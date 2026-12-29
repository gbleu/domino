//! Resolves bare package specifiers (`@scope/ui/styles/x.css`) to workspace
//! files via each workspace package's `package.json` `name` and `exports`.

use crate::types::Project;
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::fs;
use std::path::{Component, Path, PathBuf};

struct WorkspacePackage {
  name: String,
  root: PathBuf,
  source_root: PathBuf,
  exports: Option<Value>,
  main: Option<String>,
  other_entries: Vec<String>,
}

/// Conditions Node matches for an ESM `import`. `require` is left out: a dual package
/// that lists it first must still resolve to its ESM entry.
const NODE_IMPORT_CONDITIONS: [&str; 5] =
  ["node", "node-addons", "module-sync", "import", "default"];

/// Fields other tools read as the entry of a package without `exports`. Node knows `main` only.
const OTHER_ENTRY_FIELDS: [&str; 3] = ["module", "source", "types"];

/// Files a package's manifest declares for one specifier, workspace-relative.
pub(crate) struct DeclaredTargets {
  /// The one target Node would load.
  pub(crate) node: Option<PathBuf>,
  /// Every target, whatever its condition, starting with `node`.
  pub(crate) all: Vec<PathBuf>,
  root: PathBuf,
  source_root: PathBuf,
}

impl DeclaredTargets {
  /// Whether `file` is analysed code rather than build output: anything in the package's
  /// source directory, or TypeScript elsewhere under its `sourceRoot`.
  pub(crate) fn is_source(&self, file: &Path) -> bool {
    let Ok(within_source_root) = file.strip_prefix(&self.source_root) else {
      return false;
    };
    let in_source_dir = self.source_root != self.root || file.starts_with(self.root.join("src"));
    let is_typescript = file
      .extension()
      .is_some_and(|ext| ["ts", "tsx", "mts", "cts"].iter().any(|ts| ext == *ts));
    !is_declaration(file)
      && !within_source_root.parent().is_some_and(is_skipped)
      && (in_source_dir || is_typescript)
  }

  pub(crate) fn is_build_output(&self, file: &Path) -> bool {
    file
      .strip_prefix(&self.root)
      .is_ok_and(|within_root| within_root.parent().is_some_and(is_skipped))
  }
}

/// Directories the workspace walk leaves out (`WorkspaceAnalyzer::collect_file_paths`).
fn is_skipped(directory: &Path) -> bool {
  directory.iter().any(|component| {
    let name = component.to_string_lossy();
    matches!(&*name, "node_modules" | "dist" | "build") || name.starts_with('.')
  })
}

/// Declaration files sit beside the implementation, so resolving to one would hide
/// changes to it.
pub(crate) fn is_declaration(file: &Path) -> bool {
  let name = file.to_string_lossy();
  [".d.ts", ".d.mts", ".d.cts"]
    .iter()
    .any(|extension| name.ends_with(extension))
}

#[derive(Default)]
pub struct PackageIndex {
  packages: Vec<WorkspacePackage>,
}

impl PackageIndex {
  pub fn from_projects(cwd: &Path, projects: &[Project]) -> Self {
    let mut seen = FxHashSet::default();
    let mut packages: Vec<WorkspacePackage> = projects
      .iter()
      .filter(|p| seen.insert(p.root.clone()))
      .filter_map(|p| {
        let manifest: Value =
          serde_json::from_str(&fs::read_to_string(cwd.join(&p.root).join("package.json")).ok()?)
            .ok()?;
        Some(WorkspacePackage {
          name: manifest.get("name")?.as_str()?.to_string(),
          root: relative_to(cwd, &p.root),
          source_root: relative_to(cwd, &p.source_root),
          exports: manifest.get("exports").filter(|e| !e.is_null()).cloned(),
          main: manifest
            .get("main")
            .and_then(Value::as_str)
            .map(str::to_string),
          other_entries: OTHER_ENTRY_FIELDS
            .iter()
            .filter_map(|field| manifest.get(field)?.as_str().map(str::to_string))
            .collect(),
        })
      })
      .collect();
    packages.sort_by_key(|p| std::cmp::Reverse(p.name.len()));
    Self { packages }
  }

  /// Workspace-relative candidate files for a bare `specifier`. Conditional
  /// exports yield every target since the consuming bundler's conditions are unknown.
  pub fn resolve(&self, specifier: &str) -> Vec<PathBuf> {
    let Some((pkg, subpath)) = self.find(specifier) else {
      return Vec::new();
    };

    let targets = match &pkg.exports {
      None => vec![subpath],
      Some(exports) => export_targets(exports, &subpath),
    };
    targets
      .iter()
      .map(|t| normalize(&pkg.root.join(t)))
      .collect()
  }

  /// What the manifest declares for an imported module. `None` when `specifier` names no
  /// workspace package. Unlike [`PackageIndex::resolve`], honours `main` and singles out
  /// the target Node would pick.
  pub(crate) fn declared_targets(&self, specifier: &str) -> Option<DeclaredTargets> {
    let (pkg, subpath) = self.find(specifier)?;
    let (node, all) = match &pkg.exports {
      Some(exports) => (
        find_export(exports, &subpath)
          .and_then(|(target, wildcard)| node_target(target, wildcard))
          .flatten(),
        export_targets(exports, &subpath)
          .into_iter()
          .filter(|target| target.starts_with("./"))
          .collect(),
      ),
      None if subpath == "." => (
        pkg.main.clone(),
        // The package root last, for its index file.
        pkg.other_entries.iter().cloned().chain([subpath]).collect(),
      ),
      None => (Some(subpath.clone()), vec![subpath]),
    };
    let locate = |target: &String| normalize(&pkg.root.join(target));
    Some(DeclaredTargets {
      node: node.as_ref().map(locate),
      all: node.iter().chain(&all).map(locate).collect(),
      root: pkg.root.clone(),
      source_root: pkg.source_root.clone(),
    })
  }

  fn find(&self, specifier: &str) -> Option<(&WorkspacePackage, String)> {
    self.packages.iter().find_map(|pkg| {
      let rest = specifier.strip_prefix(pkg.name.as_str())?;
      match rest {
        "" => Some((pkg, ".".to_string())),
        _ => rest.strip_prefix('/').map(|s| (pkg, format!("./{s}"))),
      }
    })
  }
}

fn export_targets(exports: &Value, subpath: &str) -> Vec<String> {
  find_export(exports, subpath)
    .map(|(target, wildcard)| collect_strings(target, wildcard))
    .unwrap_or_default()
}

/// The `exports` value for `subpath`, with the text its `*` matched.
fn find_export<'a>(exports: &'a Value, subpath: &'a str) -> Option<(&'a Value, Option<&'a str>)> {
  let subpath_map = match exports {
    Value::Object(map) if map.keys().any(|k| k.starts_with('.')) => map,
    _ if subpath == "." => return Some((exports, None)),
    _ => return None,
  };

  if let Some(target) = subpath_map.get(subpath) {
    return Some((target, None));
  }
  subpath_map
    .iter()
    .filter_map(|(key, target)| {
      let (prefix, suffix) = key.split_once('*')?;
      let matched = subpath.strip_prefix(prefix)?.strip_suffix(suffix)?;
      Some(((prefix.len(), key.len()), target, matched))
    })
    .max_by_key(|(specificity, ..)| *specificity)
    .map(|(_, target, matched)| (target, Some(matched)))
}

/// `None` when no condition matches, `Some(None)` when the match is blocked by `null` or an
/// invalid target: Node then stops instead of trying the next condition.
///
/// Relies on `serde_json` keeping key order (`preserve_order`, enabled by `oxc_resolver`):
/// Node takes the first condition that matches.
fn node_target(target: &Value, wildcard: Option<&str>) -> Option<Option<String>> {
  match target {
    Value::String(path) if path.starts_with("./") => Some(collect_strings(target, wildcard).pop()),
    Value::Array(items) => {
      let mut blocked = None;
      for item in items {
        match node_target(item, wildcard) {
          Some(None) => blocked = Some(None),
          Some(found) => return Some(found),
          None => {}
        }
      }
      blocked
    }
    Value::Object(map) => map
      .iter()
      .filter(|(condition, _)| NODE_IMPORT_CONDITIONS.contains(&condition.as_str()))
      .find_map(|(_, nested)| node_target(nested, wildcard)),
    _ => Some(None),
  }
}

fn collect_strings(target: &Value, wildcard: Option<&str>) -> Vec<String> {
  match target {
    Value::String(s) => vec![match wildcard {
      Some(w) => s.replace('*', w),
      None => s.clone(),
    }],
    Value::Array(items) => items
      .iter()
      .flat_map(|v| collect_strings(v, wildcard))
      .collect(),
    Value::Object(map) => map
      .values()
      .flat_map(|v| collect_strings(v, wildcard))
      .collect(),
    _ => Vec::new(),
  }
}

fn relative_to(cwd: &Path, path: &Path) -> PathBuf {
  normalize(path.strip_prefix(cwd).unwrap_or(path))
}

pub(crate) fn normalize(path: &Path) -> PathBuf {
  let mut out = PathBuf::new();
  for component in path.components() {
    match component {
      Component::ParentDir => {
        out.pop();
      }
      Component::CurDir => {}
      other => out.push(other),
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;
  use serde_json::json;
  use tempfile::TempDir;

  fn index(manifests: &[(&str, Value)]) -> (TempDir, PackageIndex) {
    let tmp = TempDir::new().unwrap();
    let projects: Vec<Project> = manifests
      .iter()
      .map(|(root, manifest)| {
        fs::create_dir_all(tmp.path().join(root)).unwrap();
        fs::write(
          tmp.path().join(root).join("package.json"),
          manifest.to_string(),
        )
        .unwrap();
        Project {
          name: root.to_string(),
          root: PathBuf::from(root),
          source_root: PathBuf::from(root).join("src"),
          ts_config: None,
          implicit_dependencies: vec![],
          config_dependencies: vec![],
          targets: vec![],
        }
      })
      .collect();
    let idx = PackageIndex::from_projects(tmp.path(), &projects);
    (tmp, idx)
  }

  #[test]
  fn exact_subpath_export() {
    let (_tmp, idx) = index(&[(
      "packages/ui",
      json!({"name": "@scope/ui", "exports": {"./styles/x.css": "./src/styles/x.css"}}),
    )]);
    assert_eq!(
      idx.resolve("@scope/ui/styles/x.css"),
      vec![PathBuf::from("packages/ui/src/styles/x.css")]
    );
    assert!(idx.resolve("@scope/ui/styles/y.css").is_empty());
  }

  #[test]
  fn wildcard_and_conditional_exports() {
    let (_tmp, idx) = index(&[(
      "packages/ui",
      json!({"name": "@scope/ui", "exports": {
        ".": {"import": "./src/index.ts", "default": "./dist/index.js"},
        "./*": "./src/*",
        "./styles/*.css": {"style": "./src/styles/*.css"}
      }}),
    )]);
    assert_eq!(
      idx.resolve("@scope/ui/styles/x.css"),
      vec![PathBuf::from("packages/ui/src/styles/x.css")]
    );
    assert_eq!(
      idx.resolve("@scope/ui/theme.css"),
      vec![PathBuf::from("packages/ui/src/theme.css")]
    );
    let mut root = idx.resolve("@scope/ui");
    root.sort();
    assert_eq!(
      root,
      vec![
        PathBuf::from("packages/ui/dist/index.js"),
        PathBuf::from("packages/ui/src/index.ts"),
      ]
    );
  }

  #[test]
  fn longer_pattern_wins_when_prefixes_tie() {
    let (_tmp, idx) = index(&[(
      "packages/ui",
      json!({"name": "@scope/ui", "exports": {
        "./features/*.js": "./src/specific/*.ts",
        "./features/*": "./src/general/*"
      }}),
    )]);
    assert_eq!(
      idx.resolve("@scope/ui/features/a.js"),
      vec![PathBuf::from("packages/ui/src/specific/a.ts")]
    );
  }

  #[test]
  fn no_exports_falls_back_to_package_root() {
    let (_tmp, idx) = index(&[("packages/ui", json!({"name": "@scope/ui"}))]);
    assert_eq!(
      idx.resolve("@scope/ui/src/styles/x.css"),
      vec![PathBuf::from("packages/ui/src/styles/x.css")]
    );
  }

  #[test]
  fn longest_name_wins_and_prefix_must_end_at_segment() {
    let (_tmp, idx) = index(&[
      ("packages/ui", json!({"name": "@scope/ui"})),
      ("packages/ui-kit", json!({"name": "@scope/ui-kit"})),
    ]);
    assert_eq!(
      idx.resolve("@scope/ui-kit/a.css"),
      vec![PathBuf::from("packages/ui-kit/a.css")]
    );
    assert!(idx.resolve("@scope/uix/a.css").is_empty());
  }
}
