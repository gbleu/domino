use super::package_exports::{is_declaration, PackageIndex};
use super::resolve_options::{create_resolve_options, is_workspace_specifier};
use super::tsconfig_paths::TsconfigPaths;
use crate::types::Project;
use oxc_resolver::{AliasValue, Resolver};
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

type TsconfigPathsCache = RwLock<FxHashMap<PathBuf, Option<Arc<TsconfigPaths>>>>;
type TsconfigCandidateCache = RwLock<FxHashMap<PathBuf, Vec<PathBuf>>>;

/// Import resolution shared by the import index, the re-export index and the
/// reference finder, so all three agree on what a specifier points at.
///
/// An import first goes through the `paths` of the nearest `tsconfig.json` above the
/// importing file, so aliases a project declares for itself (e.g. an app's `$pages/*`)
/// reach their target. `tsconfig.base.json` alone only knows the workspace-wide ones.
/// When no such alias matches or its targets do not exist, the import resolves through
/// `tsconfig.base.json` as before.
///
/// The nearest `tsconfig.json` stands in for the one that owns the file: its `include`
/// and `exclude` are not checked. A file a stricter config would leave out still sees
/// that config's aliases, which can only add import edges.
///
/// An Nx project is often built with `tsconfig.lib.json`, `tsconfig.app.json` or a build
/// target's `tsConfig` rather than a `tsconfig.json`, so the ancestor walk alone would miss
/// aliases declared only there. Those are tried after the ancestor's, never instead of it:
/// a specifier that resolves today keeps resolving through the same config.
///
/// A workspace package then resolves through its `package.json` `exports` or `main` when
/// they lead to its sources. They often name build output instead, which is not analysed,
/// so in that case the import keeps resolving to the package's `src/` directory.
///
/// `Sync`: the import index resolves in parallel, so both caches sit behind locks.
pub(crate) struct WorkspaceResolver {
  cwd: PathBuf,
  projects: Vec<Project>,
  root_path_prefixes: Vec<String>,
  resolver: Resolver,
  /// `resolver` with the package names ignored, so only a tsconfig alias resolves one.
  tsconfig_resolver: Resolver,
  packages: PackageIndex,
  candidates_by_directory: TsconfigCandidateCache,
  paths_by_tsconfig: TsconfigPathsCache,
}

impl WorkspaceResolver {
  pub(crate) fn new(cwd: &Path, projects: Vec<Project>, root_path_prefixes: Vec<String>) -> Self {
    // Absolute once, here. `workspace_relative` strips this prefix off paths the resolver
    // returns, and those are absolute — so a relative `--cwd` made every strip fail and the
    // whole workspace resolve to nothing. Every other cwd comparison below assumes the same
    // footing.
    let cwd = std::path::absolute(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let options = create_resolve_options(&cwd, &projects);
    let mut tsconfig_options = options.clone();
    for (_, targets) in &mut tsconfig_options.alias {
      *targets = vec![AliasValue::Ignore];
    }
    let resolver = Resolver::new(options);
    Self {
      tsconfig_resolver: resolver.clone_with_options(tsconfig_options),
      resolver,
      packages: PackageIndex::from_projects(&cwd, &projects),
      cwd,
      projects,
      root_path_prefixes,
      candidates_by_directory: RwLock::default(),
      paths_by_tsconfig: RwLock::default(),
    }
  }

  /// Resolve `specifier` imported from the workspace-relative `importing_file` to a
  /// workspace-relative path. `None` when the import is external, unresolvable, or
  /// resolves outside the workspace.
  pub(crate) fn resolve(&self, importing_file: &Path, specifier: &str) -> Option<PathBuf> {
    let from_path = self.cwd.join(importing_file);
    let context = from_path.parent()?;

    if !is_relative_specifier(specifier) {
      for paths in self.tsconfig_paths_for(context) {
        let aliased = self.resolve_alias(context, &paths, specifier);
        if aliased.is_some() {
          return aliased;
        }
      }
    }

    if !is_workspace_specifier(specifier, &self.projects, &self.root_path_prefixes) {
      return None;
    }

    let configured = self.resolve_configured(context, specifier);
    let Some(declared) = self.packages.declared_targets(specifier) else {
      return configured;
    };
    let locate = |target: &PathBuf| self.resolve_path(context, &self.cwd.join(target));
    let files: Vec<PathBuf> = declared.all.iter().filter_map(locate).collect();

    // Conditions can name several sources (`node` and `browser` entries, say) while an
    // import resolves to one file, so one already reached is kept.
    if configured
      .as_ref()
      .is_some_and(|file| declared.is_source(file) && files.contains(file))
    {
      return configured;
    }

    let node_source = declared
      .node
      .as_ref()
      .and_then(locate)
      .filter(|file| declared.is_source(file));
    if node_source.is_some() && self.tsconfig_resolver.resolve(context, specifier).is_err() {
      return node_source;
    }

    configured
      .as_ref()
      .filter(|file| !declared.is_build_output(file))
      .or_else(|| files.iter().find(|file| declared.is_source(file)))
      .or(configured.as_ref())
      .or_else(|| files.iter().find(|file| !is_declaration(file)))
      .or_else(|| files.first())
      .cloned()
  }

  /// Resolution through `tsconfig.base.json` and the aliases from each package name to
  /// its source directory.
  fn resolve_configured(&self, context: &Path, specifier: &str) -> Option<PathBuf> {
    match self.resolver.resolve(context, specifier) {
      Ok(resolution) => self.workspace_relative(resolution.path()),
      Err(_) => super::simple_resolve_relative(&self.cwd, context, specifier),
    }
  }

  fn resolve_alias(
    &self,
    context: &Path,
    paths: &TsconfigPaths,
    specifier: &str,
  ) -> Option<PathBuf> {
    paths
      .candidates(specifier)
      .into_iter()
      .find_map(|candidate| self.resolve_path(context, &candidate))
  }

  fn resolve_path(&self, context: &Path, path: &Path) -> Option<PathBuf> {
    let resolution = self.resolver.resolve(context, path.to_str()?).ok()?;
    self.workspace_relative(resolution.path())
  }

  fn workspace_relative(&self, path: &Path) -> Option<PathBuf> {
    path.strip_prefix(&self.cwd).ok().map(Path::to_path_buf)
  }

  /// The configs whose `paths` apply to a file in `directory`, nearest first.
  fn tsconfig_paths_for(&self, directory: &Path) -> Vec<Arc<TsconfigPaths>> {
    self
      .tsconfig_candidates(directory)
      .into_iter()
      .filter_map(|tsconfig| self.load_tsconfig_paths(tsconfig))
      .collect()
  }

  fn tsconfig_candidates(&self, directory: &Path) -> Vec<PathBuf> {
    if let Some(cached) = read_candidate_cache(&self.candidates_by_directory, directory) {
      return cached;
    }

    let ancestor = directory
      .ancestors()
      .take_while(|ancestor| ancestor.starts_with(&self.cwd))
      .map(|ancestor| ancestor.join("tsconfig.json"))
      .find(|tsconfig| tsconfig.is_file());

    let configured = self
      .owning_project_tsconfig(directory)
      .filter(|tsconfig| tsconfig.is_file() && Some(tsconfig) != ancestor.as_ref());

    // Most specific first, by the directory each config sits in. On a tie the project's
    // configured tsconfig goes first: a `tsconfig.json` beside `tsconfig.lib.json` is the
    // ancestor walk's guess, while the configured one is what Nx actually builds the
    // project with, so it decides an alias the two define differently.
    let mut candidates: Vec<PathBuf> = [configured, ancestor].into_iter().flatten().collect();
    candidates.sort_by_key(|tsconfig| std::cmp::Reverse(config_depth(tsconfig)));

    write_candidate_cache(
      &self.candidates_by_directory,
      directory.to_path_buf(),
      candidates.clone(),
    );
    candidates
  }

  /// The `tsConfig` recorded for the innermost project containing `directory`. Nx records
  /// the config the project is actually built with, which the ancestor walk cannot infer
  /// from the filename alone.
  fn owning_project_tsconfig(&self, directory: &Path) -> Option<PathBuf> {
    let relative = directory.strip_prefix(&self.cwd).ok()?;
    let ts_config = self
      .projects
      .iter()
      .filter(|project| project_contains(&project.root, relative))
      .max_by_key(|project| project_root_depth(&project.root))?
      .ts_config
      .as_ref()?;

    // `Project::ts_config` has no single representation: the Nx loader stores `cwd.join(..)`
    // — which is still syntactically relative when `--cwd` itself is — while the Node API
    // supplies a workspace-relative path. Testing `is_absolute` picks wrong for the first,
    // joining `cwd` twice and losing the config, so try both readings and take the one that
    // is actually a file rather than inferring which kind it is.
    [ts_config.clone(), self.cwd.join(ts_config)]
      .into_iter()
      .find(|candidate| candidate.is_file())
      // Absolute, because its directory becomes the base for `paths` targets and the
      // resolver reads a relative-looking candidate as relative to the importing file.
      .map(|candidate| std::path::absolute(&candidate).unwrap_or(candidate))
  }

  fn load_tsconfig_paths(&self, tsconfig: PathBuf) -> Option<Arc<TsconfigPaths>> {
    if let Some(cached) = read_cache(&self.paths_by_tsconfig, &tsconfig) {
      return cached;
    }
    let paths = TsconfigPaths::load(&tsconfig, &self.cwd, &self.projects).map(Arc::new);
    write_cache(&self.paths_by_tsconfig, tsconfig, paths.clone());
    paths
  }
}

/// TypeScript's `pathIsRelative`: `./x`, `../x`, `.` and `..` resolve from the importing
/// file and never through `paths`, even a catch-all `"*"` key.
fn is_relative_specifier(specifier: &str) -> bool {
  specifier
    .strip_prefix("..")
    .or_else(|| specifier.strip_prefix('.'))
    .is_some_and(|rest| rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\'))
}

/// A workspace-root project has an empty root (the Nx loader's `strip_prefix(cwd)`) or a
/// literal `"."`, and contains every file. Unlike the sourceRoot fallback index in
/// `utils`, ranking by depth means it is only ever the last resort, so including it costs
/// nothing and is the only way a root-level app's configured tsconfig is ever consulted.
fn project_contains(root: &Path, relative: &Path) -> bool {
  is_workspace_root(root) || relative.starts_with(root)
}

fn project_root_depth(root: &Path) -> usize {
  if is_workspace_root(root) {
    0
  } else {
    root.components().count()
  }
}

fn config_depth(tsconfig: &Path) -> usize {
  tsconfig.parent().map_or(0, |dir| dir.components().count())
}

fn is_workspace_root(root: &Path) -> bool {
  root.as_os_str().is_empty() || root == Path::new(".")
}

/// A poisoned lock only means another thread panicked mid-insert; the map itself is
/// still a valid cache, so keep using it.
fn read_cache(cache: &TsconfigPathsCache, key: &Path) -> Option<Option<Arc<TsconfigPaths>>> {
  cache
    .read()
    .unwrap_or_else(|poisoned| poisoned.into_inner())
    .get(key)
    .cloned()
}

fn write_cache(cache: &TsconfigPathsCache, key: PathBuf, value: Option<Arc<TsconfigPaths>>) {
  cache
    .write()
    .unwrap_or_else(|poisoned| poisoned.into_inner())
    .insert(key, value);
}

fn read_candidate_cache(cache: &TsconfigCandidateCache, key: &Path) -> Option<Vec<PathBuf>> {
  cache
    .read()
    .unwrap_or_else(|poisoned| poisoned.into_inner())
    .get(key)
    .cloned()
}

fn write_candidate_cache(cache: &TsconfigCandidateCache, key: PathBuf, value: Vec<PathBuf>) {
  cache
    .write()
    .unwrap_or_else(|poisoned| poisoned.into_inner())
    .insert(key, value);
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::semantic::package_exports::normalize as normalize_path;
  use serde_json::json;
  use std::fs;
  use tempfile::TempDir;

  #[test]
  fn test_paths_skip_relative_specifiers() {
    let tmp = TempDir::new().unwrap();
    let cwd = tmp.path().canonicalize().unwrap();
    fs::create_dir_all(cwd.join("src")).unwrap();
    fs::create_dir_all(cwd.join("types")).unwrap();
    fs::write(
      cwd.join("tsconfig.json"),
      r#"{ "compilerOptions": { "paths": { "*": ["./types/*"] } } }"#,
    )
    .unwrap();
    fs::write(cwd.join("src/foo.ts"), "export const foo = 1;").unwrap();
    fs::write(cwd.join("types/foo.ts"), "export const foo = 2;").unwrap();
    fs::write(cwd.join("types/react.ts"), "export const react = 1;").unwrap();

    let resolver = WorkspaceResolver::new(&cwd, vec![], vec![]);

    assert_eq!(
      resolver.resolve(Path::new("src/app.ts"), "./foo"),
      Some(PathBuf::from("src/foo.ts")),
      "a relative import resolves from the importing file, never through `paths`"
    );
    assert_eq!(
      resolver.resolve(Path::new("src/app.ts"), "react"),
      Some(PathBuf::from("types/react.ts")),
      "a bare specifier still goes through `paths`"
    );
  }

  /// An Nx library declares its aliases in `tsconfig.lib.json`, the config Nx records in
  /// `Project::ts_config`. No `tsconfig.json` anywhere declares them, so the ancestor walk
  /// alone resolves nothing and the importing project is never marked affected.
  #[test]
  fn test_paths_from_project_configured_tsconfig() {
    let tmp = TempDir::new().unwrap();
    let cwd = tmp.path().canonicalize().unwrap();
    fs::create_dir_all(cwd.join("libs/ui/src")).unwrap();
    fs::write(
      cwd.join("libs/ui/tsconfig.lib.json"),
      r#"{ "compilerOptions": { "paths": { "$ui/*": ["./src/*"] } } }"#,
    )
    .unwrap();
    fs::write(
      cwd.join("libs/ui/src/button.ts"),
      "export const button = 1;",
    )
    .unwrap();

    let project = Project {
      name: "ui".to_string(),
      root: PathBuf::from("libs/ui"),
      source_root: PathBuf::from("libs/ui/src"),
      ts_config: Some(PathBuf::from("libs/ui/tsconfig.lib.json")),
      implicit_dependencies: vec![],
      config_dependencies: vec![],
      targets: vec![],
    };

    let without_project = WorkspaceResolver::new(&cwd, vec![], vec![]);
    assert_eq!(
      without_project.resolve(Path::new("libs/ui/src/app.ts"), "$ui/button"),
      None,
      "no tsconfig.json declares the alias, so the ancestor walk cannot find it"
    );

    let resolver = WorkspaceResolver::new(&cwd, vec![project], vec![]);
    assert_eq!(
      resolver.resolve(Path::new("libs/ui/src/app.ts"), "$ui/button"),
      Some(PathBuf::from("libs/ui/src/button.ts")),
      "the project's configured tsconfig supplies the alias"
    );
  }

  /// When both sit in the project directory, the config Nx builds with decides an alias
  /// the two define differently — the sibling `tsconfig.json` is only the ancestor walk's
  /// guess at which config owns the file.
  #[test]
  fn test_configured_tsconfig_wins_over_sibling_ancestor() {
    let tmp = TempDir::new().unwrap();
    let cwd = tmp.path().canonicalize().unwrap();
    fs::create_dir_all(cwd.join("libs/ui/src")).unwrap();
    fs::create_dir_all(cwd.join("libs/ui/shared")).unwrap();
    fs::write(
      cwd.join("libs/ui/tsconfig.json"),
      r#"{ "compilerOptions": { "paths": { "$ui/*": ["./shared/*"] } } }"#,
    )
    .unwrap();
    fs::write(
      cwd.join("libs/ui/tsconfig.lib.json"),
      r#"{ "compilerOptions": { "paths": { "$ui/*": ["./src/*"] } } }"#,
    )
    .unwrap();
    fs::write(cwd.join("libs/ui/shared/button.ts"), "export const a = 1;").unwrap();
    fs::write(cwd.join("libs/ui/src/button.ts"), "export const b = 2;").unwrap();

    let project = Project {
      name: "ui".to_string(),
      root: PathBuf::from("libs/ui"),
      source_root: PathBuf::from("libs/ui/src"),
      ts_config: Some(PathBuf::from("libs/ui/tsconfig.lib.json")),
      implicit_dependencies: vec![],
      config_dependencies: vec![],
      targets: vec![],
    };

    let resolver = WorkspaceResolver::new(&cwd, vec![project], vec![]);
    assert_eq!(
      resolver.resolve(Path::new("libs/ui/src/app.ts"), "$ui/button"),
      Some(PathBuf::from("libs/ui/src/button.ts")),
      "the project's configured tsconfig decides, not the sibling tsconfig.json"
    );
  }

  /// Specificity still orders the candidates: a `tsconfig.json` deeper than the project
  /// root is closer to the file than the project's configured config, so it goes first.
  #[test]
  fn test_deeper_ancestor_tsconfig_wins_over_configured() {
    let tmp = TempDir::new().unwrap();
    let cwd = tmp.path().canonicalize().unwrap();
    fs::create_dir_all(cwd.join("libs/ui/src/nested")).unwrap();
    fs::create_dir_all(cwd.join("libs/ui/lib-target")).unwrap();
    fs::write(
      cwd.join("libs/ui/tsconfig.lib.json"),
      r#"{ "compilerOptions": { "paths": { "$ui/*": ["./lib-target/*"] } } }"#,
    )
    .unwrap();
    fs::write(
      cwd.join("libs/ui/src/nested/tsconfig.json"),
      r#"{ "compilerOptions": { "paths": { "$ui/*": ["./deep/*"] } } }"#,
    )
    .unwrap();
    fs::create_dir_all(cwd.join("libs/ui/src/nested/deep")).unwrap();
    fs::write(
      cwd.join("libs/ui/lib-target/button.ts"),
      "export const a = 1;",
    )
    .unwrap();
    fs::write(
      cwd.join("libs/ui/src/nested/deep/button.ts"),
      "export const b = 2;",
    )
    .unwrap();

    let project = Project {
      name: "ui".to_string(),
      root: PathBuf::from("libs/ui"),
      source_root: PathBuf::from("libs/ui/src"),
      ts_config: Some(PathBuf::from("libs/ui/tsconfig.lib.json")),
      implicit_dependencies: vec![],
      config_dependencies: vec![],
      targets: vec![],
    };

    let resolver = WorkspaceResolver::new(&cwd, vec![project], vec![]);
    assert_eq!(
      resolver.resolve(Path::new("libs/ui/src/nested/app.ts"), "$ui/button"),
      Some(PathBuf::from("libs/ui/src/nested/deep/button.ts")),
      "a tsconfig.json nearer the file outranks the project's configured one"
    );
  }

  /// The Nx loader stores `cwd.join(tsConfig)`, which is still syntactically relative when
  /// `--cwd` is. Treating "not absolute" as "workspace-relative" joined `cwd` twice and the
  /// configured config vanished, taking its aliases with it.
  #[test]
  fn test_configured_tsconfig_with_relative_cwd() {
    // Relative to the process directory, so `cwd` itself is a relative path.
    let tmp = TempDir::new_in(".").unwrap();
    let cwd = PathBuf::from(tmp.path().file_name().unwrap());
    fs::create_dir_all(cwd.join("apps/web/src")).unwrap();
    fs::write(
      cwd.join("apps/web/tsconfig.app.json"),
      r#"{ "compilerOptions": { "paths": { "$app/*": ["./src/*"] } } }"#,
    )
    .unwrap();
    fs::write(cwd.join("apps/web/src/home.ts"), "export const home = 1;").unwrap();

    let project = Project {
      name: "web".to_string(),
      root: PathBuf::from("apps/web"),
      source_root: PathBuf::from("apps/web/src"),
      // As the Nx loader stores it: cwd.join(..), relative because cwd is.
      ts_config: Some(cwd.join("apps/web/tsconfig.app.json")),
      implicit_dependencies: vec![],
      config_dependencies: vec![],
      targets: vec![],
    };

    let resolver = WorkspaceResolver::new(&cwd, vec![project], vec![]);
    assert_eq!(
      resolver.resolve(Path::new("apps/web/src/main.ts"), "$app/home"),
      Some(PathBuf::from("apps/web/src/home.ts")),
      "a cwd-joined relative tsConfig must not be joined to cwd a second time"
    );
  }

  /// A root-level Nx app has an empty `root` and is built with `tsconfig.app.json`. It is
  /// the least specific match, so it must still be consulted when nothing deeper owns the
  /// file — the sourceRoot index in `utils` excludes it for a different reason.
  #[test]
  fn test_paths_from_workspace_root_project() {
    for root in ["", "."] {
      let tmp = TempDir::new().unwrap();
      let cwd = tmp.path().canonicalize().unwrap();
      fs::create_dir_all(cwd.join("src")).unwrap();
      fs::write(
        cwd.join("tsconfig.app.json"),
        r#"{ "compilerOptions": { "paths": { "$app/*": ["./src/*"] } } }"#,
      )
      .unwrap();
      fs::write(cwd.join("src/home.ts"), "export const home = 1;").unwrap();

      let project = Project {
        name: "app".to_string(),
        root: PathBuf::from(root),
        source_root: PathBuf::from("src"),
        ts_config: Some(PathBuf::from("tsconfig.app.json")),
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      };

      let resolver = WorkspaceResolver::new(&cwd, vec![project], vec![]);
      assert_eq!(
        resolver.resolve(Path::new("src/main.ts"), "$app/home"),
        Some(PathBuf::from("src/home.ts")),
        "root project with root={root:?} should supply its configured aliases"
      );
    }
  }

  /// A deeper project still outranks the workspace-root one.
  #[test]
  fn test_deeper_project_outranks_workspace_root() {
    let tmp = TempDir::new().unwrap();
    let cwd = tmp.path().canonicalize().unwrap();
    fs::create_dir_all(cwd.join("libs/ui/src")).unwrap();
    fs::create_dir_all(cwd.join("root-src")).unwrap();
    fs::write(
      cwd.join("tsconfig.app.json"),
      r#"{ "compilerOptions": { "paths": { "$x/*": ["./root-src/*"] } } }"#,
    )
    .unwrap();
    fs::write(
      cwd.join("libs/ui/tsconfig.lib.json"),
      r#"{ "compilerOptions": { "paths": { "$x/*": ["./src/*"] } } }"#,
    )
    .unwrap();
    fs::write(cwd.join("root-src/thing.ts"), "export const a = 1;").unwrap();
    fs::write(cwd.join("libs/ui/src/thing.ts"), "export const b = 2;").unwrap();

    let projects = vec![
      Project {
        name: "app".to_string(),
        root: PathBuf::from(""),
        source_root: PathBuf::from("root-src"),
        ts_config: Some(PathBuf::from("tsconfig.app.json")),
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      },
      Project {
        name: "ui".to_string(),
        root: PathBuf::from("libs/ui"),
        source_root: PathBuf::from("libs/ui/src"),
        ts_config: Some(PathBuf::from("libs/ui/tsconfig.lib.json")),
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      },
    ];

    let resolver = WorkspaceResolver::new(&cwd, projects, vec![]);
    assert_eq!(
      resolver.resolve(Path::new("libs/ui/src/app.ts"), "$x/thing"),
      Some(PathBuf::from("libs/ui/src/thing.ts")),
      "the innermost project's tsconfig wins over the workspace-root one"
    );
  }

  /// A package declaring Node subpath imports (`package.json` "imports"), a nested
  /// package declaring the same key for its own files, and a package declaring none.
  fn package_imports_workspace() -> (TempDir, PathBuf) {
    let tmp = TempDir::new().unwrap();
    let cwd = tmp.path().canonicalize().unwrap();
    for dir in [
      "apps/my-app/config",
      "apps/my-app/src/lib/internal",
      "apps/my-app/src/internal",
      "apps/my-app/src/runtime",
      "apps/my-app/nested/lib",
      "apps/web/src/lib",
    ] {
      fs::create_dir_all(cwd.join(dir)).unwrap();
    }
    fs::write(
      cwd.join("apps/my-app/package.json"),
      r##"{
  "name": "my-app",
  "type": "module",
  "imports": {
    "#config": "./config/index.ts",
    "#lib/*": "./src/lib/*",
    "#lib/internal/*": "./src/internal/*",
    "#runtime": { "node": "./src/runtime/node.ts", "import": "./src/runtime/esm.ts", "default": "./src/runtime/fallback.ts" },
    "#runtime-fallback": { "browser": "./src/runtime/browser.ts", "default": "./src/runtime/fallback.ts" },
    "#array": ["../outside.ts", "./src/runtime/esm.ts"],
    "#external": "some-external-package"
  }
}"##,
    )
    .unwrap();
    fs::write(
      cwd.join("apps/my-app/nested/package.json"),
      r##"{ "name": "my-app-nested", "imports": { "#lib/*": "./lib/*" } }"##,
    )
    .unwrap();
    fs::write(cwd.join("apps/web/package.json"), r#"{ "name": "web" }"#).unwrap();
    for file in [
      "apps/my-app/config/index.ts",
      "apps/my-app/src/lib/utils.ts",
      "apps/my-app/src/lib/internal/helper.ts",
      "apps/my-app/src/internal/helper.ts",
      "apps/my-app/src/runtime/node.ts",
      "apps/my-app/src/runtime/esm.ts",
      "apps/my-app/src/runtime/fallback.ts",
      "apps/my-app/src/runtime/browser.ts",
      "apps/my-app/nested/lib/utils.ts",
      "apps/web/src/lib/utils.ts",
    ] {
      fs::write(cwd.join(file), "export const value = 1;").unwrap();
    }
    (tmp, cwd)
  }

  #[test]
  fn test_package_imports_exact_and_pattern_keys() {
    let (_tmp, cwd) = package_imports_workspace();
    let resolver = WorkspaceResolver::new(&cwd, vec![], vec![]);
    let from = Path::new("apps/my-app/src/features/feature.spec.ts");

    assert_eq!(
      resolver.resolve(from, "#config"),
      Some(PathBuf::from("apps/my-app/config/index.ts")),
      "an exact key maps to its target, relative to the package directory"
    );
    assert_eq!(
      resolver.resolve(from, "#lib/utils.ts"),
      Some(PathBuf::from("apps/my-app/src/lib/utils.ts")),
      "a `*` key substitutes the matched subpath into the target"
    );
    assert_eq!(
      resolver.resolve(from, "#lib/internal/helper.ts"),
      Some(PathBuf::from("apps/my-app/src/internal/helper.ts")),
      "the key with the longest prefix before `*` wins"
    );
    assert_eq!(
      resolver.resolve(from, "#unknown/thing.ts"),
      None,
      "a key the package does not declare resolves to nothing"
    );
  }

  #[test]
  fn test_package_imports_map_output_extension_to_source() {
    let (_tmp, cwd) = package_imports_workspace();
    let resolver = WorkspaceResolver::new(&cwd, vec![], vec![]);
    let from = Path::new("apps/my-app/src/features/feature.spec.ts");

    assert_eq!(
      resolver.resolve(from, "#lib/utils.js"),
      Some(PathBuf::from("apps/my-app/src/lib/utils.ts")),
      "a `.js` target resolves to its `.ts` source, as a relative import does"
    );
    assert_eq!(
      resolver.resolve(from, "#lib/utils"),
      Some(PathBuf::from("apps/my-app/src/lib/utils.ts")),
      "an extensionless target goes through the extension candidates"
    );
  }

  #[test]
  fn test_package_imports_conditional_and_array_targets() {
    let (_tmp, cwd) = package_imports_workspace();
    let resolver = WorkspaceResolver::new(&cwd, vec![], vec![]);
    let from = Path::new("apps/my-app/src/features/feature.spec.ts");

    assert_eq!(
      resolver.resolve(from, "#runtime"),
      Some(PathBuf::from("apps/my-app/src/runtime/esm.ts")),
      "the first key in file order among the active conditions wins; `node` is not one"
    );
    assert_eq!(
      resolver.resolve(from, "#runtime-fallback"),
      Some(PathBuf::from("apps/my-app/src/runtime/fallback.ts")),
      "an inactive condition falls through to `default`"
    );
    assert_eq!(
      resolver.resolve(from, "#array"),
      Some(PathBuf::from("apps/my-app/src/runtime/esm.ts")),
      "an array target skips invalid entries and takes the first valid one"
    );
    assert_eq!(
      resolver.resolve(from, "#external"),
      None,
      "a bare package target outside the workspace stays unresolved"
    );
  }

  /// The package scope is the nearest `package.json` above the importing file, even when
  /// an enclosing package declares the same key.
  #[test]
  fn test_package_imports_use_nearest_package_scope() {
    let (_tmp, cwd) = package_imports_workspace();
    let resolver = WorkspaceResolver::new(&cwd, vec![], vec![]);

    assert_eq!(
      resolver.resolve(Path::new("apps/my-app/nested/consumer.ts"), "#lib/utils.ts"),
      Some(PathBuf::from("apps/my-app/nested/lib/utils.ts")),
      "the nested package's own `imports` apply, not its parent's"
    );
    assert_eq!(
      resolver.resolve(Path::new("apps/web/src/consumer.ts"), "#lib/utils.ts"),
      None,
      "a package without `imports` does not inherit another package's"
    );
  }

  /// `packages/lib`, published as `@acme/lib`, holding `files` and `manifest`'s fields.
  fn package_workspace(manifest: serde_json::Value, files: &[&str]) -> (TempDir, Vec<Project>) {
    let tmp = TempDir::new().unwrap();
    let mut manifest = manifest;
    manifest["name"] = "@acme/lib".into();
    let manifest = manifest.to_string();
    let sources = files.iter().map(|file| (*file, "export const v = 1;"));
    for (file, content) in sources.chain([
      ("package.json", manifest.as_str()),
      (
        "../app/src/main.ts",
        "import { v } from '@acme/lib/feature';\nv;",
      ),
    ]) {
      let path = normalize_path(&tmp.path().join("packages/lib").join(file));
      fs::create_dir_all(path.parent().unwrap()).unwrap();
      fs::write(path, content).unwrap();
    }
    let projects = [("@acme/lib", "packages/lib"), ("@acme/app", "packages/app")]
      .map(|(name, root)| Project {
        name: name.to_string(),
        root: PathBuf::from(root),
        source_root: PathBuf::from(root),
        ts_config: None,
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      })
      .to_vec();
    (tmp, projects)
  }

  fn resolve_package(
    manifest: serde_json::Value,
    files: &[&str],
    specifier: &str,
  ) -> Option<String> {
    let (tmp, projects) = package_workspace(manifest, files);
    let cwd = tmp.path().canonicalize().unwrap();
    WorkspaceResolver::new(&cwd, projects, vec![])
      .resolve(Path::new("packages/app/src/main.ts"), specifier)
      .map(|path| path.to_string_lossy().replace('\\', "/"))
      .map(|path| path.replacen("packages/lib/", "", 1))
  }

  #[test]
  fn test_package_exports_and_main_lead_to_sources() {
    let files = &[
      "src/index.ts",
      "src/x.ts",
      "src/legacy.cts",
      "src/feature.ts",
    ];
    for (manifest, specifier) in [
      (json!({"exports": "./src/x.ts"}), "@acme/lib"),
      (
        json!({"exports": {"./feature": "./src/x.ts"}}),
        "@acme/lib/feature",
      ),
      (
        json!({"exports": {"./feature": "./src/x.js"}}),
        "@acme/lib/feature",
      ),
      (
        json!({"exports": {"./feature": ["./src/x.ts"]}}),
        "@acme/lib/feature",
      ),
      (
        json!({"exports": {"./features/*": "./src/*.ts"}}),
        "@acme/lib/features/x",
      ),
      (
        json!({"exports": {"require": "./src/legacy.cts", "import": "./src/x.ts", "default": "./src/legacy.cts"}}),
        "@acme/lib",
      ),
      (
        json!({"exports": {".": {"browser": "./src/legacy.cts", "node": {"import": "./src/x.ts"}}}}),
        "@acme/lib",
      ),
      (json!({"main": "./src/x"}), "@acme/lib"),
      (json!({"main": "./src/legacy.cts"}), "@acme/lib/src/x"),
    ] {
      assert_eq!(
        resolve_package(manifest.clone(), files, specifier).as_deref(),
        Some("src/x.ts"),
        "{specifier} with {manifest}"
      );
    }
  }

  /// Build output may exist on a developer's disk and never on CI, so it must not change
  /// what an import resolves to when the sources answer.
  #[test]
  fn test_package_build_output_falls_back_to_src() {
    let files = &[
      "src/index.ts",
      "src/index.d.ts",
      "src/browser.ts",
      "src/feature.ts",
      "dist/index.js",
      "dist/feature.js",
    ];
    for (manifest, specifier, expected) in [
      (
        json!({"exports": "./dist/index.js"}),
        "@acme/lib",
        "src/index.ts",
      ),
      (
        json!({"main": "./dist/index.js"}),
        "@acme/lib",
        "src/index.ts",
      ),
      (
        json!({"exports": {"./feature": "./dist/feature.js"}}),
        "@acme/lib/feature",
        "src/feature.ts",
      ),
      (
        json!({"exports": {"browser": "./src/browser.ts", "import": "./dist/index.js", "default": "./src/browser.ts"}}),
        "@acme/lib",
        "src/index.ts",
      ),
      (
        json!({"exports": "./src/index.d.ts"}),
        "@acme/lib",
        "src/index.ts",
      ),
      (
        json!({"types": "./src/browser.ts"}),
        "@acme/lib",
        "src/index.ts",
      ),
      (
        json!({"exports": {"node": "./src/browser.ts", "default": "./src/index.ts"}}),
        "@acme/lib",
        "src/index.ts",
      ),
    ] {
      assert_eq!(
        resolve_package(manifest.clone(), files, specifier).as_deref(),
        Some(expected),
        "{specifier} with {manifest}"
      );
    }
  }

  #[test]
  fn test_package_targets_used_when_src_has_no_match() {
    for (manifest, files, specifier, expected) in [
      (
        json!({"main": "./dist/x.js", "exports": "./lib/x.ts"}),
        vec!["lib/x.ts", "dist/x.js"],
        "@acme/lib",
        "lib/x.ts",
      ),
      (
        json!({"exports": {"types": "./lib/x.d.ts", "require": "./lib/x.cjs", "import": "./lib/x.js"}}),
        vec!["lib/x.d.ts", "lib/x.cjs", "lib/x.js"],
        "@acme/lib",
        "lib/x.js",
      ),
      (
        json!({}),
        vec!["src/x.ts", "index.js"],
        "@acme/lib",
        "index.js",
      ),
      (
        json!({}),
        vec!["src/x.ts"],
        "@acme/lib/src/x.ts",
        "src/x.ts",
      ),
      (
        json!({"exports": {"./feature": {"import": "./dist/x.js", "source": "./src/x.ts"}}}),
        vec!["src/x.ts", "dist/x.js"],
        "@acme/lib/feature",
        "src/x.ts",
      ),
      (
        json!({"main": "./dist/index.js", "source": "./lib/index.ts"}),
        vec!["lib/index.ts", "dist/index.js"],
        "@acme/lib",
        "lib/index.ts",
      ),
      (
        json!({"main": "./index.js", "types": "./types.ts"}),
        vec!["index.js", "types.ts"],
        "@acme/lib",
        "index.js",
      ),
    ] {
      assert_eq!(
        resolve_package(manifest.clone(), &files, specifier).as_deref(),
        Some(expected),
        "{specifier} with {manifest}"
      );
    }
  }

  #[test]
  fn test_root_tsconfig_alias_wins_over_package_exports() {
    let (tmp, projects) = package_workspace(
      json!({"exports": {"./feature": "./src/x.ts"}}),
      &["src/x.ts", "src/aliased.ts"],
    );
    let cwd = tmp.path().canonicalize().unwrap();
    fs::write(
      cwd.join("tsconfig.base.json"),
      r#"{ "compilerOptions": { "paths": { "@acme/lib/feature": ["./packages/lib/src/aliased.ts"] } } }"#,
    )
    .unwrap();

    assert_eq!(
      WorkspaceResolver::new(&cwd, projects, vec![])
        .resolve(Path::new("packages/app/src/main.ts"), "@acme/lib/feature"),
      Some(PathBuf::from("packages/lib/src/aliased.ts"))
    );
  }

  #[test]
  fn test_package_target_edge_cases() {
    let files = &["src/index.ts", "src/x.ts", "dist/index.ts"];
    for (case, manifest, expected) in [
      (
        "TypeScript build output is not a source",
        json!({"exports": "./dist/index.ts"}),
        "src/index.ts",
      ),
      (
        "an output extension declares the same source",
        json!({"exports": {"node": "./src/x.ts", "default": "./src/index.js"}}),
        "src/index.ts",
      ),
      (
        "Node skips an array target outside the package",
        json!({"exports": ["../lib/dist/wrong.ts", "./src/x.ts"]}),
        "src/x.ts",
      ),
      (
        "a null condition blocks the ones after it",
        json!({"exports": {"node": null, "default": "./src/x.ts"}}),
        "src/index.ts",
      ),
      (
        "a null exports field counts as absent",
        json!({"exports": null, "main": "./src/x.ts"}),
        "src/x.ts",
      ),
    ] {
      assert_eq!(
        resolve_package(manifest, files, "@acme/lib").as_deref(),
        Some(expected),
        "{case}"
      );
    }
  }

  #[test]
  fn test_referenced_tsconfig_alias_wins_over_package_exports() {
    let (tmp, projects) = package_workspace(
      json!({"exports": {"./feature": "./src/x.ts"}}),
      &["src/x.ts", "src/aliased.ts"],
    );
    let cwd = tmp.path().canonicalize().unwrap();
    fs::write(
      cwd.join("tsconfig.base.json"),
      r#"{ "files": [], "references": [{ "path": "./packages/app/tsconfig.app.json" }] }"#,
    )
    .unwrap();
    fs::write(
      cwd.join("packages/app/tsconfig.app.json"),
      r#"{ "compilerOptions": { "composite": true, "paths": { "@acme/lib/feature": ["../lib/src/aliased.ts"] } }, "include": ["src"] }"#,
    )
    .unwrap();

    let resolver = WorkspaceResolver::new(&cwd, projects, vec![]);
    let importer = Path::new("packages/app/src/main.ts");
    assert_eq!(
      resolver.resolve(importer, "@acme/lib/feature"),
      Some(PathBuf::from("packages/lib/src/aliased.ts"))
    );
  }

  #[test]
  fn test_dot_prefixed_file_is_a_source() {
    assert_eq!(
      resolve_package(
        json!({"exports": {"./feature": "./src/.runtime.ts"}}),
        &["src/.runtime.ts", "src/feature.ts"],
        "@acme/lib/feature",
      )
      .as_deref(),
      Some("src/.runtime.ts")
    );
  }

  #[test]
  fn test_invalid_export_target_is_never_a_fallback() {
    assert_eq!(
      resolve_package(
        json!({"exports": ["../lib/src/wrong.ts", "./dist/right.js"]}),
        &["src/wrong.ts", "dist/right.js"],
        "@acme/lib",
      )
      .as_deref(),
      Some("dist/right.js")
    );
  }

  #[test]
  fn test_import_index_follows_package_exports() {
    let (tmp, projects) = package_workspace(
      json!({"exports": {"./feature": "./src/x.ts"}}),
      &["src/x.ts"],
    );
    let cwd = tmp.path().canonicalize().unwrap();
    let profiler = std::sync::Arc::new(crate::profiler::Profiler::new(false));
    let analyzer = crate::semantic::WorkspaceAnalyzer::new(projects, &cwd, profiler).unwrap();

    let importers = &analyzer.import_index[&(PathBuf::from("packages/lib/src/x.ts"), "v".into())];
    assert_eq!(importers[0].0, PathBuf::from("packages/app/src/main.ts"));
  }
}
