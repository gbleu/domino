//! Asset reference finder for detecting non-source file dependencies
//!
//! This module provides functionality to find source files that reference
//! non-source assets (HTML templates, CSS stylesheets, JSON configs, images, etc.)
//!
//! The algorithm matches traf's approach:
//! 1. Extract changed non-source files from git diff
//! 2. Search source files for quoted strings containing the asset filename
//! 3. Resolve paths to verify the import actually points to the changed file
//! 4. Return source file references for further analysis

use crate::error::Result;
use crate::semantic::package_exports::{normalize, PackageIndex};
use crate::types::AssetReference;
use crate::utils::is_source_file;
use ignore::WalkBuilder;
use regex::Regex;
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tracing::debug;

/// Finds references to non-source assets in source files
pub struct AssetReferenceFinder {
  /// Workspace root directory
  cwd: PathBuf,
  /// Cache for compiled regex patterns: filename -> regex
  regex_cache: RefCell<rustc_hash::FxHashMap<String, Regex>>,
  packages: PackageIndex,
}

impl AssetReferenceFinder {
  /// Create a new asset reference finder
  pub fn new(cwd: &Path) -> Self {
    Self {
      cwd: cwd.to_path_buf(),
      regex_cache: RefCell::new(rustc_hash::FxHashMap::default()),
      packages: PackageIndex::default(),
    }
  }

  pub fn with_packages(mut self, packages: PackageIndex) -> Self {
    self.packages = packages;
    self
  }

  /// Find all source files that reference any of the given asset files.
  ///
  /// This scans the workspace exactly **once** for the entire batch of
  /// changed assets, instead of doing a full directory walk + re-reading
  /// every source file once per asset. Each source file's contents are read
  /// a single time and matched against every asset's pattern before moving
  /// on to the next file.
  ///
  /// # Arguments
  /// * `asset_paths` - Paths to the asset files (relative to workspace root)
  ///
  /// # Returns
  /// A map from each input asset path to the `AssetReference`s found for it.
  /// Every path in `asset_paths` is present in the map, even if no
  /// references were found for it (empty vector).
  pub fn find_references_batch(
    &self,
    asset_paths: &[PathBuf],
  ) -> Result<rustc_hash::FxHashMap<PathBuf, Vec<AssetReference>>> {
    let mut results: rustc_hash::FxHashMap<PathBuf, Vec<AssetReference>> =
      rustc_hash::FxHashMap::default();

    // Build a (asset_path, filename, pattern) matcher for every asset that
    // has a filename component. Assets without one just get an empty entry.
    let mut matchers: Vec<(&PathBuf, &str, Regex)> = Vec::new();
    for asset_path in asset_paths {
      results.entry(asset_path.clone()).or_default();

      let file_name = match asset_path.file_name().and_then(|n| n.to_str()) {
        Some(name) => name,
        None => {
          debug!("Asset path has no filename: {:?}", asset_path);
          continue;
        }
      };

      // Build regex pattern: ['"`](?P<path>[^'"`]*{escaped_filename})['"`]
      match self.get_or_create_pattern(file_name) {
        Ok(pattern) => matchers.push((asset_path, file_name, pattern)),
        Err(e) => debug!("Failed to build pattern for asset '{}': {}", file_name, e),
      }
    }

    if matchers.is_empty() {
      return Ok(results);
    }

    debug!(
      "Searching workspace once for references to {} asset(s)",
      matchers.len()
    );

    // Enumerate source files once, from git's file list so ignore files a
    // change can edit cannot hide a tracked referencing source; outside a git
    // repository, fall back to a walk that respects .gitignore.
    // NOTE: This intentionally walks the whole workspace rather than reusing
    // `WorkspaceAnalyzer::files` (already-parsed sources) — the analyzer only
    // collects files under each project's declared sourceRoot, while asset
    // references can legitimately live in source files outside any project's
    // sourceRoot (e.g. root-level scripts). Reusing `analyzer.files` would
    // silently narrow coverage compared to the previous per-asset behavior.
    let candidates = self.git_files().unwrap_or_else(|| {
      WalkBuilder::new(&self.cwd)
        .hidden(false) // Include hidden files
        .git_ignore(true) // Respect .gitignore
        .git_exclude(true) // Respect .git/info/exclude
        .build()
        .filter_map(|e| e.ok())
        .map(|e| e.into_path())
        .collect()
    });
    for path in &candidates {
      let path = path.as_path();

      // Skip directories and non-source files
      if path.is_dir() || !is_source_file(path) {
        continue;
      }

      let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(_) => continue, // Skip files we can't read
      };
      let content = String::from_utf8_lossy(&bytes);

      // Match every asset's pattern against this file's content in one read.
      for (asset_path, file_name, pattern) in &matchers {
        // Quick check: does the file contain the asset filename at all?
        if !content.contains(*file_name) {
          continue;
        }

        if let Some(file_refs) = self.search_content(path, &content, pattern, asset_path) {
          results
            .entry((*asset_path).clone())
            .or_default()
            .extend(file_refs);
        }
      }
    }

    for (asset_path, refs) in &results {
      debug!("Found {} references to asset {:?}", refs.len(), asset_path);
    }

    Ok(results)
  }

  /// Search the already-read `content` of `source_file` for references to
  /// the asset at `asset_path`, using the precompiled `pattern` for its
  /// filename.
  fn search_content(
    &self,
    source_file: &Path,
    content: &str,
    pattern: &Regex,
    asset_path: &Path,
  ) -> Option<Vec<AssetReference>> {
    let mut references = Vec::new();

    for (line_num, line) in content.lines().enumerate() {
      for captures in pattern.captures_iter(line) {
        if let Some(path_match) = captures.name("path") {
          let rel_path = path_match.as_str();

          // Resolve the path and verify it points to the asset
          if self.path_resolves_to(source_file, rel_path, asset_path) {
            references.push(AssetReference {
              source_file: source_file
                .strip_prefix(&self.cwd)
                .unwrap_or(source_file)
                .to_path_buf(),
              line: line_num + 1, // 1-indexed
              column: path_match.start(),
              matched_path: rel_path.to_string(),
            });

            debug!(
              "Found reference to '{}' in {:?} at line {}",
              rel_path,
              source_file,
              line_num + 1
            );
          }
        }
      }
    }

    if references.is_empty() {
      None
    } else {
      Some(references)
    }
  }

  /// Check if a relative path in a source file resolves to the asset path
  fn path_resolves_to(&self, source_file: &Path, rel_path: &str, asset_path: &Path) -> bool {
    // Get the directory containing the source file
    let source_dir = source_file.parent().unwrap_or(Path::new("."));

    let is_bare = !rel_path.starts_with('.') && !rel_path.starts_with('/');
    if is_bare {
      let asset_rel = normalize(asset_path.strip_prefix(&self.cwd).unwrap_or(asset_path));
      if self.packages.resolve(rel_path).contains(&asset_rel) {
        return true;
      }
    }

    // Relative, or bare-but-file-relative (e.g. Angular `templateUrl: 'x.html'`)
    let resolved = self.cwd.join(source_dir).join(rel_path);

    // Normalize both paths for comparison
    let resolved_normalized = self.normalize_path(&resolved);
    let asset_normalized = self.normalize_path(&self.cwd.join(asset_path));

    resolved_normalized == asset_normalized
  }

  /// Normalize a path for comparison (resolve . and ..)
  fn normalize_path(&self, path: &Path) -> PathBuf {
    let mut components = Vec::new();

    for component in path.components() {
      match component {
        std::path::Component::ParentDir => {
          components.pop();
        }
        std::path::Component::CurDir => {}
        _ => {
          components.push(component);
        }
      }
    }

    components.iter().collect()
  }

  /// Get or create a compiled regex pattern for the given filename
  fn get_or_create_pattern(&self, file_name: &str) -> Result<Regex> {
    let mut cache = self.regex_cache.borrow_mut();

    if let Some(pattern) = cache.get(file_name) {
      return Ok(pattern.clone());
    }

    // Escape special regex characters in the filename
    let escaped = regex::escape(file_name);

    // Pattern: ['"`](?P<path>[^'"`]*{escaped_filename})['"`]
    // This matches:
    // - templateUrl: './hero.component.html' (Angular)
    // - import logo from "./logo.png" (ES6)
    // - require('../config.json') (CommonJS)
    // - url(`./bg.png`) (CSS-in-JS)
    let pattern_str = format!(r#"['"`](?P<path>[^'"`]*{})['\"`]"#, escaped);

    let pattern = Regex::new(&pattern_str)?;
    cache.insert(file_name.to_string(), pattern.clone());

    Ok(pattern)
  }

  /// Files git lists under `cwd`: every tracked file, whether or not an
  /// ignore file matches it, plus untracked files git does not ignore.
  /// `None` outside a git repository.
  fn git_files(&self) -> Option<Vec<PathBuf>> {
    let output = Command::new("git")
      .args([
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
      ])
      .current_dir(&self.cwd)
      .output()
      .ok()?;
    if !output.status.success() {
      return None;
    }
    Some(
      output
        .stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| self.cwd.join(git_path(p)))
        .collect(),
    )
  }
}

#[cfg(unix)]
fn git_path(bytes: &[u8]) -> PathBuf {
  use std::os::unix::ffi::OsStrExt;
  PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
}

#[cfg(not(unix))]
fn git_path(bytes: &[u8]) -> PathBuf {
  PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::fs;
  use tempfile::TempDir;

  fn create_test_workspace() -> TempDir {
    let temp = TempDir::new().expect("Failed to create temp dir");
    fs::create_dir_all(temp.path().join("src/components")).expect("Failed to create dirs");
    temp
  }

  /// Test helper: run the batch API for a single asset and return its
  /// references, mirroring the old single-asset `find_references` API.
  fn find_refs_for(finder: &AssetReferenceFinder, asset_path: &Path) -> Vec<AssetReference> {
    finder
      .find_references_batch(&[asset_path.to_path_buf()])
      .unwrap()
      .remove(asset_path)
      .unwrap_or_default()
  }

  #[test]
  fn test_find_references_single_quote() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    // Create asset file
    fs::write(cwd.join("src/components/hero.html"), "<h1>Hero</h1>").unwrap();

    // Create source file with single-quoted reference
    fs::write(
      cwd.join("src/components/hero.component.ts"),
      r#"@Component({
  templateUrl: './hero.html',
})
export class HeroComponent {}
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);
    let refs = find_refs_for(&finder, Path::new("src/components/hero.html"));

    assert_eq!(refs.len(), 1);
    assert_eq!(
      refs[0].source_file,
      PathBuf::from("src/components/hero.component.ts")
    );
    assert_eq!(refs[0].line, 2);
    assert_eq!(refs[0].matched_path, "./hero.html");
  }

  #[test]
  fn test_find_references_double_quote() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    // Create files
    fs::write(cwd.join("src/components/styles.css"), ".btn {}").unwrap();
    fs::write(
      cwd.join("src/components/button.ts"),
      r#"import "./styles.css";
export function Button() {}
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);
    let refs = find_refs_for(&finder, Path::new("src/components/styles.css"));

    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].line, 1);
    assert_eq!(refs[0].matched_path, "./styles.css");
  }

  #[test]
  fn test_find_references_backtick() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    fs::write(cwd.join("src/components/config.json"), "{}").unwrap();
    fs::write(
      cwd.join("src/components/app.ts"),
      "const template = `./config.json`;",
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);
    let refs = find_refs_for(&finder, Path::new("src/components/config.json"));

    assert_eq!(refs.len(), 1);
  }

  #[test]
  fn test_path_resolution_parent_dir() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    // Create asset in parent directory
    fs::create_dir_all(cwd.join("src/assets")).unwrap();
    fs::write(cwd.join("src/assets/logo.png"), "png-data").unwrap();

    // Create source file that references via ../
    fs::write(
      cwd.join("src/components/header.ts"),
      r#"const logo = require('../assets/logo.png');
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);
    let refs = find_refs_for(&finder, Path::new("src/assets/logo.png"));

    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].matched_path, "../assets/logo.png");
  }

  #[test]
  fn test_no_match_different_file() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    // Create two files with similar names
    fs::write(cwd.join("src/components/styles.css"), ".btn {}").unwrap();
    fs::write(cwd.join("src/components/other-styles.css"), ".other {}").unwrap();

    // Reference only one of them
    fs::write(
      cwd.join("src/components/button.ts"),
      r#"import "./styles.css";
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);

    // Should NOT find references to other-styles.css
    let refs = find_refs_for(&finder, Path::new("src/components/other-styles.css"));
    assert!(refs.is_empty());
  }

  #[test]
  fn test_multiple_references_same_file() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    fs::write(cwd.join("src/components/theme.css"), ".theme {}").unwrap();
    fs::write(
      cwd.join("src/components/app.ts"),
      r#"import './theme.css';
const themePath = './theme.css';
require('./theme.css');
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);
    let refs = find_refs_for(&finder, Path::new("src/components/theme.css"));

    assert_eq!(refs.len(), 3);
  }

  #[test]
  fn test_angular_component_decorator() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    fs::write(
      cwd.join("src/components/hero.component.html"),
      "<h1>Hero</h1>",
    )
    .unwrap();
    fs::write(cwd.join("src/components/hero.component.css"), ".hero {}").unwrap();

    fs::write(
      cwd.join("src/components/hero.component.ts"),
      r#"import { Component } from '@angular/core';

@Component({
  selector: 'app-hero',
  templateUrl: './hero.component.html',
  styleUrls: ['./hero.component.css'],
})
export class HeroComponent {
  title = 'Hero';
}
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);

    // Find HTML template references
    let html_refs = find_refs_for(&finder, Path::new("src/components/hero.component.html"));
    assert_eq!(html_refs.len(), 1);
    assert_eq!(html_refs[0].line, 5);

    // Find CSS references
    let css_refs = find_refs_for(&finder, Path::new("src/components/hero.component.css"));
    assert_eq!(css_refs.len(), 1);
    assert_eq!(css_refs[0].line, 6);
  }

  #[test]
  fn test_find_references_batch_attributes_each_asset_separately() {
    let temp = create_test_workspace();
    let cwd = temp.path();

    // Two referenced assets plus one unreferenced asset, all scanned in a
    // single batch call.
    fs::write(cwd.join("src/components/hero.html"), "<h1>Hero</h1>").unwrap();
    fs::write(cwd.join("src/components/styles.css"), ".btn {}").unwrap();
    fs::write(cwd.join("src/components/orphan.json"), "{}").unwrap();

    fs::write(
      cwd.join("src/components/hero.component.ts"),
      r#"@Component({
  templateUrl: './hero.html',
})
export class HeroComponent {}
"#,
    )
    .unwrap();
    fs::write(
      cwd.join("src/components/button.ts"),
      r#"import "./styles.css";
export function Button() {}
"#,
    )
    .unwrap();

    let finder = AssetReferenceFinder::new(cwd);
    let mut results = finder
      .find_references_batch(&[
        PathBuf::from("src/components/hero.html"),
        PathBuf::from("src/components/styles.css"),
        PathBuf::from("src/components/orphan.json"),
      ])
      .unwrap();

    // Every requested asset must be present in the result map.
    assert_eq!(results.len(), 3);

    let hero_refs = results
      .remove(Path::new("src/components/hero.html"))
      .unwrap();
    assert_eq!(hero_refs.len(), 1);
    assert_eq!(
      hero_refs[0].source_file,
      PathBuf::from("src/components/hero.component.ts")
    );
    assert_eq!(hero_refs[0].matched_path, "./hero.html");

    let css_refs = results
      .remove(Path::new("src/components/styles.css"))
      .unwrap();
    assert_eq!(css_refs.len(), 1);
    assert_eq!(
      css_refs[0].source_file,
      PathBuf::from("src/components/button.ts")
    );
    assert_eq!(css_refs[0].matched_path, "./styles.css");

    // The unreferenced asset must still have an (empty) entry, not be missing.
    let orphan_refs = results
      .remove(Path::new("src/components/orphan.json"))
      .unwrap();
    assert!(orphan_refs.is_empty());
  }

  #[test]
  fn test_find_references_scans_ignored_tracked_and_non_utf8_sources() {
    let temp = create_test_workspace();
    let cwd = temp.path();
    let git = |args: &[&str]| {
      let status = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .status()
        .unwrap();
      assert!(status.success());
    };
    git(&["init", "-q"]);

    fs::write(cwd.join("src/components/hero.html"), "<h1>Hero</h1>").unwrap();
    fs::write(cwd.join(".gitignore"), "hero.component.ts\n").unwrap();
    fs::write(cwd.join(".ignore"), "hero.component.ts\n").unwrap();
    fs::write(
      cwd.join("src/components/hero.component.ts"),
      "export const t = './hero.html';\n",
    )
    .unwrap();
    fs::write(
      cwd.join("src/components/banner.ts"),
      b"// \xff\nexport const t = './hero.html';\n",
    )
    .unwrap();
    git(&["add", "-A"]);
    git(&["add", "-f", "src/components/hero.component.ts"]);

    let finder = AssetReferenceFinder::new(cwd);
    let mut sources: Vec<_> = find_refs_for(&finder, Path::new("src/components/hero.html"))
      .into_iter()
      .map(|r| r.source_file)
      .collect();
    sources.sort();
    assert_eq!(
      sources,
      vec![
        PathBuf::from("src/components/banner.ts"),
        PathBuf::from("src/components/hero.component.ts"),
      ]
    );
  }
}
