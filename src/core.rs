use crate::error::Result;
use crate::git;
use crate::lockfile;
use crate::named_inputs;
use crate::path_aliases;
use crate::profiler::Profiler;
use crate::semantic::analyzer::{DeletedChanges, FileSemanticData};
use crate::semantic::{AssetReferenceFinder, PackageIndex, ReferenceFinder, WorkspaceAnalyzer};
use crate::types::{
  AffectCause, AffectedProjectInfo, AffectedReport, AffectedResult, ChangedFile, GlobalTrigger,
  Import, LockfileStrategy, Project, ReportTotals, RootTsconfigStrategy, TrueAffectedConfig,
};
use crate::utils::{self, ProjectIndex};
use oxc_ast::AstKind;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::debug;

/// Mutable state for tracking affected symbols during analysis
struct AffectedState<'a> {
  affected_packages: &'a mut FxHashSet<String>,
  project_causes: Option<&'a mut FxHashMap<String, Vec<AffectCause>>>,
  visited: &'a mut FxHashSet<(PathBuf, String)>,
  /// Nodes fully traced by earlier changed files that finished without an error
  /// (see `shared_visited` in `find_affected_internal`). Only read here; it is
  /// extended between files, never during a traversal.
  completed: Option<&'a FxHashSet<(PathBuf, String)>>,
}

/// Record a `DirectChange` cause for `pkg` for each changed line (or a
/// single line-0 cause when no lines are known). Shared by both the source
/// root-fallback path (Step 6a) and the asset path (Step 6b), which
/// otherwise had identical inlined blocks.
fn record_direct_change_causes(
  project_causes: &mut FxHashMap<String, Vec<AffectCause>>,
  pkg: &str,
  file: &Path,
  changed_lines: &[usize],
) {
  if changed_lines.is_empty() {
    project_causes
      .entry(pkg.to_string())
      .or_default()
      .push(AffectCause::DirectChange {
        file: file.to_path_buf(),
        symbol: None,
        line: 0,
      });
  } else {
    for &line in changed_lines {
      project_causes
        .entry(pkg.to_string())
        .or_default()
        .push(AffectCause::DirectChange {
          file: file.to_path_buf(),
          symbol: None,
          line,
        });
    }
  }
}

/// Main true-affected algorithm implementation
pub fn find_affected(
  config: TrueAffectedConfig,
  profiler: Arc<Profiler>,
) -> Result<AffectedResult> {
  find_affected_internal(config, profiler, false)
}

/// Main true-affected algorithm implementation with optional report generation
pub fn find_affected_with_report(
  config: TrueAffectedConfig,
  profiler: Arc<Profiler>,
) -> Result<AffectedResult> {
  find_affected_internal(config, profiler, true)
}

fn find_affected_internal(
  mut config: TrueAffectedConfig,
  profiler: Arc<Profiler>,
  generate_report: bool,
) -> Result<AffectedResult> {
  config.cwd = crate::utils::canonical_workspace_root(&config.cwd)?;

  debug!("Starting true-affected analysis");
  debug!("Base: {}", config.base);
  debug!("Projects: {}", config.projects.len());

  let run_started_at_unix_secs = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map(|d| d.as_secs() as i64)
    .unwrap_or(0);

  // Step 1: Get changed files from git (also returns the merge-base SHA)
  let (changed_files, merge_base) =
    git::get_changed_files(&config.cwd, &config.base, config.head.as_deref())?;
  debug!("Found {} changed files", changed_files.len());
  let total_changed_files = changed_files.len();

  if changed_files.is_empty() {
    debug!("No changes detected");
    return Ok(AffectedResult {
      affected_projects: vec![],
      report: generate_report.then(|| AffectedReport::empty(run_started_at_unix_secs)),
    });
  }

  // Step 1b: Apply the workspace's global-invalidation config — Nx
  // `namedInputs` or Turborepo `globalDependencies`, whichever the workspace
  // uses (see `resolve_global_inputs` for precedence) — collecting global
  // triggers and applying negation filtering.
  //
  // When --report is NOT requested, a single global trigger lets us match
  // `nx affected` / `turbo run --filter` immediately without running the
  // expensive semantic pipeline. When --report IS requested, we continue through
  // semantic analysis even on a global run so the HTML can separate "globally
  // invalidated" from "semantically affected" projects — the whole point of the
  // report.
  let resolved_inputs = named_inputs::resolve_global_inputs(&config.cwd);

  // Detect the package manager up front so dependency-manifest files (the
  // package manager's lockfile and the workspace-root package.json) can be
  // exempted from global invalidation below.
  let detected_pm = lockfile::detect_package_manager(&config.cwd);
  let lockfile_filename = detected_pm.as_ref().map(|pm| lockfile::lockfile_name(pm));
  let lockfile_changed = detected_pm
    .as_ref()
    .is_some_and(|pm| lockfile::has_lockfile_changed(&changed_files, pm));

  // Dependency manifests (the lockfile, and package.json when the lockfile also
  // changed) are exempt from global invalidation so the lockfile analysis
  // (Step 5c) computes the real affected set instead of short-circuiting to "all
  // projects". The exemption is gated on that analysis actually running: under
  // `LockfileStrategy::None` there is no Step 5c, so a manifest listed in
  // `sharedGlobals` / `globalDependencies` stays a global trigger rather than
  // being silently dropped
  // (which would flip all → 0 — the same under-inclusion the package.json guard
  // prevents). Any *other* global trigger (.nvmrc, nx.json, ...) always
  // invalidates every project. If the analysis then fails, Step 5c adds a global
  // trigger back.
  let lockfile_analysis_enabled = !matches!(config.lockfile_strategy, LockfileStrategy::None);
  let mut global_triggers: Vec<GlobalTrigger> = if let Some(ref inputs) = resolved_inputs {
    named_inputs::check_global_invalidation(inputs, &changed_files)
      .into_iter()
      .filter(|t| {
        !(lockfile_analysis_enabled
          && lockfile::is_dependency_manifest(&t.file, detected_pm.as_ref(), lockfile_changed))
      })
      .collect()
  } else {
    Vec::new()
  };

  // A changed workspace-root tsconfig is a global trigger in every workspace
  // type, not only when a namedInputs / globalDependencies pattern lists it:
  // its path aliases feed module resolution for all projects. Appended after
  // the config-derived triggers so the report still names that config first.
  // The `aliases` strategy narrows a paths-only change to the files using the
  // changed aliases, traced in Step 5d once the analyzer exists.
  let root_tsconfig_triggers =
    named_inputs::root_tsconfig_triggers(&changed_files, &global_triggers);
  let mut changed_aliases = Vec::new();
  match config.root_tsconfig_strategy {
    RootTsconfigStrategy::None => {}
    RootTsconfigStrategy::Aliases if !root_tsconfig_triggers.is_empty() => {
      match path_aliases::changed_aliases_between(&config.cwd, &merge_base, config.head.as_deref())
      {
        Some(aliases) => {
          debug!(
            "Root tsconfig changed only path aliases: {:?}",
            aliases.iter().map(|a| &a.alias).collect::<Vec<_>>()
          );
          changed_aliases = aliases;
        }
        None => global_triggers.extend(root_tsconfig_triggers),
      }
    }
    _ => global_triggers.extend(root_tsconfig_triggers),
  }

  if !global_triggers.is_empty() && !generate_report {
    let mut all_projects: Vec<String> = config.projects.iter().map(|p| p.name.clone()).collect();
    all_projects.sort();
    profiler.print_report();
    return Ok(AffectedResult {
      affected_projects: all_projects,
      report: None,
    });
  }

  let changed_files = if let Some(ref inputs) = resolved_inputs {
    named_inputs::filter_negated_files(inputs, changed_files, &config.projects)
  } else {
    changed_files
  };

  // Step 2: Build project index for O(unique_roots) lookups instead of O(n_projects)
  // Also parses each project's tsconfig to extract exclude patterns, so that
  // files excluded by tsconfig (e.g. stories, specs) don't mark a project affected.
  let project_index = ProjectIndex::new(&config.projects, &config.cwd);

  // Step 3: Build workspace analyzer (includes building import index)
  debug!("Building workspace semantic analysis...");
  let analyzer = WorkspaceAnalyzer::new(config.projects.clone(), &config.cwd, profiler.clone())?;
  debug!("Analyzed {} files", analyzer.files.len());

  // Step 4: Initialize reference finder
  let reference_finder = ReferenceFinder::new(&analyzer, &config.cwd, profiler.clone());

  // Step 5: Track affected packages and their causes
  let mut affected_packages = FxHashSet::default();
  let mut project_causes: FxHashMap<String, Vec<AffectCause>> = FxHashMap::default();

  // Step 6: Partition changed files into source and non-source (excluding the
  // lockfile). `detected_pm` / `lockfile_filename` were computed above so the
  // dependency-manifest exemption and this partition share one detection.
  let (source_files, asset_files): (Vec<&ChangedFile>, Vec<&ChangedFile>) = changed_files
    .iter()
    .filter(|f| {
      lockfile_filename
        .as_ref()
        .is_none_or(|name| f.file_path.to_str() != Some(*name))
    })
    .partition(|f| utils::is_source_file(&f.file_path));

  debug!(
    "Partitioned files: {} source, {} assets",
    source_files.len(),
    asset_files.len()
  );

  // Traversal from a (file, symbol) node reaches the same packages no matter which
  // changed file it started from, so nodes traced by one changed file can be
  // skipped by the next. Without this, a diff touching many files that share
  // consumers re-traces the same downstream graph once per file.
  //
  // Each file still traces with its own per-file visited set, exactly as before.
  // That set is merged in here only when every symbol of the file traced without
  // an error: in a clean depth-first traversal, a node that skipped an ancestor
  // still on the stack is covered once that ancestor completes, so by the end of
  // the file every node in the set has its full closure in `affected_packages`.
  // A file whose traversal failed part-way merges nothing, so a partially traced
  // node can never suppress a later file's traversal.
  //
  // The report path does not use this set, so its output (the cause paths recorded
  // per changed file) stays identical to before this sharing was introduced.
  let mut shared_visited: FxHashSet<(PathBuf, String)> = FxHashSet::default();

  // Step 6a: Process source files
  for changed_file in &source_files {
    let file_path = &changed_file.file_path;

    // Check if file exists in our analyzed files. A source-typed file (.ts/.tsx/.js/.jsx)
    // can live inside a project's root but outside its sourceRoot (e.g. jest.config.js,
    // webpack.config.js at project root when sourceRoot = "<proj>/src"). The semantic
    // analyzer only walks sourceRoot, so such files never reach it — but they still
    // belong to the project and changing them must mark it affected. Fall back to the
    // same root-based ownership lookup used for assets.
    if !analyzer.files.contains_key(file_path) {
      debug!(
        "Source file not in analyzer.files, using root fallback: {:?}",
        file_path
      );
      let owning_packages = project_index.get_owning_packages_by_path(file_path);
      for pkg in &owning_packages {
        debug!(
          "File {:?} belongs to package '{}' (via root fallback)",
          file_path, pkg
        );
        affected_packages.insert(pkg.clone());

        if generate_report {
          record_direct_change_causes(
            &mut project_causes,
            pkg,
            file_path,
            &changed_file.changed_lines,
          );
        }
      }
      continue;
    }

    // Resolve symbols for each changed line once — shared by both report-building
    // and the deduplication pass below to avoid redundant AST lookups.
    let symbols_by_line: Vec<(usize, Vec<String>)> = changed_file
      .changed_lines
      .iter()
      .map(
        |&line| match analyzer.find_node_at_line(file_path, line, 0) {
          Ok(symbols) => (line, symbols),
          Err(e) => {
            debug!(
              "Error finding symbol at line {} in {:?}: {}",
              line, file_path, e
            );
            (line, Vec::new())
          }
        },
      )
      .collect();

    // A changed or deleted line outside every symbol that belongs to top-level
    // side-effect code (`import "./setup"`, `console.log(helper())`) changes
    // what loading the module does, which no symbol trace carries. See
    // `process_side_effect_change`.
    let new_side_effect = symbols_by_line
      .iter()
      .any(|(line, symbols)| symbols.is_empty() && analyzer.is_side_effect_line(file_path, *line));
    // The old side of replacement hunks is only checked for a removed side
    // effect, so it is not needed once the new side shows one.
    let replaced_lines: &[usize] = if new_side_effect {
      &[]
    } else {
      &changed_file.replaced_lines
    };

    // A changed line of a static import or re-export may make the file load a
    // module it did not load at the base revision, which no symbol trace carries
    // either: see `WorkspaceAnalyzer::loads_module_absent_from`.
    let touches_module_load = !new_side_effect
      && changed_file
        .changed_lines
        .iter()
        .any(|&line| analyzer.is_module_load_line(file_path, line));

    let has_removed_lines = !changed_file.deleted_lines.is_empty() || !replaced_lines.is_empty();
    let base_source = if has_removed_lines || touches_module_load {
      match git::get_file_at_revision(&config.cwd, &merge_base, file_path) {
        Ok(base_source) => base_source,
        Err(e) => {
          debug!("Failed to read base revision of {:?}: {}", file_path, e);
          None
        }
      }
    } else {
      None
    };

    // Recover symbols removed by pure-deletion hunks. Their lines are gone from
    // the working tree, so `find_node_at_line` above (which reads the current
    // file) can't see them; instead we re-parse the file at the base revision
    // and resolve the enclosing top-level symbol at each deleted line. This is
    // what lets dependents of a deleted symbol — an object property, a `switch`
    // case, or a whole exported declaration — be traced. Consumers still import
    // the symbol in the current graph, so the traversal below reaches them.
    let deleted_changes = match &base_source {
      Some(base_source) if has_removed_lines => analyzer.find_deleted_changes(
        file_path,
        base_source,
        &changed_file.deleted_lines,
        replaced_lines,
      ),
      _ => DeletedChanges::default(),
    };
    let new_module_load = touches_module_load
      && base_source
        .as_deref()
        .is_some_and(|base_source| analyzer.loads_module_absent_from(file_path, base_source));
    if new_module_load {
      debug!(
        "{:?} loads a module it did not load at the base revision",
        file_path
      );
    }
    let deleted_symbols = &deleted_changes.symbols;
    let has_side_effect_change =
      new_side_effect || deleted_changes.has_side_effect || new_module_load;
    if !deleted_symbols.is_empty() {
      debug!(
        "Recovered {} deleted symbol(s) from base revision of {:?}: {:?}",
        deleted_symbols.len(),
        file_path,
        deleted_symbols
      );
    }

    // Add all packages that own this file (multiple projects can share the same sourceRoot).
    // Uses the unfiltered lookup — a directly changed file always belongs to its project
    // regardless of tsconfig excludes (spec files, stories, config files all count).
    let owning_packages = project_index.get_owning_packages_by_path(file_path);
    for pkg in &owning_packages {
      debug!("File {:?} belongs to package '{}'", file_path, pkg);
      affected_packages.insert(pkg.clone());

      // Record direct change cause if generating report
      if generate_report {
        for &(line, ref symbols) in &symbols_by_line {
          if symbols.is_empty() {
            project_causes
              .entry(pkg.clone())
              .or_default()
              .push(AffectCause::DirectChange {
                file: file_path.clone(),
                symbol: None,
                line,
              });
          } else {
            for symbol in symbols {
              project_causes
                .entry(pkg.clone())
                .or_default()
                .push(AffectCause::DirectChange {
                  file: file_path.clone(),
                  symbol: Some(symbol.clone()),
                  line,
                });
            }
          }
        }

        // Deleted symbols have no surviving new-side line; record them at line 0
        // so the report still explains why the owning package is affected.
        for symbol in deleted_symbols {
          project_causes
            .entry(pkg.clone())
            .or_default()
            .push(AffectCause::DirectChange {
              file: file_path.clone(),
              symbol: Some(symbol.clone()),
              line: 0,
            });
        }
        // Likewise for deleted side-effect code, which has no symbol to name.
        if deleted_changes.has_side_effect {
          project_causes
            .entry(pkg.clone())
            .or_default()
            .push(AffectCause::DirectChange {
              file: file_path.clone(),
              symbol: None,
              line: 0,
            });
        }
      }
    }

    // Pre-deduplicate: collect unique symbols across all changed lines (plus any
    // recovered from deletions) before tracing. This avoids redundant recursive
    // reference traversals when many changed lines map to the same symbol (e.g.
    // additions inside a single large exported object).
    let mut unique_symbols: FxHashSet<&String> = symbols_by_line
      .iter()
      .flat_map(|(_, symbols)| symbols.iter())
      .collect();
    unique_symbols.extend(deleted_symbols.iter());

    debug!(
      "Found {} unique symbols from {} changed, {} deleted and {} replaced lines in {:?} (side-effect change: {})",
      unique_symbols.len(),
      changed_file.changed_lines.len(),
      changed_file.deleted_lines.len(),
      changed_file.replaced_lines.len(),
      file_path,
      has_side_effect_change
    );

    // Trace each unique symbol exactly once with a per-file visited set. Without
    // a report, nodes completed by earlier error-free files (`shared_visited`) are
    // skipped as well.
    // NOTE: sharing the visited set across symbols is correct for affected_packages
    // (set insert is idempotent) but means project_causes may not record every
    // independent cause path — a project affected via two different symbols will
    // only have the cause from whichever symbol was traced first.
    let mut visited = FxHashSet::default();
    let mut file_had_error = false;
    let mut state = AffectedState {
      affected_packages: &mut affected_packages,
      project_causes: if generate_report {
        Some(&mut project_causes)
      } else {
        None
      },
      visited: &mut visited,
      completed: (!generate_report).then_some(&shared_visited),
    };

    // Any change to the file, even one resolving to no symbol, reaches the files
    // importing it for its side effects (`import "./file"`).
    if let Err(e) = propagate_to_side_effect_importers(
      &analyzer,
      &reference_finder,
      file_path,
      &project_index,
      &mut state,
    ) {
      file_had_error = true;
      debug!(
        "Error propagating {:?} to its side-effect importers: {}",
        file_path, e
      );
    }

    if has_side_effect_change {
      if let Err(e) = process_side_effect_change(
        &analyzer,
        &reference_finder,
        file_path,
        &project_index,
        &mut state,
      ) {
        file_had_error = true;
        debug!(
          "Error processing side-effect change in {:?}: {}",
          file_path, e
        );
      }
    }

    for symbol_name in &unique_symbols {
      debug!("Processing symbol '{}' in {:?}", symbol_name, file_path);
      if let Err(e) = process_changed_symbol(
        &analyzer,
        &reference_finder,
        file_path,
        symbol_name,
        &project_index,
        &mut state,
      ) {
        file_had_error = true;
        debug!(
          "Error processing symbol '{}' in {:?}: {}",
          symbol_name, file_path, e
        );
      }
    }

    if !generate_report {
      promote_completed(&mut shared_visited, visited, file_had_error);
    }
  }

  // Step 6b: Process non-source asset files
  if !asset_files.is_empty() {
    debug!("Processing {} asset files", asset_files.len());
    let asset_finder = AssetReferenceFinder::new(&config.cwd)
      .with_packages(PackageIndex::from_projects(&config.cwd, &config.projects));

    // Scan the workspace exactly once for the whole batch of changed assets,
    // instead of once per asset (a full directory walk + re-reading every
    // source file, per asset, was the dominant cost for PRs touching many
    // assets).
    let asset_paths: Vec<PathBuf> = asset_files.iter().map(|f| f.file_path.clone()).collect();
    let mut asset_references_by_path = match asset_finder.find_references_batch(&asset_paths) {
      Ok(references) => references,
      Err(e) => {
        debug!("Error finding references for asset batch: {}", e);
        FxHashMap::default()
      }
    };

    for asset_file in &asset_files {
      let asset_path = &asset_file.file_path;

      // Mark all owning projects as affected — uses unfiltered lookup (direct change).
      let owning_packages = project_index.get_owning_packages_by_path(asset_path);
      for pkg in &owning_packages {
        debug!("Asset {:?} belongs to package '{}'", asset_path, pkg);
        affected_packages.insert(pkg.clone());

        if generate_report {
          record_direct_change_causes(
            &mut project_causes,
            pkg,
            asset_path,
            &asset_file.changed_lines,
          );
        }
      }

      // Find source files that reference this asset — looked up from the
      // single batched scan performed above for all changed assets, rather
      // than re-scanning the workspace per asset.
      {
        let references = asset_references_by_path
          .remove(asset_path)
          .unwrap_or_default();
        debug!(
          "Found {} references to asset {:?}",
          references.len(),
          asset_path
        );

        for reference in references {
          let source_file_rel = &reference.source_file;

          // Mark all referencing projects as affected
          let ref_packages = project_index.get_package_names_by_path(source_file_rel);
          for pkg in &ref_packages {
            affected_packages.insert(pkg.clone());

            // Record asset change cause if generating report
            if generate_report {
              project_causes
                .entry(pkg.clone())
                .or_default()
                .push(AffectCause::AssetChange {
                  asset_file: asset_path.clone(),
                  referenced_in: source_file_rel.clone(),
                  line: reference.line,
                });
            }
          }

          // Find the import binding that references this asset
          // The asset is referenced via an import like:
          //   import diamondLottie from '../../../assets/lotties/analysis/diamond.json';
          // We need to find the local name (diamondLottie) and then trace all exports that use it

          // Get the asset filename to match against import paths
          let asset_filename = asset_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");

          // Look for an import in this file that matches the asset path
          let import_local_name = analyzer
            .imports
            .get(source_file_rel)
            .and_then(|file_imports| {
              file_imports.iter().find_map(|import| {
                // Check if the import's from_module contains the asset filename.
                // A side-effect import (`import "./styles.css"`) binds no name to
                // trace; the referencing project is already marked above.
                if !import.is_side_effect() && import.from_module.contains(asset_filename) {
                  debug!(
                    "Found import '{}' (local: '{}') matching asset '{}'",
                    import.from_module, import.local_name, asset_filename
                  );
                  Some(import.local_name.clone())
                } else {
                  None
                }
              })
            });

          if let Some(local_name) = import_local_name {
            debug!(
              "Asset import local name: '{}' in {:?}",
              local_name, source_file_rel
            );

            // Find exported symbols that use this import
            // E.g., if "diamondLottie" is imported and used by "Diamond" export,
            // we need to trace "Diamond" to find affected projects
            match analyzer.find_exported_symbols_using(source_file_rel, &local_name) {
              Ok(exported_symbols) if !exported_symbols.is_empty() => {
                debug!(
                  "Found {} exported symbols using '{}': {:?}",
                  exported_symbols.len(),
                  local_name,
                  exported_symbols
                );

                // Trace each exported symbol that uses the import
                for export_symbol in exported_symbols {
                  let mut visited = FxHashSet::default();
                  let mut state = AffectedState {
                    affected_packages: &mut affected_packages,
                    project_causes: if generate_report {
                      Some(&mut project_causes)
                    } else {
                      None
                    },
                    visited: &mut visited,
                    completed: None,
                  };

                  debug!(
                    "Tracing exported symbol '{}' from asset reference",
                    export_symbol
                  );

                  if let Err(e) = process_changed_symbol(
                    &analyzer,
                    &reference_finder,
                    source_file_rel,
                    &export_symbol,
                    &project_index,
                    &mut state,
                  ) {
                    debug!(
                      "Error processing exported symbol '{}' from asset reference: {}",
                      export_symbol, e
                    );
                  }
                }
              }
              Ok(_) => {
                // No exported symbols use this import - the import is unused or only used internally
                // Still try to trace the import symbol itself in case it's directly exported
                debug!(
                  "No exported symbols use '{}', tracing import symbol directly",
                  local_name
                );

                let mut visited = FxHashSet::default();
                let mut state = AffectedState {
                  affected_packages: &mut affected_packages,
                  project_causes: if generate_report {
                    Some(&mut project_causes)
                  } else {
                    None
                  },
                  visited: &mut visited,
                  completed: None,
                };

                if let Err(e) = process_changed_symbol(
                  &analyzer,
                  &reference_finder,
                  source_file_rel,
                  &local_name,
                  &project_index,
                  &mut state,
                ) {
                  debug!(
                    "Error processing import symbol '{}' from asset reference: {}",
                    local_name, e
                  );
                }
              }
              Err(e) => {
                debug!(
                  "Error finding exported symbols using '{}': {}",
                  local_name, e
                );
              }
            }
          } else {
            debug!(
              "No import found for asset '{}' in {:?}",
              asset_filename, source_file_rel
            );
          }
        }
      }
    }
  }

  // Step 5c: Process lockfile changes
  if !matches!(config.lockfile_strategy, LockfileStrategy::None) {
    if let Some(ref pm) = detected_pm {
      // Reuse the single `lockfile_changed` computed above rather than
      // recomputing on the (post-negation) filtered set. This guarantees the
      // exemption gate and the analysis agree on whether the lockfile changed —
      // if they diverged, a lockfile could be dropped from global triggers yet
      // skipped here, silently under-including (all -> 0).
      if lockfile_changed {
        debug!("Lockfile changed, strategy: {:?}", config.lockfile_strategy);
        match lockfile::find_affected_dependencies(&config.cwd, &merge_base, pm) {
          Ok(affected_deps) if !affected_deps.is_empty() => {
            debug!("Found {} affected direct dependencies", affected_deps.len());

            let mut lockfile_visited = FxHashSet::default();

            for (file_path, file_imports) in &analyzer.imports {
              // Collect (import, matched canonical dep name) pairs
              // Side-effect imports of external packages (`import "reflect-metadata"`)
              // are left out, as they were before they were recorded at all.
              let matching_imports: Vec<_> = file_imports
                .iter()
                .filter(|imp| !imp.is_side_effect())
                .filter_map(|imp| {
                  lockfile::match_affected_dependency(&imp.from_module, &affected_deps)
                    .map(|dep| (imp, dep))
                })
                .collect();

              if matching_imports.is_empty() {
                continue;
              }

              let owning_packages = project_index.get_package_names_by_path(file_path);
              for pkg in &owning_packages {
                affected_packages.insert(pkg.clone());
                if generate_report {
                  for &(_, dep_name) in &matching_imports {
                    project_causes.entry(pkg.clone()).or_default().push(
                      AffectCause::LockfileChange {
                        dependency: dep_name.to_string(),
                        importing_file: file_path.clone(),
                      },
                    );
                  }
                }
              }

              if matches!(config.lockfile_strategy, LockfileStrategy::Full) {
                for &(imp, _) in &matching_imports {
                  let symbols_to_trace =
                    match analyzer.find_exported_symbols_using(file_path, &imp.local_name) {
                      Ok(exports) if !exports.is_empty() => exports,
                      Ok(_) => vec![imp.local_name.clone()],
                      Err(e) => {
                        debug!("Error finding exports using '{}': {}", imp.local_name, e);
                        continue;
                      }
                    };

                  for sym in symbols_to_trace {
                    let mut state = AffectedState {
                      affected_packages: &mut affected_packages,
                      project_causes: if generate_report {
                        Some(&mut project_causes)
                      } else {
                        None
                      },
                      visited: &mut lockfile_visited,
                      completed: None,
                    };
                    if let Err(e) = process_changed_symbol(
                      &analyzer,
                      &reference_finder,
                      file_path,
                      &sym,
                      &project_index,
                      &mut state,
                    ) {
                      debug!("Error tracing lockfile symbol '{}': {}", sym, e);
                    }
                  }
                }
              }
            }
          }
          Ok(_) => debug!("Lockfile changed but no dependency versions differ"),
          // Nothing else bounds what this diff reaches: the manifests left the global
          // triggers in Step 1b so that this step could answer for them. eprintln, because
          // `--ci` and `--json` silence tracing below error and tracing writes to stdout,
          // where CI captures the JSON.
          Err(e) => {
            eprintln!(
              "Lockfile analysis failed, treating every project as affected: {}",
              e
            );
            let lockfile = lockfile::lockfile_name(pm);
            global_triggers.push(GlobalTrigger {
              file: PathBuf::from(lockfile),
              named_input: "lockfile analysis failed".to_string(),
              raw_pattern: lockfile.to_string(),
            });
          }
        }
      }
    }
  }

  // Step 5d: Trace a root tsconfig change narrowed to its path aliases (Step 1b).
  // A file is matched on its source text, so side-effect imports and require()
  // count; its structured imports and re-exports of the alias are then traced.
  // A mention that is neither (require(), import(), a side-effect import,
  // `export {} from`) has no binding to follow, so every export of that file
  // is traced instead.
  if !changed_aliases.is_empty() {
    // Report users per (project, alias), so a widely used alias yields one
    // cause per project rather than one per file. Ordered, so each project's
    // causes come out sorted by alias without relying on a later sort.
    let mut alias_users: Option<BTreeMap<(String, String), BTreeSet<PathBuf>>> =
      generate_report.then(BTreeMap::default);
    // Files the analyzer skipped (configs, e2e, non-JS sources) can only be
    // marked, not traced.
    let projects = config
      .projects
      .iter()
      .map(|p| (p.root.as_path(), p.source_root.as_path()));
    for (file_path, mentioned) in
      path_aliases::files_mentioning(&config.cwd, projects, &changed_aliases, |path| {
        analyzer.files.contains_key(path)
      })
    {
      mark_path_alias_user(
        &project_index,
        &file_path,
        &mentioned,
        &mut affected_packages,
        alias_users.as_mut(),
      );
    }

    let mut alias_visited = FxHashSet::default();
    // Names importers take from each file, built on first use: only files that
    // reach an alias without a binding, or through `export *`, need it.
    let mut names_imported_by_source: Option<FxHashMap<&Path, Vec<&String>>> = None;
    for (file_path, file_data) in &analyzer.files {
      let mentioned: Vec<_> = changed_aliases
        .iter()
        .filter(|alias| alias.mentioned_in(file_data.source()))
        .collect();
      if mentioned.is_empty() {
        continue;
      }
      mark_path_alias_user(
        &project_index,
        file_path,
        &mentioned,
        &mut affected_packages,
        alias_users.as_mut(),
      );

      let uses_alias = |specifier: &str| mentioned.iter().any(|alias| alias.matches(specifier));
      let mut names_imported_from_file = || {
        names_imported_by_source
          .get_or_insert_with(|| {
            let mut by_source: FxHashMap<&Path, Vec<&String>> = FxHashMap::default();
            for (source, name) in analyzer.import_index.keys() {
              // A side-effect import takes no name from the file
              if name != Import::SIDE_EFFECT {
                by_source.entry(source.as_path()).or_default().push(name);
              }
            }
            by_source
          })
          .get(file_path.as_path())
          .into_iter()
          .flatten()
          .map(|name| (*name).clone())
          .collect::<Vec<_>>()
      };
      let mut symbols: Vec<String> = Vec::new();

      // Compared by offset rather than by specifier: the same specifier can be
      // both imported and `require`d in one file. Any quoted mention that is
      // not a structured specifier counts, including one in a comment, a
      // `jest.mock('@alias')` or a `declare module '@alias'`, so such a file
      // has every export traced: an over-selection accepted for never missing
      // a real use.
      let structured = structured_specifier_offsets(file_data);
      let has_unstructured_mention = mentioned.iter().any(|alias| {
        alias
          .mention_offsets(file_data.source())
          .any(|offset| !structured.contains(&offset))
      });
      if has_unstructured_mention {
        symbols.extend(
          analyzer
            .exports
            .get(file_path)
            .into_iter()
            .flatten()
            .map(|export| export.exported_name.clone())
            .filter(|name| name != "*"),
        );
        // Names an `export *` passes through are recorded only by importers.
        symbols.extend(names_imported_from_file());
      }

      // A side-effect import of a changed alias (`import "@scope/setup"`) now loads
      // another module: what loading this file does changed.
      let mut has_side_effect_import = false;
      for import in analyzer.imports.get(file_path).into_iter().flatten() {
        if !uses_alias(&import.from_module) {
          continue;
        }
        if import.is_side_effect() {
          has_side_effect_import = true;
          continue;
        }
        // Traced as a changed symbol: through the code in this file that uses
        // the binding, private helpers included, to the exports built on it,
        // and through a re-export of the binding itself. An unused import
        // reaches nothing; the file is still marked above.
        symbols.push(import.local_name.clone());
      }
      for export in analyzer.exports.get(file_path).into_iter().flatten() {
        if !export.re_export_from.as_deref().is_some_and(uses_alias) {
          continue;
        }
        if export.exported_name == "*" {
          // `export *` names nothing itself: trace every name importers take
          // from this file, except those the file exports explicitly, which
          // shadow anything the star would pass through.
          let exports = analyzer.exports.get(file_path).into_iter().flatten();
          let explicit: FxHashSet<&str> = exports
            .map(|export| export.exported_name.as_str())
            .filter(|name| *name != "*")
            .collect();
          symbols.extend(
            names_imported_from_file()
              .into_iter()
              .filter(|name| !explicit.contains(name.as_str())),
          );
        } else {
          symbols.push(export.exported_name.clone());
        }
      }
      symbols.sort();
      symbols.dedup();

      for sym in symbols {
        let mut state = AffectedState {
          affected_packages: &mut affected_packages,
          project_causes: if generate_report {
            Some(&mut project_causes)
          } else {
            None
          },
          visited: &mut alias_visited,
          completed: None,
        };
        if let Err(e) = process_changed_symbol(
          &analyzer,
          &reference_finder,
          file_path,
          &sym,
          &project_index,
          &mut state,
        ) {
          debug!("Error tracing path-alias symbol '{}': {}", sym, e);
        }
      }

      if has_side_effect_import {
        let mut state = AffectedState {
          affected_packages: &mut affected_packages,
          project_causes: if generate_report {
            Some(&mut project_causes)
          } else {
            None
          },
          visited: &mut alias_visited,
          completed: None,
        };
        if let Err(e) = process_side_effect_change(
          &analyzer,
          &reference_finder,
          file_path,
          &project_index,
          &mut state,
        ) {
          debug!(
            "Error tracing the path-alias side-effect import of {:?}: {}",
            file_path, e
          );
        }
      }
    }

    for ((project, alias), files) in alias_users.into_iter().flatten() {
      project_causes
        .entry(project)
        .or_default()
        .push(AffectCause::TsconfigPathAlias {
          alias,
          file_count: files.len(),
          importing_files: files
            .into_iter()
            .take(MAX_PATH_ALIAS_FILES_LISTED)
            .collect(),
        });
    }
  }

  // Step 6: Add implicit dependencies
  add_implicit_dependencies(
    &config.projects,
    &mut affected_packages,
    if generate_report {
      Some(&mut project_causes)
    } else {
      None
    },
  );

  // Step 8: Union semantic and global-invalidation results.
  //
  // Track the set of projects with semantic causes (used for ReportTotals)
  // before unioning so we don't lose that distinction once global causes are
  // mixed in. When global triggers fired, every workspace project is
  // affected — matching Nx's behavior — but semantic causes are still
  // recorded for the projects that have them.
  let semantically_affected_names: FxHashSet<String> = affected_packages.iter().cloned().collect();

  if !global_triggers.is_empty() {
    for project in &config.projects {
      affected_packages.insert(project.name.clone());
    }
  }

  let mut affected_projects: Vec<String> = affected_packages.into_iter().collect();
  affected_projects.sort();

  debug!("Affected projects: {:?}", affected_projects);

  // Step 9: Build report if requested
  let report = if generate_report {
    if !global_triggers.is_empty() {
      // Attach a GlobalInvalidation cause per trigger to every project so
      // the report can render the per-project pill, and so the collapsed
      // group is unambiguous about which file(s) caused the invalidation.
      for project in &config.projects {
        let entry = project_causes.entry(project.name.clone()).or_default();
        for trigger in &global_triggers {
          entry.push(AffectCause::GlobalInvalidation {
            file: trigger.file.clone(),
            named_input: trigger.named_input.clone(),
          });
        }
      }
    }

    let mut projects_info: Vec<AffectedProjectInfo> = project_causes
      .into_iter()
      .map(|(name, mut causes)| {
        // Deduplicate causes - sort and remove duplicates
        causes.sort();
        causes.dedup();
        AffectedProjectInfo { name, causes }
      })
      .collect();
    projects_info.sort_by(|a, b| a.name.cmp(&b.name));

    let globally_invalidated_names: FxHashSet<String> = if global_triggers.is_empty() {
      FxHashSet::default()
    } else {
      config.projects.iter().map(|p| p.name.clone()).collect()
    };

    let overlap = globally_invalidated_names
      .intersection(&semantically_affected_names)
      .count();
    let totals = ReportTotals {
      globally_invalidated: globally_invalidated_names.len().saturating_sub(overlap),
      semantically_affected: semantically_affected_names.len(),
      overlap,
      changed_files: total_changed_files,
    };

    Some(AffectedReport {
      projects: projects_info,
      global_triggers,
      totals,
      version: env!("CARGO_PKG_VERSION"),
      run_started_at_unix_secs,
    })
  } else {
    None
  };

  // Print profiling report if enabled
  profiler.print_report();

  Ok(AffectedResult {
    affected_projects,
    report,
  })
}

/// Most files a [`AffectCause::TsconfigPathAlias`] lists; the rest are only
/// counted, so an alias used across a large project keeps the report small.
pub const MAX_PATH_ALIAS_FILES_LISTED: usize = 5;

/// Mark the projects owning `file_path`, which uses the `mentioned` changed path
/// aliases. Its imports now resolve elsewhere, so it counts as changed and the
/// unfiltered (direct-change) ownership lookup applies. When reporting, the file
/// is collected under each (owning project, alias) in `alias_users`.
fn mark_path_alias_user(
  project_index: &ProjectIndex,
  file_path: &Path,
  mentioned: &[&path_aliases::AliasPattern],
  affected_packages: &mut FxHashSet<String>,
  alias_users: Option<&mut BTreeMap<(String, String), BTreeSet<PathBuf>>>,
) {
  let owners = project_index.get_owning_packages_by_path(file_path);
  if let Some(users) = alias_users {
    for pkg in &owners {
      for alias in mentioned {
        users
          .entry((pkg.clone(), alias.alias.clone()))
          .or_default()
          .insert(file_path.to_path_buf());
      }
    }
  }
  affected_packages.extend(owners);
}

/// Byte offsets (at the opening quote) of the specifiers in `file_data` that
/// Step 5d can trace through a binding: those of imports that bind a name and
/// of re-exports that name something (`export *` included). Side-effect
/// imports, `export {} from`, `import()` and `require()` are left out.
fn structured_specifier_offsets(file_data: &FileSemanticData) -> FxHashSet<usize> {
  file_data
    .semantic()
    .nodes()
    .iter()
    .filter_map(|node| match node.kind() {
      AstKind::ImportDeclaration(decl)
        if decl.specifiers.as_ref().is_some_and(|s| !s.is_empty()) =>
      {
        Some(decl.source.span)
      }
      AstKind::ExportNamedDeclaration(decl) if !decl.specifiers.is_empty() => {
        decl.source.as_ref().map(|s| s.span)
      }
      AstKind::ExportAllDeclaration(decl) => Some(decl.source.span),
      _ => None,
    })
    .map(|span| span.start as usize)
    .collect()
}

fn process_changed_symbol(
  analyzer: &WorkspaceAnalyzer,
  reference_finder: &ReferenceFinder,
  file_path: &Path,
  symbol_name: &str,
  project_index: &ProjectIndex,
  state: &mut AffectedState,
) -> Result<()> {
  // Avoid infinite recursion
  let key = (file_path.to_path_buf(), symbol_name.to_string());
  if state.completed.is_some_and(|done| done.contains(&key)) || !state.visited.insert(key) {
    return Ok(());
  }

  trace_changed_symbol(
    analyzer,
    reference_finder,
    file_path,
    symbol_name,
    project_index,
    state,
  )
}

/// Merge a changed file's per-file visited set into the cross-file set once its
/// traversal is over. A file where any symbol failed contributes nothing: a node
/// can complete while skipping an ancestor that is still on the stack, and if that
/// ancestor then fails, the skipped references were never traced.
fn promote_completed(
  completed: &mut FxHashSet<(PathBuf, String)>,
  file_visited: FxHashSet<(PathBuf, String)>,
  file_had_error: bool,
) {
  if !file_had_error {
    completed.extend(file_visited);
  }
}

/// The traversal behind [`process_changed_symbol`], run once its `(file, symbol)`
/// node has been claimed in the per-file visited set.
fn trace_changed_symbol(
  analyzer: &WorkspaceAnalyzer,
  reference_finder: &ReferenceFinder,
  file_path: &Path,
  symbol_name: &str,
  project_index: &ProjectIndex,
  state: &mut AffectedState,
) -> Result<()> {
  debug!("Processing symbol '{}' in {:?}", symbol_name, file_path);

  // The file has a changed symbol, so files importing it for its side effects
  // depend on a changed module.
  propagate_to_side_effect_importers(analyzer, reference_finder, file_path, project_index, state)?;

  // Get the source projects for causality tracking (may be multiple with shared sourceRoot)
  let source_projects = project_index.get_package_names_by_path(file_path);

  // 1. Find local references in the same file
  let local_refs = analyzer.find_local_references(file_path, symbol_name)?;
  debug!(
    "Found {} local references for '{}'",
    local_refs.len(),
    symbol_name
  );

  for local_ref in local_refs {
    // Find the root symbol containing this reference
    let container_symbols =
      analyzer.find_node_at_line(file_path, local_ref.line, local_ref.column)?;
    // Used by top-level code outside every symbol (`console.log(helper())`):
    // what loading the module does changed.
    if container_symbols.is_empty() && analyzer.is_side_effect_line(file_path, local_ref.line) {
      process_side_effect_change(analyzer, reference_finder, file_path, project_index, state)?;
    }
    for container_symbol in container_symbols {
      // Skip if it's the same symbol (self-reference)
      if container_symbol != symbol_name {
        debug!(
          "Local reference in '{}' at line {}",
          container_symbol, local_ref.line
        );
        // Recursively process the containing symbol
        process_changed_symbol(
          analyzer,
          reference_finder,
          file_path,
          &container_symbol,
          project_index,
          state,
        )?;
      }
    }
  }

  // 2. Find cross-file references (includes exported symbols)
  let cross_file_refs = reference_finder.find_cross_file_references(symbol_name, file_path)?;
  debug!(
    "Found {} cross-file references for '{}'",
    cross_file_refs.len(),
    symbol_name
  );

  // 3. Handle internal (non-exported) symbols with no cross-file references
  // This is critical for tracking transitive dependencies through exported containers.
  //
  // Example scenario:
  //   - Internal function `helperFn()` is modified (no cross-file refs, not exported)
  //   - Exported component `MyComponent` uses `helperFn()`
  //   - Other files import and use `MyComponent`
  //
  // Without this check, we'd miss that `MyComponent` is affected, and thus miss
  // all projects that depend on `MyComponent`. This matches TypeScript's behavior
  // where findAllReferences tracks symbols through their exported containers.
  //
  // We skip exported symbols here because they're already handled by cross-file
  // reference tracking in step 2 above.
  if cross_file_refs.is_empty() && !analyzer.is_symbol_exported(file_path, symbol_name) {
    debug!(
      "Symbol '{}' has no cross-file references and is not exported. Checking if exported symbols use it.",
      symbol_name
    );

    let exported_symbols_using = analyzer.find_exported_symbols_using(file_path, symbol_name)?;
    debug!(
      "Found {} exported symbols using '{}': {:?}",
      exported_symbols_using.len(),
      symbol_name,
      exported_symbols_using
    );

    // Recursively process each exported symbol that uses this local symbol
    // This propagates the change through the export boundary
    for exported_symbol in exported_symbols_using {
      process_changed_symbol(
        analyzer,
        reference_finder,
        file_path,
        &exported_symbol,
        project_index,
        state,
      )?;
    }
  }

  // For each cross-file reference, recursively process the containing symbol in that file
  for reference in cross_file_refs {
    // Mark all matching packages as affected
    let ref_packages = project_index.get_package_names_by_path(&reference.file_path);
    for pkg in &ref_packages {
      state.affected_packages.insert(pkg.clone());

      // Track cause if generating report
      if let Some(ref mut causes_map) = state.project_causes {
        for src_proj in &source_projects {
          causes_map
            .entry(pkg.clone())
            .or_default()
            .push(AffectCause::ImportedSymbol {
              source_project: src_proj.clone(),
              symbol: symbol_name.to_string(),
              via_file: reference.file_path.clone(),
              source_file: file_path.to_path_buf(),
            });
        }
      }
    }

    // Special case: line=0,column=0 is a sentinel for "entire file affected"
    // In this case, we need to process all exports from that file
    if reference.line == 0 && reference.column == 0 {
      debug!(
        "File {:?} is conservatively affected (entire-file sentinel). Processing all its exports.",
        reference.file_path
      );
      process_changed_file(
        analyzer,
        reference_finder,
        &reference.file_path,
        project_index,
        state,
      )?;
    } else {
      // Normal case: find the root symbol containing this reference in the other file
      if let Ok(container_symbols) =
        analyzer.find_node_at_line(&reference.file_path, reference.line, reference.column)
      {
        // Used by top-level code of the importing file, as for local references
        if container_symbols.is_empty()
          && analyzer.is_side_effect_line(&reference.file_path, reference.line)
        {
          process_side_effect_change(
            analyzer,
            reference_finder,
            &reference.file_path,
            project_index,
            state,
          )?;
        }
        for container_symbol in container_symbols {
          debug!(
            "Cross-file reference in '{}' at {:?}:{}",
            container_symbol, reference.file_path, reference.line
          );
          // Recursively process the containing symbol in the importing file
          process_changed_symbol(
            analyzer,
            reference_finder,
            &reference.file_path,
            &container_symbol,
            project_index,
            state,
          )?;
        }
      }
    }
  }

  Ok(())
}

/// Visited-set key marking a file already processed as changed as a whole. Not a
/// valid identifier, so it cannot collide with a traced symbol.
const WHOLE_FILE_KEY: &str = "<whole-file>";

/// Visited-set key marking a file already processed as having a side-effect
/// change. Not a valid identifier either.
const SIDE_EFFECT_CHANGE_KEY: &str = "<side-effect-change>";

/// `symbol` of the `ImportedSymbol` cause recorded for a file that depends on the
/// whole of a changed module (side-effect import, side-effect change) rather than
/// on one of its symbols.
const WHOLE_MODULE_SYMBOL: &str = "*";

/// Treat `file_path` as changed as a whole: trace every symbol it exports, and
/// reach the files importing it for its side effects. Re-exports are skipped: they
/// forward another module's symbols, which are traced on their own.
///
/// This is also what the entire-file sentinel of a reference (`line == 0`) means.
fn process_changed_file(
  analyzer: &WorkspaceAnalyzer,
  reference_finder: &ReferenceFinder,
  file_path: &Path,
  project_index: &ProjectIndex,
  state: &mut AffectedState,
) -> Result<()> {
  if !state
    .visited
    .insert((file_path.to_path_buf(), WHOLE_FILE_KEY.to_string()))
  {
    return Ok(());
  }

  propagate_to_side_effect_importers(analyzer, reference_finder, file_path, project_index, state)?;

  if let Some(exports) = analyzer.exports.get(file_path) {
    for export in exports {
      if export.re_export_from.is_some() {
        continue;
      }
      // The local name is what the file declares (`export { local as exported }`)
      let local_name = export.local_name.as_ref().unwrap_or(&export.exported_name);
      debug!(
        "Processing exported symbol '{}' of {:?}, changed as a whole",
        local_name, file_path
      );
      process_changed_symbol(
        analyzer,
        reference_finder,
        file_path,
        local_name,
        project_index,
        state,
      )?;
    }
  }

  Ok(())
}

/// `file_path` changed (a symbol of it, its side effects, or the file as a whole).
/// A file importing it for its side effects (`import "./file"`) depends on all of
/// it: loading the importer runs the changed module, so the importer's own
/// side effects changed. Each such importer gets a side-effect change.
///
/// A dynamic `import("./file")` of a module exporting nothing (a script run for its
/// effects) can only be for its side effects too, so it counts as one. Dynamic
/// imports of modules with exports keep their lazy boundary.
fn propagate_to_side_effect_importers(
  analyzer: &WorkspaceAnalyzer,
  reference_finder: &ReferenceFinder,
  file_path: &Path,
  project_index: &ProjectIndex,
  state: &mut AffectedState,
) -> Result<()> {
  let key = (file_path.to_path_buf(), Import::SIDE_EFFECT.to_string());
  if !state.visited.insert(key.clone()) {
    return Ok(());
  }

  let static_importers = analyzer.import_index.get(&key).into_iter().flatten();
  let exports_nothing = analyzer
    .exports
    .get(file_path)
    .is_none_or(|exports| exports.is_empty());
  let dynamic_importers = analyzer
    .import_index
    .get(&(file_path.to_path_buf(), "*".to_string()))
    .into_iter()
    .flatten()
    .filter(|(_, _, _, is_dynamic)| exports_nothing && *is_dynamic);

  for (importing_file, ..) in static_importers.chain(dynamic_importers) {
    debug!(
      "{:?} imports changed {:?} for its side effects",
      importing_file, file_path
    );
    record_whole_module_dependent(project_index, importing_file, file_path, state);
    process_side_effect_change(
      analyzer,
      reference_finder,
      importing_file,
      project_index,
      state,
    )?;
  }

  Ok(())
}

/// What loading `file_path` does changed: top-level code outside every symbol
/// changed (`console.log(helper())`, an added or removed `import "./setup"`), or
/// it imports a changed module for its side effects. The file is changed as a
/// whole, and so is every file statically loading it, whatever it imports
/// (named, default or namespace import). Side-effect importers are reached
/// through [`process_changed_file`], as a side-effect change of their own.
fn process_side_effect_change(
  analyzer: &WorkspaceAnalyzer,
  reference_finder: &ReferenceFinder,
  file_path: &Path,
  project_index: &ProjectIndex,
  state: &mut AffectedState,
) -> Result<()> {
  if !state
    .visited
    .insert((file_path.to_path_buf(), SIDE_EFFECT_CHANGE_KEY.to_string()))
  {
    return Ok(());
  }

  for importing_file in analyzer.binding_importers_of(file_path) {
    debug!(
      "{:?} imports {:?}, whose side effects changed",
      importing_file, file_path
    );
    record_whole_module_dependent(project_index, importing_file, file_path, state);
    // Whatever loads this importer still runs the changed side effects. Carry
    // the change through it when tracing its exports cannot reach all of its
    // consumers: it has none, or it re-exports (tracing skips re-exports, yet
    // their consumers load the importer too).
    let carry_through = analyzer.exports.get(importing_file).is_none_or(|exports| {
      exports.is_empty()
        || exports
          .iter()
          .any(|e| e.re_export_from.is_some() && !e.is_type_only)
    });
    if carry_through {
      process_side_effect_change(
        analyzer,
        reference_finder,
        importing_file,
        project_index,
        state,
      )?;
    } else {
      process_changed_file(
        analyzer,
        reference_finder,
        importing_file,
        project_index,
        state,
      )?;
    }
  }

  process_changed_file(analyzer, reference_finder, file_path, project_index, state)
}

/// Mark the projects owning `importing_file`, which depends on the whole of the
/// changed `source_file`, affected, with an `ImportedSymbol` cause naming the
/// whole module.
fn record_whole_module_dependent(
  project_index: &ProjectIndex,
  importing_file: &Path,
  source_file: &Path,
  state: &mut AffectedState,
) {
  let source_projects = project_index.get_package_names_by_path(source_file);
  for pkg in project_index.get_package_names_by_path(importing_file) {
    if let Some(ref mut causes_map) = state.project_causes {
      for source_project in &source_projects {
        causes_map
          .entry(pkg.clone())
          .or_default()
          .push(AffectCause::ImportedSymbol {
            source_project: source_project.clone(),
            symbol: WHOLE_MODULE_SYMBOL.to_string(),
            via_file: importing_file.to_path_buf(),
            source_file: source_file.to_path_buf(),
          });
      }
    }
    state.affected_packages.insert(pkg);
  }
}

/// Whether an Nx `implicitDependencies` entry should be treated as a glob
/// (matched against known project **names**, not paths).
fn is_implicit_dep_glob(pattern: &str) -> bool {
  let pat = pattern.strip_prefix('!').unwrap_or(pattern);
  pat.contains('*') || pat.contains('?') || pat.contains('[')
}

/// Expand Nx-style `implicitDependencies` entries against known project names.
///
/// - Literals are kept as-is (even if no project with that name exists).
/// - Globs (`*`, `?`, `[…]`) are matched against project names only.
/// - Entries starting with `!` exclude matching names (Nx / minimatch style).
fn expand_implicit_dependencies(patterns: &[String], project_names: &[String]) -> Vec<String> {
  let mut includes: Vec<String> = Vec::new();
  let mut exclude_globs: Vec<glob::Pattern> = Vec::new();
  let mut exclude_literals: FxHashSet<String> = FxHashSet::default();

  for pattern in patterns {
    if let Some(negated) = pattern.strip_prefix('!') {
      if negated.is_empty() {
        continue;
      }
      if is_implicit_dep_glob(negated) {
        match glob::Pattern::new(negated) {
          Ok(p) => exclude_globs.push(p),
          Err(e) => {
            debug!(
              "Ignoring invalid implicitDependencies exclude glob '{}': {}",
              negated, e
            );
          }
        }
      } else {
        exclude_literals.insert(negated.to_string());
      }
      continue;
    }

    if is_implicit_dep_glob(pattern) {
      match glob::Pattern::new(pattern) {
        Ok(glob_pat) => {
          for name in project_names {
            if glob_pat.matches(name) {
              includes.push(name.clone());
            }
          }
        }
        Err(e) => {
          debug!(
            "Ignoring invalid implicitDependencies glob '{}': {}",
            pattern, e
          );
        }
      }
    } else {
      includes.push(pattern.clone());
    }
  }

  let mut result: Vec<String> = includes
    .into_iter()
    .filter(|name| {
      if exclude_literals.contains(name) {
        return false;
      }
      !exclude_globs.iter().any(|p| p.matches(name))
    })
    .collect();
  result.sort();
  result.dedup();
  result
}

/// Add the dependents declared through `implicitDependencies` and target config
/// of every affected project. One hop only, by design: the affected set is
/// snapshotted first, so a project pulled in here does not pull in its own
/// declared dependents in turn. That matches the pre-existing
/// `implicitDependencies` behaviour; making declared links transitive is a
/// separate decision for both kinds at once.
fn add_implicit_dependencies(
  projects: &[Project],
  affected_packages: &mut FxHashSet<String>,
  mut project_causes: Option<&mut FxHashMap<String, Vec<AffectCause>>>,
) {
  // Build a map of package -> dependents declared through `implicitDependencies`
  // or through target config (`inputs[].projects`, `dependsOn[].projects`).
  // Expand Nx-style globs against known project names up front so lookups stay O(1).
  let project_names: Vec<String> = projects.iter().map(|p| p.name.clone()).collect();
  let mut dep_map: FxHashMap<String, Vec<(String, DeclaredLink)>> = FxHashMap::default();

  for project in projects {
    let implicit = expand_implicit_dependencies(&project.implicit_dependencies, &project_names)
      .into_iter()
      .map(|dep| (dep, DeclaredLink::Implicit));
    let config = expand_config_dependencies(&project.config_dependencies, &project_names)
      .into_iter()
      .map(|dep| (dep, DeclaredLink::TargetConfig));
    // A glob such as `lib-*` can match the declaring project itself; a
    // project is not its own dependent.
    for (dep, link) in implicit
      .chain(config)
      .filter(|(dep, _)| dep != &project.name)
    {
      dep_map
        .entry(dep)
        .or_default()
        .push((project.name.clone(), link));
    }
  }

  // For each affected package, add its declared dependents
  let affected_clone: Vec<String> = affected_packages.iter().cloned().collect();

  for pkg in affected_clone {
    if let Some(dependents) = dep_map.get(&pkg) {
      debug!("Adding declared dependents for '{}': {:?}", pkg, dependents);
      for (dependent, link) in dependents {
        affected_packages.insert(dependent.clone());

        if let Some(ref mut causes_map) = project_causes {
          let depends_on = pkg.clone();
          causes_map
            .entry(dependent.clone())
            .or_default()
            .push(match link {
              DeclaredLink::Implicit => AffectCause::ImplicitDependency { depends_on },
              DeclaredLink::TargetConfig => AffectCause::TargetConfigDependency { depends_on },
            });
        }
      }
    }
  }
}

/// Where a declared (non-import) project link came from.
#[derive(Debug, Clone, Copy)]
enum DeclaredLink {
  Implicit,
  TargetConfig,
}

/// Expand the raw `projects` values from a project's target config.
///
/// Nx accepts two keywords there besides project names and patterns. Both are
/// handled before expansion, because the expander would keep them as literal
/// project names that match nothing:
/// - `self`: the project itself; not a link to another project.
/// - `dependencies`: the project's own dependencies, which the import graph
///   already covers.
///
/// Everything else (literals, `*?[` globs, `!` exclusions) goes through
/// [`expand_implicit_dependencies`]. Tag selectors (`tag:x`) are not supported:
/// Domino does not read project tags, so they match nothing.
fn expand_config_dependencies(patterns: &[String], project_names: &[String]) -> Vec<String> {
  let patterns: Vec<String> = patterns
    .iter()
    .filter(|p| !matches!(p.as_str(), "self" | "dependencies"))
    .cloned()
    .collect();
  expand_implicit_dependencies(&patterns, project_names)
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::path::PathBuf;

  fn project(name: &str, implicit_dependencies: Vec<&str>) -> Project {
    Project {
      name: name.to_string(),
      root: PathBuf::from(format!("libs/{name}")),
      source_root: PathBuf::from(format!("libs/{name}")),
      ts_config: None,
      implicit_dependencies: implicit_dependencies
        .into_iter()
        .map(str::to_string)
        .collect(),
      config_dependencies: vec![],
      targets: vec![],
    }
  }

  #[test]
  fn test_add_implicit_dependencies() {
    let projects = vec![
      project("app", vec!["lib1", "lib2"]),
      project("lib1", vec![]),
      project("lib2", vec![]),
    ];

    let mut affected = FxHashSet::default();
    affected.insert("lib1".to_string());

    add_implicit_dependencies(&projects, &mut affected, None);

    assert!(affected.contains("lib1"));
    assert!(affected.contains("app")); // Should be added as implicit dependent
  }

  #[test]
  fn test_add_implicit_dependencies_expands_globs() {
    let projects = vec![
      project("probe", vec!["lib-a", "integration-*-module"]),
      project("lib-a", vec![]),
      project("integration-foo-module", vec![]),
      project("integration-bar-module", vec![]),
      project("unrelated", vec![]),
    ];

    // Glob match: changing integration-foo-module should select probe
    let mut affected = FxHashSet::default();
    affected.insert("integration-foo-module".to_string());
    add_implicit_dependencies(&projects, &mut affected, None);
    assert!(affected.contains("probe"));
    assert!(!affected.contains("unrelated"));

    // Literal match still works
    let mut affected_literal = FxHashSet::default();
    affected_literal.insert("lib-a".to_string());
    add_implicit_dependencies(&projects, &mut affected_literal, None);
    assert!(affected_literal.contains("probe"));

    // Non-matching name does not select probe
    let mut affected_unrelated = FxHashSet::default();
    affected_unrelated.insert("unrelated".to_string());
    add_implicit_dependencies(&projects, &mut affected_unrelated, None);
    assert!(!affected_unrelated.contains("probe"));
  }

  #[test]
  fn test_expand_config_dependencies_treats_keywords_as_keywords() {
    // Even when a project happens to be named after a keyword, the keyword
    // is never read as a project name
    let names = vec![
      "self".to_string(),
      "dependencies".to_string(),
      "lib-a".to_string(),
      "lib-b".to_string(),
    ];
    let expanded = expand_config_dependencies(
      &[
        "self".to_string(),
        "dependencies".to_string(),
        "lib-*".to_string(),
        "!lib-b".to_string(),
      ],
      &names,
    );
    assert_eq!(expanded, vec!["lib-a".to_string()]);
  }

  #[test]
  fn test_config_dependency_recorded_with_its_own_cause() {
    let mut consumer = project("consumer", vec![]);
    consumer.config_dependencies = vec!["lib-a".to_string()];
    let projects = vec![consumer, project("lib-a", vec![])];

    let mut affected = FxHashSet::default();
    affected.insert("lib-a".to_string());
    let mut causes: FxHashMap<String, Vec<AffectCause>> = FxHashMap::default();
    add_implicit_dependencies(&projects, &mut affected, Some(&mut causes));

    assert!(affected.contains("consumer"));
    assert_eq!(
      causes["consumer"],
      vec![AffectCause::TargetConfigDependency {
        depends_on: "lib-a".to_string()
      }]
    );
  }

  #[test]
  fn test_declared_link_matching_the_project_itself_is_skipped() {
    // `lib-*` matches lib-b's own name; a project is not its own dependent
    let mut lib_b = project("lib-b", vec![]);
    lib_b.config_dependencies = vec!["lib-*".to_string()];
    let projects = vec![project("lib-a", vec![]), lib_b];

    let mut affected = FxHashSet::default();
    affected.insert("lib-b".to_string());
    let mut causes: FxHashMap<String, Vec<AffectCause>> = FxHashMap::default();
    add_implicit_dependencies(&projects, &mut affected, Some(&mut causes));

    assert!(
      !causes.contains_key("lib-b"),
      "unexpected self-link cause: {causes:?}"
    );
  }

  #[test]
  fn test_expand_implicit_dependencies_supports_negation() {
    let names = vec![
      "pkg-a".to_string(),
      "pkg-b".to_string(),
      "other".to_string(),
    ];
    let expanded =
      expand_implicit_dependencies(&["pkg-*".to_string(), "!pkg-b".to_string()], &names);
    assert_eq!(expanded, vec!["pkg-a".to_string()]);
  }

  #[test]
  fn test_expand_implicit_dependencies_deduplicates_overlapping_matches() {
    let names = vec!["app-a".to_string(), "app-b".to_string()];
    let expanded = expand_implicit_dependencies(
      &[
        "app-*".to_string(),
        "app-a".to_string(),
        "app-*".to_string(),
      ],
      &names,
    );
    assert_eq!(expanded, vec!["app-a".to_string(), "app-b".to_string()]);
  }

  fn visited_key(file: &str, symbol: &str) -> (PathBuf, String) {
    (PathBuf::from(file), symbol.to_string())
  }

  #[test]
  fn test_promote_completed_skips_files_with_a_failed_traversal() {
    let mut completed = FxHashSet::default();

    let failed: FxHashSet<_> = [visited_key("a.ts", "a"), visited_key("b.ts", "b")]
      .into_iter()
      .collect();
    promote_completed(&mut completed, failed, true);
    assert!(
      completed.is_empty(),
      "a file whose traversal failed part-way must not mark any node as done"
    );

    let clean: FxHashSet<_> = [visited_key("c.ts", "c"), visited_key("d.ts", "d")]
      .into_iter()
      .collect();
    promote_completed(&mut completed, clean.clone(), false);
    assert_eq!(completed, clean);
  }

  #[test]
  fn test_process_changed_symbol_skips_completed_and_keeps_failed_nodes_per_file() {
    let dir = tempfile::TempDir::new().unwrap();
    let profiler = Arc::new(Profiler::new(false));
    let analyzer = WorkspaceAnalyzer::new(vec![], dir.path(), profiler.clone()).unwrap();
    let reference_finder = ReferenceFinder::new(&analyzer, dir.path(), profiler);
    let project_index = ProjectIndex::new(&[], dir.path());

    // Neither file is in the analyzer, so tracing either one fails with FileNotFound.
    let done = dir.path().join("done.ts");
    let missing = dir.path().join("missing.ts");
    let completed: FxHashSet<_> = [(done.clone(), "done".to_string())].into_iter().collect();

    let mut affected_packages = FxHashSet::default();
    let mut visited = FxHashSet::default();
    let mut state = AffectedState {
      affected_packages: &mut affected_packages,
      project_causes: None,
      visited: &mut visited,
      completed: Some(&completed),
    };

    // A node completed by an earlier clean file is skipped before any lookup.
    process_changed_symbol(
      &analyzer,
      &reference_finder,
      &done,
      "done",
      &project_index,
      &mut state,
    )
    .expect("a completed node must be skipped, not traced");

    // A node that fails stays in the per-file set, exactly like the per-file
    // traversal before the cross-file set existed, so later symbols of the same
    // file skip it rather than re-tracing it.
    assert!(process_changed_symbol(
      &analyzer,
      &reference_finder,
      &missing,
      "missing",
      &project_index,
      &mut state,
    )
    .is_err());
    assert!(process_changed_symbol(
      &analyzer,
      &reference_finder,
      &missing,
      "missing",
      &project_index,
      &mut state,
    )
    .is_ok());

    // Side-effect propagation also claims the file's `<side-effect>` sentinel.
    assert!(visited.contains(&(missing, "missing".to_string())));
    assert!(!visited.contains(&(done, "done".to_string())));
  }
}
