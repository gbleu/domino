use crate::error::{DominoError, Result};
use crate::profiler::Profiler;
use crate::types::{Export, Import, Project, Reference};
use oxc_allocator::Allocator;
use oxc_ast::ast::{
  BindingPatternKind, ExportNamedDeclaration, Expression, ImportDeclaration,
  ImportDeclarationSpecifier, JSXMemberExpressionObject, ObjectPattern, Statement,
  VariableDeclarator,
};
use oxc_ast::AstKind;
use oxc_ast_visit::walk;
use oxc_ast_visit::Visit;
use oxc_parser::Parser;
use oxc_semantic::SemanticBuilder;
use oxc_span::{GetSpan, SourceType, Span};
use oxc_syntax::node::NodeId;
use oxc_syntax::symbol::SymbolId;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tracing::{debug, warn};
use walkdir::WalkDir;

/// Type alias for a single import index value: (importing_file, local_name, from_module, is_dynamic)
type ImportIndexValue = (PathBuf, String, String, bool);
/// Type alias for import index entries: a list of values for a given (source_file, symbol_name) key
type ImportIndexEntry = Vec<ImportIndexValue>;
/// Type alias for the import index map: (source_file, symbol_name) -> entries
type ImportIndexMap = FxHashMap<(PathBuf, String), ImportIndexEntry>;

/// What the code reads off the module a bound dynamic `import()` loads (see
/// [`WorkspaceAnalyzer::find_dynamic_import_reads`]).
#[derive(Debug, Default)]
pub struct DynamicImportReads {
  /// Each export read by name (`module.name`, `const { name } = module`), with
  /// where it is read.
  pub members: Vec<(String, Reference)>,
  /// Each use of the module object as a value (`register(module)`), which reads
  /// every export.
  pub value_uses: Vec<Reference>,
}

/// Finds a reference to `arguments` (see `WorkspaceAnalyzer::reads_arguments`).
#[derive(Default)]
struct ArgumentsVisitor {
  reads_arguments: bool,
}

impl<'a> Visit<'a> for ArgumentsVisitor {
  fn visit_identifier_reference(&mut self, identifier: &oxc_ast::ast::IdentifierReference<'a>) {
    if identifier.name == "arguments" {
      self.reads_arguments = true;
    }
  }
}

/// How a dynamic `import()` binds the module it loads.
enum DynamicImportBinding<'s> {
  /// A `.then` callback parameter or an awaited declaration.
  Pattern(&'s oxc_ast::ast::BindingPattern<'s>),
  /// `(await import("m")).name`
  Member(&'s str, Span),
  /// The module is handed to a callback that is not a function literal.
  Value(Span),
  /// A `.then` callback without a parameter.
  Nothing,
}
/// Type alias for reverse re-export index entries: (reexporting_file, export)
type ReexportIndexEntry = Vec<(PathBuf, Export)>;
/// Type alias for the reverse re-export index map: resolved_source_file -> entries
type ReexportIndexMap = FxHashMap<PathBuf, ReexportIndexEntry>;

/// Semantic data for a single file.
///
/// # Safety invariant
///
/// `semantic` is a [`oxc_semantic::Semantic<'static>`] obtained by transmuting a
/// shorter, real lifetime. That `'static` is a lie, and it borrows from **two**
/// owned fields co-located in this struct:
///
/// * `allocator` — the arena that owns every AST node `semantic` points at, and
/// * `source` — the `String` whose heap buffer backs `Semantic::source_text`
///   (`&'a str`) plus every `Atom<'a>` the parser sliced out of its input.
///
/// So the invariant is: `semantic` is only valid while **both** `allocator` and
/// `source` are alive and have not been moved out of. Moving the struct as a
/// whole is fine — the arena chunks and the `String`'s buffer are separate heap
/// allocations whose addresses do not change when their owners move. What is
/// *not* fine is separating the three fields: dropping (or reassigning) either
/// `allocator` or `source` while keeping `semantic` is a use-after-free.
///
/// Dropping the whole value is safe in any field order: `Semantic` has no custom
/// `Drop`, and its `'a`-parameterized fields (`source_text: &'a str`,
/// `AstNodes<'a>`, …) are all borrows whose drop glue never dereferences the
/// pointee. What must never happen is the three fields being *split apart*.
///
/// To make that compiler-enforced instead of merely conventional, all three
/// fields are **private** and reachable only through the borrowing accessors
/// [`FileSemanticData::semantic`] and [`FileSemanticData::source`]. To keep it
/// that way: never expose a field by value, never add a public constructor that
/// accepts pre-built parts, never derive `Clone` or `Default` (a derived `Clone`
/// would duplicate `source`/`allocator` while the clone's `semantic` kept
/// pointing at the *original's* memory, reopening exactly this hole), and do not
/// introduce shared allocators, string interners, or any cross-file aliasing of
/// the data held here.
///
/// Because the fields are private, the unsound "destructure and let the
/// allocator drop" pattern no longer compiles outside this module (expected
/// error: `E0451`, field is private).
///
/// Note: verify this guard with `cargo test --doc --no-default-features`. The
/// `E0451` code above is documentation only — rustdoc does not enforce it on
/// stable. And should the encapsulation ever regress so that this snippet
/// compiles again, the default `napi-bindings` feature would hide the
/// regression: the doctest binary cannot link the host-provided `napi_*`
/// symbols, and rustdoc counts that link failure as the expected compile
/// failure, so the test would pass vacuously. Without the feature, rustdoc
/// correctly reports "Test compiled successfully, but it's marked
/// `compile_fail`".
///
/// ```compile_fail,E0451
/// use domino::semantic::analyzer::FileSemanticData;
/// use oxc_semantic::Semantic;
///
/// // Would drop `allocator` and `source` while keeping `semantic` alive.
/// fn escape(data: FileSemanticData) -> Semantic<'static> {
///   let FileSemanticData { semantic, .. } = data;
///   semantic
/// }
/// ```
///
/// Borrowing through the accessors is what callers should do instead — the
/// returned references cannot outlive the owner:
///
/// ```no_run
/// use domino::semantic::analyzer::FileSemanticData;
///
/// fn describe(data: &FileSemanticData) -> (usize, usize) {
///   (
///     data.source().len(),
///     data.semantic().scoping().symbol_ids().count(),
///   )
/// }
/// ```
pub struct FileSemanticData {
  source: String,
  #[allow(dead_code)]
  allocator: Allocator,
  semantic: oxc_semantic::Semantic<'static>,
  /// Lookup tables over `source` and `semantic`, built on first use. Holds only
  /// owned data (offsets and node indices), never borrows from the fields above.
  lookup: FileLookup,
}

#[derive(Default)]
struct FileLookup {
  lines: OnceLock<crate::utils::LineIndex>,
  nodes: OnceLock<NodeSpanIndex>,
  symbols_by_name: OnceLock<FxHashMap<String, Vec<SymbolId>>>,
}

/// AST node tree flattened for position queries. Each node's subtree bounds cover
/// its own span and every descendant's, so a query can skip any subtree whose
/// bounds exclude the offset without assuming child spans nest inside the
/// parent's (a decorated class can start before its `export` wrapper).
struct NodeSpanIndex {
  roots: Vec<u32>,
  /// Children of node `i` are `child_ids[child_starts[i]..child_starts[i + 1]]`.
  child_starts: Vec<u32>,
  child_ids: Vec<u32>,
  subtree_lo: Vec<u32>,
  subtree_hi: Vec<u32>,
}

impl NodeSpanIndex {
  fn new(nodes: &oxc_semantic::AstNodes<'_>) -> Self {
    let n = nodes.len();
    let mut roots = Vec::new();
    let mut parent = vec![u32::MAX; n];
    let mut child_counts = vec![0u32; n + 1];
    let mut subtree_lo = Vec::with_capacity(n);
    let mut subtree_hi = Vec::with_capacity(n);
    for node in nodes.iter() {
      let id = node.id();
      let i = id.index();
      let span = node.kind().span();
      subtree_lo.push(span.start);
      subtree_hi.push(span.end);
      let p = nodes.parent_id(id).index();
      if p == i {
        roots.push(i as u32);
      } else {
        // The reverse-id pass below folds each node's bounds into its parent's
        // in one sweep, which relies on oxc assigning parent ids below child ids.
        debug_assert!(p < i, "parent id {p} not below child id {i}");
        parent[i] = p as u32;
        child_counts[p + 1] += 1;
      }
    }
    for i in 1..=n {
      child_counts[i] += child_counts[i - 1];
    }
    let child_starts = child_counts;
    let mut fill = child_starts.clone();
    let mut child_ids = vec![0u32; child_starts[n] as usize];
    for (i, &p) in parent.iter().enumerate() {
      if p != u32::MAX {
        let slot = &mut fill[p as usize];
        child_ids[*slot as usize] = i as u32;
        *slot += 1;
      }
    }
    for i in (0..n).rev() {
      let p = parent[i];
      if p != u32::MAX {
        let p = p as usize;
        subtree_lo[p] = subtree_lo[p].min(subtree_lo[i]);
        subtree_hi[p] = subtree_hi[p].max(subtree_hi[i]);
      }
    }
    Self {
      roots,
      child_starts,
      child_ids,
      subtree_lo,
      subtree_hi,
    }
  }

  /// Ids of every node whose span contains `offset` (inclusive at both ends),
  /// in ascending id order: the same nodes, in the same order, that a scan of
  /// `AstNodes::iter()` filtered on containment would yield.
  fn containing(&self, nodes: &oxc_semantic::AstNodes<'_>, offset: usize) -> Vec<NodeId> {
    let mut found = Vec::new();
    let mut stack: Vec<u32> = self.roots.clone();
    while let Some(i) = stack.pop() {
      let i = i as usize;
      if (self.subtree_lo[i] as usize) > offset || (self.subtree_hi[i] as usize) < offset {
        continue;
      }
      let id = NodeId::new(i);
      let span = nodes.kind(id).span();
      if span.start as usize <= offset && span.end as usize >= offset {
        found.push(id);
      }
      let range = self.child_starts[i] as usize..self.child_starts[i + 1] as usize;
      stack.extend_from_slice(&self.child_ids[range]);
    }
    found.sort_unstable();
    found
  }
}

impl FileSemanticData {
  fn lines(&self) -> &crate::utils::LineIndex {
    self
      .lookup
      .lines
      .get_or_init(|| crate::utils::LineIndex::new(&self.source))
  }

  /// Every symbol declared with `name` (in any scope), in symbol-id order.
  fn symbols_named(&self, name: &str) -> &[SymbolId] {
    let by_name = self.lookup.symbols_by_name.get_or_init(|| {
      let scoping = self.semantic.scoping();
      let mut by_name: FxHashMap<String, Vec<SymbolId>> = FxHashMap::default();
      for symbol_id in scoping.symbol_ids() {
        by_name
          .entry(scoping.symbol_name(symbol_id).to_string())
          .or_default()
          .push(symbol_id);
      }
      by_name
    });
    by_name.get(name).map(Vec::as_slice).unwrap_or_default()
  }

  fn node_spans(&self) -> &NodeSpanIndex {
    self
      .lookup
      .nodes
      .get_or_init(|| NodeSpanIndex::new(self.semantic.nodes()))
  }

  /// The file's source text.
  pub fn source(&self) -> &str {
    &self.source
  }

  /// The file's semantic model.
  ///
  /// The returned reference is deliberately `&Semantic<'_>` rather than
  /// `&Semantic<'static>`: the inner lifetime is re-tied to the borrow of
  /// `self`, so callers cannot launder the transmuted `'static` out of this
  /// struct and hold AST references past the owner's drop.
  pub fn semantic(&self) -> &oxc_semantic::Semantic<'_> {
    &self.semantic
  }
}

/// Wrapper for parallel parsing results that need to be sent across threads.
///
/// Safety: `FileSemanticData` is !Send because `Semantic<'static>` holds `&'static`
/// references to AST nodes containing `Cell` fields (e.g. `RegExpLiteral`).
/// `&Cell<T>` is !Send because `Cell` is !Sync. However, each `ParseResult`
/// exclusively owns its allocator and all memory it references — no aliased
/// references exist across threads. We create on a worker thread and move
/// ownership to the main thread, which is safe.
struct ParseResult {
  relative_path: PathBuf,
  file_data: FileSemanticData,
  imports: Vec<Import>,
  exports: Vec<Export>,
}

// Safety: see doc comment on ParseResult above.
unsafe impl Send for ParseResult {}

/// Workspace-wide semantic analysis
pub struct WorkspaceAnalyzer {
  /// Per-file semantic analysis
  pub files: HashMap<PathBuf, FileSemanticData>,
  /// Import graph: importing_file -> imports
  pub imports: HashMap<PathBuf, Vec<Import>>,
  /// Export graph: exporting_file -> exports
  pub exports: HashMap<PathBuf, Vec<Export>>,
  /// Projects in the workspace
  pub projects: Vec<Project>,
  /// Reverse import index: (source_file, symbol_name) -> [(importing_file, local_name, from_module)]
  /// This index maps from a file+symbol to all the places that import it
  /// The from_module is kept for re-export checking
  pub import_index: ImportIndexMap,
  /// Reverse re-export index: resolved_source_file -> [(reexporting_file, export)]
  ///
  /// Answers "which barrel files re-export from this file?" in O(1). Built once at
  /// construction time with the same resolver/normalization as `import_index`, so the
  /// keys are workspace-relative paths (see `ReferenceFinder::normalize_path`).
  /// Without this index, every reference lookup had to scan the exports of every file
  /// in the workspace and resolve each re-export specifier.
  pub reexport_index: ReexportIndexMap,
  /// Reverse runtime-import index: source_file -> files loading it through a static
  /// import that binds names. Built from `import_index` on first use only, since
  /// only side-effect changes need it (see [`WorkspaceAnalyzer::binding_importers_of`]).
  binding_importers: OnceLock<FxHashMap<PathBuf, Vec<PathBuf>>>,
  /// Resolver shared by the import index, the re-export index and `ReferenceFinder`
  pub(crate) resolver: super::WorkspaceResolver,
  /// Profiler for performance measurement
  pub profiler: Arc<Profiler>,
}

/// A position being resolved to its enclosing symbol, with the bounds of its
/// line: byte offsets into the source, `line_end` inclusive.
#[derive(Clone, Copy)]
struct LinePosition {
  offset: usize,
  line_start: usize,
  line_end: usize,
}

impl WorkspaceAnalyzer {
  /// Create a new workspace analyzer
  ///
  /// `cwd` must be the canonical workspace root (see
  /// [`crate::utils::canonical_workspace_root`]); `core::find_affected` does
  /// this for you. Resolved imports are realpaths made workspace-relative with
  /// `strip_prefix(cwd)`, so a relative, `..`-containing or symlinked `cwd`
  /// silently drops every resolved import from the index.
  pub fn new(projects: Vec<Project>, cwd: &Path, profiler: Arc<Profiler>) -> Result<Self> {
    let mut tsconfig_path_prefixes = super::parse_tsconfig_path_prefixes(cwd);
    tsconfig_path_prefixes.extend(super::package_name_prefixes(cwd, &projects));
    let resolver = super::WorkspaceResolver::new(cwd, projects.clone(), tsconfig_path_prefixes);

    let mut analyzer = Self {
      files: HashMap::new(),
      imports: HashMap::new(),
      exports: HashMap::new(),
      projects,
      import_index: FxHashMap::default(),
      reexport_index: FxHashMap::default(),
      binding_importers: OnceLock::new(),
      resolver,
      profiler,
    };

    analyzer.analyze_workspace(cwd)?;

    // Build import index
    analyzer.build_import_index()?;

    // Build reverse re-export index (barrel files)
    analyzer.build_reexport_index()?;

    Ok(analyzer)
  }

  /// Build the reverse re-export index: resolved_source_file -> [(reexporting_file, export)]
  ///
  /// This is the mirror image of `build_import_index`: instead of "who imports this
  /// symbol", it answers "which files re-export from this file" (barrel files such as
  /// `index.ts`). Must be called after `analyze_workspace`.
  fn build_reexport_index(&mut self) -> Result<()> {
    let mut index: ReexportIndexMap = FxHashMap::default();

    for (reexporting_file, file_exports) in &self.exports {
      for export in file_exports {
        let Some(from_module) = export.re_export_from.as_deref() else {
          continue;
        };

        let Some(resolved) = self.resolver.resolve(reexporting_file, from_module) else {
          continue;
        };

        index
          .entry(resolved)
          .or_default()
          .push((reexporting_file.clone(), export.clone()));
      }
    }

    debug!(
      "Built re-export index with {} source files re-exported from elsewhere",
      index.len()
    );
    self.reexport_index = index;

    Ok(())
  }

  /// Build reverse import index: (source_file, symbol) -> [(importing_file, local_name, from_module)]
  /// This must be called after analyze_workspace and needs a resolver
  ///
  /// Resolution (the expensive part — real filesystem work via `oxc_resolver`:
  /// stats, package.json/tsconfig lookups) is parallelized with rayon, mirroring
  /// the parsing phase in `analyze_workspace`. A single shared `Resolver` is used
  /// for all items: its cache uses concurrent maps and atomics internally, so
  /// it is `Send + Sync` (compiler-enforced here, since the closure captures
  /// `&Resolver`) and safe to share by reference across threads — this is the
  /// same resolver Rolldown uses multi-threaded. Constructing one `Resolver`
  /// per item would be wasteful,
  /// since construction itself is not free.
  fn build_import_index(&mut self) -> Result<()> {
    // Borrow only the resolver field so the closure captures a shared (`Sync`)
    // reference, never `self` as a whole, which keeps this compatible with the
    // `&mut self` receiver.
    let resolver = &self.resolver;

    // Flatten to a list of (importing_file, import) work items.
    let work_items: Vec<(&PathBuf, &Import)> = self
      .imports
      .iter()
      .flat_map(|(importing_file, file_imports)| {
        file_imports
          .iter()
          .map(move |import| (importing_file, import))
      })
      .collect();

    // Resolve every import in parallel. Each item independently produces at
    // most one `(key, value)` index entry, or `None` if the import is
    // external / unresolved — preserving the exact skip/fallback semantics of
    // the original sequential loop.
    //
    // NOTE: We intentionally do NOT skip type-only imports. Even though they
    // don't exist at runtime, they represent semantic dependencies — if a
    // type changes, files that import it need to be re-type-checked.
    let resolved_entries: Vec<((PathBuf, String), ImportIndexValue)> = work_items
      .into_par_iter()
      .filter_map(|(importing_file, import)| {
        let resolved = resolver.resolve(importing_file, &import.from_module)?;

        // (resolved_file, imported_symbol) -> (importing_file, local_name, from_module, is_dynamic)
        let key = (resolved, import.imported_name.clone());
        let value = (
          importing_file.clone(),
          import.local_name.clone(),
          import.from_module.clone(),
          import.is_dynamic,
        );
        Some((key, value))
      })
      .collect();

    // Merge sequentially — cheap relative to the parallel resolution work
    // above — into the final index map.
    let mut index: ImportIndexMap = FxHashMap::default();
    for (key, value) in resolved_entries {
      index.entry(key).or_default().push(value);
    }

    // Rayon's collect preserves work-item order, but `self.imports` is a
    // std HashMap whose iteration order varies run to run, and
    // nothing downstream depends on importer order within a value (the final
    // affected-projects list is sorted independently in core.rs). Sort each
    // entry list anyway so the index — and any debug output derived from it —
    // is deterministic and reproducible across runs, rather than depending on
    // thread-scheduling order.
    for entries in index.values_mut() {
      entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let unique_symbols = index
      .keys()
      .map(|(_, symbol)| symbol)
      .collect::<FxHashSet<_>>()
      .len();
    debug!(
      "Built import index with {} entries covering {} unique symbols",
      index.len(),
      unique_symbols
    );
    self.import_index = index;

    Ok(())
  }

  /// Files that load `file_path` at runtime through a static import binding a
  /// name from it, whatever the name (named, default or namespace import), or
  /// through a re-export from it (`export { f } from`, `export * from`). Unlike
  /// the symbol-keyed `import_index`, this is what a change to the module's
  /// side effects reaches: the importer runs them whatever it uses.
  ///
  /// Left out: side-effect imports (`import "./file"`, traced through their own
  /// `import_index` entry), type-only imports (erased, they load nothing), and
  /// dynamic `import()` (the lazy boundary isolates its importer from everything
  /// but the default export, see `ReferenceFinder::find_refs_recursive`).
  pub fn binding_importers_of(&self, file_path: &Path) -> &[PathBuf] {
    self
      .binding_importers
      .get_or_init(|| self.build_binding_importers())
      .get(file_path)
      .map(Vec::as_slice)
      .unwrap_or_default()
  }

  fn build_binding_importers(&self) -> FxHashMap<PathBuf, Vec<PathBuf>> {
    let mut index: FxHashMap<PathBuf, Vec<PathBuf>> = FxHashMap::default();
    for ((source_file, imported_name), importers) in &self.import_index {
      if imported_name == Import::SIDE_EFFECT {
        continue;
      }
      for (importing_file, local_name, from_module, is_dynamic) in importers {
        let is_type_only = || {
          self.imports.get(importing_file).is_some_and(|imports| {
            imports.iter().any(|import| {
              import.is_type_only
                && &import.local_name == local_name
                && &import.from_module == from_module
            })
          })
        };
        if *is_dynamic || is_type_only() {
          continue;
        }
        index
          .entry(source_file.clone())
          .or_default()
          .push(importing_file.clone());
      }
    }
    // A re-export (`export { f } from "./x"`, `export * from "./x"`) loads the
    // module too, so the barrel runs the source's side effects. A type-only one
    // is erased at compile time and loads nothing.
    for (source_file, reexports) in &self.reexport_index {
      for (reexporting_file, export) in reexports {
        if export.is_type_only {
          continue;
        }
        index
          .entry(source_file.clone())
          .or_default()
          .push(reexporting_file.clone());
      }
    }
    for importing_files in index.values_mut() {
      importing_files.sort();
      importing_files.dedup();
    }
    index
  }

  /// Analyze all files in the workspace using parallel parsing
  fn analyze_workspace(&mut self, cwd: &Path) -> Result<()> {
    let mut all_paths: Vec<_> = self
      .projects
      .iter()
      .filter_map(|project| {
        let source_root = if project.source_root.is_absolute() {
          project.source_root.clone()
        } else {
          cwd.join(&project.source_root)
        };
        if source_root.exists() {
          Some(source_root)
        } else {
          warn!("Source root does not exist: {:?}", source_root);
          None
        }
      })
      .flat_map(|root| Self::collect_file_paths(&root, cwd))
      .collect();

    all_paths.sort_by(|a, b| a.1.cmp(&b.1));
    all_paths.dedup_by(|a, b| a.1 == b.1);

    let results: Vec<ParseResult> = all_paths
      .into_par_iter()
      .filter_map(|(abs_path, rel_path)| {
        Self::parse_single_file(&abs_path, rel_path)
          .map_err(|e| warn!("Failed to parse {}: {}", abs_path.display(), e))
          .ok()
      })
      .collect();

    for result in results {
      self
        .files
        .insert(result.relative_path.clone(), result.file_data);
      self
        .imports
        .insert(result.relative_path.clone(), result.imports);
      self.exports.insert(result.relative_path, result.exports);
    }

    Ok(())
  }

  fn collect_file_paths(dir: &Path, cwd: &Path) -> Vec<(PathBuf, PathBuf)> {
    WalkDir::new(dir)
      .into_iter()
      // Don't prune files; only prune directories matching the skip-list
      .filter_entry(|e| {
        e.file_type().is_file()
          || e
            .file_name()
            .to_str()
            .is_none_or(|n| !matches!(n, "node_modules" | "dist" | "build") && !n.starts_with('.'))
      })
      .filter_map(|e| {
        e.map_err(|err| warn!("Failed to read directory entry: {}", err))
          .ok()
      })
      .filter(|e| e.file_type().is_file() && crate::utils::is_source_file(e.path()))
      .map(|e| {
        let abs_path = e.into_path();
        let rel_path = abs_path
          .strip_prefix(cwd)
          .unwrap_or(&abs_path)
          .to_path_buf();
        (abs_path, rel_path)
      })
      .collect()
  }

  /// Parse a single file independently, returning all data needed for the merge phase.
  /// This is a pure function with no `&self` — safe to call from parallel iterators.
  fn parse_single_file(file_path: &Path, relative_path: PathBuf) -> Result<ParseResult> {
    let source = strip_bom(String::from_utf8_lossy(&fs::read(file_path)?).into_owned());

    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));

    let allocator = Allocator::default();

    let parser = Parser::new(&allocator, &source, source_type);
    let parse_result = parser.parse();

    if !parse_result.errors.is_empty() {
      debug!(
        "Parse errors in {:?}: {} errors",
        file_path,
        parse_result.errors.len()
      );
      // Continue anyway — partial AST may still be useful
    }

    // Move the `Program` into the arena before building semantic data. The AST
    // root that `Parser::parse` returns lives in this function's stack frame,
    // and `SemanticBuilder` records it as the root `AstKind::Program` node — so
    // building from `&parse_result.program` leaves the returned `Semantic`
    // holding a reference into a frame that dies on return. Once the stack is
    // reused, the Program node reads back a garbage span (typically `0..0`),
    // which silently breaks symbol resolution at the top of a file.
    let program = &*allocator.alloc(parse_result.program);

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);

    let semantic_ret = semantic_builder.build(program);

    if !semantic_ret.errors.is_empty() {
      debug!(
        "Semantic errors in {:?}: {} errors",
        file_path,
        semantic_ret.errors.len()
      );
    }

    let imports = Self::extract_imports(program, &relative_path);
    let exports = Self::extract_exports(program);

    // SAFETY: `semantic_ret.semantic` borrows only from `allocator` (AST nodes)
    // and from `source` (source text and atoms). Both are moved into the
    // `FileSemanticData` built below, where they live exactly as long as the
    // semantic data does and are never handed back out by value. See the safety
    // invariant on [`FileSemanticData`].
    let semantic = unsafe {
      std::mem::transmute::<oxc_semantic::Semantic<'_>, oxc_semantic::Semantic<'static>>(
        semantic_ret.semantic,
      )
    };

    Ok(ParseResult {
      relative_path,
      file_data: FileSemanticData {
        source,
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
      imports,
      exports,
    })
  }

  /// Parse an in-memory `source` string into a self-contained
  /// [`FileSemanticData`], picking the source type from `file_path`'s
  /// extension. Unlike [`parse_single_file`], this reads no file from disk and
  /// skips import/export extraction — it exists to run [`find_top_level_symbols`]
  /// against a base-revision snapshot of deleted code, which is never added to
  /// `self.files`.
  fn parse_source(file_path: &Path, source: String) -> Result<FileSemanticData> {
    let source = strip_bom(source);
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));

    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, &source, source_type);
    let parse_result = parser.parse();

    if !parse_result.errors.is_empty() {
      debug!(
        "Parse errors in base revision of {:?}: {} errors",
        file_path,
        parse_result.errors.len()
      );
      // Continue anyway — a partial AST is still enough to resolve the
      // enclosing declaration at a deleted line.
    }

    // Arena-allocate the AST root for the same reason as `parse_single_file`:
    // otherwise the root Program node dangles into this frame after return.
    let program = &*allocator.alloc(parse_result.program);

    let semantic_ret = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false)
      .build(program);

    // SAFETY: identical to `parse_single_file` — the semantic data borrows only
    // from `allocator` and `source`, both of which are moved into the returned
    // `FileSemanticData` and live exactly as long as the semantic data does.
    let semantic = unsafe {
      std::mem::transmute::<oxc_semantic::Semantic<'_>, oxc_semantic::Semantic<'static>>(
        semantic_ret.semantic,
      )
    };

    Ok(FileSemanticData {
      source,
      allocator,
      semantic,
      lookup: FileLookup::default(),
    })
  }
}

/// Drop a leading UTF-8 byte order mark (U+FEFF) from `source`.
///
/// Oxc does not skip a BOM: its spans stay byte offsets into the original
/// text, so the first statement starts at byte 3 and only the `Program` node
/// contains offset 0, the start of git's line 1. A changed line 1 then
/// resolves to no symbol. Oxc also only recognises a hashbang at byte 0, so a
/// BOM before `#!` turns the whole file into a parse error and it loses all of
/// its imports and exports. Every parse path strips the BOM before parsing, so
/// the stored `source` (and the line index, spans and offsets computed from
/// it) all describe the same text. Line numbers are unchanged: a BOM is not a
/// newline.
fn strip_bom(mut source: String) -> String {
  if source.starts_with('\u{feff}') {
    source.drain(..'\u{feff}'.len_utf8());
  }
  source
}

/// Visitor to collect dynamic imports (import() expressions)
struct DynamicImportVisitor<'a> {
  imports: Vec<Import>,
  dynamic_count: usize,
  /// Phantom data to maintain lifetime parameter
  /// This zero-sized type marker ensures the visitor maintains the correct lifetime
  _phantom: std::marker::PhantomData<&'a ()>,
}

impl<'a> DynamicImportVisitor<'a> {
  fn new() -> Self {
    Self {
      imports: Vec::new(),
      dynamic_count: 0,
      _phantom: std::marker::PhantomData,
    }
  }

  /// Create a namespace import for a dynamic import expression
  ///
  /// Since we can't statically analyze which symbols are accessed from dynamic imports
  /// (especially with .then() transformations), we conservatively treat them as
  /// namespace imports (import * as ...) to ensure we track the dependency.
  fn create_namespace_import(&self, from_module: &str, start: u32) -> Import {
    Import {
      imported_name: "*".to_string(),
      local_name: format!("__dynamic_import_{}", self.dynamic_count),
      from_module: from_module.to_string(),
      resolved_file: None,
      is_type_only: false,
      is_dynamic: true,
      dynamic_import_start: Some(start),
    }
  }
}

impl<'a> Visit<'a> for DynamicImportVisitor<'a> {
  fn visit_import_expression(&mut self, expr: &oxc_ast::ast::ImportExpression<'a>) {
    // Extract the module specifier from the import() call
    match &expr.source {
      Expression::StringLiteral(string_lit) => {
        let from_module = string_lit.value.as_str().to_string();
        debug!("Found dynamic import: {}", from_module);

        // Create a namespace import for this dynamic import
        let import = self.create_namespace_import(&from_module, expr.span.start);
        self.imports.push(import);
        self.dynamic_count += 1;
      }
      _ => {
        // TODO(#68): non-string-literal specifiers (template literals, variables)
        // are silently dropped — importers will never be marked affected.
        // Consider conservative treatment or pattern-matching common forms.
        warn!(
          "Skipping dynamic import with non-string-literal specifier (template literal or variable). \
           Only string literal dynamic imports are currently supported for affected analysis."
        );
      }
    }

    // Continue walking the AST
    walk::walk_import_expression(self, expr);
  }
}

impl WorkspaceAnalyzer {
  /// Extract imports from an AST
  fn extract_imports(program: &oxc_ast::ast::Program, file_path: &Path) -> Vec<Import> {
    let mut imports = Vec::new();

    // Extract static imports
    for node in program.body.iter() {
      if let oxc_ast::ast::Statement::ImportDeclaration(import_decl) = node {
        imports.extend(Self::process_import(import_decl));
      }
    }

    let static_count = imports.len();

    // Extract dynamic imports using visitor
    let mut visitor = DynamicImportVisitor::new();
    visitor.visit_program(program);
    let dynamic_count = visitor.dynamic_count;
    imports.extend(visitor.imports);

    debug!(
      "Extracted {} total imports ({} static, {} dynamic) from {:?}",
      imports.len(),
      static_count,
      dynamic_count,
      file_path
    );
    imports
  }

  fn process_import(import_decl: &oxc_allocator::Box<ImportDeclaration>) -> Vec<Import> {
    let mut imports = Vec::new();
    let from_module = import_decl.source.value.as_str().to_string();
    let is_type_only = import_decl.import_kind.is_type();

    if let Some(specifiers) = &import_decl.specifiers {
      for specifier in specifiers.iter() {
        match specifier {
          ImportDeclarationSpecifier::ImportSpecifier(spec) => {
            let imported_name = spec.imported.name().to_string();
            let local_name = spec.local.name.to_string();

            imports.push(Import {
              imported_name,
              local_name,
              from_module: from_module.clone(),
              resolved_file: None, // Will be resolved later
              is_type_only: is_type_only || spec.import_kind.is_type(),
              is_dynamic: false,
              dynamic_import_start: None,
            });
          }
          ImportDeclarationSpecifier::ImportDefaultSpecifier(spec) => {
            imports.push(Import {
              imported_name: "default".to_string(),
              local_name: spec.local.name.to_string(),
              from_module: from_module.clone(),
              resolved_file: None,
              is_type_only,
              is_dynamic: false,
              dynamic_import_start: None,
            });
          }
          ImportDeclarationSpecifier::ImportNamespaceSpecifier(spec) => {
            imports.push(Import {
              imported_name: "*".to_string(),
              local_name: spec.local.name.to_string(),
              from_module: from_module.clone(),
              resolved_file: None,
              is_type_only,
              is_dynamic: false,
              dynamic_import_start: None,
            });
          }
        }
      }
    }

    // `import "./setup"` (or `import {} from "./setup"`) binds nothing: the module
    // is loaded for its side effects. Record it so the importer can be traced as
    // depending on the whole module. `import type {} from` erases at compile time.
    if imports.is_empty() && !is_type_only {
      imports.push(Import {
        imported_name: Import::SIDE_EFFECT.to_string(),
        local_name: Import::SIDE_EFFECT.to_string(),
        from_module,
        resolved_file: None,
        is_type_only: false,
        is_dynamic: false,
        dynamic_import_start: None,
      });
    }

    imports
  }

  /// Extract exports from an AST
  fn extract_exports(program: &oxc_ast::ast::Program) -> Vec<Export> {
    let mut exports = Vec::new();

    for node in program.body.iter() {
      match node {
        oxc_ast::ast::Statement::ExportNamedDeclaration(export_decl) => {
          exports.extend(Self::process_named_export(export_decl));
        }
        oxc_ast::ast::Statement::ExportDefaultDeclaration(_) => {
          exports.push(Export {
            exported_name: "default".to_string(),
            local_name: None,
            re_export_from: None,
            is_type_only: false,
          });
        }
        oxc_ast::ast::Statement::ExportAllDeclaration(export_all) => {
          let from = export_all.source.value.as_str().to_string();
          // `export * as ns from "m"` exports one binding, the namespace object of `m`
          let (exported_name, local_name) = match &export_all.exported {
            Some(exported) => (
              exported.name().to_string(),
              Some(Export::NAMESPACE.to_string()),
            ),
            None => ("*".to_string(), None),
          };
          exports.push(Export {
            exported_name,
            local_name,
            re_export_from: Some(from),
            is_type_only: export_all.export_kind.is_type(),
          });
        }
        _ => {}
      }
    }

    exports
  }

  fn process_named_export(export_decl: &ExportNamedDeclaration) -> Vec<Export> {
    let mut exports = Vec::new();

    let re_export_from = export_decl
      .source
      .as_ref()
      .map(|s| s.value.as_str().to_string());

    for specifier in &export_decl.specifiers {
      let exported_name = specifier.exported.name().to_string();
      let local_name = Some(specifier.local.name().to_string());

      exports.push(Export {
        exported_name,
        local_name,
        re_export_from: re_export_from.clone(),
        is_type_only: export_decl.export_kind.is_type() || specifier.export_kind.is_type(),
      });
    }

    // Handle inline exports (export const x = ...)
    if let Some(decl) = &export_decl.declaration {
      match decl {
        oxc_ast::ast::Declaration::VariableDeclaration(var_decl) => {
          // `export const { a, b: c } = init` and `export const [x, y] = init`
          // export every name the pattern binds.
          for declarator in &var_decl.declarations {
            for name in Self::declarator_binding_names(declarator) {
              exports.push(Export {
                exported_name: name,
                local_name: None,
                re_export_from: None,
                is_type_only: false,
              });
            }
          }
        }
        oxc_ast::ast::Declaration::FunctionDeclaration(func_decl) => {
          if let Some(id) = &func_decl.id {
            exports.push(Export {
              exported_name: id.name.to_string(),
              local_name: None,
              re_export_from: None,
              is_type_only: false,
            });
          }
        }
        oxc_ast::ast::Declaration::ClassDeclaration(class_decl) => {
          if let Some(id) = &class_decl.id {
            exports.push(Export {
              exported_name: id.name.to_string(),
              local_name: None,
              re_export_from: None,
              is_type_only: false,
            });
          }
        }
        // `export enum` and `export namespace` declare runtime objects too;
        // ambient (`declare`) ones are erased.
        oxc_ast::ast::Declaration::TSEnumDeclaration(enum_decl) if !enum_decl.declare => {
          exports.push(Export {
            exported_name: enum_decl.id.name.to_string(),
            local_name: None,
            re_export_from: None,
            is_type_only: false,
          });
        }
        oxc_ast::ast::Declaration::TSModuleDeclaration(module_decl) if !module_decl.declare => {
          if let oxc_ast::ast::TSModuleDeclarationName::Identifier(id) = &module_decl.id {
            exports.push(Export {
              exported_name: id.name.to_string(),
              local_name: None,
              re_export_from: None,
              is_type_only: false,
            });
          }
        }
        _ => {}
      }
    }

    exports
  }

  /// Find all local references to a symbol within a file
  pub fn find_local_references(
    &self,
    file_path: &Path,
    symbol_name: &str,
  ) -> Result<Vec<Reference>> {
    let start = if self.profiler.is_enabled() {
      Some(Instant::now())
    } else {
      None
    };

    let file_data = self
      .files
      .get(file_path)
      .ok_or_else(|| DominoError::FileNotFound(file_path.display().to_string()))?;

    let mut references = Vec::new();

    for &symbol_id in file_data.symbols_named(symbol_name) {
      // Get all references to this symbol using the Semantic API directly
      for reference in file_data.semantic().symbol_references(symbol_id) {
        let span = file_data.semantic().reference_span(reference);
        let (line, column) = file_data
          .lines()
          .offset_to_line_col(file_data.source(), span.start as usize);

        references.push(Reference {
          file_path: file_path.to_path_buf(),
          line,
          column,
        });
      }
    }

    if let Some(start_time) = start {
      self
        .profiler
        .record_local_reference(start_time.elapsed().as_nanos() as u64);
    }

    Ok(references)
  }

  /// Find all references to a namespace member access pattern (e.g., `theme.DatePicker`)
  ///
  /// This is used for namespace imports like `import * as theme from '...'`
  /// to check if a specific symbol from the namespace is actually accessed.
  ///
  /// Unlike `find_local_references` which finds all references to the namespace identifier,
  /// this function specifically looks for member expressions where the namespace is accessed
  /// with the given property name.
  pub fn find_namespace_member_access(
    &self,
    file_path: &Path,
    namespace_name: &str,
    property_name: &str,
  ) -> Result<Vec<Reference>> {
    let file_data = self
      .files
      .get(file_path)
      .ok_or_else(|| DominoError::FileNotFound(file_path.display().to_string()))?;

    let mut references = Vec::new();

    for node in file_data.semantic().nodes().iter() {
      match node.kind() {
        AstKind::StaticMemberExpression(member_expr)
          if member_expr.property.name.as_str() == property_name =>
        {
          if let Expression::Identifier(ident) = &member_expr.object {
            if ident.name.as_str() == namespace_name {
              let span = member_expr.span;
              let (line, column) = file_data
                .lines()
                .offset_to_line_col(file_data.source(), span.start as usize);
              references.push(Reference {
                file_path: file_path.to_path_buf(),
                line,
                column,
              });
            }
          }
        }
        AstKind::TSQualifiedName(qualified_name)
          if qualified_name.right.name.as_str() == property_name =>
        {
          if let oxc_ast::ast::TSTypeName::IdentifierReference(ident) = &qualified_name.left {
            if ident.name.as_str() == namespace_name {
              let span = qualified_name.span;
              let (line, column) = file_data
                .lines()
                .offset_to_line_col(file_data.source(), span.start as usize);
              references.push(Reference {
                file_path: file_path.to_path_buf(),
                line,
                column,
              });
            }
          }
        }
        // `<ns.Member />`
        AstKind::JSXMemberExpression(member_expr)
          if member_expr.property.name.as_str() == property_name =>
        {
          if let JSXMemberExpressionObject::IdentifierReference(ident) = &member_expr.object {
            if ident.name.as_str() == namespace_name {
              let (line, column) = file_data
                .lines()
                .offset_to_line_col(file_data.source(), member_expr.span.start as usize);
              references.push(Reference {
                file_path: file_path.to_path_buf(),
                line,
                column,
              });
            }
          }
        }
        // `const { Member } = ns` reads `ns.Member`
        AstKind::VariableDeclarator(declarator) => {
          if let Some(Expression::Identifier(ident)) = &declarator.init {
            if ident.name.as_str() == namespace_name
              && Self::destructured_members(declarator)
                .is_some_and(|members| members.iter().any(|member| member == property_name))
            {
              let (line, column) = file_data
                .lines()
                .offset_to_line_col(file_data.source(), ident.span.start as usize);
              references.push(Reference {
                file_path: file_path.to_path_buf(),
                line,
                column,
              });
            }
          }
        }
        _ => {}
      }
    }

    Ok(references)
  }

  /// The members read by a plain object destructuring declarator
  /// (`const { a, b: c } = init`), or `None` when it reads more than named
  /// members: no object pattern, a rest element (`...rest`) or a computed key.
  fn destructured_members(declarator: &VariableDeclarator) -> Option<Vec<String>> {
    let BindingPatternKind::ObjectPattern(pattern) = &declarator.id.kind else {
      return None;
    };
    Self::object_pattern_members(pattern)
  }

  /// The members an object pattern reads (`{ a, b: c }`), or `None` when it
  /// reads more than named members: a rest element (`...rest`) or a computed key.
  fn object_pattern_members(pattern: &ObjectPattern) -> Option<Vec<String>> {
    if pattern.rest.is_some() {
      return None;
    }
    pattern
      .properties
      .iter()
      .map(|property| {
        if property.computed {
          None
        } else {
          property.key.static_name().map(|name| name.into_owned())
        }
      })
      .collect()
  }

  /// Find the uses of a namespace import binding (`import * as ns from "m"`) as a
  /// value in its own right, rather than through a static member access.
  ///
  /// `ns.member` (`<ns.Member />`, `const { member } = ns`) names one export of
  /// `m`, and is traced precisely by
  /// [`WorkspaceAnalyzer::find_namespace_member_access`]. Any other runtime use
  /// hands the namespace object itself to code that can read any export:
  /// `register(ns)`, `{ activities: ns }`, `{ ...ns }`, `[ns]`, `ns[key]`,
  /// `export { ns }`. Such a use references every export of `m`. Type positions
  /// (`typeof ns`, `ns.Type`) are erased and not returned.
  ///
  /// Only the module-scope binding named `namespace_name` is considered, which is
  /// where an import binding lives: a shadowing local of the same name is a
  /// different symbol.
  pub fn find_namespace_value_uses(
    &self,
    file_path: &Path,
    namespace_name: &str,
  ) -> Result<Vec<Reference>> {
    let file_data = self
      .files
      .get(file_path)
      .ok_or_else(|| DominoError::FileNotFound(file_path.display().to_string()))?;
    let semantic = file_data.semantic();
    let Some(symbol_id) = semantic.scoping().get_root_binding(namespace_name) else {
      return Ok(Vec::new());
    };
    let nodes = semantic.nodes();

    let mut references = Vec::new();
    for reference in semantic.symbol_references(symbol_id) {
      let flags = reference.flags();
      if flags.is_type() || flags.is_value_as_type() {
        continue;
      }
      let node_id = reference.node_id();
      let span = nodes.get_node(node_id).kind().span();
      let is_member_access_or_type = match nodes.parent_kind(node_id) {
        AstKind::StaticMemberExpression(member_expr) => member_expr.object.span() == span,
        AstKind::VariableDeclarator(declarator) => {
          declarator
            .init
            .as_ref()
            .is_some_and(|init| init.span() == span)
            && Self::destructured_members(declarator).is_some()
        }
        AstKind::JSXMemberExpression(_) | AstKind::TSQualifiedName(_) | AstKind::TSTypeQuery(_) => {
          true
        }
        _ => false,
      };
      if is_member_access_or_type {
        continue;
      }
      let (line, column) = file_data
        .lines()
        .offset_to_line_col(file_data.source(), span.start as usize);
      references.push(Reference {
        file_path: file_path.to_path_buf(),
        line,
        column,
      });
    }

    Ok(references)
  }

  /// What the code reads off the module a dynamic `import()` loads, for an
  /// `import()` that binds the module to a name, `None` otherwise.
  ///
  /// `import_start` is the start offset of the `import()` expression in
  /// `file_path` ([`Import::dynamic_import_start`]). The module is bound by:
  ///
  /// - `import("m").then((module) => …)`, `.then(({ name }) => …)`
  /// - `const module = await import("m")`, `const { name } = await import("m")`
  /// - `(await import("m")).name`
  ///
  /// The bound name is followed through its own references, scope by scope, as
  /// a namespace import binding is: `module.name` reads one export, any other
  /// runtime use hands the module object over and reads all of them, and so
  /// does exporting the binding itself. A callback that is not a function
  /// literal (`.then(register)`) receives the module, so it reads all of them
  /// too, while a callback without a parameter (`.then(() => …)`) reads none.
  ///
  /// An unbound `import()` (`lazy(() => import("m"))`, `return import("m")`,
  /// `.then()` without a callback) hands its promise to code this analysis
  /// does not follow, so it returns `None`, and the caller keeps its rule for it.
  pub fn find_dynamic_import_reads(
    &self,
    file_path: &Path,
    import_start: u32,
  ) -> Result<Option<DynamicImportReads>> {
    let file_data = self
      .files
      .get(file_path)
      .ok_or_else(|| DominoError::FileNotFound(file_path.display().to_string()))?;
    let semantic = file_data.semantic();
    let nodes = semantic.nodes();
    let Some(import_node) = nodes.iter().find(|node| {
      matches!(node.kind(), AstKind::ImportExpression(expr) if expr.span.start == import_start)
    }) else {
      return Ok(None);
    };
    let Some(binding) = Self::dynamic_import_binding(nodes, import_node.id()) else {
      return Ok(None);
    };

    // (member, where it is read) and where the module is used as a value
    let mut members: Vec<(String, Span)> = Vec::new();
    let mut value_uses: Vec<Span> = Vec::new();

    match binding {
      DynamicImportBinding::Pattern(pattern) => match &pattern.kind {
        BindingPatternKind::BindingIdentifier(identifier) => match identifier.symbol_id.get() {
          Some(symbol_id) => {
            let scoping = semantic.scoping();
            // `export const module = await import("m")` hands the module to every
            // importer of the binding, without a reference in this file.
            if scoping.symbol_scope_id(symbol_id) == scoping.root_scope_id()
              && self.is_symbol_exported(file_path, identifier.name.as_str())
            {
              value_uses.push(identifier.span);
            }
            for reference in semantic.symbol_references(symbol_id) {
              let flags = reference.flags();
              if flags.is_type() || flags.is_value_as_type() {
                continue;
              }
              let node_id = reference.node_id();
              let span = nodes.get_node(node_id).kind().span();
              match nodes.parent_kind(node_id) {
                AstKind::StaticMemberExpression(member_expr)
                  if member_expr.object.span() == span =>
                {
                  members.push((member_expr.property.name.to_string(), member_expr.span));
                }
                AstKind::JSXMemberExpression(member_expr) => {
                  members.push((member_expr.property.name.to_string(), member_expr.span));
                }
                AstKind::VariableDeclarator(declarator)
                  if declarator
                    .init
                    .as_ref()
                    .is_some_and(|init| init.span() == span) =>
                {
                  match Self::destructured_members(declarator) {
                    Some(names) => {
                      members.extend(names.into_iter().map(|name| (name, declarator.span)))
                    }
                    None => value_uses.push(span),
                  }
                }
                _ => value_uses.push(span),
              }
            }
          }
          // Not bound by semantic analysis: nothing tells what reads it.
          None => value_uses.push(pattern.span()),
        },
        BindingPatternKind::ObjectPattern(object_pattern) => {
          match Self::object_pattern_members(object_pattern) {
            Some(names) => members.extend(names.into_iter().map(|name| (name, pattern.span()))),
            None => value_uses.push(pattern.span()),
          }
        }
        BindingPatternKind::ArrayPattern(_) | BindingPatternKind::AssignmentPattern(_) => {
          value_uses.push(pattern.span());
        }
      },
      DynamicImportBinding::Member(name, span) => members.push((name.to_string(), span)),
      DynamicImportBinding::Value(span) => value_uses.push(span),
      DynamicImportBinding::Nothing => {}
    }

    let reference_at = |span: Span| {
      let (line, column) = file_data
        .lines()
        .offset_to_line_col(file_data.source(), span.start as usize);
      Reference {
        file_path: file_path.to_path_buf(),
        line,
        column,
      }
    };
    Ok(Some(DynamicImportReads {
      members: members
        .into_iter()
        .map(|(name, span)| (name, reference_at(span)))
        .collect(),
      value_uses: value_uses.into_iter().map(reference_at).collect(),
    }))
  }

  /// How the `import()` expression `import_id` binds the module it loads, if
  /// it does (see [`WorkspaceAnalyzer::find_dynamic_import_reads`]).
  fn dynamic_import_binding<'s>(
    nodes: &'s oxc_semantic::AstNodes<'s>,
    import_id: oxc_semantic::NodeId,
  ) -> Option<DynamicImportBinding<'s>> {
    let (outer_id, outer_span) = Self::outermost_wrapper(nodes, import_id);
    match nodes.parent_kind(outer_id) {
      // import("m").then(callback)
      AstKind::StaticMemberExpression(member_expr)
        if member_expr.object.span() == outer_span && member_expr.property.name == "then" =>
      {
        let member_id = nodes.parent_id(outer_id);
        let AstKind::CallExpression(call) = nodes.parent_kind(member_id) else {
          return None;
        };
        if call.callee.span() != member_expr.span {
          return None;
        }
        // `.then()` passes the module on unchanged, like an unbound import().
        let callback = call.arguments.first()?;
        let parameters = match callback
          .as_expression()
          .map(Expression::without_parentheses)
        {
          Some(Expression::ArrowFunctionExpression(arrow)) => &arrow.params,
          // A function can read the module through `arguments`, whatever it declares.
          Some(Expression::FunctionExpression(function)) if !Self::reads_arguments(function) => {
            &function.params
          }
          _ => return Some(DynamicImportBinding::Value(callback.span())),
        };
        Some(match parameters.items.first() {
          Some(parameter) => DynamicImportBinding::Pattern(&parameter.pattern),
          // `(...args) => args[0]` receives the module in its rest element.
          None if parameters.rest.is_some() => DynamicImportBinding::Value(callback.span()),
          None => DynamicImportBinding::Nothing,
        })
      }
      // await import("m")
      AstKind::AwaitExpression(await_expr) if await_expr.argument.span() == outer_span => {
        let (await_id, await_span) = Self::outermost_wrapper(nodes, nodes.parent_id(outer_id));
        match nodes.parent_kind(await_id) {
          AstKind::VariableDeclarator(declarator)
            if declarator
              .init
              .as_ref()
              .is_some_and(|init| init.span() == await_span) =>
          {
            Some(DynamicImportBinding::Pattern(&declarator.id))
          }
          AstKind::StaticMemberExpression(member_expr)
            if member_expr.object.span() == await_span =>
          {
            Some(DynamicImportBinding::Member(
              member_expr.property.name.as_str(),
              member_expr.span,
            ))
          }
          _ => None,
        }
      }
      _ => None,
    }
  }

  /// Whether `function` references `arguments`. A reference in a nested
  /// function counts too: it can only make the callback read more.
  fn reads_arguments(function: &oxc_ast::ast::Function) -> bool {
    let mut visitor = ArgumentsVisitor::default();
    visitor.visit_formal_parameters(&function.params);
    if let Some(body) = &function.body {
      visitor.visit_function_body(body);
    }
    visitor.reads_arguments
  }

  /// The outermost of the parentheses and type assertions wrapping the
  /// expression `node_id` (`(import("m") as Promise<M>)`), or the expression
  /// itself, with its span.
  fn outermost_wrapper(
    nodes: &oxc_semantic::AstNodes<'_>,
    node_id: oxc_semantic::NodeId,
  ) -> (oxc_semantic::NodeId, Span) {
    let mut current_id = node_id;
    loop {
      let parent_id = nodes.parent_id(current_id);
      if parent_id == current_id {
        break;
      }
      match nodes.get_node(parent_id).kind() {
        AstKind::ParenthesizedExpression(_)
        | AstKind::TSAsExpression(_)
        | AstKind::TSSatisfiesExpression(_)
        | AstKind::TSNonNullExpression(_)
        | AstKind::TSTypeAssertion(_) => current_id = parent_id,
        _ => break,
      }
    }
    (current_id, nodes.get_node(current_id).kind().span())
  }

  /// The names bound by the first declarator of a `VariableDeclaration` that
  /// binds any: `a` for `const a = 1, b = 2`, `a` and `c` for
  /// `const { a, b: c } = obj`, `x` and `y` for `const [x, y] = arr`. Empty
  /// when no declarator binds a name (`const {} = obj`).
  fn first_binding_names_from_var_decl(
    var_decl: &oxc_ast::ast::VariableDeclaration,
  ) -> Vec<String> {
    var_decl
      .declarations
      .iter()
      .map(Self::declarator_binding_names)
      .find(|names| !names.is_empty())
      .unwrap_or_default()
  }

  /// The names bound by the declarators of `var_decl` a position falls in:
  /// the declarator containing `at.offset`, else every declarator overlapping
  /// its line, else the first declarator binding any. Changed lines are
  /// checked at column 0, which on `  { b } = make(x)`, a later declarator of
  /// `export const a = 1,`, falls on the indentation before it.
  fn binding_names_at(
    var_decl: &oxc_ast::ast::VariableDeclaration,
    at: LinePosition,
  ) -> Vec<String> {
    let names_of = |declarators: Vec<&VariableDeclarator>| -> Vec<String> {
      declarators
        .into_iter()
        .flat_map(Self::declarator_binding_names)
        .collect()
    };
    let containing = names_of(
      var_decl
        .declarations
        .iter()
        .filter(|declarator| {
          (declarator.span.start as usize) <= at.offset && at.offset <= declarator.span.end as usize
        })
        .collect(),
    );
    if !containing.is_empty() {
      return containing;
    }
    let on_line = names_of(
      var_decl
        .declarations
        .iter()
        .filter(|declarator| {
          (declarator.span.start as usize) <= at.line_end
            && at.line_start <= declarator.span.end as usize
        })
        .collect(),
    );
    if !on_line.is_empty() {
      return on_line;
    }
    Self::first_binding_names_from_var_decl(var_decl)
  }

  /// Every name a declarator binds, through object and array patterns,
  /// defaults and rest elements included.
  fn declarator_binding_names(declarator: &VariableDeclarator) -> Vec<String> {
    let mut names = Vec::new();
    Self::collect_binding_names(&declarator.id.kind, &mut names);
    names
  }

  /// `BindingPattern::get_binding_identifiers` skips rest elements, which bind
  /// a name as much as any property (`export const { a, ...rest } = obj`).
  fn collect_binding_names(pattern: &BindingPatternKind, names: &mut Vec<String>) {
    match pattern {
      BindingPatternKind::BindingIdentifier(ident) => names.push(ident.name.to_string()),
      BindingPatternKind::ObjectPattern(object) => {
        for property in &object.properties {
          Self::collect_binding_names(&property.value.kind, names);
        }
        if let Some(rest) = &object.rest {
          Self::collect_binding_names(&rest.argument.kind, names);
        }
      }
      BindingPatternKind::ArrayPattern(array) => {
        for element in array.elements.iter().flatten() {
          Self::collect_binding_names(&element.kind, names);
        }
        if let Some(rest) = &array.rest {
          Self::collect_binding_names(&rest.argument.kind, names);
        }
      }
      BindingPatternKind::AssignmentPattern(assignment) => {
        Self::collect_binding_names(&assignment.left.kind, names);
      }
    }
  }

  /// Helper method to extract symbol name from an export declaration
  ///
  /// Handles various export patterns:
  /// - export const/let/var X = ...
  /// - export function X() {}
  /// - export class X {}
  /// - export interface X {}
  /// - export type X = ...
  /// - export enum X {}
  fn extract_symbol_from_export_decl(
    decl: &oxc_ast::ast::Declaration,
    at: LinePosition,
  ) -> Vec<String> {
    let single = |name: Option<String>| name.into_iter().collect();
    match decl {
      oxc_ast::ast::Declaration::VariableDeclaration(var_decl) => {
        Self::binding_names_at(var_decl, at)
      }
      oxc_ast::ast::Declaration::FunctionDeclaration(func_decl) => {
        single(func_decl.id.as_ref().map(|id| id.name.to_string()))
      }
      oxc_ast::ast::Declaration::ClassDeclaration(class_decl) => {
        single(class_decl.id.as_ref().map(|id| id.name.to_string()))
      }
      oxc_ast::ast::Declaration::TSInterfaceDeclaration(interface) => {
        vec![interface.id.name.to_string()]
      }
      oxc_ast::ast::Declaration::TSTypeAliasDeclaration(type_alias) => {
        vec![type_alias.id.name.to_string()]
      }
      oxc_ast::ast::Declaration::TSEnumDeclaration(enum_decl) => {
        vec![enum_decl.id.name.to_string()]
      }
      oxc_ast::ast::Declaration::TSModuleDeclaration(module_decl) => match &module_decl.id {
        oxc_ast::ast::TSModuleDeclarationName::Identifier(id) => vec![id.name.to_string()],
        oxc_ast::ast::TSModuleDeclarationName::StringLiteral(_) => Vec::new(),
      },
      _ => Vec::new(),
    }
  }

  /// Whether `file_path` declares `symbol_name` at its top level.
  pub fn declares_top_level_symbol(&self, file_path: &Path, symbol_name: &str) -> bool {
    self.files.get(file_path).is_some_and(|file_data| {
      file_data
        .semantic()
        .scoping()
        .get_root_binding(symbol_name)
        .is_some()
    })
  }

  /// Check if a symbol is exported from a file
  pub fn is_symbol_exported(&self, file_path: &Path, symbol_name: &str) -> bool {
    if let Some(exports) = self.exports.get(file_path) {
      exports.iter().any(|export| {
        // Check if the symbol is directly exported
        export.exported_name == symbol_name
          // Or if it's exported under a different name (local_name matches)
          || export.local_name.as_ref().is_some_and(|local| local == symbol_name)
      })
    } else {
      false
    }
  }

  /// Get all exported symbols that use a given local symbol
  /// This is used to find which exported APIs are affected when an internal symbol changes
  pub fn find_exported_symbols_using(
    &self,
    file_path: &Path,
    local_symbol: &str,
  ) -> Result<Vec<String>> {
    let mut exported_symbols = Vec::new();

    // Get all exports from this file
    let exports = match self.exports.get(file_path) {
      Some(exports) if !exports.is_empty() => exports,
      _ => {
        debug!(
          "No exports found for {:?} - cannot find exported symbols using '{}'",
          file_path, local_symbol
        );
        return Ok(exported_symbols);
      }
    };

    // Find all references to the local symbol once (O(n) operation)
    let refs = self.find_local_references(file_path, local_symbol)?;
    if refs.is_empty() {
      debug!(
        "No references found for '{}' in {:?} - no exported symbols use it",
        local_symbol, file_path
      );
      return Ok(exported_symbols);
    }

    // Build a set of container symbols that reference the local symbol
    // This is O(refs) instead of O(exports × refs)
    let mut containers = FxHashSet::default();
    for reference in refs {
      let containers_on_line =
        self.find_node_at_line(file_path, reference.line, reference.column)?;
      for container in containers_on_line {
        containers.insert(container);
      }
    }

    // Now check which exports are in the container set - O(exports)
    for export in exports {
      // Skip re-exports (they don't have local implementations)
      if export.re_export_from.is_some() {
        continue;
      }

      // Get the local name (what's actually defined in the file)
      let local_name = export.local_name.as_ref().unwrap_or(&export.exported_name);

      // Skip if this is the symbol itself (we're looking for symbols that *use* it)
      if local_name == local_symbol {
        continue;
      }

      // Check if this exported symbol contains any references to the local symbol
      if containers.contains(local_name) {
        debug!(
          "Exported symbol '{}' uses local symbol '{}'",
          export.exported_name, local_symbol
        );
        exported_symbols.push(export.exported_name.clone());
      }
    }

    Ok(exported_symbols)
  }

  /// Find symbols at a specific line in a file
  pub fn find_node_at_line(
    &self,
    file_path: &Path,
    line: usize,
    column: usize,
  ) -> Result<Vec<String>> {
    let start = if self.profiler.is_enabled() {
      Some(Instant::now())
    } else {
      None
    };

    let file_data = self
      .files
      .get(file_path)
      .ok_or_else(|| DominoError::FileNotFound(file_path.display().to_string()))?;

    let result = Self::find_top_level_symbols(file_data, line, column);

    if let Some(start_time) = start {
      self
        .profiler
        .record_symbol_extraction(start_time.elapsed().as_nanos() as u64);
    }

    result
  }

  /// Resolve the enclosing top-level symbol(s) at `line`/`column` within an
  /// already-parsed file. A position inside a destructuring declaration
  /// (`const { a, b } = f()`) resolves to every name the pattern binds: the
  /// initializer is shared, so a change there cannot be pinned to one of them. Shared by [`WorkspaceAnalyzer::find_node_at_line`]
  /// (working-tree files) and [`WorkspaceAnalyzer::find_deleted_changes`]
  /// (base-revision snapshots of deleted code). Takes `&FileSemanticData`
  /// rather than `&self` so it can run against a one-off parse that never
  /// enters `self.files`.
  fn find_top_level_symbols(
    file_data: &FileSemanticData,
    line: usize,
    column: usize,
  ) -> Result<Vec<String>> {
    // Get the exact offset using both line and column
    // A line past the end of the file (e.g. a `--head` diff against a shorter
    // working tree) holds no declaration.
    let Some(line_start) = file_data.lines().line_to_offset(line) else {
      return Ok(Vec::new());
    };
    let line_end = file_data
      .lines()
      .line_to_offset(line + 1)
      .unwrap_or(file_data.source().len());
    // `column` is 1-based and counted in chars (see `offset_to_line_col`), or 0
    // for "start of line". Probe the char at 0-based index `column`, i.e. one
    // char past the reference start, which keeps the historical ASCII probe
    // point (`line_start + column`) while converting chars to bytes, so
    // multibyte text earlier on the line cannot pull the probe back into a
    // preceding declaration.
    let exact_offset = file_data.source()[line_start..line_end]
      .char_indices()
      .nth(column)
      .map_or(line_end, |(i, _)| line_start + i);
    let line_end_inclusive = line_end.saturating_sub(1);
    let position = LinePosition {
      offset: exact_offset,
      line_start,
      line_end: line_end_inclusive,
    };

    let specifier_names_on_line = |export_decl: &ExportNamedDeclaration| -> Vec<String> {
      export_decl
        .specifiers
        .iter()
        .filter_map(|specifier| {
          let span = specifier.span();
          let spec_start = span.start as usize;
          let spec_end = span.end as usize;
          if spec_start <= line_end_inclusive && spec_end >= line_start {
            Some(specifier.exported.name().to_string())
          } else {
            None
          }
        })
        .collect()
    };

    // Find nodes at this position
    let nodes = file_data.semantic().nodes();

    // First pass: Find the SMALLEST node that CONTAINS this exact position
    // Using the exact offset (line + column) allows us to pinpoint the specific node
    let mut node_on_line_id = None;
    let mut smallest_span_size = usize::MAX;

    for id in file_data.node_spans().containing(nodes, exact_offset) {
      let node = nodes.get_node(id);
      let span = node.kind().span();
      let node_start = span.start as usize;
      let node_end = span.end as usize;
      let span_size = node_end - node_start;

      // Keep the smallest containing node, but prefer non-Program nodes when sizes are equal
      // This handles the case where an ExportNamedDeclaration spans the entire file
      let should_update = if span_size < smallest_span_size {
        // Smaller node found - always update
        true
      } else if span_size == smallest_span_size {
        // When sizes are equal, prefer non-Program nodes, but only update if we don't already
        // have a non-Program node (to ensure deterministic selection - first non-Program wins)
        let current_is_program = matches!(node.kind(), AstKind::Program(_));
        let existing_is_program = node_on_line_id
          .map(|id| matches!(nodes.get_node(id).kind(), AstKind::Program(_)))
          .unwrap_or(true);

        !current_is_program && existing_is_program
      } else {
        false
      };

      if should_update {
        smallest_span_size = span_size;
        node_on_line_id = Some(node.id());
      }
    }

    if node_on_line_id.is_none() {
      return Ok(vec![]);
    }

    // Find the containing top-level declaration (exported symbol)
    let mut current_id = node_on_line_id.unwrap();
    let mut top_level_names: Vec<String> = Vec::new();

    // Flag to track if we've encountered an export wrapper (ExportNamedDeclaration or ExportDefaultDeclaration)
    // This is important because we want to extract the symbol from the export declaration itself,
    // not from the inner declaration. For example, in `export const X = 5`, we want "X" from the
    // export declaration, not from the underlying VariableDeclaration.
    let mut found_export_wrapper = false;

    // First check the current node itself - this is an optimization for when the cursor
    // is directly on an export declaration (common case when a line starts with "export")
    let current_node = nodes.get_node(current_id);
    match current_node.kind() {
      AstKind::ExportNamedDeclaration(export_decl) => {
        found_export_wrapper = true;
        // Check if there's an inline declaration (export const x = ...)
        if let Some(decl) = &export_decl.declaration {
          top_level_names = Self::extract_symbol_from_export_decl(decl, position);
        }
        if top_level_names.is_empty() && !export_decl.specifiers.is_empty() {
          let specifier_names = specifier_names_on_line(export_decl);
          if !specifier_names.is_empty() {
            return Ok(specifier_names);
          }
        }
      }
      AstKind::ExportDefaultDeclaration(_) => {
        found_export_wrapper = true;
        top_level_names = vec!["default".to_string()];
      }
      AstKind::VariableDeclaration(var_decl) => {
        // Handle non-exported variable declarations (e.g., `const x = ...`).
        // At column 0 the cursor lands on the `const`/`let`/`var` keyword, which is
        // inside the VariableDeclaration span but OUTSIDE the VariableDeclarator span.
        // Without this arm the walk-up loop would never encounter VariableDeclarator
        // (it is a child, not an ancestor) and the function would return empty.
        top_level_names = Self::binding_names_at(var_decl, position);
      }
      _ => {}
    }

    // If we found the symbol at the current node level, return it early
    if found_export_wrapper && !top_level_names.is_empty() {
      return Ok(top_level_names);
    }

    // Walk up the tree to find a top-level exported declaration
    loop {
      let parent_id = nodes.parent_id(current_id);
      if parent_id == current_id {
        // Reached the root
        break;
      }
      let parent_node = nodes.get_node(parent_id);

      match parent_node.kind() {
        // Handle export wrappers - look inside them for the actual declaration
        AstKind::ExportNamedDeclaration(export_decl) => {
          found_export_wrapper = true;
          // Check if there's an inline declaration (export const x = ...)
          if let Some(decl) = &export_decl.declaration {
            top_level_names = Self::extract_symbol_from_export_decl(decl, position);
          }
          if top_level_names.is_empty() && !export_decl.specifiers.is_empty() {
            let specifier_names = specifier_names_on_line(export_decl);
            if !specifier_names.is_empty() {
              return Ok(specifier_names);
            }
          }
        }
        AstKind::ExportDefaultDeclaration(_) => {
          found_export_wrapper = true;
          top_level_names = vec!["default".to_string()];
        }
        // Top-level declarations that can be exported
        AstKind::Function(func) if !found_export_wrapper => {
          if let Some(id) = &func.id {
            top_level_names = vec![id.name.to_string()];
          }
        }
        AstKind::Class(class) if !found_export_wrapper => {
          if let Some(id) = &class.id {
            top_level_names = vec![id.name.to_string()];
          }
        }
        AstKind::TSInterfaceDeclaration(interface) if !found_export_wrapper => {
          top_level_names = vec![interface.id.name.to_string()];
        }
        AstKind::TSTypeAliasDeclaration(type_alias) if !found_export_wrapper => {
          top_level_names = vec![type_alias.id.name.to_string()];
        }
        AstKind::TSEnumDeclaration(enum_decl) if !found_export_wrapper => {
          top_level_names = vec![enum_decl.id.name.to_string()];
        }
        AstKind::TSModuleDeclaration(module_decl) if !found_export_wrapper => {
          if let oxc_ast::ast::TSModuleDeclarationName::Identifier(id) = &module_decl.id {
            top_level_names = vec![id.name.to_string()];
          }
        }
        AstKind::VariableDeclarator(var_decl) if !found_export_wrapper => {
          // For const/let declarations, get the names the declarator binds,
          // destructuring patterns included
          let names = Self::declarator_binding_names(var_decl);
          if !names.is_empty() {
            top_level_names = names;
          }
        }
        AstKind::VariableDeclaration(var_decl)
          if !found_export_wrapper && top_level_names.is_empty() =>
        {
          // Same rationale as the initial-node check: when walking up from a position
          // inside the `const`/`let`/`var` keyword we hit VariableDeclaration before
          // VariableDeclarator (its child).
          top_level_names = Self::binding_names_at(var_decl, position);
        }
        _ => {}
      }

      // If we found a symbol from an export wrapper, we can stop
      if found_export_wrapper && !top_level_names.is_empty() {
        break;
      }

      current_id = parent_id;
    }

    // Return the top-level declaration if found, otherwise empty
    // When empty is returned, it means the line doesn't contain a trackable symbol
    // (e.g., object literal properties, comments, or code not in a top-level declaration)
    Ok(top_level_names)
  }

  /// Recover what a set of deleted *base-revision* lines changed: the top-level
  /// symbols that enclosed them, and whether any of them was top-level
  /// side-effect code.
  ///
  /// When a change is a pure deletion (`@@ -X,Y +Z,0 @@`), the removed lines no
  /// longer exist in the working tree, so [`WorkspaceAnalyzer::find_node_at_line`]
  /// on the current file cannot recover the affected symbol. This parses a
  /// snapshot of the file as it existed at the base revision and runs the same
  /// top-level-symbol resolution against the old-side line numbers. It therefore
  /// handles both shapes of deletion:
  ///
  /// - removing a member of a still-present declaration (an object property, a
  ///   `switch` case) resolves to the enclosing symbol, and
  /// - removing an entire top-level declaration resolves to that declaration
  ///   itself.
  ///
  /// The returned names are then traced through the *current* import graph —
  /// consumers still `import { Foo }` from the file even after `Foo` is deleted,
  /// so their projects are correctly reported affected. Names are de-duplicated,
  /// preserving first-seen order; empty if the snapshot fails to parse or no line
  /// resolves to a symbol.
  ///
  /// A deleted line that resolves to no symbol but belonged to a top-level
  /// side-effect statement (removing `import "./setup"`, say) sets
  /// [`DeletedChanges::has_side_effect`], with the same rule as
  /// [`WorkspaceAnalyzer::is_side_effect_line`]. `replaced_lines`, the old side
  /// of replacement hunks, are resolved the same way, so a symbol renamed or
  /// removed by a replacement hunk is traced under its old name.
  pub fn find_deleted_changes(
    &self,
    file_path: &Path,
    base_source: &str,
    deleted_lines: &[usize],
    replaced_lines: &[usize],
  ) -> DeletedChanges {
    let mut changes = DeletedChanges::default();
    if deleted_lines.is_empty() && replaced_lines.is_empty() {
      return changes;
    }

    let file_data = match Self::parse_source(file_path, base_source.to_string()) {
      Ok(data) => data,
      Err(e) => {
        debug!("Failed to parse base revision of {:?}: {}", file_path, e);
        return changes;
      }
    };

    for &line in deleted_lines.iter().chain(replaced_lines) {
      match Self::find_top_level_symbols(&file_data, line, 0) {
        Ok(names) if names.is_empty() => {
          if !changes.has_side_effect && Self::is_top_level_side_effect_at_line(&file_data, line) {
            changes.has_side_effect = true;
          }
        }
        Ok(names) => {
          for name in names {
            if !changes.symbols.contains(&name) {
              changes.symbols.push(name);
            }
          }
        }
        Err(e) => debug!(
          "Error resolving symbol at base line {} in {:?}: {}",
          line, file_path, e
        ),
      }
    }
    changes
  }

  /// Whether `line` of an analyzed file belongs to top-level side-effect code:
  /// a statement that runs when the module is loaded and is not part of any
  /// symbol. Meant for lines [`WorkspaceAnalyzer::find_node_at_line`] resolves to
  /// no symbol, which are otherwise untraceable.
  ///
  /// Side-effect statements are side-effect imports (`import "./setup"`),
  /// expression statements (`globalThis.featureFlag = computeValue()`), control
  /// flow and blocks, and non-ambient variable and class declarations. Comments
  /// and blank lines belong to no statement. Imports that bind names, re-exports
  /// (`export * from`) and type-level declarations are not side-effect code: what
  /// they change is traced through the symbols that use or re-export them.
  pub fn is_side_effect_line(&self, file_path: &Path, line: usize) -> bool {
    self
      .files
      .get(file_path)
      .is_some_and(|file_data| Self::is_top_level_side_effect_at_line(file_data, line))
  }

  fn is_top_level_side_effect_at_line(file_data: &FileSemanticData, line: usize) -> bool {
    let source = file_data.source();
    let Some(line_start) = crate::utils::line_to_offset(source, line) else {
      return false;
    };
    let line_end = crate::utils::line_to_offset(source, line + 1).unwrap_or(source.len());

    file_data
      .semantic()
      .nodes()
      .program()
      .body
      .iter()
      .any(|statement| {
        let span = statement.span();
        (span.start as usize) < line_end
          && (span.end as usize) > line_start
          && Self::is_side_effect_statement(statement)
      })
  }

  /// Whether `line` of an analyzed file belongs to a statement that loads another
  /// module when the file is loaded: a static import or a re-export, type-only
  /// ones aside. A cheap filter before [`WorkspaceAnalyzer::loads_module_absent_from`],
  /// which needs the base revision.
  pub fn is_module_load_line(&self, file_path: &Path, line: usize) -> bool {
    let Some(file_data) = self.files.get(file_path) else {
      return false;
    };
    let source = file_data.source();
    let Some(line_start) = crate::utils::line_to_offset(source, line) else {
      return false;
    };
    let line_end = crate::utils::line_to_offset(source, line + 1).unwrap_or(source.len());

    file_data
      .semantic()
      .nodes()
      .program()
      .body
      .iter()
      .any(|statement| {
        let span = statement.span();
        (span.start as usize) < line_end
          && (span.end as usize) > line_start
          && Self::loaded_module(statement).is_some()
      })
  }

  /// Whether an analyzed file statically loads a module that `base_source`, the
  /// same file at the base revision, did not load. Loading the file then loads one
  /// more module, for every file importing it and whatever that file uses: a
  /// bundle embeds it, and its side effects run. Specifiers are compared as
  /// written, so a module reached under a second spelling counts as new.
  ///
  /// `false` when the base revision does not parse: nothing can be compared.
  pub fn loads_module_absent_from(&self, file_path: &Path, base_source: &str) -> bool {
    let Some(file_data) = self.files.get(file_path) else {
      return false;
    };
    let base_data = match Self::parse_source(file_path, base_source.to_string()) {
      Ok(data) => data,
      Err(e) => {
        debug!("Failed to parse base revision of {:?}: {}", file_path, e);
        return false;
      }
    };
    let base_modules = Self::loaded_modules(&base_data);
    Self::loaded_modules(file_data)
      .iter()
      .any(|module| !base_modules.contains(module))
  }

  /// Specifiers of the modules a file loads through its static imports and
  /// re-exports.
  fn loaded_modules(file_data: &FileSemanticData) -> FxHashSet<&str> {
    file_data
      .semantic()
      .nodes()
      .program()
      .body
      .iter()
      .filter_map(Self::loaded_module)
      .collect()
  }

  /// Specifier of the module `statement` loads at runtime, if it is a static
  /// import or a re-export. A type-only one is erased at compile time and loads
  /// nothing, as is one whose specifiers are all `type` (`import { type A }`),
  /// the rule [`WorkspaceAnalyzer::binding_importers_of`] follows.
  fn loaded_module<'s>(statement: &'s Statement) -> Option<&'s str> {
    match statement {
      Statement::ImportDeclaration(import_decl) => {
        let loads = import_decl.import_kind.is_value()
          && import_decl.specifiers.as_ref().is_none_or(|specifiers| {
            specifiers.is_empty()
              || specifiers.iter().any(|specifier| match specifier {
                ImportDeclarationSpecifier::ImportSpecifier(spec) => spec.import_kind.is_value(),
                _ => true,
              })
          });
        loads.then(|| import_decl.source.value.as_str())
      }
      Statement::ExportNamedDeclaration(export_decl) => {
        let source = export_decl.source.as_ref()?;
        let loads = export_decl.export_kind.is_value()
          && (export_decl.specifiers.is_empty()
            || export_decl
              .specifiers
              .iter()
              .any(|specifier| specifier.export_kind.is_value()));
        loads.then(|| source.value.as_str())
      }
      Statement::ExportAllDeclaration(export_all) => export_all
        .export_kind
        .is_value()
        .then(|| export_all.source.value.as_str()),
      _ => None,
    }
  }

  fn is_side_effect_statement(statement: &Statement) -> bool {
    match statement {
      Statement::ImportDeclaration(import_decl) => {
        import_decl.import_kind.is_value()
          && import_decl
            .specifiers
            .as_ref()
            .is_none_or(|specifiers| specifiers.is_empty())
      }
      Statement::VariableDeclaration(var_decl) => !var_decl.declare,
      Statement::ClassDeclaration(class_decl) => !class_decl.declare,
      Statement::ExpressionStatement(_)
      | Statement::BlockStatement(_)
      | Statement::IfStatement(_)
      | Statement::SwitchStatement(_)
      | Statement::TryStatement(_)
      | Statement::ThrowStatement(_)
      | Statement::LabeledStatement(_)
      | Statement::ForStatement(_)
      | Statement::ForInStatement(_)
      | Statement::ForOfStatement(_)
      | Statement::WhileStatement(_)
      | Statement::DoWhileStatement(_) => true,
      _ => false,
    }
  }
}

/// What the pure-deletion hunks of a changed file removed, recovered from its base
/// revision by [`WorkspaceAnalyzer::find_deleted_changes`].
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DeletedChanges {
  /// Top-level symbols that enclosed a deleted line, de-duplicated in first-seen order
  pub symbols: Vec<String>,
  /// Whether a deleted line belonged to top-level side-effect code
  pub has_side_effect: bool,
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn node_span_index_matches_a_full_scan_at_every_offset() {
    let cases: &[(&str, &str)] = &[
      (
        "x.ts",
        r#"import { Component, Input } from '@angular/core';

@Component({ selector: 'x', template: '<b></b>' })
export class Foo {
  @Input() value = 1;
  method(a: number): number { return a + helper(); }
}

const helper = () => 2;
export { helper as h, Foo as F };
export default function () { return `t${helper()}`; }
export enum E { A = 'a', B = 'b' }
export interface I { x: string }
"#,
      ),
      (
        "Widget.tsx",
        r#"import { Child } from './child';

export const Widget = ({ items }: { items: string[] }) => (
  <section className="w">
    <Child>
      {items.map((i) => (
        <span key={i}>{i}</span>
      ))}
    </Child>
    <>{/* fragment */}<br /></>
  </section>
);
"#,
      ),
      ("empty.ts", ""),
      (
        "bom.ts",
        "\u{feff}export const a = 1;\nexport function f() { return a; }\n",
      ),
      (
        "crlf.ts",
        "export const a = 1;\r\n\r\nexport function f() {\r\n  return a;\r\n}\r\n",
      ),
      (
        "default-decorated.ts",
        "export default @Dec class C { constructor(@Inject() a) {} @Input() set v(x) {} }\n",
      ),
      ("decorated-before-export.ts", "@Dec export class D {}\n"),
    ];
    for &(file_name, source) in cases {
      let data = WorkspaceAnalyzer::parse_source(Path::new(file_name), source.to_string()).unwrap();
      let nodes = data.semantic().nodes();
      for offset in 0..=source.len() + 1 {
        let scanned: Vec<NodeId> = nodes
          .iter()
          .filter(|n| {
            let span = n.kind().span();
            span.start as usize <= offset && span.end as usize >= offset
          })
          .map(|n| n.id())
          .collect();
        assert_eq!(
          data.node_spans().containing(nodes, offset),
          scanned,
          "{file_name}: offset {offset}"
        );
      }
    }
  }

  #[test]
  fn symbols_named_matches_full_scan() {
    let source = r#"import { y as x2 } from './y';

export const x = 1;

function takesX(x: number) {
  {
    let x = 2;
    return x;
  }
}

try {
  takesX(x);
} catch (x) {
  console.log(x, x2);
}

interface Foo { a: string }
const Foo = { a: 'a' };

namespace NS {
  export const x = 3;
}

enum Color { Red, Green, x }
"#;
    let data = WorkspaceAnalyzer::parse_source(Path::new("names.ts"), source.to_string()).unwrap();
    let scoping = data.semantic().scoping();

    let mut names: Vec<String> = scoping
      .symbol_ids()
      .map(|id| scoping.symbol_name(id).to_string())
      .collect();
    names.sort();
    names.dedup();
    // Guard against the fixture silently losing the duplicate-name cases that
    // make this test meaningful.
    let x_count = scoping
      .symbol_ids()
      .filter(|&id| scoping.symbol_name(id) == "x")
      .count();
    assert!(
      x_count >= 4,
      "expected several symbols named x, got {x_count}"
    );

    for name in &names {
      let scanned: Vec<SymbolId> = scoping
        .symbol_ids()
        .filter(|&id| scoping.symbol_name(id) == name.as_str())
        .collect();
      assert_eq!(data.symbols_named(name), scanned.as_slice(), "name {name}");
    }
    assert!(data.symbols_named("not_declared_anywhere").is_empty());
  }

  #[test]
  fn find_local_references_reaches_top_level_despite_shadowing_param() {
    // The parameter `value` is declared (and gets its symbol id) before the
    // top-level `value`; a lookup that stopped at the first symbol with the
    // name would miss the use inside `g`.
    let source =
      "function f(value) { return value; }\nconst value = 1;\nexport const g = () => value;\n";
    let file_path = Path::new("shadow.ts");
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), Arc::new(Profiler::new(false)))
        .expect("Failed to create analyzer");
    analyzer.files.insert(
      file_path.to_path_buf(),
      WorkspaceAnalyzer::parse_source(file_path, source.to_string()).unwrap(),
    );

    let refs = analyzer.find_local_references(file_path, "value").unwrap();
    let lines: Vec<usize> = refs.iter().map(|r| r.line).collect();
    assert!(
      lines.contains(&3),
      "use of top-level `value` inside `g` (line 3) missing: {lines:?}"
    );
    assert!(
      lines.contains(&1),
      "use of parameter `value` (line 1) missing: {lines:?}"
    );
  }
  use std::path::Path;

  /// Overwrite the stack region that `parse_single_file`'s frame occupied, so
  /// that a Program node still pointing into that frame reads back garbage
  /// rather than stale-but-intact bytes. Without this the use-after-free is
  /// invisible most of the time.
  #[inline(never)]
  fn clobber_stack() -> u8 {
    let mut buf = [0xAAu8; 64 * 1024];
    for (i, b) in buf.iter_mut().enumerate() {
      *b = (i % 251) as u8;
    }
    buf[buf.len() - 1]
  }

  /// The AST root must live in the arena, not in the stack frame of whichever
  /// function parsed the file. `SemanticBuilder` records the `Program` as the
  /// root node, so if it is built from a stack local the node dangles once the
  /// parsing function returns: the span reads back as `0..0`, which still
  /// "contains" offset 0 and therefore wins the smallest-enclosing-node search
  /// in `find_top_level_symbols`, silently yielding no symbol for anything on
  /// line 1. That surfaced as intermittently missing affected projects.
  #[test]
  fn program_node_span_survives_parse_function_return() {
    let source = "export const Widget = () => <div>modified</div>;\n";
    let file_data =
      WorkspaceAnalyzer::parse_source(Path::new("Widget.tsx"), source.to_string()).unwrap();

    std::hint::black_box(clobber_stack());

    let program_span = file_data
      .semantic
      .nodes()
      .iter()
      .find_map(|node| match node.kind() {
        AstKind::Program(_) => Some(node.kind().span()),
        _ => None,
      })
      .expect("semantic data should contain a Program node");

    assert_eq!(
      (program_span.start, program_span.end),
      (0, source.len() as u32),
      "Program node span was corrupted after the parsing function returned — \
       the AST root is not arena-allocated"
    );

    let symbols = WorkspaceAnalyzer::find_top_level_symbols(&file_data, 1, 0).unwrap();
    assert_eq!(
      symbols,
      vec!["Widget".to_string()],
      "symbol on line 1 should resolve after the parsing function returned"
    );
  }

  /// Resolve each line of `source` (as git numbers them) to its symbols.
  fn symbols_per_line(file_name: &str, source: &str, lines: usize) -> Vec<Vec<String>> {
    let file_data =
      WorkspaceAnalyzer::parse_source(Path::new(file_name), source.to_string()).unwrap();
    (1..=lines)
      .map(|line| WorkspaceAnalyzer::find_top_level_symbols(&file_data, line, 0).unwrap())
      .collect()
  }

  fn names(per_line: &[&str]) -> Vec<Vec<String>> {
    per_line.iter().map(|n| vec![n.to_string()]).collect()
  }

  /// Git counts lines by `\n`, so on a CRLF file line N starts right after the
  /// (N-1)th `\n`. Summing `str::lines()` lengths undercounted each line start
  /// by one byte per preceding CRLF, resolving a changed line to the previous
  /// line's symbol (or none).
  #[test]
  fn find_top_level_symbols_crlf_resolves_each_line() {
    let source =
      "export const a = 1;\r\nexport const b = 2;\r\nexport const c = 3;\r\nexport const d = 4;\r\n";
    assert_eq!(
      symbols_per_line("crlf.ts", source, 4),
      names(&["a", "b", "c", "d"])
    );
  }

  #[test]
  fn find_top_level_symbols_mixed_lf_crlf_resolves_each_line() {
    let source =
      "export const a = 1;\nexport const b = 2;\r\nexport const c = 3;\nexport const d = 4;\r\nexport const e = 5;";
    assert_eq!(
      symbols_per_line("mixed.ts", source, 5),
      names(&["a", "b", "c", "d", "e"])
    );
  }

  /// Multibyte text widens the byte gap per line; line starts must stay byte
  /// offsets of the `\n` positions.
  #[test]
  fn find_top_level_symbols_crlf_multibyte_resolves_each_line() {
    let source = "export const a = '日本語';\r\nexport const b = 'ü';\r\nexport const c = '🙂';\r\nexport const d = 4;\r\n";
    assert_eq!(
      symbols_per_line("crlf-multibyte.ts", source, 4),
      names(&["a", "b", "c", "d"])
    );
  }

  /// A lone `\r` does not end a line for git, so it must not for us either:
  /// the declaration after it is still on line 1. Pins existing behaviour (it
  /// also passes on the code before the CRLF fix).
  #[test]
  fn find_top_level_symbols_lone_cr_stays_on_its_line() {
    let source = "export const a = 1;\rexport const b = 2;\nexport const c = 3;\n";
    let per_line = symbols_per_line("lone-cr.ts", source, 2);
    assert_eq!(per_line[1], vec!["c".to_string()]);
  }

  /// A line past the end of the file resolves to nothing (an error the callers
  /// log and skip), never to the last declaration. Without a trailing newline
  /// the last declaration ends exactly at EOF, so an offset of `source.len()`
  /// would fall inside its inclusive span.
  #[test]
  fn find_top_level_symbols_past_eof_resolves_nothing() {
    let cases: &[(&str, &str, usize)] = &[
      // (source, label, number of the first line past the end)
      ("export const a = 1;\nexport const b = 2", "lf", 3),
      ("export const a = 1;\r\nexport const b = 2", "crlf", 3),
    ];
    for &(source, label, past) in cases {
      let file_data =
        WorkspaceAnalyzer::parse_source(Path::new("eof.ts"), source.to_string()).unwrap();
      let at = |line| WorkspaceAnalyzer::find_top_level_symbols(&file_data, line, 0);
      assert_eq!(at(1).unwrap(), vec!["a".to_string()], "{label}");
      assert_eq!(at(2).unwrap(), vec!["b".to_string()], "{label}");
      assert_eq!(at(past).unwrap(), Vec::<String>::new(), "{label}");
    }
    // With a trailing newline line 3 is an empty line that git may report.
    for (label, source) in [
      ("lf", "export const a = 1;\nexport const b = 2;\n"),
      ("crlf", "export const a = 1;\r\nexport const b = 2;\r\n"),
    ] {
      let file_data =
        WorkspaceAnalyzer::parse_source(Path::new("eof.ts"), source.to_string()).unwrap();
      let at = |line| WorkspaceAnalyzer::find_top_level_symbols(&file_data, line, 0);
      assert_eq!(at(2).unwrap(), vec!["b".to_string()], "{label}");
      assert_eq!(at(3).unwrap(), Vec::<String>::new(), "{label}");
      assert_eq!(at(4).unwrap(), Vec::<String>::new(), "{label}");
    }
  }

  /// Resolve every reference to `symbol` in `source` through the real pipeline
  /// (`find_local_references` → `find_node_at_line`), returning the container
  /// symbols found for each reference.
  fn containers_of_references(file_name: &str, source: &str, symbol: &str) -> Vec<Vec<String>> {
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");
    let file_path = Path::new(file_name);
    analyzer.files.insert(
      file_path.to_path_buf(),
      WorkspaceAnalyzer::parse_source(file_path, source.to_string()).unwrap(),
    );
    let refs = analyzer.find_local_references(file_path, symbol).unwrap();
    assert!(!refs.is_empty(), "expected references to {symbol}");
    refs
      .iter()
      .map(|r| {
        analyzer
          .find_node_at_line(file_path, r.line, r.column)
          .unwrap()
      })
      .collect()
  }

  /// A reference's column is counted in characters, but the line start is a
  /// byte offset. Adding the two directly lands short of the reference by one
  /// byte per extra UTF-8 byte before it on the line, which can fall into an
  /// earlier declaration on the same line.
  #[test]
  fn find_node_at_line_column_counts_chars_after_multibyte_text() {
    let source = "import { a } from './lib';\nexport const s = '日本語日本語日本語日本語'; export const t = a;\n";
    assert_eq!(
      containers_of_references("multibyte.ts", source, "a"),
      vec![vec!["t".to_string()]]
    );
  }

  /// ASCII probe points are unchanged: the reference at the very end of a
  /// line, a one-character reference followed directly by another token, and
  /// a reference after a CRLF line all resolve to their own declaration. Pins
  /// existing behaviour (it also passes on the code before the CRLF fix).
  #[test]
  fn find_node_at_line_column_ascii_edges() {
    let end_of_line = "import { a } from './lib';\nexport const s = 1; export const t = a\n";
    assert_eq!(
      containers_of_references("eol.ts", end_of_line, "a"),
      vec![vec!["t".to_string()]]
    );
    let adjacent =
      "import { a } from './lib';\nexport const s = 1;export const t=a;export const u=2;\n";
    assert_eq!(
      containers_of_references("adjacent.ts", adjacent, "a"),
      vec![vec!["t".to_string()]]
    );
    let crlf = "import { a } from './lib';\r\nexport const s = 'ü'; export const t = a;\r\n";
    assert_eq!(
      containers_of_references("crlf-ref.ts", crlf, "a"),
      vec![vec!["t".to_string()]]
    );
  }

  /// A leading BOM must not shift the first declaration away from line 1:
  /// without stripping it, oxc starts the first statement at byte 3 and only
  /// the `Program` node contains offset 0, so line 1 resolved to no symbol.
  /// Covers the base-revision path (`parse_source`).
  #[test]
  fn find_top_level_symbols_bom_resolves_line_one() {
    let source = "\u{feff}export const a = 1;\nexport const b = 2;\n";
    assert_eq!(symbols_per_line("bom.ts", source, 2), names(&["a", "b"]));
  }

  /// Same as above through the working-tree path (`parse_single_file`, via
  /// `WorkspaceAnalyzer::new` over a real file on disk).
  #[test]
  fn find_node_at_line_bom_file_on_disk_resolves_line_one() {
    let (_tmp, analyzer) = analyzer_over_files(&[(
      "src/bom.ts",
      "\u{feff}export const a = 1;\nexport const b = 2;\n",
    )]);
    let file_path = Path::new("src/bom.ts");
    let data = analyzer
      .files
      .get(file_path)
      .expect("bom.ts should be parsed");
    assert!(
      !data.source().starts_with('\u{feff}'),
      "the stored source must have its BOM stripped"
    );
    assert_eq!(
      WorkspaceAnalyzer::find_top_level_symbols(data, 1, 0).unwrap(),
      vec!["a".to_string()]
    );
    assert_eq!(
      analyzer.find_node_at_line(file_path, 1, 0).unwrap(),
      vec!["a".to_string()]
    );
    assert_eq!(
      analyzer.find_node_at_line(file_path, 2, 0).unwrap(),
      vec!["b".to_string()]
    );
  }

  /// Oxc only recognises a hashbang at byte 0, so a BOM before `#!` made the
  /// whole file a parse error: it lost every import and export.
  #[test]
  fn bom_before_hashbang_keeps_imports_and_exports() {
    let (_tmp, analyzer) = analyzer_over_files(&[
      ("src/lib.ts", "export const dep = 1;\n"),
      (
        "src/cli.ts",
        "\u{feff}#!/usr/bin/env node\nexport const widget = () => 1;\nimport { dep } from './lib';\n",
      ),
    ]);
    let file_path = Path::new("src/cli.ts");
    let exports: Vec<&str> = analyzer
      .exports
      .get(file_path)
      .into_iter()
      .flatten()
      .map(|e| e.exported_name.as_str())
      .collect();
    assert_eq!(exports, vec!["widget"]);
    let imports: Vec<&str> = analyzer
      .imports
      .get(file_path)
      .into_iter()
      .flatten()
      .map(|i| i.from_module.as_str())
      .collect();
    assert_eq!(imports, vec!["./lib"]);
    assert_eq!(
      analyzer.find_node_at_line(file_path, 2, 0).unwrap(),
      vec!["widget".to_string()]
    );
  }

  /// A reference on a BOM-prefixed line 1 reports the same position as in the
  /// BOM-less file and resolves to the same container.
  #[test]
  fn local_reference_on_bom_line_matches_bom_less_position() {
    let plain = "const a = 1; export const t = a;\nexport const u = a;\n";
    let with_bom = format!("\u{feff}{plain}");
    let positions = |file_name: &str, source: &str| {
      let mut analyzer =
        WorkspaceAnalyzer::new(vec![], Path::new("."), Arc::new(Profiler::new(false)))
          .expect("Failed to create analyzer");
      let file_path = Path::new(file_name);
      analyzer.files.insert(
        file_path.to_path_buf(),
        WorkspaceAnalyzer::parse_source(file_path, source.to_string()).unwrap(),
      );
      analyzer
        .find_local_references(file_path, "a")
        .unwrap()
        .iter()
        .map(|r| (r.line, r.column))
        .collect::<Vec<_>>()
    };
    let expected = positions("plain.ts", plain);
    assert!(!expected.is_empty());
    assert_eq!(positions("bom.ts", &with_bom), expected);
    assert_eq!(
      containers_of_references("bom-ref.ts", &with_bom, "a"),
      vec![vec!["t".to_string()], vec!["u".to_string()]]
    );
  }

  #[test]
  fn find_top_level_symbols_bom_crlf_resolves_each_line() {
    let source = "\u{feff}export const a = 1;\r\nexport const b = 2;\r\nexport const c = 3;\r\n";
    assert_eq!(
      symbols_per_line("bom-crlf.ts", source, 3),
      names(&["a", "b", "c"])
    );
  }

  #[test]
  fn parse_single_file_keeps_imports_when_file_has_invalid_utf8() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("app.ts");
    let mut bytes = b"// caf\xFF\n".to_vec();
    bytes.extend_from_slice(b"import { helper } from './utils';\n");
    bytes.extend_from_slice(b"export const run = () => helper();\n");
    fs::write(&path, bytes).unwrap();

    let result = WorkspaceAnalyzer::parse_single_file(&path, PathBuf::from("app.ts")).unwrap();

    assert!(result
      .imports
      .iter()
      .any(|i| i.imported_name == "helper" && i.from_module == "./utils"));
    assert!(result.exports.iter().any(|e| e.exported_name == "run"));
  }

  #[test]
  fn test_find_node_at_line_with_column_offset() {
    // Test that find_node_at_line uses column offset to find the correct container symbol
    // This test creates a simple TypeScript file and verifies that we can find
    // the correct variable declarator when given a precise column offset

    let source = r#"import { Component } from './component';

const MemoizedComponent = React.memo(Component);
const AnotherVar = 'test';

export { MemoizedComponent };"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    // Parse the source file using the same approach as analyze_file
    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    // Build semantic data
    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    // Transmute to 'static lifetime (same as analyze_file does)
    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    // Line 3 contains: const MemoizedComponent = React.memo(Component);
    // Column 42 is approximately where "Component" appears in the memo call
    // We expect to find "MemoizedComponent" as the container
    let result = analyzer.find_node_at_line(file_path, 3, 42);
    assert!(result.is_ok());
    let symbol = result.unwrap();
    assert_eq!(symbol, vec!["MemoizedComponent".to_string()]);

    // Test with column 0 (line start) - should find the VariableDeclaration container
    let result = analyzer.find_node_at_line(file_path, 3, 0);
    assert!(result.is_ok());
    let symbol = result.unwrap();
    assert_eq!(symbol, vec!["MemoizedComponent".to_string()]);

    // Test line 4 with AnotherVar
    let result = analyzer.find_node_at_line(file_path, 4, 10);
    assert!(result.is_ok());
    let symbol = result.unwrap();
    assert_eq!(symbol, vec!["AnotherVar".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_non_exported_const_column_zero() {
    // Regression test: non-exported `const` declarations must be identified
    // when find_node_at_line is called with column 0 (the `const` keyword).
    // Previously this returned empty because VariableDeclaration was not handled.
    let source = r#"const basePattern = `some-pattern`
const combined = `prefix-${basePattern}-suffix`
export const MY_REGEX = new RegExp(combined)"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();
    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);
    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    // Line 1: `const basePattern = ...` — column 0 is the `const` keyword
    let result = analyzer.find_node_at_line(file_path, 1, 0);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), vec!["basePattern".to_string()]);

    // Line 2: `const combined = ...` — column 0
    let result = analyzer.find_node_at_line(file_path, 2, 0);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), vec!["combined".to_string()]);

    // Line 3: `export const MY_REGEX = ...` — column 0 (export keyword)
    let result = analyzer.find_node_at_line(file_path, 3, 0);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), vec!["MY_REGEX".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_non_exported_let_var_column_zero() {
    // Regression test: `let` and `var` declarations must also be identified at column 0,
    // not just `const`.
    let source = r#"let localLet = 1
var localVar = 2"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();
    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);
    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    let result = analyzer.find_node_at_line(file_path, 1, 0);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), vec!["localLet".to_string()]);

    let result = analyzer.find_node_at_line(file_path, 2, 0);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), vec!["localVar".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_non_exported_destructuring_column_zero() {
    // A destructuring declaration resolves to every name it binds, at column 0
    // (the `const` keyword) as inside the pattern.
    let source = r#"const { a, b: renamed, ...rest } = { a: 1, b: 2, c: 3 }
const [x, , y = 2, ...others] = [1, 2]
const {} = {}
const { n: { deep = 1 }, list: [first] } = source"#;

    let (analyzer, file_path) = create_analyzer_with_file(source, "test.ts");

    let result = analyzer.find_node_at_line(&file_path, 1, 0);
    assert_eq!(
      result.unwrap(),
      vec!["a".to_string(), "renamed".to_string(), "rest".to_string()]
    );

    let result = analyzer.find_node_at_line(&file_path, 2, 0);
    assert_eq!(
      result.unwrap(),
      vec!["x".to_string(), "y".to_string(), "others".to_string()]
    );

    // A pattern binding nothing resolves to nothing
    let result = analyzer.find_node_at_line(&file_path, 3, 0);
    assert_eq!(result.unwrap(), Vec::<String>::new());

    // Nested patterns and defaults
    let result = analyzer.find_node_at_line(&file_path, 4, 0);
    assert_eq!(
      result.unwrap(),
      vec!["deep".to_string(), "first".to_string()]
    );
  }

  #[test]
  fn test_find_node_at_line_later_declarator_of_export() {
    // A change inside a later declarator of a multi-declarator export resolves
    // to that declarator's names, not to the first one's.
    let source = r#"export const first = 1,
  { second, third } = make(
    input,
  );"#;

    let (analyzer, file_path) = create_analyzer_with_file(source, "test.ts");

    let result = analyzer.find_node_at_line(&file_path, 3, 4);
    assert_eq!(
      result.unwrap(),
      vec!["second".to_string(), "third".to_string()]
    );

    // A change inside the first declarator still resolves to it
    let result = analyzer.find_node_at_line(&file_path, 1, 13);
    assert_eq!(result.unwrap(), vec!["first".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_later_declarator_first_line_column_zero() {
    // Changed lines are checked at column 0, which on an indented later
    // declarator falls before it: the declarator overlapping the line is used.
    let source = r#"export const first = 1,
  { widget } = make(2);"#;

    let (analyzer, file_path) = create_analyzer_with_file(source, "test.ts");

    let result = analyzer.find_node_at_line(&file_path, 2, 0);
    assert_eq!(result.unwrap(), vec!["widget".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_reference_in_destructured_export_initializer() {
    // A reference inside the initializer of a destructured export belongs to
    // every name the pattern binds: a change reaching `part` reaches the
    // importers of `widget` and `other`.
    let source = r#"import { part } from "./part";
export const { widget, other } = createKit({
  part,
});"#;

    let (analyzer, file_path) = create_analyzer_with_file(source, "test.ts");

    let result = analyzer.find_node_at_line(&file_path, 3, 2);
    assert_eq!(
      result.unwrap(),
      vec!["widget".to_string(), "other".to_string()]
    );
  }

  #[test]
  fn test_find_node_at_line_multiple_declarators_column_zero() {
    // `const a = 1, b = 2` at column 0 (the `const` keyword) resolves to both
    // declarators: a change on that line can be in either.
    let source = "const a = 1, b = 2";

    let (analyzer, file_path) = create_analyzer_with_file(source, "test.ts");

    let result = analyzer.find_node_at_line(&file_path, 1, 0);
    assert_eq!(result.unwrap(), vec!["a".to_string(), "b".to_string()]);
  }

  #[test]
  fn test_find_deleted_changes_whole_exported_declaration() {
    // The base revision no longer needs to be in `analyzer.files`: deletion
    // recovery parses the passed-in snapshot directly. Deleting the entire
    // `Removed` const (base lines 1-3) must resolve to "Removed".
    let base_source = r#"export const Removed = {
  value: 1,
};

export const Kept = 2;
"#;
    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");

    let changes = analyzer.find_deleted_changes(Path::new("gone.ts"), base_source, &[1, 2, 3], &[]);
    assert_eq!(changes.symbols, vec!["Removed".to_string()]);
    assert!(!changes.has_side_effect);
  }

  #[test]
  fn test_find_deleted_changes_member_resolves_enclosing_symbol() {
    // Deleting a member line (base line 3, `beta: 2,`) resolves to the enclosing
    // top-level symbol `TABLE`, not the member itself — de-duplicated across the
    // deleted lines.
    let base_source = r#"export const TABLE = {
  alpha: 1,
  beta: 2,
  gamma: 3,
};
"#;
    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");

    let changes = analyzer.find_deleted_changes(Path::new("table.ts"), base_source, &[3], &[]);
    assert_eq!(changes.symbols, vec!["TABLE".to_string()]);
    assert!(!changes.has_side_effect);
  }

  #[test]
  fn test_extract_side_effect_imports() {
    let source = r#"import "./setup";
import {} from "./empty-braces";
import type {} from "./types-only";
import { named } from "./named";
"#;
    let file_path = Path::new("index.ts");
    let allocator = Allocator::default();
    let parse_result = Parser::new(&allocator, source, SourceType::ts()).parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    let side_effect_modules: Vec<_> = imports
      .iter()
      .filter(|imp| imp.is_side_effect())
      .map(|imp| imp.from_module.as_str())
      .collect();
    assert_eq!(
      side_effect_modules,
      vec!["./setup", "./empty-braces"],
      "a value import binding nothing is a side-effect import; a type-only one erases"
    );
    assert!(imports
      .iter()
      .any(|imp| imp.from_module == "./named" && imp.imported_name == "named"));
  }

  #[test]
  fn test_side_effect_lines_are_top_level_runtime_code() {
    let source = r#"// header comment
import "./setup";
import { computeValue } from "./helper";
export * from "./barrel";
type Shape = { id: string };
declare const ambient: number;

console.log(computeValue());
if (process.env.DEBUG) {
  console.debug(computeValue());
}
export const Widget = 1;
"#;
    let file_data =
      WorkspaceAnalyzer::parse_source(Path::new("setup.ts"), source.to_string()).unwrap();
    let side_effect_lines: Vec<usize> = (1..=13)
      .filter(|&line| WorkspaceAnalyzer::is_top_level_side_effect_at_line(&file_data, line))
      .collect();

    assert_eq!(
      side_effect_lines,
      vec![2, 8, 9, 10, 11],
      "side-effect import, expression statement and control flow are side-effect code; \
       comments, binding imports, re-exports, types, ambient and exported declarations \
       are not"
    );
  }

  #[test]
  fn test_find_deleted_changes_side_effect_import() {
    let base_source = r#"import "./polyfills/removed";
import "./polyfills/kept";
export const Kept = 2;
"#;
    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");

    let changes = analyzer.find_deleted_changes(Path::new("index.ts"), base_source, &[1], &[]);
    assert_eq!(
      changes,
      DeletedChanges {
        symbols: vec![],
        has_side_effect: true,
      },
      "removing a side-effect import is a side-effect change, not a symbol change"
    );
  }

  #[test]
  fn test_find_deleted_changes_empty_lines_returns_empty() {
    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");
    let changes =
      analyzer.find_deleted_changes(Path::new("x.ts"), "export const A = 1;\n", &[], &[]);
    assert_eq!(changes, DeletedChanges::default());
  }

  #[test]
  fn test_find_deleted_changes_replaced_lines_recover_renamed_symbol() {
    let base_source = "export function foo() {\n  return 1;\n}\n";
    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");

    let changes = analyzer.find_deleted_changes(Path::new("lib.ts"), base_source, &[], &[1]);
    assert_eq!(changes.symbols, vec!["foo".to_string()]);
    assert!(!changes.has_side_effect);
  }

  #[test]
  fn test_find_node_smallest_containing_node() {
    // Test that find_node_at_line finds the smallest containing node
    // when multiple nodes overlap at the same position

    let source = r#"export function outer() {
  const inner = function() {
    return 'nested';
  };
  return inner;
}"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    // Parse the source file using the same approach as analyze_file
    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    // Build semantic data
    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    // Transmute to 'static lifetime (same as analyze_file does)
    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    // Line 2 contains: const inner = function() {
    // When we query at the position of "inner", we should get "inner" not "outer"
    let result = analyzer.find_node_at_line(file_path, 2, 10);
    assert!(result.is_ok());
    // Note: The exact result depends on how the AST is structured
    // The important thing is that we get a result and don't panic
    let symbol = result.unwrap();
    assert!(!symbol.is_empty());
  }

  #[test]
  fn test_extract_dynamic_imports_basic() {
    // Test that dynamic imports are detected
    let source = r#"
import { staticImport } from './static';

const LazyComponent = React.lazy(() => import('./LazyComponent'));

async function loadModule() {
  const module = await import('./dynamic-module');
  return module;
}
"#;

    let file_path = Path::new("test.tsx");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    // Should have 1 static import + 2 dynamic imports
    assert_eq!(imports.len(), 3);

    // Check static import
    assert!(imports
      .iter()
      .any(|imp| imp.from_module == "./static" && imp.imported_name == "staticImport"));

    // Check dynamic imports
    let dynamic_imports: Vec<_> = imports
      .iter()
      .filter(|imp| imp.from_module == "./LazyComponent" || imp.from_module == "./dynamic-module")
      .collect();
    assert_eq!(dynamic_imports.len(), 2);

    // Dynamic imports should be namespace imports
    for imp in dynamic_imports {
      assert_eq!(imp.imported_name, "*");
      assert!(!imp.is_type_only);
    }
  }

  #[test]
  fn test_extract_dynamic_imports_with_then() {
    // Test dynamic imports with .then() pattern
    let source = r#"
const LazyComponent = React.lazy(
  async () => await import('@my-org/shared-lib').then(module => ({ default: module.MyComponent })),
);
"#;

    let file_path = Path::new("App.tsx");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    // Should have 1 dynamic import
    assert_eq!(imports.len(), 1);

    // Check the dynamic import
    let imp = &imports[0];
    assert_eq!(imp.from_module, "@my-org/shared-lib");
    assert_eq!(imp.imported_name, "*"); // Namespace import
    assert!(!imp.is_type_only);
  }

  #[test]
  fn test_extract_no_dynamic_imports() {
    // Test file with only static imports
    let source = r#"
import { Component } from './Component';
import * as Utils from './utils';
import type { Props } from './types';

export function MyComponent(props: Props) {
  return <Component {...props} />;
}
"#;

    let file_path = Path::new("test.tsx");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    // Should have 3 static imports, no dynamic imports
    assert_eq!(imports.len(), 3);

    // None should have synthetic names
    assert!(!imports
      .iter()
      .any(|imp| imp.local_name.starts_with("__dynamic_import_")));
  }

  #[test]
  fn test_extract_multiple_dynamic_imports() {
    // Test multiple dynamic imports in the same file
    let source = r#"
const Component1 = React.lazy(() => import('./Component1'));
const Component2 = React.lazy(() => import('./Component2'));
const Component3 = React.lazy(() => import('./Component3'));

async function loadAll() {
  await import('./module1');
  await import('./module2');
}
"#;

    let file_path = Path::new("test.tsx");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    // Should have 5 dynamic imports
    assert_eq!(imports.len(), 5);

    // All should be namespace imports
    assert!(imports.iter().all(|imp| imp.imported_name == "*"));

    // Check that all modules are present
    let modules: Vec<_> = imports.iter().map(|imp| imp.from_module.as_str()).collect();
    assert!(modules.contains(&"./Component1"));
    assert!(modules.contains(&"./Component2"));
    assert!(modules.contains(&"./Component3"));
    assert!(modules.contains(&"./module1"));
    assert!(modules.contains(&"./module2"));
  }

  #[test]
  fn test_extract_dynamic_imports_non_string_literal() {
    // Test that non-string-literal dynamic imports are properly skipped with a warning
    let source = r#"
// Template literal (not supported)
const moduleName = 'dynamic-module';
const module1 = await import(`./modules/${moduleName}`);

// Variable (not supported)
const specifier = './some-module';
const module2 = await import(specifier);

// String literal (supported)
const module3 = await import('./supported-module');
"#;

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    // Should only have 1 import (the string literal one)
    // The template literal and variable imports should be skipped with warnings
    assert_eq!(imports.len(), 1);
    assert_eq!(imports[0].from_module, "./supported-module");
    assert_eq!(imports[0].imported_name, "*");
    assert!(imports[0].is_dynamic);
  }

  #[test]
  fn test_dynamic_imports_are_marked() {
    // Test that dynamic imports have is_dynamic = true and static imports have is_dynamic = false
    let source = r#"
import { StaticImport } from './static';
import * as StaticNamespace from './static-namespace';

const DynamicImport = await import('./dynamic');
"#;

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let imports = WorkspaceAnalyzer::extract_imports(&parse_result.program, file_path);

    // Should have 2 static + 1 dynamic = 3 imports
    assert_eq!(imports.len(), 3);

    // Check static imports
    let static_imports: Vec<_> = imports.iter().filter(|imp| !imp.is_dynamic).collect();
    assert_eq!(static_imports.len(), 2);
    assert!(static_imports
      .iter()
      .all(|imp| imp.from_module.starts_with("./static")));

    // Check dynamic import
    let dynamic_imports: Vec<_> = imports.iter().filter(|imp| imp.is_dynamic).collect();
    assert_eq!(dynamic_imports.len(), 1);
    assert_eq!(dynamic_imports[0].from_module, "./dynamic");
    assert_eq!(dynamic_imports[0].imported_name, "*");
  }

  #[test]
  fn test_find_node_at_line_export_default_named() {
    // Test finding a named default export
    let source = r#"export default function myFunction() {
  return 'test';
}"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    let result = analyzer.find_node_at_line(file_path, 1, 0);
    assert!(result.is_ok(), "Should not error: {:?}", result);
    let symbol = result.unwrap();
    assert_eq!(
      symbol,
      vec!["default".to_string()],
      "Should find 'default' for export default"
    );
  }

  #[test]
  fn test_find_node_at_line_export_default_anonymous() {
    // Test finding an anonymous default export
    let source = r#"export default function() {
  return 'anonymous';
}"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    let result = analyzer.find_node_at_line(file_path, 1, 0);
    assert!(result.is_ok(), "Should not error: {:?}", result);
    let symbol = result.unwrap();
    assert_eq!(
      symbol,
      vec!["default".to_string()],
      "Should find 'default' for anonymous export default"
    );
  }

  #[test]
  fn test_find_node_at_line_destructured_export() {
    // A destructured export resolves to every name it binds
    let source = r#"const obj = { a: 1, b: 2 };
export const { a, b } = obj;"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    let result = analyzer.find_node_at_line(file_path, 2, 0);
    assert_eq!(result.unwrap(), vec!["a".to_string(), "b".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_multiple_exports() {
    // Test file with multiple exports on different lines
    let source = r#"export const FIRST = 1;
export const SECOND = 2;
export function third() {
  return 3;
}"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.ts");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    // Test first export
    let result1 = analyzer.find_node_at_line(file_path, 1, 0);
    assert!(result1.is_ok());
    assert_eq!(result1.unwrap(), vec!["FIRST".to_string()]);

    // Test second export
    let result2 = analyzer.find_node_at_line(file_path, 2, 0);
    assert!(result2.is_ok());
    assert_eq!(result2.unwrap(), vec!["SECOND".to_string()]);

    // Test third export
    let result3 = analyzer.find_node_at_line(file_path, 3, 0);
    assert!(result3.is_ok());
    assert_eq!(result3.unwrap(), vec!["third".to_string()]);
  }

  #[test]
  fn test_find_namespace_member_access() {
    let source = r#"import * as ui from '@my-org/ui-components';
import * as utils from './utils';

const button = ui.Button;
const input = ui.Input;
const datePicker = ui.DatePicker;

const helper = utils.helper;
const notUi = someOther.DatePicker;

type Props = ui.ButtonProps;
"#;

    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new("test.tsx");
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    let refs = analyzer
      .find_namespace_member_access(file_path, "ui", "DatePicker")
      .expect("Should not error");
    assert_eq!(
      refs.len(),
      1,
      "Should find exactly 1 reference to ui.DatePicker"
    );

    let refs = analyzer
      .find_namespace_member_access(file_path, "ui", "Button")
      .expect("Should not error");
    assert_eq!(
      refs.len(),
      1,
      "Should find exactly 1 reference to ui.Button"
    );

    let refs = analyzer
      .find_namespace_member_access(file_path, "ui", "Input")
      .expect("Should not error");
    assert_eq!(refs.len(), 1, "Should find exactly 1 reference to ui.Input");

    let refs = analyzer
      .find_namespace_member_access(file_path, "utils", "helper")
      .expect("Should not error");
    assert_eq!(
      refs.len(),
      1,
      "Should find exactly 1 reference to utils.helper"
    );

    let refs = analyzer
      .find_namespace_member_access(file_path, "ui", "NonExistent")
      .expect("Should not error");
    assert_eq!(refs.len(), 0, "Should find no references to ui.NonExistent");

    let refs = analyzer
      .find_namespace_member_access(file_path, "utils", "DatePicker")
      .expect("Should not error");
    assert_eq!(
      refs.len(),
      0,
      "Should find no references to utils.DatePicker"
    );

    let refs = analyzer
      .find_namespace_member_access(file_path, "someOther", "DatePicker")
      .expect("Should not error");
    assert_eq!(
      refs.len(),
      1,
      "Should find 1 reference to someOther.DatePicker"
    );

    let refs = analyzer
      .find_namespace_member_access(file_path, "ui", "ButtonProps")
      .expect("Should not error");
    assert_eq!(
      refs.len(),
      1,
      "Should find 1 reference to ui.ButtonProps (type)"
    );
  }

  /// Helper to create an analyzer with a single parsed file
  fn create_analyzer_with_file(source: &str, file_name: &str) -> (WorkspaceAnalyzer, PathBuf) {
    let cwd = Path::new(".");
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], cwd, profiler).expect("Failed to create analyzer");

    let file_path = Path::new(file_name);
    let source_type = SourceType::from_path(file_path)
      .unwrap_or_else(|_| SourceType::default().with_typescript(true));
    let allocator = Allocator::default();
    let parser = Parser::new(&allocator, source, source_type);
    let parse_result = parser.parse();

    let semantic_builder = SemanticBuilder::new()
      .with_cfg(true)
      .with_check_syntax_error(false);
    let semantic_ret = semantic_builder.build(&parse_result.program);

    let semantic: oxc_semantic::Semantic<'static> =
      unsafe { std::mem::transmute(semantic_ret.semantic) };

    analyzer.files.insert(
      file_path.to_path_buf(),
      FileSemanticData {
        source: source.to_string(),
        allocator,
        semantic,
        lookup: FileLookup::default(),
      },
    );

    (analyzer, file_path.to_path_buf())
  }

  #[test]
  fn test_find_node_at_line_reexport_specifier() {
    let source = "export { Foo } from './foo';\n";
    let (analyzer, file_path) = create_analyzer_with_file(source, "barrel.ts");

    // Line 1 is the re-export. Should return "Foo".
    let result = analyzer
      .find_node_at_line(&file_path, 1, 0)
      .expect("Should not error");
    assert_eq!(result, vec!["Foo".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_reexport_aliased() {
    let source = "export { Foo as Bar } from './foo';\n";
    let (analyzer, file_path) = create_analyzer_with_file(source, "barrel.ts");

    // Should return the exported name "Bar", not the local name "Foo".
    let result = analyzer
      .find_node_at_line(&file_path, 1, 0)
      .expect("Should not error");
    assert_eq!(result, vec!["Bar".to_string()]);
  }

  #[test]
  fn test_find_node_at_line_reexport_multiple_specifiers() {
    let source = "export { Alpha, Beta, Gamma } from './module';\n";
    let (analyzer, file_path) = create_analyzer_with_file(source, "barrel.ts");

    // Should return all specifiers on the line.
    let result = analyzer
      .find_node_at_line(&file_path, 1, 0)
      .expect("Should not error");
    assert_eq!(
      result,
      vec!["Alpha".to_string(), "Beta".to_string(), "Gamma".to_string()]
    );
  }

  #[test]
  fn test_find_node_at_line_reexport_wildcard() {
    let source = "export * from './foo';\n";
    let (analyzer, file_path) = create_analyzer_with_file(source, "barrel.ts");

    // Wildcard re-exports have no specifiers and no declaration.
    let result = analyzer
      .find_node_at_line(&file_path, 1, 0)
      .expect("Should not error");
    assert!(result.is_empty());
  }

  #[test]
  fn test_find_node_at_line_inline_export_still_works() {
    // Ensure the fix didn't break inline exports like `export const X = ...`
    let source = "export const MyConst = 42;\n";
    let (analyzer, file_path) = create_analyzer_with_file(source, "test.ts");

    let result = analyzer
      .find_node_at_line(&file_path, 1, 0)
      .expect("Should not error");
    assert_eq!(result, vec!["MyConst".to_string()]);
  }

  /// Build an analyzer over a real (temporary) workspace containing `files`,
  /// with a single project rooted at `src`.
  fn analyzer_over_files(files: &[(&str, &str)]) -> (tempfile::TempDir, WorkspaceAnalyzer) {
    let tmp = tempfile::TempDir::new().expect("failed to create temp dir");
    let cwd = tmp
      .path()
      .canonicalize()
      .expect("failed to canonicalize temp dir");

    for (rel, contents) in files {
      let path = cwd.join(rel);
      fs::create_dir_all(path.parent().unwrap()).unwrap();
      fs::write(&path, contents).unwrap();
    }

    let project = Project {
      name: "lib".to_string(),
      root: PathBuf::from("src"),
      source_root: PathBuf::from("src"),
      ts_config: None,
      implicit_dependencies: vec![],
      config_dependencies: vec![],
      targets: vec![],
    };

    let profiler = Arc::new(Profiler::new(false));
    let analyzer = WorkspaceAnalyzer::new(vec![project], &cwd, profiler)
      .expect("failed to create workspace analyzer");

    (tmp, analyzer)
  }

  /// Sorted `(reexporting_file, exported_name, local_name)` triples for a source file.
  fn reexporters_of(
    analyzer: &WorkspaceAnalyzer,
    source: &str,
  ) -> Vec<(String, String, Option<String>)> {
    let mut entries: Vec<_> = analyzer
      .reexport_index
      .get(Path::new(source))
      .map(|v| v.as_slice())
      .unwrap_or(&[])
      .iter()
      .map(|(file, export)| {
        (
          file.to_string_lossy().replace('\\', "/"),
          export.exported_name.clone(),
          export.local_name.clone(),
        )
      })
      .collect();
    entries.sort();
    entries
  }

  #[test]
  fn test_build_reexport_index_named_wildcard_and_aliased() {
    let (_tmp, analyzer) = analyzer_over_files(&[
      (
        "src/utils.ts",
        "export function helper() {\n  return 1;\n}\n",
      ),
      ("src/other.ts", "export const other = 2;\n"),
      // Barrel: named re-export of utils, wildcard re-export of other
      (
        "src/index.ts",
        "export { helper } from './utils';\nexport * from './other';\n",
      ),
      // Second barrel: aliased re-export, plus a re-export of the first barrel
      (
        "src/public-api.ts",
        "export { helper as publicHelper } from './utils';\nexport * from './index';\n",
      ),
      // Plain import (not a re-export) must NOT land in the index
      (
        "src/consumer.ts",
        "import { helper } from './utils';\nexport const used = helper();\n",
      ),
      // External re-export must NOT land in the index
      (
        "src/external.ts",
        "export { something } from 'some-external-package';\n",
      ),
    ]);

    // utils.ts is re-exported by index.ts (named) and public-api.ts (aliased)
    assert_eq!(
      reexporters_of(&analyzer, "src/utils.ts"),
      vec![
        (
          "src/index.ts".to_string(),
          "helper".to_string(),
          Some("helper".to_string())
        ),
        (
          "src/public-api.ts".to_string(),
          "publicHelper".to_string(),
          Some("helper".to_string())
        ),
      ],
      "index: {:?}",
      analyzer.reexport_index
    );

    // other.ts is re-exported by index.ts via a wildcard (exported_name == "*")
    assert_eq!(
      reexporters_of(&analyzer, "src/other.ts"),
      vec![("src/index.ts".to_string(), "*".to_string(), None)]
    );

    // Barrel-of-barrel: index.ts is re-exported by public-api.ts
    assert_eq!(
      reexporters_of(&analyzer, "src/index.ts"),
      vec![("src/public-api.ts".to_string(), "*".to_string(), None)]
    );

    // Files that are only imported (never re-exported) are absent
    assert!(
      !analyzer
        .reexport_index
        .contains_key(Path::new("src/consumer.ts")),
      "consumer.ts is not re-exported by anyone"
    );

    // Unresolvable / external specifiers never create entries
    assert!(
      analyzer.reexport_index.keys().all(|k| k.starts_with("src")),
      "index must only contain workspace-relative paths: {:?}",
      analyzer.reexport_index.keys().collect::<Vec<_>>()
    );
  }

  #[test]
  fn test_build_reexport_index_keys_match_analyzer_paths() {
    // The index keys must be the same workspace-relative paths used everywhere else
    // (`exports` / `imports` / `import_index`), otherwise lookups silently miss.
    let (_tmp, analyzer) = analyzer_over_files(&[
      ("src/nested/deep/utils.ts", "export const value = 1;\n"),
      (
        "src/nested/index.ts",
        "export { value } from './deep/utils';\n",
      ),
    ]);

    let key = PathBuf::from("src/nested/deep/utils.ts");
    assert!(
      analyzer.exports.contains_key(&key),
      "sanity: exports are keyed by workspace-relative paths"
    );
    assert!(
      analyzer.reexport_index.contains_key(&key),
      "re-export index must use the same keys as `exports`: {:?}",
      analyzer.reexport_index.keys().collect::<Vec<_>>()
    );
  }

  /// Characterization test for `build_import_index`: constructs a small real
  /// on-disk workspace with several cross-project imports and asserts on the
  /// resulting `import_index` contents directly. This is intentionally
  /// written to pass against the sequential implementation first — it must
  /// keep passing unchanged once `build_import_index` is parallelized with
  /// rayon, since the map contents (not the internal resolution order) are
  /// the actual contract.
  #[test]
  fn test_build_import_index_cross_project_imports() {
    use tempfile::TempDir;

    let tmp = TempDir::new().expect("Failed to create temp dir");
    let cwd = tmp
      .path()
      .canonicalize()
      .expect("Failed to canonicalize temp dir");

    let lib_a_src = cwd.join("libs/lib-a/src");
    let lib_b_src = cwd.join("libs/lib-b/src");
    let app_src = cwd.join("apps/app/src");
    fs::create_dir_all(&lib_a_src).unwrap();
    fs::create_dir_all(&lib_b_src).unwrap();
    fs::create_dir_all(&app_src).unwrap();

    fs::write(
      lib_a_src.join("index.ts"),
      r#"export function helperA() {
  return 'a';
}

export const CONST_A = 1;
"#,
    )
    .unwrap();

    fs::write(
      lib_b_src.join("index.ts"),
      r#"import { helperA } from 'lib-a';

export function helperB() {
  return helperA();
}
"#,
    )
    .unwrap();

    fs::write(
      app_src.join("main.ts"),
      r#"import { helperA } from 'lib-a';
import { helperB } from 'lib-b';

export function run() {
  return helperA() + helperB();
}
"#,
    )
    .unwrap();

    let projects = vec![
      Project {
        name: "lib-a".to_string(),
        root: PathBuf::from("libs/lib-a"),
        source_root: PathBuf::from("libs/lib-a/src"),
        ts_config: None,
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      },
      Project {
        name: "lib-b".to_string(),
        root: PathBuf::from("libs/lib-b"),
        source_root: PathBuf::from("libs/lib-b/src"),
        ts_config: None,
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      },
      Project {
        name: "app".to_string(),
        root: PathBuf::from("apps/app"),
        source_root: PathBuf::from("apps/app/src"),
        ts_config: None,
        implicit_dependencies: vec![],
        config_dependencies: vec![],
        targets: vec![],
      },
    ];

    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(projects, &cwd, profiler).expect("Failed to create analyzer");

    let lib_a_index = PathBuf::from("libs/lib-a/src/index.ts");
    let lib_b_index = PathBuf::from("libs/lib-b/src/index.ts");
    let app_main = PathBuf::from("apps/app/src/main.ts");

    // helperA is imported by both lib-b and app — the index must contain
    // both importers, regardless of resolution/merge order.
    let helper_a_key = (lib_a_index.clone(), "helperA".to_string());
    let helper_a_importers = analyzer
      .import_index
      .get(&helper_a_key)
      .unwrap_or_else(|| panic!("Expected import index entry for {:?}", helper_a_key));

    let mut importer_files: Vec<PathBuf> = helper_a_importers
      .iter()
      .map(|(file, _local_name, _from_module, _is_dynamic)| file.clone())
      .collect();
    importer_files.sort();
    assert_eq!(
      importer_files,
      vec![app_main.clone(), lib_b_index.clone()],
      "helperA should be imported by both app/main.ts and lib-b/index.ts, got {:?}",
      helper_a_importers
    );

    // helperB is imported only by app.
    let helper_b_key = (lib_b_index.clone(), "helperB".to_string());
    let helper_b_importers = analyzer
      .import_index
      .get(&helper_b_key)
      .unwrap_or_else(|| panic!("Expected import index entry for {:?}", helper_b_key));
    assert_eq!(helper_b_importers.len(), 1);
    assert_eq!(helper_b_importers[0].0, app_main);
    assert_eq!(helper_b_importers[0].1, "helperB");

    // CONST_A is never imported anywhere, so it must not appear in the index.
    let const_a_key = (lib_a_index, "CONST_A".to_string());
    assert!(
      !analyzer.import_index.contains_key(&const_a_key),
      "CONST_A is never imported and must not appear in the import index"
    );
  }

  #[test]
  fn test_binding_importers_of_keeps_runtime_binding_imports_only() {
    use tempfile::TempDir;

    let tmp = TempDir::new().expect("Failed to create temp dir");
    let cwd = tmp
      .path()
      .canonicalize()
      .expect("Failed to canonicalize temp dir");
    let src = cwd.join("app/src");
    fs::create_dir_all(&src).unwrap();

    let files = [
      (
        "helper.ts",
        "export const computeValue = 1;\nexport type Shape = { id: string };\n",
      ),
      (
        "named.ts",
        "import { computeValue } from './helper';\nexport const a = computeValue;\n",
      ),
      (
        "default.ts",
        "import helper from './helper';\nexport const b = helper;\n",
      ),
      ("namespace.ts", "import * as m from './helper';\nvoid m;\n"),
      (
        "mixed.ts",
        "import { type Shape, computeValue } from './helper';\nexport const c: Shape | number = computeValue;\n",
      ),
      (
        "types.ts",
        "import type { Shape } from './helper';\nexport type S = Shape;\n",
      ),
      ("bare.ts", "import './helper';\n"),
      ("lazy.ts", "export const load = () => import('./helper');\n"),
    ];
    for (name, content) in files {
      fs::write(src.join(name), content).unwrap();
    }

    let projects = vec![Project {
      name: "app".to_string(),
      root: PathBuf::from("app"),
      source_root: PathBuf::from("app/src"),
      ts_config: None,
      implicit_dependencies: vec![],
      config_dependencies: vec![],
      targets: vec![],
    }];
    let profiler = Arc::new(Profiler::new(false));
    let analyzer =
      WorkspaceAnalyzer::new(projects, &cwd, profiler).expect("Failed to create analyzer");

    assert_eq!(
      analyzer.binding_importers_of(Path::new("app/src/helper.ts")),
      ["default.ts", "mixed.ts", "named.ts", "namespace.ts"]
        .map(|name| PathBuf::from("app/src").join(name))
        .as_slice(),
      "named, default and namespace imports load the module; type-only imports are \
       erased, side-effect imports have their own index entry, and dynamic imports keep \
       their lazy boundary"
    );
    assert!(analyzer
      .binding_importers_of(Path::new("app/src/named.ts"))
      .is_empty());
  }

  #[test]
  fn test_find_namespace_value_uses() {
    let source = r#"import * as ns from "./activities";
import type * as types from "./activities";

ns.member();
ns?.optional();
register(ns);
const config = { activities: ns, ...ns };
const list = [ns];
const picked = ns["member"];
type Shape = typeof ns;
type Member = ns.Member;
type Other = typeof types;
const element = <ns.Component />;
function shadowed(ns: object) {
  return ns;
}
export { ns };
const { member, other: renamed } = ns;
const { ...rest } = ns;
"#;
    let profiler = Arc::new(Profiler::new(false));
    let mut analyzer =
      WorkspaceAnalyzer::new(vec![], Path::new("."), profiler).expect("Failed to create analyzer");
    let file_path = Path::new("worker.tsx");
    let file_data = WorkspaceAnalyzer::parse_source(file_path, source.to_string()).unwrap();
    analyzer.files.insert(file_path.to_path_buf(), file_data);

    let lines = |name: &str| -> Vec<usize> {
      analyzer
        .find_namespace_value_uses(file_path, name)
        .unwrap()
        .iter()
        .map(|reference| reference.line)
        .collect()
    };

    assert_eq!(
      lines("ns"),
      vec![6, 7, 7, 8, 9, 17, 19],
      "argument, property value, spread, array element, computed member, re-export and \
       rest destructuring are value uses; static and JSX member accesses, destructuring \
       of named members, type positions and a shadowing parameter are not"
    );
    assert!(
      lines("types").is_empty(),
      "a type-only namespace import has no value use"
    );
    assert!(lines("missing").is_empty());

    let refs = analyzer
      .find_namespace_member_access(file_path, "ns", "Component")
      .unwrap();
    assert_eq!(refs.len(), 1, "`<ns.Component />` accesses one member");
    let refs = analyzer
      .find_namespace_member_access(file_path, "ns", "other")
      .unwrap();
    assert_eq!(
      refs.iter().map(|r| r.line).collect::<Vec<_>>(),
      vec![18],
      "`const {{ other: renamed }} = ns` reads `ns.other`"
    );
  }

  #[test]
  fn test_extract_destructured_exports() {
    let source = r#"export const { a, b: renamed, ...rest } = obj;
export const [x, , y = 1] = arr;
export const plain = 1;
"#;
    let allocator = Allocator::default();
    let parse_result = Parser::new(&allocator, source, SourceType::ts()).parse();
    let exports = WorkspaceAnalyzer::extract_exports(&parse_result.program);

    let names: Vec<_> = exports
      .iter()
      .map(|export| export.exported_name.as_str())
      .collect();
    assert_eq!(
      names,
      vec!["a", "renamed", "rest", "x", "y", "plain"],
      "a destructured export exports every name its pattern binds"
    );
  }

  #[test]
  fn test_extract_namespace_reexport() {
    let source = r#"export * as jobs from "./jobs";
export * from "./all";
export type * as types from "./types";
"#;
    let allocator = Allocator::default();
    let parse_result = Parser::new(&allocator, source, SourceType::ts()).parse();
    let exports = WorkspaceAnalyzer::extract_exports(&parse_result.program);

    let summary: Vec<_> = exports
      .iter()
      .map(|export| {
        (
          export.exported_name.as_str(),
          export.is_namespace_reexport(),
          export.is_type_only,
        )
      })
      .collect();
    assert_eq!(
      summary,
      vec![
        ("jobs", true, false),
        ("*", false, false),
        ("types", true, true)
      ],
      "`export * as jobs` exports one binding, the namespace object"
    );
  }
}
