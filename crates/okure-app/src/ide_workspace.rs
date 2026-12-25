//! IDE workspace operations: Explorer CRUD, Quick Open fuzzy finder, and workspace text search.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use globset::{Glob, GlobSet, GlobSetBuilder};
use okure_core::OkureResult;
use regex::{NoExpand, Regex, RegexBuilder};

use crate::runtime::spawn_tokio_channel;
use crate::state::WorkspaceNode;

const IGNORED_SEARCH_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
];

const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;
const BINARY_CHECK_BYTES: usize = 4096;
const MAX_LINE_TEXT_CHARS: usize = 160;
const MAX_DUPLICATE_ATTEMPTS: usize = 10_000;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scored file match returned by [`fuzzy_find_workspace_files`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickOpenMatch {
    pub path: PathBuf,
    pub name: String,
    pub relative_path: String,
    pub score: i32,
}

/// A single text search hit returned by [`search_workspace_sync`] / [`search_workspace_channel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchMatch {
    pub path: PathBuf,
    pub relative_path: String,
    pub line: usize,
    pub column: usize,
    pub line_text: String,
}

/// Options controlling global workspace text search and replace.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub case_sensitive: bool,
    pub max_results: usize,
    pub use_regex: bool,
    pub whole_word: bool,
    pub include_glob: String,
    pub exclude_glob: String,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            case_sensitive: false,
            max_results: 300,
            use_regex: false,
            whole_word: false,
            include_glob: String::new(),
            exclude_glob: String::new(),
        }
    }
}

/// Summary returned by [`replace_in_workspace_sync`] / [`replace_in_workspace_channel`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplaceSummary {
    pub files_modified: usize,
    pub replacements: usize,
}

// ---------------------------------------------------------------------------
// Explorer CRUD with strict workspace confinement
// ---------------------------------------------------------------------------

fn canonical_workspace_root(workspace_root: &Path) -> Result<PathBuf, String> {
    let root = fs::canonicalize(workspace_root)
        .map_err(|err| format!("Failed to resolve workspace root: {err}"))?;
    if !root.is_dir() {
        return Err("Workspace root is not a directory".to_string());
    }
    Ok(root)
}

fn validate_entry_name(name: &str) -> Result<&str, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("Name cannot be empty".to_string());
    }
    if trimmed == "." || trimmed == ".." {
        return Err("Name cannot be '.' or '..'".to_string());
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains('\0') {
        return Err("Name cannot contain path separators or NUL bytes".to_string());
    }
    let mut components = Path::new(trimmed).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(trimmed),
        _ => Err(format!("Invalid entry name: {trimmed}")),
    }
}

fn resolve_confined_dir(dir: &Path, workspace_root: &Path) -> Result<(PathBuf, PathBuf), String> {
    let root = canonical_workspace_root(workspace_root)?;
    let canonical_dir = fs::canonicalize(dir)
        .map_err(|err| format!("Failed to resolve parent directory: {err}"))?;
    if !canonical_dir.starts_with(&root) {
        return Err("Path escapes workspace root".to_string());
    }
    if !canonical_dir.is_dir() {
        return Err("Parent path is not a directory".to_string());
    }
    Ok((root, canonical_dir))
}

fn resolve_confined_existing(
    path: &Path,
    workspace_root: &Path,
) -> Result<(PathBuf, PathBuf), String> {
    let root = canonical_workspace_root(workspace_root)?;
    let canonical_target =
        fs::canonicalize(path).map_err(|err| format!("Failed to resolve path: {err}"))?;
    if !canonical_target.starts_with(&root) {
        return Err("Path escapes workspace root".to_string());
    }
    Ok((root, canonical_target))
}

/// Creates a new empty file named `name` inside `parent_dir`, strictly confined to `workspace_root`.
pub fn create_file(
    parent_dir: &Path,
    name: &str,
    workspace_root: &Path,
) -> Result<PathBuf, String> {
    let valid_name = validate_entry_name(name)?;
    let (root, canonical_parent) = resolve_confined_dir(parent_dir, workspace_root)?;
    let target = canonical_parent.join(valid_name);
    if !target.starts_with(&root) {
        return Err("Target path escapes workspace root".to_string());
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target)
        .map_err(|err| format!("Failed to create file '{valid_name}': {err}"))?;
    Ok(target)
}

/// Creates a new directory named `name` inside `parent_dir`, strictly confined to `workspace_root`.
pub fn create_folder(
    parent_dir: &Path,
    name: &str,
    workspace_root: &Path,
) -> Result<PathBuf, String> {
    let valid_name = validate_entry_name(name)?;
    let (root, canonical_parent) = resolve_confined_dir(parent_dir, workspace_root)?;
    let target = canonical_parent.join(valid_name);
    if !target.starts_with(&root) {
        return Err("Target path escapes workspace root".to_string());
    }
    if fs::symlink_metadata(&target).is_ok() {
        return Err(format!("Entry already exists: {valid_name}"));
    }
    fs::create_dir(&target)
        .map_err(|err| format!("Failed to create folder '{valid_name}': {err}"))?;
    Ok(target)
}

/// Renames an existing file or folder to `new_name` within its parent directory inside `workspace_root`.
pub fn rename_entry(path: &Path, new_name: &str, workspace_root: &Path) -> Result<PathBuf, String> {
    let valid_name = validate_entry_name(new_name)?;
    let (root, canonical_target) = resolve_confined_existing(path, workspace_root)?;
    if canonical_target == root {
        return Err("Cannot rename the workspace root".to_string());
    }
    let parent = canonical_target
        .parent()
        .ok_or_else(|| "Entry has no parent directory".to_string())?;
    if !parent.starts_with(&root) {
        return Err("Parent directory escapes workspace root".to_string());
    }
    let dest = parent.join(valid_name);
    if !dest.starts_with(&root) {
        return Err("Destination path escapes workspace root".to_string());
    }
    if dest == canonical_target {
        return Ok(dest);
    }
    if fs::symlink_metadata(&dest).is_ok() {
        let same_entry = fs::canonicalize(&dest)
            .map(|existing| existing == canonical_target)
            .unwrap_or(false);
        if !same_entry {
            return Err(format!("Target already exists: {valid_name}"));
        }
    }
    fs::rename(&canonical_target, &dest)
        .map_err(|err| format!("Failed to rename entry to '{valid_name}': {err}"))?;
    Ok(dest)
}

/// Moves an existing file or folder `src` into `dest_dir`, strictly confined to `workspace_root`.
/// Rejects moving the workspace root, moving into a non-directory, moving a directory into itself
/// or one of its descendants, and colliding with an existing entry at the destination.
pub fn move_entry(src: &Path, dest_dir: &Path, workspace_root: &Path) -> Result<PathBuf, String> {
    let (root, canonical_src) = resolve_confined_existing(src, workspace_root)?;
    if canonical_src == root {
        return Err("Cannot move the workspace root".to_string());
    }
    let (_, canonical_dest_dir) = resolve_confined_dir(dest_dir, workspace_root)?;
    if canonical_src.is_dir() && canonical_dest_dir.starts_with(&canonical_src) {
        return Err("Cannot move a directory into itself or its descendant".to_string());
    }
    let entry_name = canonical_src
        .file_name()
        .ok_or_else(|| "Source entry has no name".to_string())?;
    let dest = canonical_dest_dir.join(entry_name);
    if !dest.starts_with(&root) {
        return Err("Destination path escapes workspace root".to_string());
    }
    if dest == canonical_src {
        return Ok(dest);
    }
    if fs::symlink_metadata(&dest).is_ok() {
        let same_entry = fs::canonicalize(&dest)
            .map(|existing| existing == canonical_src)
            .unwrap_or(false);
        if !same_entry {
            return Err(format!(
                "Target already exists: {}",
                entry_name.to_string_lossy()
            ));
        }
    }
    fs::rename(&canonical_src, &dest).map_err(|err| format!("Failed to move entry: {err}"))?;
    Ok(dest)
}

/// Deletes an existing file or folder strictly inside `workspace_root`.
/// Refuses to delete `workspace_root` itself or any path escaping it.
pub fn delete_entry(path: &Path, workspace_root: &Path) -> Result<(), String> {
    let (root, canonical_target) = resolve_confined_existing(path, workspace_root)?;
    if canonical_target == root {
        return Err("Refusing to delete the workspace root".to_string());
    }
    let metadata = fs::symlink_metadata(&canonical_target)
        .map_err(|err| format!("Failed to inspect path: {err}"))?;
    if metadata.is_dir() {
        fs::remove_dir_all(&canonical_target)
            .map_err(|err| format!("Failed to delete folder: {err}"))?;
    } else {
        fs::remove_file(&canonical_target)
            .map_err(|err| format!("Failed to delete file: {err}"))?;
    }
    Ok(())
}

/// Duplicates an existing file as `<stem> copy.<ext>`, `<stem> copy 2.<ext>`, etc.
pub fn duplicate_file(path: &Path, workspace_root: &Path) -> Result<PathBuf, String> {
    let (root, canonical_target) = resolve_confined_existing(path, workspace_root)?;
    if canonical_target == root {
        return Err("Cannot duplicate the workspace root".to_string());
    }
    if !canonical_target.is_file() {
        return Err("Can only duplicate regular files".to_string());
    }
    let parent = canonical_target
        .parent()
        .ok_or_else(|| "File has no parent directory".to_string())?;
    let stem = canonical_target
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "File has an invalid name".to_string())?;
    let ext = canonical_target.extension().and_then(|e| e.to_str());

    for n in 1..=MAX_DUPLICATE_ATTEMPTS {
        let candidate = match (n, ext) {
            (1, Some(e)) => format!("{stem} copy.{e}"),
            (1, None) => format!("{stem} copy"),
            (_, Some(e)) => format!("{stem} copy {n}.{e}"),
            (_, None) => format!("{stem} copy {n}"),
        };
        let dest = parent.join(&candidate);
        if !dest.starts_with(&root) {
            return Err("Destination path escapes workspace root".to_string());
        }
        if fs::symlink_metadata(&dest).is_ok() {
            continue;
        }
        match OpenOptions::new().write(true).create_new(true).open(&dest) {
            Ok(mut out_file) => {
                let copy_result = (|| -> io::Result<()> {
                    let mut src_file = fs::File::open(&canonical_target)?;
                    io::copy(&mut src_file, &mut out_file)?;
                    Ok(())
                })();
                if let Err(err) = copy_result {
                    let _ = fs::remove_file(&dest);
                    return Err(format!("Failed to copy file contents: {err}"));
                }
                return Ok(dest);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("Failed to create duplicate file: {err}")),
        }
    }

    Err("Unable to find an available duplicate filename".to_string())
}

// ---------------------------------------------------------------------------
// Quick Open fuzzy finder
// ---------------------------------------------------------------------------

/// Fuzzy-matches workspace files against `query`, skipping directories.
///
/// - When `query` is empty, returns the first `limit` files sorted by `relative_path` ascending.
/// - When `query` is non-empty, returns the top `limit` matching files sorted by `score`
///   descending, then `relative_path` ascending.
pub fn fuzzy_find_workspace_files(
    query: &str,
    nodes: &[WorkspaceNode],
    limit: usize,
) -> Vec<QuickOpenMatch> {
    if limit == 0 {
        return Vec::new();
    }

    let normalized_query = query.trim().replace('\\', "/");
    if normalized_query.is_empty() {
        let mut results: Vec<QuickOpenMatch> = nodes
            .iter()
            .filter(|node| !node.is_dir)
            .map(|node| QuickOpenMatch {
                path: node.path.clone(),
                name: node.name.clone(),
                relative_path: node.relative_path.clone(),
                score: 0,
            })
            .collect();
        results.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        results.truncate(limit);
        return results;
    }

    let query_lower = normalized_query.to_lowercase();
    let query_lower_chars: Vec<char> = query_lower.chars().collect();

    let mut matches: Vec<QuickOpenMatch> = nodes
        .iter()
        .filter(|node| !node.is_dir)
        .filter_map(|node| {
            let score = score_file_match(
                &node.name,
                &node.relative_path,
                &normalized_query,
                &query_lower,
                &query_lower_chars,
            )?;
            Some(QuickOpenMatch {
                path: node.path.clone(),
                name: node.name.clone(),
                relative_path: node.relative_path.clone(),
                score,
            })
        })
        .collect();

    matches.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.relative_path.cmp(&b.relative_path))
    });
    matches.truncate(limit);
    matches
}

fn score_file_match(
    name: &str,
    rel_path: &str,
    query_raw: &str,
    query_lower: &str,
    query_lower_chars: &[char],
) -> Option<i32> {
    let name_lower = name.to_lowercase();
    let rel_lower = rel_path.to_lowercase();
    let name_len = i32::try_from(name_lower.chars().count())
        .unwrap_or(500)
        .min(500);
    let rel_len = i32::try_from(rel_lower.chars().count())
        .unwrap_or(500)
        .min(500);

    // 1. Exact filename match
    if name_lower == query_lower {
        return Some(if name == query_raw { 10_100 } else { 10_000 });
    }

    // 2. Exact relative path match
    if rel_lower == query_lower {
        return Some(9_000);
    }

    // 3. Filename prefix match
    if name_lower.starts_with(query_lower) {
        return Some(8_000 - name_len);
    }

    let name_raw_chars: Vec<char> = name.chars().collect();
    let name_lower_chars: Vec<char> = name_lower.chars().collect();

    // 4. Filename word-boundary substring / 5. Filename substring
    if let Some((pos, at_boundary)) =
        find_substring_with_boundary(&name_raw_chars, &name_lower_chars, query_lower_chars)
    {
        let pos_penalty = i32::try_from(pos.saturating_mul(2)).unwrap_or(500).min(500);
        return if at_boundary {
            Some(7_000 - pos_penalty - name_len)
        } else {
            Some(5_500 - pos_penalty - name_len)
        };
    }

    let rel_raw_chars: Vec<char> = rel_path.chars().collect();
    let rel_lower_chars: Vec<char> = rel_lower.chars().collect();

    // 6. Relative path word-boundary substring / 7. Relative path substring
    if let Some((pos, at_boundary)) =
        find_substring_with_boundary(&rel_raw_chars, &rel_lower_chars, query_lower_chars)
    {
        let pos_penalty = i32::try_from(pos.saturating_mul(2)).unwrap_or(500).min(500);
        return if at_boundary {
            Some(4_000 - pos_penalty - rel_len)
        } else {
            Some(2_500 - pos_penalty - rel_len)
        };
    }

    // 8. Filename subsequence match
    if let Some(sub_score) =
        subsequence_score(&name_raw_chars, &name_lower_chars, query_lower_chars)
    {
        return Some((1_000 + sub_score - (name_len / 5)).clamp(500, 1_499));
    }

    // 9. Relative path subsequence match
    if let Some(sub_score) = subsequence_score(&rel_raw_chars, &rel_lower_chars, query_lower_chars)
    {
        return Some((250 + sub_score - (rel_len / 8)).clamp(1, 499));
    }

    None
}

fn is_word_boundary(raw_chars: &[char], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let Some(prev) = raw_chars.get(idx - 1) else {
        return false;
    };
    let Some(curr) = raw_chars.get(idx) else {
        return false;
    };
    matches!(prev, '_' | '-' | '.' | '/' | '\\' | ' ')
        || (curr.is_uppercase() && prev.is_lowercase())
}

fn find_substring_with_boundary(
    raw_chars: &[char],
    lower_chars: &[char],
    query_chars: &[char],
) -> Option<(usize, bool)> {
    if query_chars.is_empty() || query_chars.len() > lower_chars.len() {
        return None;
    }
    let mut best_non_boundary: Option<usize> = None;
    let limit = lower_chars.len() - query_chars.len();
    for start in 0..=limit {
        if &lower_chars[start..start + query_chars.len()] == query_chars {
            if is_word_boundary(raw_chars, start) {
                return Some((start, true));
            }
            if best_non_boundary.is_none() {
                best_non_boundary = Some(start);
            }
        }
    }
    best_non_boundary.map(|pos| (pos, false))
}

fn subsequence_score(
    raw_chars: &[char],
    lower_chars: &[char],
    query_chars: &[char],
) -> Option<i32> {
    if query_chars.is_empty() {
        return None;
    }
    let mut score: i32 = 0;
    let mut qi = 0;
    let mut prev_match: Option<usize> = None;

    for (ti, &tc) in lower_chars.iter().enumerate() {
        if qi >= query_chars.len() {
            break;
        }
        if tc == query_chars[qi] {
            if ti == 0 {
                score += 18;
            }
            if is_word_boundary(raw_chars, ti) {
                score += 14;
            }
            if let Some(prev) = prev_match {
                if ti == prev + 1 {
                    score += 16;
                } else {
                    let gap = i32::try_from(ti - prev - 1).unwrap_or(50).min(50);
                    score -= gap;
                }
            }
            prev_match = Some(ti);
            qi += 1;
        }
    }

    if qi == query_chars.len() {
        Some(score)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Global workspace text search & replace
// ---------------------------------------------------------------------------

/// Validates the search query (when regex or whole-word compilation applies) and the
/// comma-separated include/exclude glob patterns.
pub fn validate_search_query(query: &str, opts: &SearchOptions) -> Result<(), String> {
    if !query.is_empty() && (opts.use_regex || opts.whole_word) {
        compile_search_regex(query, opts)?;
    }
    compile_glob_set(&opts.include_glob, "include")?;
    compile_glob_set(&opts.exclude_glob, "exclude")?;
    Ok(())
}

fn compile_search_regex(query: &str, opts: &SearchOptions) -> Result<Regex, String> {
    let base = if opts.use_regex {
        query.to_string()
    } else {
        regex::escape(query)
    };
    let pattern = if opts.whole_word {
        format!(r"\b(?:{base})\b")
    } else {
        base
    };
    RegexBuilder::new(&pattern)
        .case_insensitive(!opts.case_sensitive)
        .build()
        .map_err(|err| format!("Invalid regex pattern: {err}"))
}

fn compile_glob_set(raw: &str, label: &str) -> Result<Option<GlobSet>, String> {
    let mut builder = GlobSetBuilder::new();
    let mut has_patterns = false;

    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let normalized = trimmed.replace('\\', "/");
        let cleaned = normalized.strip_prefix("./").unwrap_or(&normalized);
        if cleaned.is_empty() {
            continue;
        }
        let glob =
            Glob::new(cleaned).map_err(|err| format!("Invalid {label} glob '{trimmed}': {err}"))?;
        builder.add(glob);
        if !cleaned.contains('/') {
            let nested_pattern = format!("**/{cleaned}");
            let nested_glob = Glob::new(&nested_pattern)
                .map_err(|err| format!("Invalid {label} glob '{trimmed}': {err}"))?;
            builder.add(nested_glob);
        }
        has_patterns = true;
    }

    if !has_patterns {
        return Ok(None);
    }

    builder
        .build()
        .map(Some)
        .map_err(|err| format!("Invalid {label} glob set: {err}"))
}

fn matches_glob_filters(
    relative_path: &str,
    include: Option<&GlobSet>,
    exclude: Option<&GlobSet>,
) -> bool {
    if let Some(inc) = include
        && !inc.is_match(relative_path)
    {
        return false;
    }
    if let Some(exc) = exclude
        && exc.is_match(relative_path)
    {
        return false;
    }
    true
}

/// Synchronously searches text files under `root` for `query` according to `opts`.
/// Returns an empty vector gracefully when the regex or glob patterns are invalid.
pub fn search_workspace_sync(root: &Path, query: &str, opts: &SearchOptions) -> Vec<SearchMatch> {
    if query.is_empty() || opts.max_results == 0 || !root.is_dir() {
        return Vec::new();
    }

    let Ok(include_set) = compile_glob_set(&opts.include_glob, "include") else {
        return Vec::new();
    };
    let Ok(exclude_set) = compile_glob_set(&opts.exclude_glob, "exclude") else {
        return Vec::new();
    };
    let regex = if opts.use_regex || opts.whole_word {
        match compile_search_regex(query, opts) {
            Ok(re) => Some(re),
            Err(_) => return Vec::new(),
        }
    } else {
        None
    };

    let query_lower_ascii = query.is_ascii().then(|| query.to_ascii_lowercase());
    let query_lower_chars: Vec<char> = query.chars().flat_map(|c| c.to_lowercase()).collect();

    let mut matches = Vec::new();
    search_dir_recursive(
        root,
        root,
        query,
        query_lower_ascii.as_deref(),
        &query_lower_chars,
        regex.as_ref(),
        include_set.as_ref(),
        exclude_set.as_ref(),
        opts,
        &mut matches,
    );
    matches
}

/// Asynchronously searches text files under `root` using the shared Tokio runtime,
/// delivering results via an `async_channel::Receiver`.
pub fn search_workspace_channel(
    root: PathBuf,
    query: String,
    opts: SearchOptions,
) -> OkureResult<async_channel::Receiver<Vec<SearchMatch>>> {
    spawn_tokio_channel(move |tx| async move {
        let joined =
            tokio::task::spawn_blocking(move || search_workspace_sync(&root, &query, &opts)).await;
        if let Ok(results) = joined {
            let _ = tx.send(results).await;
        }
    })
}

/// Synchronously replaces all matches of `query` with `replacement` across workspace files
/// under `root`, skipping ignored directories, binaries, non-UTF-8 files, and files over 2 MB.
/// All writes are confined inside `root` and performed via atomic temp-file rename.
pub fn replace_in_workspace_sync(
    root: &Path,
    query: &str,
    replacement: &str,
    opts: &SearchOptions,
) -> Result<ReplaceSummary, String> {
    if query.is_empty() {
        return Err("Search query cannot be empty".to_string());
    }
    let canonical_root = canonical_workspace_root(root)?;
    let regex = compile_search_regex(query, opts)?;
    let include_set = compile_glob_set(&opts.include_glob, "include")?;
    let exclude_set = compile_glob_set(&opts.exclude_glob, "exclude")?;

    let mut summary = ReplaceSummary::default();
    replace_dir_recursive(
        &canonical_root,
        &canonical_root,
        &regex,
        replacement,
        opts.use_regex,
        include_set.as_ref(),
        exclude_set.as_ref(),
        &mut summary,
    )?;
    Ok(summary)
}

/// Asynchronously replaces matches across workspace files under `root` using the shared
/// Tokio runtime, delivering the result via an `async_channel::Receiver`.
pub fn replace_in_workspace_channel(
    root: PathBuf,
    query: String,
    replacement: String,
    opts: SearchOptions,
) -> OkureResult<async_channel::Receiver<Result<ReplaceSummary, String>>> {
    spawn_tokio_channel(move |tx| async move {
        let joined = tokio::task::spawn_blocking(move || {
            replace_in_workspace_sync(&root, &query, &replacement, &opts)
        })
        .await;
        let result = match joined {
            Ok(res) => res,
            Err(err) => Err(format!("Replace task failed: {err}")),
        };
        let _ = tx.send(result).await;
    })
}

fn should_skip_search_dir(name: &str) -> bool {
    IGNORED_SEARCH_DIRS.contains(&name)
}

fn collect_sorted_entries(dir: &Path) -> Option<Vec<(bool, String, PathBuf)>> {
    let read_dir = fs::read_dir(dir).ok()?;
    let mut entries: Vec<(bool, String, PathBuf)> = read_dir
        .filter_map(|res| res.ok())
        .filter_map(|entry| {
            let file_type = entry.file_type().ok()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if file_type.is_dir() {
                if should_skip_search_dir(&name) {
                    return None;
                }
                return Some((true, name, entry.path()));
            }
            if file_type.is_file() {
                return Some((false, name, entry.path()));
            }
            None
        })
        .collect();

    entries.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.to_lowercase().cmp(&b.1.to_lowercase()))
            .then_with(|| a.1.cmp(&b.1))
    });
    Some(entries)
}

#[allow(clippy::too_many_arguments)]
fn search_dir_recursive(
    root: &Path,
    dir: &Path,
    query: &str,
    query_lower_ascii: Option<&str>,
    query_lower_chars: &[char],
    regex: Option<&Regex>,
    include_set: Option<&GlobSet>,
    exclude_set: Option<&GlobSet>,
    opts: &SearchOptions,
    out: &mut Vec<SearchMatch>,
) {
    if out.len() >= opts.max_results {
        return;
    }

    let Some(entries) = collect_sorted_entries(dir) else {
        return;
    };

    for (is_dir, name, path) in entries {
        if out.len() >= opts.max_results {
            return;
        }
        if is_dir {
            search_dir_recursive(
                root,
                &path,
                query,
                query_lower_ascii,
                query_lower_chars,
                regex,
                include_set,
                exclude_set,
                opts,
                out,
            );
            continue;
        }

        let relative_path = path
            .strip_prefix(root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or(name);
        if !matches_glob_filters(&relative_path, include_set, exclude_set) {
            continue;
        }

        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if metadata.len() > MAX_SEARCH_FILE_BYTES {
            continue;
        }

        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let check_len = bytes.len().min(BINARY_CHECK_BYTES);
        if bytes[..check_len].contains(&0) {
            continue;
        }

        let text = String::from_utf8_lossy(&bytes);
        for (line_idx, line) in text.lines().enumerate() {
            if out.len() >= opts.max_results {
                return;
            }
            let found = if let Some(re) = regex {
                re.find(line).map(|m| {
                    let char_start = line[..m.start()].chars().count();
                    let match_len = m.as_str().chars().count();
                    (char_start, match_len)
                })
            } else {
                find_match_in_line(
                    line,
                    query,
                    query_lower_ascii,
                    query_lower_chars,
                    opts.case_sensitive,
                )
            };
            if let Some((char_start, match_len)) = found {
                out.push(SearchMatch {
                    path: path.clone(),
                    relative_path: relative_path.clone(),
                    line: line_idx + 1,
                    column: char_start + 1,
                    line_text: trim_line_around_match(line, char_start, match_len),
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn replace_dir_recursive(
    root: &Path,
    dir: &Path,
    regex: &Regex,
    replacement: &str,
    use_regex: bool,
    include_set: Option<&GlobSet>,
    exclude_set: Option<&GlobSet>,
    summary: &mut ReplaceSummary,
) -> Result<(), String> {
    let Some(entries) = collect_sorted_entries(dir) else {
        return Ok(());
    };

    for (is_dir, name, path) in entries {
        if is_dir {
            replace_dir_recursive(
                root,
                &path,
                regex,
                replacement,
                use_regex,
                include_set,
                exclude_set,
                summary,
            )?;
            continue;
        }

        let relative_path = path
            .strip_prefix(root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or(name);
        if !matches_glob_filters(&relative_path, include_set, exclude_set) {
            continue;
        }

        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if metadata.len() > MAX_SEARCH_FILE_BYTES {
            continue;
        }

        let Ok(canonical_path) = fs::canonicalize(&path) else {
            continue;
        };
        if !canonical_path.starts_with(root) {
            continue;
        }

        let Ok(bytes) = fs::read(&canonical_path) else {
            continue;
        };
        let check_len = bytes.len().min(BINARY_CHECK_BYTES);
        if bytes[..check_len].contains(&0) {
            continue;
        }

        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };

        let count = regex.find_iter(&text).count();
        if count == 0 {
            continue;
        }

        let replaced = if use_regex {
            regex.replace_all(&text, replacement)
        } else {
            regex.replace_all(&text, NoExpand(replacement))
        };
        if replaced == text.as_str() {
            continue;
        }

        write_file_atomic(
            &canonical_path,
            root,
            replaced.as_bytes(),
            metadata.permissions(),
        )?;
        summary.files_modified += 1;
        summary.replacements += count;
    }

    Ok(())
}

fn write_file_atomic(
    target: &Path,
    root: &Path,
    contents: &[u8],
    permissions: fs::Permissions,
) -> Result<(), String> {
    if !target.starts_with(root) {
        return Err("Target path escapes workspace root".to_string());
    }
    let parent = target
        .parent()
        .ok_or_else(|| "Target file has no parent directory".to_string())?;
    if !parent.starts_with(root) {
        return Err("Target parent directory escapes workspace root".to_string());
    }

    let pid = std::process::id();
    let mut created: Option<(PathBuf, fs::File)> = None;
    for _ in 0..64 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".okure-replace-{pid}-{seq}.tmp");
        let tmp_path = parent.join(tmp_name);
        if !tmp_path.starts_with(root) {
            return Err("Temporary path escapes workspace root".to_string());
        }
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                created = Some((tmp_path, file));
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("Failed to create temporary file: {err}")),
        }
    }

    let (tmp_path, mut tmp_file) =
        created.ok_or_else(|| "Failed to allocate temporary file for replace".to_string())?;

    let write_result = (|| -> io::Result<()> {
        tmp_file.write_all(contents)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        let _ = fs::set_permissions(&tmp_path, permissions);
        fs::rename(&tmp_path, target)?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to write updated file '{}': {err}",
            target.display()
        ));
    }

    Ok(())
}

fn find_match_in_line(
    line: &str,
    query: &str,
    query_lower_ascii: Option<&str>,
    query_lower_chars: &[char],
    case_sensitive: bool,
) -> Option<(usize, usize)> {
    if case_sensitive {
        let byte_idx = line.find(query)?;
        let char_start = line[..byte_idx].chars().count();
        let char_len = query.chars().count();
        return Some((char_start, char_len));
    }

    if let Some(q_ascii) = query_lower_ascii
        && line.is_ascii()
    {
        let line_lower = line.to_ascii_lowercase();
        let byte_idx = line_lower.find(q_ascii)?;
        return Some((byte_idx, q_ascii.len()));
    }

    let line_chars: Vec<char> = line.chars().collect();
    for start in 0..line_chars.len() {
        let mut qi = 0;
        let mut end = start;
        while end < line_chars.len() && qi < query_lower_chars.len() {
            let mut matched = true;
            for lc in line_chars[end].to_lowercase() {
                if qi >= query_lower_chars.len() || lc != query_lower_chars[qi] {
                    matched = false;
                    break;
                }
                qi += 1;
            }
            if !matched {
                break;
            }
            end += 1;
        }
        if qi == query_lower_chars.len() {
            return Some((start, end - start));
        }
    }
    None
}

fn trim_line_around_match(line: &str, match_start: usize, match_len: usize) -> String {
    let trimmed = line.trim_end();
    let chars: Vec<char> = trimmed.chars().collect();
    let total = chars.len();
    if total <= MAX_LINE_TEXT_CHARS {
        return trimmed.to_string();
    }

    let (start, end) = if match_len >= MAX_LINE_TEXT_CHARS {
        let s = match_start.min(total);
        let e = s.saturating_add(MAX_LINE_TEXT_CHARS).min(total);
        (s, e)
    } else {
        let context_before = MAX_LINE_TEXT_CHARS / 3;
        let mut s = match_start.saturating_sub(context_before);
        let mut e = s.saturating_add(MAX_LINE_TEXT_CHARS).min(total);
        let match_end = match_start.saturating_add(match_len).min(total);
        if match_end > e {
            e = match_end;
            s = e.saturating_sub(MAX_LINE_TEXT_CHARS);
        } else if e == total {
            s = e.saturating_sub(MAX_LINE_TEXT_CHARS);
        }
        (s, e)
    };

    let mut out = String::with_capacity(MAX_LINE_TEXT_CHARS + 6);
    if start > 0 {
        out.push('…');
    }
    for &ch in &chars[start..end] {
        out.push(ch);
    }
    if end < total {
        out.push('…');
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "okure-ide-workspace-{label}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_node(root: &Path, rel: &str, is_dir: bool) -> WorkspaceNode {
        let path = root.join(rel);
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let extension = if is_dir {
            None
        } else {
            path.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
        };
        WorkspaceNode {
            path,
            name,
            relative_path: rel.to_string(),
            is_dir,
            depth: rel.matches('/').count(),
            git_status: None,
            extension,
        }
    }

    #[test]
    fn crud_create_rename_duplicate_delete_lifecycle() {
        let ws = TempDir::new("crud");
        let root = ws.path();

        let dir = create_folder(root, "src", root).unwrap();
        assert!(dir.is_dir());

        let file = create_file(&dir, "main.rs", root).unwrap();
        assert!(file.is_file());
        fs::write(&file, "fn main() {}\n").unwrap();

        // Duplicate with extension -> copy, copy 2
        let copy1 = duplicate_file(&file, root).unwrap();
        assert_eq!(copy1.file_name().unwrap().to_str().unwrap(), "main copy.rs");
        assert_eq!(fs::read_to_string(&copy1).unwrap(), "fn main() {}\n");

        let copy2 = duplicate_file(&file, root).unwrap();
        assert_eq!(
            copy2.file_name().unwrap().to_str().unwrap(),
            "main copy 2.rs"
        );

        // Duplicate without extension
        let no_ext = create_file(&dir, "Makefile", root).unwrap();
        let no_ext_copy = duplicate_file(&no_ext, root).unwrap();
        assert_eq!(
            no_ext_copy.file_name().unwrap().to_str().unwrap(),
            "Makefile copy"
        );

        // Rename file
        let renamed = rename_entry(&copy1, "app.rs", root).unwrap();
        assert!(!copy1.exists());
        assert!(renamed.is_file());
        assert_eq!(fs::read_to_string(&renamed).unwrap(), "fn main() {}\n");

        // Delete file & folder
        delete_entry(&renamed, root).unwrap();
        assert!(!renamed.exists());

        delete_entry(&dir, root).unwrap();
        assert!(!dir.exists());
    }

    #[test]
    fn crud_rejects_invalid_names_traversal_and_root_delete() {
        let ws = TempDir::new("confinement");
        let outside = TempDir::new("outside");
        let root = ws.path();

        // Empty / dot / separators
        for bad in ["", "   ", ".", "..", "a/b", "a\\b", "../evil.rs", "x\0y"] {
            assert!(
                create_file(root, bad, root).is_err(),
                "expected err for {bad:?}"
            );
            assert!(
                create_folder(root, bad, root).is_err(),
                "expected err for {bad:?}"
            );
        }

        // Parent escaping workspace root
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "nope").unwrap();

        assert!(create_file(outside.path(), "hack.txt", root).is_err());
        assert!(create_folder(outside.path(), "hack_dir", root).is_err());
        assert!(rename_entry(&outside_file, "renamed.txt", root).is_err());
        assert!(duplicate_file(&outside_file, root).is_err());
        assert!(delete_entry(&outside_file, root).is_err());
        assert!(outside_file.exists());

        // Path traversal via ..
        let escaped_parent = root.join("..").join(outside.path().file_name().unwrap());
        assert!(create_file(&escaped_parent, "escape.txt", root).is_err());

        // Refusing to delete or rename workspace root itself
        assert!(delete_entry(root, root).is_err());
        assert!(rename_entry(root, "new_root", root).is_err());
        assert!(duplicate_file(root, root).is_err());

        // Invalid rename target name
        let file = create_file(root, "ok.txt", root).unwrap();
        assert!(rename_entry(&file, "", root).is_err());
        assert!(rename_entry(&file, "sub/ok.txt", root).is_err());
        assert!(rename_entry(&file, "..", root).is_err());
        assert!(file.exists());
    }

    #[cfg(unix)]
    #[test]
    fn crud_rejects_symlink_escaping_workspace_root() {
        let ws = TempDir::new("symlink-ws");
        let outside = TempDir::new("symlink-outside");
        let root = ws.path();

        let outside_file = outside.path().join("target.txt");
        fs::write(&outside_file, "external").unwrap();

        let link_file = root.join("escape_link.txt");
        std::os::unix::fs::symlink(&outside_file, &link_file).unwrap();

        let link_dir = root.join("escape_dir");
        std::os::unix::fs::symlink(outside.path(), &link_dir).unwrap();

        assert!(create_file(&link_dir, "bad.txt", root).is_err());
        assert!(rename_entry(&link_file, "bad.txt", root).is_err());
        assert!(duplicate_file(&link_file, root).is_err());
        assert!(delete_entry(&link_file, root).is_err());
        assert!(outside_file.exists());
    }

    #[test]
    fn fuzzy_finder_empty_and_ranked_matches() {
        let root = Path::new("/ws");
        let nodes = vec![
            make_node(root, "src", true),
            make_node(root, "src/main.rs", false),
            make_node(root, "src/domain.rs", false),
            make_node(root, "src/ide_workspace.rs", false),
            make_node(root, "src/main_helper.rs", false),
            make_node(root, "README.md", false),
            make_node(root, "main.rs", false),
        ];

        // Empty query skips dirs, sorts by relative_path asc, respects limit
        let empty = fuzzy_find_workspace_files("  ", &nodes, 3);
        assert_eq!(empty.len(), 3);
        assert_eq!(empty[0].relative_path, "README.md");
        assert_eq!(empty[1].relative_path, "main.rs");
        assert_eq!(empty[2].relative_path, "src/domain.rs");

        // Exact filename match ranks above prefix & substring; tie broken by relative_path asc
        let hits = fuzzy_find_workspace_files("main.rs", &nodes, 5);
        assert_eq!(hits[0].relative_path, "main.rs");
        assert_eq!(hits[1].relative_path, "src/main.rs");

        let partial = fuzzy_find_workspace_files("main", &nodes, 5);
        assert_eq!(partial[0].relative_path, "main.rs");
        assert_eq!(partial[1].relative_path, "src/main.rs");
        assert_eq!(partial[2].relative_path, "src/main_helper.rs");
        assert_eq!(partial[3].relative_path, "src/domain.rs");

        // Subsequence match on word boundaries
        let sub = fuzzy_find_workspace_files("iws", &nodes, 5);
        assert_eq!(sub.len(), 1);
        assert_eq!(sub[0].relative_path, "src/ide_workspace.rs");

        // Path-qualified query
        let path_q = fuzzy_find_workspace_files("src/main", &nodes, 5);
        assert_eq!(path_q[0].relative_path, "src/main.rs");
    }

    #[test]
    fn search_case_sensitivity_ignored_dirs_binary_and_positions() {
        let ws = TempDir::new("search");
        let root = ws.path();

        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/alpha.rs"),
            "first line\nsecond Needle line\nthird needle line\n",
        )
        .unwrap();

        // Ignored directories must be skipped
        for ignored in [
            ".git",
            "target",
            "node_modules",
            ".venv",
            "venv",
            "__pycache__",
            ".mypy_cache",
            ".pytest_cache",
        ] {
            let dir = root.join(ignored);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("hit.txt"), "needle inside ignored dir\n").unwrap();
        }

        // Binary file with NUL byte in first 4 KB must be skipped
        let mut bin = vec![0_u8; 64];
        bin.extend_from_slice(b"needle in binary");
        fs::write(root.join("src/blob.bin"), bin).unwrap();

        // Case-insensitive search
        let ci_opts = SearchOptions::default();
        let ci_hits = search_workspace_sync(root, "needle", &ci_opts);
        assert_eq!(ci_hits.len(), 2);
        assert_eq!(ci_hits[0].relative_path, "src/alpha.rs");
        assert_eq!(ci_hits[0].line, 2);
        assert_eq!(ci_hits[0].column, 8);
        assert_eq!(ci_hits[1].line, 3);
        assert_eq!(ci_hits[1].column, 7);

        // Case-sensitive search
        let cs_opts = SearchOptions {
            case_sensitive: true,
            max_results: 300,
            ..Default::default()
        };
        let cs_hits = search_workspace_sync(root, "Needle", &cs_opts);
        assert_eq!(cs_hits.len(), 1);
        assert_eq!(cs_hits[0].line, 2);
        assert_eq!(cs_hits[0].column, 8);

        // Empty query returns empty
        assert!(search_workspace_sync(root, "", &ci_opts).is_empty());

        // Async channel search matches sync results
        let rx =
            search_workspace_channel(root.to_path_buf(), "Needle".to_string(), cs_opts).unwrap();
        let async_hits = rx.recv_blocking().unwrap();
        assert_eq!(async_hits, cs_hits);
    }

    #[test]
    fn search_trims_long_lines_and_respects_max_results_and_size_limit() {
        let ws = TempDir::new("search-limits");
        let root = ws.path();

        let prefix = "a".repeat(250);
        let suffix = "b".repeat(250);
        fs::write(
            root.join("long.txt"),
            format!("{prefix}MARKER{suffix}\nMARKER second\nMARKER third\n"),
        )
        .unwrap();

        // File > 2 MB must be skipped
        let huge = vec![b'x'; (2 * 1024 * 1024) + 128];
        fs::write(root.join("huge.txt"), huge).unwrap();

        let hits = search_workspace_sync(
            root,
            "MARKER",
            &SearchOptions {
                case_sensitive: true,
                max_results: 2,
                ..Default::default()
            },
        );
        assert_eq!(hits.len(), 2);
        assert!(hits[0].line_text.contains("MARKER"));
        assert!(hits[0].line_text.starts_with('…'));
        assert!(hits[0].line_text.ends_with('…'));
        assert_eq!(hits[0].column, 251);
        assert_eq!(hits[1].line, 2);
    }

    #[test]
    fn validate_search_query_reports_invalid_regex_and_globs() {
        let valid_regex = SearchOptions {
            use_regex: true,
            include_glob: "*.rs, src/**/*.py".to_string(),
            exclude_glob: "tests/**, *.min.js".to_string(),
            ..Default::default()
        };
        assert!(validate_search_query(r"fn\s+\w+", &valid_regex).is_ok());

        let bad_regex = SearchOptions {
            use_regex: true,
            ..Default::default()
        };
        assert!(validate_search_query("[unclosed", &bad_regex).is_err());

        // Plain mode treats brackets as literal characters
        let plain = SearchOptions::default();
        assert!(validate_search_query("[unclosed", &plain).is_ok());

        let bad_include = SearchOptions {
            include_glob: "[bad".to_string(),
            ..Default::default()
        };
        assert!(validate_search_query("needle", &bad_include).is_err());

        let bad_exclude = SearchOptions {
            exclude_glob: "ok.rs, [bad".to_string(),
            ..Default::default()
        };
        assert!(validate_search_query("needle", &bad_exclude).is_err());
    }

    #[test]
    fn search_regex_whole_word_and_globs() {
        let ws = TempDir::new("search-advanced");
        let root = ws.path();

        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(
            root.join("src/main.rs"),
            "let foo = 1;\nlet foobar = 2;\nlet item_42 = 3;\n",
        )
        .unwrap();
        fs::write(root.join("src/script.py"), "foo = 1\nfoobar = 2\n").unwrap();
        fs::write(root.join("src/bundle.min.js"), "foo = 99;\n").unwrap();
        fs::write(root.join("tests/test_main.rs"), "let foo = 0;\n").unwrap();

        // Regex search with invalid pattern returns empty gracefully
        let bad_opts = SearchOptions {
            use_regex: true,
            ..Default::default()
        };
        assert!(search_workspace_sync(root, "(unclosed", &bad_opts).is_empty());

        // Valid regex search
        let re_opts = SearchOptions {
            use_regex: true,
            case_sensitive: true,
            ..Default::default()
        };
        let re_hits = search_workspace_sync(root, r"item_\d+", &re_opts);
        assert_eq!(re_hits.len(), 1);
        assert_eq!(re_hits[0].relative_path, "src/main.rs");
        assert_eq!(re_hits[0].line, 3);
        assert_eq!(re_hits[0].column, 5);

        // Whole-word plain search (escapes regex metacharacters too)
        let ww_opts = SearchOptions {
            whole_word: true,
            include_glob: "*.rs, *.py".to_string(),
            exclude_glob: "tests/**, *.min.js".to_string(),
            ..Default::default()
        };
        let ww_hits = search_workspace_sync(root, "foo", &ww_opts);
        assert_eq!(ww_hits.len(), 2);
        assert_eq!(ww_hits[0].relative_path, "src/main.rs");
        assert_eq!(ww_hits[0].line, 1);
        assert_eq!(ww_hits[1].relative_path, "src/script.py");
        assert_eq!(ww_hits[1].line, 1);

        // Whole-word + regex alternation
        let ww_re_opts = SearchOptions {
            use_regex: true,
            whole_word: true,
            include_glob: "*.rs".to_string(),
            exclude_glob: "tests/**".to_string(),
            ..Default::default()
        };
        let ww_re_hits = search_workspace_sync(root, "foo|item_42", &ww_re_opts);
        assert_eq!(ww_re_hits.len(), 2);
        assert_eq!(ww_re_hits[0].line, 1);
        assert_eq!(ww_re_hits[1].line, 3);
    }

    #[test]
    fn search_include_and_exclude_glob_invalid_returns_empty() {
        let ws = TempDir::new("search-bad-glob");
        let root = ws.path();
        fs::write(root.join("a.rs"), "needle\n").unwrap();

        let bad_inc = SearchOptions {
            include_glob: "[unclosed".to_string(),
            ..Default::default()
        };
        assert!(search_workspace_sync(root, "needle", &bad_inc).is_empty());

        let bad_exc = SearchOptions {
            exclude_glob: "{unclosed".to_string(),
            ..Default::default()
        };
        assert!(search_workspace_sync(root, "needle", &bad_exc).is_empty());
    }

    #[test]
    fn replace_in_workspace_plain_and_regex_and_validation() {
        let ws = TempDir::new("replace");
        let root = ws.path();

        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("node_modules")).unwrap();
        fs::write(root.join("src/a.rs"), "let val = foo;\nlet other = foo;\n").unwrap();
        fs::write(root.join("src/b.txt"), "foo here\nfoobar\n").unwrap();
        fs::write(root.join("node_modules/skip.js"), "foo\n").unwrap();
        let mut bin = vec![0_u8; 32];
        bin.extend_from_slice(b"foo");
        fs::write(root.join("src/blob.bin"), bin).unwrap();

        // Rejects empty query and invalid regex/glob
        assert!(replace_in_workspace_sync(root, "", "bar", &SearchOptions::default()).is_err());
        assert!(
            replace_in_workspace_sync(
                root,
                "[bad",
                "bar",
                &SearchOptions {
                    use_regex: true,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            replace_in_workspace_sync(
                root,
                "foo",
                "bar",
                &SearchOptions {
                    include_glob: "[bad".to_string(),
                    ..Default::default()
                }
            )
            .is_err()
        );

        // Plain replacement with whole_word must NOT expand `$1`
        let plain_opts = SearchOptions {
            whole_word: true,
            include_glob: "*.rs, *.txt".to_string(),
            ..Default::default()
        };
        let summary = replace_in_workspace_sync(root, "foo", "$1_bar", &plain_opts).unwrap();
        assert_eq!(
            summary,
            ReplaceSummary {
                files_modified: 2,
                replacements: 3,
            }
        );
        assert_eq!(
            fs::read_to_string(root.join("src/a.rs")).unwrap(),
            "let val = $1_bar;\nlet other = $1_bar;\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("src/b.txt")).unwrap(),
            "$1_bar here\nfoobar\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("node_modules/skip.js")).unwrap(),
            "foo\n"
        );

        // Regex replacement expands capture groups via channel
        fs::write(root.join("src/c.rs"), "fn old_alpha()\nfn old_beta()\n").unwrap();
        let rx = replace_in_workspace_channel(
            root.to_path_buf(),
            r"old_(\w+)".to_string(),
            "new_$1".to_string(),
            SearchOptions {
                use_regex: true,
                include_glob: "*.rs".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let re_summary = rx.recv_blocking().unwrap().unwrap();
        assert_eq!(
            re_summary,
            ReplaceSummary {
                files_modified: 1,
                replacements: 2,
            }
        );
        assert_eq!(
            fs::read_to_string(root.join("src/c.rs")).unwrap(),
            "fn new_alpha()\nfn new_beta()\n"
        );
    }

    #[test]
    fn move_entry_succeeds_and_rejects_cycles_collisions_and_escapes() {
        let ws = TempDir::new("move-ws");
        let outside = TempDir::new("move-outside");
        let root = ws.path();

        let dir_a = create_folder(root, "dir_a", root).unwrap();
        let dir_b = create_folder(root, "dir_b", root).unwrap();
        let sub_a = create_folder(&dir_a, "sub", root).unwrap();
        let file = create_file(&dir_a, "note.txt", root).unwrap();
        fs::write(&file, "hello").unwrap();

        // Move file from dir_a to dir_b
        let moved = move_entry(&file, &dir_b, root).unwrap();
        assert_eq!(moved, dir_b.join("note.txt"));
        assert!(!file.exists());
        assert_eq!(fs::read_to_string(&moved).unwrap(), "hello");

        // Collision at destination must fail
        let dup = create_file(&dir_a, "note.txt", root).unwrap();
        fs::write(&dup, "other").unwrap();
        assert!(move_entry(&dup, &dir_b, root).is_err());
        assert!(dup.exists());
        assert_eq!(fs::read_to_string(&moved).unwrap(), "hello");

        // Moving workspace root must fail
        assert!(move_entry(root, &dir_b, root).is_err());

        // Moving into non-directory must fail
        assert!(move_entry(&dup, &moved, root).is_err());

        // Moving directory into itself or its own descendant must fail
        assert!(move_entry(&dir_a, &dir_a, root).is_err());
        assert!(move_entry(&dir_a, &sub_a, root).is_err());

        // Escaping workspace root must fail
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "nope").unwrap();
        assert!(move_entry(&dup, outside.path(), root).is_err());
        assert!(move_entry(&outside_file, &dir_b, root).is_err());

        // Moving sibling directory with shared prefix should succeed
        let dir_a_copy = create_folder(root, "dir_a_2", root).unwrap();
        let moved_dir = move_entry(&dir_a_copy, &dir_a, root).unwrap();
        assert_eq!(moved_dir, dir_a.join("dir_a_2"));
        assert!(moved_dir.is_dir());
    }
}
