//! # Filesystem tools: list, read, write, grep
//!
//! These are the safe file operations exposed to the agent. Every function
//! validates paths through [`super::path`], skips heavy directories, and caps
//! output so a huge repository cannot flood the model's context window.
//!
//! ## References
//!
//! - Regex in Rust: <https://docs.rs/regex/latest/regex/>
//! - `walkdir` for recursive traversal: <https://docs.rs/walkdir/latest/walkdir/>
//! - Path traversal attack: <https://owasp.org/www-community/attacks/Path_Traversal>

use super::gitignore::GitIgnore;
use super::path::{canonical_root, ensure_canonical_within_root, resolve_in_root};
use super::text::{truncate, truncate_to};
use crate::constants::tools::{
    BINARY_SNIFF_BYTES, DUPLICATE_EDIT_ENDING_LINES, DUPLICATE_EDIT_MAX_PREFIX_LINES,
    DUPLICATE_EDIT_MIN_FILE_LINES, DUPLICATE_EDIT_NEW_DIVISOR, DUPLICATE_EDIT_OLD_DIVISOR,
    GREP_MAX_DEPTH, MAX_CLOSEST_LINES, MAX_LISTED_FILES, SKIPPED_DIRS, SKIPPED_ROOT_DIRS,
};
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use walkdir::{DirEntry, WalkDir};

/// Whether a recursive walk skips this directory: a cache or dependency tree
/// anywhere, or a build or data directory directly under the workspace root.
fn is_skipped_dir(directory: &Path, workspace: &Path) -> bool {
    let name = directory
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_default();

    SKIPPED_DIRS.contains(&name.as_ref()) || is_skipped_root_dir(directory, workspace, &name)
}

/// Whether `directory` sits directly under the workspace root and is named
/// like build output or data.
fn is_skipped_root_dir(directory: &Path, workspace: &Path, name: &str) -> bool {
    directory.parent() == Some(workspace) && SKIPPED_ROOT_DIRS.contains(&name)
}

/// Return `path` relative to the workspace root for display.
///
/// `entry.path()` comes from a walk rooted at the canonical directory, so it is
/// absolute even when the caller supplied a relative `root` like `"."`. Always
/// strip against the canonical root first, then fall back to the raw root.
fn relative_to_root<'a>(path: &'a Path, root: &Path, canonical_root: &Path) -> &'a Path {
    path.strip_prefix(canonical_root)
        .or_else(|_| path.strip_prefix(root))
        .unwrap_or(path)
}

/// Build a recursive directory walker that skips the directories
/// [`is_skipped_dir`] names and paths ignored by the workspace `.gitignore`.
/// The directory the walk starts in is never skipped, so asking for `data`
/// or `book/book` explicitly still lists it.
///
/// # Arguments
/// - `start`: canonical directory to walk.
/// - `workspace`: canonical workspace root.
/// - `max_depth`: maximum recursion depth.
///
/// # Returns
/// An iterator over directory entries.
fn walker<'a>(
    start: &'a Path,
    workspace: &'a Path,
    max_depth: usize,
) -> impl Iterator<Item = Result<DirEntry, walkdir::Error>> + 'a {
    let gitignore = GitIgnore::load(workspace);

    WalkDir::new(start)
        .max_depth(max_depth)
        .follow_links(false)
        .into_iter()
        .filter_entry(move |entry| is_walked(entry, workspace, &gitignore))
}

/// Whether the walk enters or yields `entry`: everything except a skipped
/// directory or a `.gitignore`-ignored path below the start of the walk.
fn is_walked(entry: &DirEntry, workspace: &Path, gitignore: &GitIgnore) -> bool {
    if entry.depth() == 0 {
        return true;
    }

    if entry.file_type().is_dir() && is_skipped_dir(entry.path(), workspace) {
        return false;
    }

    let relative = entry.path().strip_prefix(workspace).unwrap_or(entry.path());
    !gitignore.is_ignored(relative, entry.file_type().is_dir())
}

/// Whether a walk item is a file, or an error that must reach the caller.
fn is_file_or_error(entry: &Result<DirEntry>) -> bool {
    entry
        .as_ref()
        .map_or(true, |entry| entry.file_type().is_file())
}

/// Whether a walk item is a file, a directory, or an error that must reach
/// the caller. The starting directory itself is never listed.
fn is_listed_entry(entry: &Result<DirEntry>) -> bool {
    entry.as_ref().map_or(true, |entry| {
        entry.depth() > 0 && (entry.file_type().is_file() || entry.file_type().is_dir())
    })
}

/// The model's `path` resolved inside the workspace in canonical form, or an
/// error when it is not a directory or escapes the workspace.
fn canonical_directory(root: &Path, path: &str) -> Result<PathBuf> {
    let directory = resolve_in_root(root, path)?;
    let directory = directory_only(directory)?;

    ensure_canonical_within_root(root, &directory)
}

/// `directory` unchanged when it is a directory, else an error.
fn directory_only(directory: PathBuf) -> Result<PathBuf> {
    if !directory.is_dir() {
        bail!("not a directory: {}", directory.display());
    }

    Ok(directory)
}

/// The model's `path` resolved inside the workspace in canonical form, or an
/// error when it is not a file or escapes the workspace.
fn canonical_file(root: &Path, path: &str) -> Result<PathBuf> {
    let file = resolve_in_root(root, path)?;
    let file = file_only(file)?;

    ensure_canonical_within_root(root, &file)
}

/// `file` unchanged when it is a file, else an error.
fn file_only(file: PathBuf) -> Result<PathBuf> {
    if !file.is_file() {
        bail!("not a file: {}", file.display());
    }

    Ok(file)
}

/// `file` unchanged unless it is a symlink. `action` names the refused
/// operation in the error, such as `write` or `edit`.
fn refuse_symlink(file: PathBuf, action: &str) -> Result<PathBuf> {
    let is_symlink =
        fs::symlink_metadata(&file).is_ok_and(|metadata| metadata.file_type().is_symlink());

    if is_symlink {
        bail!("refusing to {action} through symlink: {}", file.display());
    }

    Ok(file)
}

/// The note after a listing or a search: what was not found when `count` is
/// zero, a truncation note when `count` reached `limit`, else nothing.
fn closing_note(count: usize, limit: usize, nothing_found: &str, unit: &str) -> String {
    match (count, count == limit) {
        (0, _) => format!("({nothing_found})\n"),
        (_, true) => format!("... (truncated at {limit} {unit})\n"),
        (_, false) => String::new(),
    }
}

/// List files and directories under a path as a human-readable string.
///
/// # Arguments
/// - `root`: workspace root used for path safety.
/// - `path`: relative directory to list.
/// - `max_depth`: maximum recursion depth.
///
/// # Returns
/// One line per entry: relative path and byte size for files, or
/// `relative/ (directory)` for directories.
pub(crate) fn list_files(root: &Path, path: &str, max_depth: usize) -> Result<String> {
    let directory = canonical_directory(root, path)?;
    let canonical_root = canonical_root(root)?;

    // The walk is lazy, so it stops at the first error or at the listing limit.
    let entries: Vec<DirEntry> = walker(&directory, &canonical_root, max_depth)
        .map(|entry| entry.context("walkdir error"))
        .filter(is_listed_entry)
        .take(MAX_LISTED_FILES)
        .collect::<Result<_>>()?;

    Ok(truncate(listing_text(&entries, root, &canonical_root)))
}

/// One line per entry with its relative path and size, then the closing note.
fn listing_text(entries: &[DirEntry], root: &Path, canonical_root: &Path) -> String {
    let mut listing: String = entries
        .iter()
        .map(|entry| listing_line(entry, root, canonical_root))
        .collect();

    listing.push_str(&closing_note(
        entries.len(),
        MAX_LISTED_FILES,
        "no files found",
        "files",
    ));

    listing
}

/// `path (size bytes)` for a file, or `path/ (directory)` for a directory.
fn listing_line(entry: &DirEntry, root: &Path, canonical_root: &Path) -> String {
    let relative = relative_to_root(entry.path(), root, canonical_root).to_string_lossy();
    if entry.file_type().is_dir() {
        return format!("{relative}/ (directory)\n");
    }
    let size = entry.metadata().map(|metadata| metadata.len()).unwrap_or(0);

    format!("{relative} ({size} bytes)\n")
}

/// The lines of a file that [`read_file`] returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LineRange {
    /// First line to return, counting from 1.
    pub(crate) offset: usize,
    /// Most lines to return; `None` reads on to the end of the file.
    pub(crate) limit: Option<usize>,
}

impl Default for LineRange {
    /// The whole file.
    fn default() -> Self {
        Self {
            offset: 1,
            limit: None,
        }
    }
}

/// Read whole lines of a text file, as many as fit in `max_chars`.
///
/// The text is returned exactly as stored, so it can be copied into an
/// `old_string`. The header names the lines returned and the file's line
/// count, and a read that stops before the end says which `offset` reads on.
///
/// # Arguments
/// - `root`: workspace root used for path safety.
/// - `path`: relative file path.
/// - `range`: the first line and the most lines to return.
/// - `max_chars`: most bytes of file text to return; a first line longer
///   than that is cut.
///
/// # Returns
/// A header line, the lines, and the offset to read on from when lines are
/// left.
pub(crate) fn read_file(
    root: &Path,
    path: &str,
    range: LineRange,
    max_chars: usize,
) -> Result<String> {
    let file = canonical_file(root, path)?;
    let canonical_root = canonical_root(root)?;
    let content = fs::read_to_string(&file).context("failed to read file (may be binary)")?;
    let total = content.split_inclusive('\n').count();
    let first = range.offset.max(1);

    ensure!(
        first <= total.max(1),
        "offset {first} is past the end of {path}, which has {total} lines"
    );

    let shown_path = relative_to_root(&file, root, &canonical_root).display();
    let (text, last) = whole_lines(&content, first, range.limit, max_chars);
    let span = line_span(first, last, total);
    let rest = continuation(&text, last, total);

    Ok(format!("--- {shown_path} ({span}) ---\n{text}{rest}"))
}

/// The whole lines of `content` from line `first` on, at most `limit` of
/// them and at least one, while they fit in `max_chars` bytes; a first line
/// longer than that is cut. Returns the text and the number of its last line.
fn whole_lines(
    content: &str,
    first: usize,
    limit: Option<usize>,
    max_chars: usize,
) -> (String, usize) {
    let most_lines = limit.unwrap_or(usize::MAX).max(1);
    let mut text = String::new();
    let mut last = first - 1;

    for line in content
        .split_inclusive('\n')
        .skip(first - 1)
        .take(most_lines)
    {
        if !text.is_empty() && text.len() + line.len() > max_chars {
            break;
        }

        text.push_str(line);
        last += 1;
    }

    (truncate_to(text, max_chars), last)
}

/// The lines a read returned, such as `lines 1-40 of 120`.
fn line_span(first: usize, last: usize, total: usize) -> String {
    match total {
        0 => "empty file".to_string(),
        _ => format!("lines {first}-{last} of {total}"),
    }
}

/// For a read that stops before line `total`, a line that says how many
/// lines are left and which `offset` reads on; empty otherwise.
fn continuation(text: &str, last: usize, total: usize) -> String {
    if last >= total {
        return String::new();
    }

    let separator = if text.ends_with('\n') { "" } else { "\n" };

    format!(
        "{separator}... {} more lines; read on with offset={}",
        total - last,
        last + 1
    )
}

/// Add `content` to the end of a file, creating it and its parent
/// directories when it does not exist yet. A long file is written in parts
/// this way when one reply cannot hold all of it.
///
/// # Returns
/// A confirmation string with the absolute path, the bytes added and the
/// file's new size.
pub(crate) fn append_file(root: &Path, path: &str, content: &str) -> Result<String> {
    let file = resolve_in_root(root, path)?;
    let file = write_target(root, file)?;

    let mut opened = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file)
        .with_context(|| format!("failed to open {}", file.display()))?;
    opened
        .write_all(content.as_bytes())
        .with_context(|| format!("failed to append to {}", file.display()))?;
    let size = opened.metadata()?.len();

    Ok(format!(
        "✅ appended {} bytes to {path} ({size} bytes now)",
        content.len()
    ))
}

/// Write (or overwrite) a file, creating parent directories as needed.
///
/// # Arguments
/// - `root`: workspace root used for path safety.
/// - `path`: relative file path.
/// - `content`: full file contents.
///
/// # Returns
/// A confirmation string with `path` as given and the byte count.
pub(crate) fn write_file(root: &Path, path: &str, content: &str) -> Result<String> {
    let file = resolve_in_root(root, path)?;
    let file = write_target(root, file)?;

    fs::write(&file, content).with_context(|| format!("failed to write {}", file.display()))?;

    Ok(format!("✅ wrote {path} ({} bytes)", content.len()))
}

/// The path a write goes to: inside the canonical parent directory, which is
/// created first. A path with no parent, such as `/`, is returned unchanged.
fn write_target(root: &Path, file: PathBuf) -> Result<PathBuf> {
    match file.parent() {
        Some(parent) => target_in_parent(root, parent, &file),
        None => Ok(file),
    }
}

/// `file`'s name joined to the canonical form of `parent`, after creating
/// `parent` and checking that it lies inside the workspace.
fn target_in_parent(root: &Path, parent: &Path, file: &Path) -> Result<PathBuf> {
    create_parent_inside_root(root, parent, file)?;
    let canonical_parent = ensure_canonical_within_root(root, parent)?;

    // Parent-directory symlinks are already rejected by canonicalization,
    // but a symlink in the final component would still be followed by
    // `fs::write`. Refuse to write through any existing symlink so the
    // agent can never modify a file outside the workspace.
    let target = canonical_parent.join(file.file_name().unwrap_or_default());

    refuse_symlink(target, "write")
}

/// Create `parent` and its missing ancestors for writing `file`, after
/// checking that the part of `parent` that already exists lies inside the
/// workspace. A symlink that leads outside is refused before any folder is
/// made behind it.
fn create_parent_inside_root(root: &Path, parent: &Path, file: &Path) -> Result<()> {
    ensure_canonical_within_root(root, deepest_existing_ancestor(parent))?;

    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent dirs for {}", file.display()))
}

/// The deepest of `path` and its ancestors that exists, a symlink counted
/// as existing even when its target is missing; `path` itself when none do.
fn deepest_existing_ancestor(path: &Path) -> &Path {
    path.ancestors()
        .find(|ancestor| fs::symlink_metadata(ancestor).is_ok())
        .unwrap_or(path)
}

/// Replace a literal string inside an existing file.
///
/// A coding agent makes most edits by changing a few lines, not by rewriting a
/// whole file, so this is the tool models reach for most. The match is literal
/// (no regex) and must be unique unless `replace_all` is set, which prevents an
/// ambiguous `old_string` from silently editing the wrong place.
///
/// # Arguments
/// - `root`: workspace root used for path safety.
/// - `path`: relative file path.
/// - `old_string`: exact text to find.
/// - `new_string`: replacement text.
/// - `replace_all`: replace every occurrence instead of requiring a unique match.
///
/// # Returns
/// A confirmation string with how many replacements were made.
pub(crate) fn edit_file(
    root: &Path,
    path: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<String> {
    if !resolve_in_root(root, path)?.exists() {
        bail!("{path} does not exist; use write_file to create a new file");
    }
    let file = editable_file(root, path)?;
    refuse_empty_old_string(old_string)?;
    let content = fs::read_to_string(&file).context("failed to read file (may be binary)")?;
    let (old_string, new_string) = with_file_line_endings(&content, old_string, new_string);
    refuse_applied_edit(&content, &old_string, &new_string, path)?;
    let replacements = replacement_count(&content, &old_string, path, replace_all)?;
    refuse_duplicate_document(&content, &old_string, &new_string, path, replace_all)?;

    let updated = replaced_text(&content, &old_string, &new_string, replace_all);
    fs::write(&file, updated).with_context(|| format!("failed to write {}", file.display()))?;

    Ok(edit_summary(path, replacements))
}

/// The canonical path of the file an edit changes, or an error when it is not
/// a file inside the workspace or is a symlink.
fn editable_file(root: &Path, path: &str) -> Result<PathBuf> {
    let file = canonical_file(root, path)?;

    refuse_symlink(file, "edit")
}

/// An error when `old_string` is empty, which would match everywhere.
fn refuse_empty_old_string(old_string: &str) -> Result<()> {
    if old_string.is_empty() {
        bail!(
            "old_string must not be empty: copy the lines to change from read_file; use \
             write_file only to create a new file"
        );
    }

    Ok(())
}

/// `old_string` and `new_string` written with CRLF line endings when
/// `content` uses CRLF and does not contain `old_string` as given, else both
/// unchanged. Models write `\n`, so without this a multi-line edit of a
/// CRLF file is never found.
fn with_file_line_endings(content: &str, old_string: &str, new_string: &str) -> (String, String) {
    if !needs_crlf(content, old_string) {
        return (old_string.to_string(), new_string.to_string());
    }

    (with_crlf(old_string), with_crlf(new_string))
}

/// Whether an edit tries CRLF line endings: `content` uses CRLF and does not
/// contain `old_string` as given.
fn needs_crlf(content: &str, old_string: &str) -> bool {
    !content.contains(old_string) && content.contains("\r\n")
}

/// `text` with every line ending written as CRLF.
fn with_crlf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\n', "\r\n")
}

/// How many places an edit replaces, or an error when `old_string` is
/// missing, or appears more than once without `replace_all`.
fn replacement_count(
    content: &str,
    old_string: &str,
    path: &str,
    replace_all: bool,
) -> Result<usize> {
    let occurrences = overlapping_count(content, old_string);

    match (occurrences, replace_all) {
        (0, _) => bail!("{}", missing_text_help(content, old_string, path)),
        (1, _) => Ok(1),
        // `str::replace` replaces only matches that do not overlap.
        (_, true) => Ok(content.matches(old_string).count()),
        (_, false) => bail!(
            "old_string appears {occurrences} times in {path}; add surrounding context or pass replace_all=true"
        ),
    }
}

/// Shortest `new_string`, in characters, that counts as proof an edit was
/// already made; shorter text such as `}` appears in many files by chance.
const MIN_APPLIED_EDIT_CHARS: usize = 20;

/// An error when the edit is already in `content`: the file holds
/// `new_string` and no longer holds `old_string`, as after the same edit ran
/// twice. Without it, the model is shown the closest text elsewhere in the
/// file and goes looking for a change it already made.
fn refuse_applied_edit(
    content: &str,
    old_string: &str,
    new_string: &str,
    path: &str,
) -> Result<()> {
    let is_distinct = new_string.trim().len() >= MIN_APPLIED_EDIT_CHARS;
    let is_applied = is_distinct && !content.contains(old_string) && content.contains(new_string);

    ensure!(
        !is_applied,
        "this edit is already in {path}: the file holds new_string and no longer holds \
         old_string, so nothing was changed; do not repeat it"
    );

    Ok(())
}

/// An error when `edit_file` matches only a short prefix near the start of a
/// file while `new_string` looks like a complete replacement document, which
/// would leave the old body duplicated at the bottom of the file.
fn refuse_duplicate_document(
    content: &str,
    old_string: &str,
    new_string: &str,
    path: &str,
    replace_all: bool,
) -> Result<()> {
    if replace_all {
        return Ok(());
    }

    let Some(start) = content.find(old_string) else {
        return Ok(());
    };
    let tail = &content[start + old_string.len()..];

    if duplicates_root_closing_tag(content, tail, new_string)
        || duplicates_file_ending(content, start, old_string, new_string, tail)
    {
        bail!(
            "refusing edit_file on {path}: old_string matches only part of the file while \
             new_string looks like a full-file replacement, which would leave duplicate old \
             lines at the bottom. Use write_file for a full rewrite, or put only the changed \
             section in old_string and new_string."
        );
    }

    Ok(())
}

/// Whether `new_string` introduces a document-root closing tag (`</html>`, or
/// `</svg>` in a standalone SVG document) that still remains in `tail`, which
/// would concatenate two whole documents in one file.
fn duplicates_root_closing_tag(content: &str, tail: &str, new_string: &str) -> bool {
    let tail_lower = tail.to_ascii_lowercase();
    let new_lower = new_string.to_ascii_lowercase();

    if tail_lower.contains("</html>") && new_lower.contains("</html>") {
        return true;
    }

    let is_standalone_svg = !content.to_ascii_lowercase().contains("<html")
        && (content.trim_start().starts_with("<svg") || content.trim_start().starts_with("<?xml"));

    is_standalone_svg && tail_lower.contains("</svg>") && new_lower.contains("</svg>")
}

/// Whether a small top-of-file `old_string` is being replaced by a large
/// `new_string` that repeats the file's final non-empty lines while those same
/// lines remain untouched in `tail`.
fn duplicates_file_ending(
    content: &str,
    start: usize,
    old_string: &str,
    new_string: &str,
    tail: &str,
) -> bool {
    let prefix_lines = content[..start].lines().count();
    let total_lines = content.lines().count();
    let old_lines = old_string.lines().count();
    let new_lines = new_string.lines().count();

    if prefix_lines > DUPLICATE_EDIT_MAX_PREFIX_LINES
        || total_lines < DUPLICATE_EDIT_MIN_FILE_LINES
        || old_lines * DUPLICATE_EDIT_OLD_DIVISOR > total_lines
        || new_lines * DUPLICATE_EDIT_NEW_DIVISOR < total_lines
    {
        return false;
    }

    let tail_ending: Vec<&str> = tail
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .rev()
        .take(DUPLICATE_EDIT_ENDING_LINES)
        .collect();

    if tail_ending.len() < DUPLICATE_EDIT_ENDING_LINES {
        return false;
    }

    let new_trimmed: Vec<&str> = new_string
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();

    tail_ending
        .iter()
        .all(|ending_line| new_trimmed.contains(ending_line))
}

/// The error for an `old_string` that `content` does not hold: the closest
/// text the file has, and whether it differs only in whitespace.
fn missing_text_help(content: &str, old_string: &str, path: &str) -> String {
    let Some(closest) = closest_lines(content, old_string) else {
        return format!(
            "old_string was not found in {path}, and none of its lines are in the file; \
             read the file again with read_file and copy the exact text"
        );
    };

    let whitespace_note = match same_but_whitespace(&closest.text, old_string) {
        true => "It differs from old_string only in whitespace, such as indentation.\n",
        false => "",
    };
    let diff_note = first_diff_note(&closest.text, old_string, closest.first);

    format!(
        "old_string was not found in {path}. The closest text in the file, lines {}-{}, is:\n\
         {}\n{whitespace_note}{diff_note}Copy old_string exactly from the file.",
        closest.first, closest.last, closest.text
    )
}

/// Diagnostic naming the first line where `old_string` diverges from the
/// matched file excerpt, so multi-line mismatches pinpoint blank-line or
/// indentation differences immediately.
fn first_diff_note(excerpt: &str, old_string: &str, first_line: usize) -> String {
    let diff = excerpt
        .lines()
        .zip(old_string.lines())
        .enumerate()
        .find(|(_, (actual, expected))| actual != expected);

    match diff {
        Some((offset, (actual, expected))) => format!(
            "First difference at line {}: old_string has {:?}, file has {:?}.\n",
            first_line + offset,
            expected,
            actual
        ),
        None => String::new(),
    }
}

/// Lines of a file shown in an error.
struct Excerpt {
    /// Number of the first line, counting from 1.
    first: usize,
    /// Number of the last line.
    last: usize,
    /// The lines, joined with `\n`.
    text: String,
}

/// The lines of `content` where `old_string` most likely belongs: found by
/// the longest line of `old_string` that the file has, ignoring the spaces
/// around it, and as many lines as `old_string` has, at most
/// [`MAX_CLOSEST_LINES`]. `None` when the file has none of its lines.
fn closest_lines(content: &str, old_string: &str) -> Option<Excerpt> {
    let file_lines: Vec<&str> = content.lines().collect();
    let mut wanted: Vec<(usize, &str)> = old_string
        .lines()
        .map(str::trim)
        .enumerate()
        .filter(|(_index, line)| !line.is_empty())
        .collect();
    wanted.sort_by_key(|(_index, line)| std::cmp::Reverse(line.len()));

    let (wanted_index, file_index) = wanted.iter().find_map(|(wanted_index, line)| {
        file_lines
            .iter()
            .position(|file_line| file_line.trim() == *line)
            .map(|file_index| (*wanted_index, file_index))
    })?;

    let first = match wanted.iter().min_by_key(|(index, _)| *index).and_then(
        |(first_wanted, first_line)| {
            file_lines
                .iter()
                .position(|file_line| file_line.trim() == *first_line)
                .filter(|&pos| {
                    pos <= file_index && file_index - pos <= old_string.lines().count() + 2
                })
                .map(|pos| pos.saturating_sub(*first_wanted))
        },
    ) {
        Some(aligned) => aligned,
        None => file_index.saturating_sub(wanted_index),
    };
    let count = old_string.lines().count().min(MAX_CLOSEST_LINES);
    let last = (first + count).min(file_lines.len());

    Some(Excerpt {
        first: first + 1,
        last,
        text: file_lines[first..last].join("\n"),
    })
}

/// Whether `text` and `old_string` have the same lines once the spaces
/// around each line are removed.
fn same_but_whitespace(text: &str, old_string: &str) -> bool {
    text.lines()
        .map(str::trim)
        .eq(old_string.lines().map(str::trim))
}

/// How many places in `content` start a match of `old_string`, counting
/// matches that overlap. `"}\n}\n"` occurs twice in `"}\n}\n}\n"`, so an edit
/// of it is ambiguous, although `str::matches` finds it only once.
fn overlapping_count(content: &str, old_string: &str) -> usize {
    content
        .char_indices()
        .filter(|(start, _character)| content[*start..].starts_with(old_string))
        .count()
}

/// `content` with every occurrence of `old_string` replaced when
/// `replace_all` is set, else only the first.
fn replaced_text(content: &str, old_string: &str, new_string: &str, replace_all: bool) -> String {
    if replace_all {
        return content.replace(old_string, new_string);
    }

    content.replacen(old_string, new_string, 1)
}

/// The confirmation line of an edit, such as `edited a.rs (2 replacements)`.
fn edit_summary(path: &str, replacements: usize) -> String {
    let plural = if replacements == 1 { "" } else { "s" };

    format!("✅ edited {path} ({replacements} replacement{plural})")
}

/// Regex-search file contents in a directory.
///
/// # Arguments
/// - `root`: workspace root used for path safety.
/// - `pattern`: regular expression to search for.
/// - `path`: relative directory to search.
/// - `max_results`: maximum number of matches to return.
///
/// # Returns
/// Lines of the form `file:line: matched text`.
pub(crate) fn grep_files(
    root: &Path,
    pattern: &str,
    path: &str,
    max_results: usize,
) -> Result<String> {
    let directory = canonical_directory(root, path)?;
    let canonical_root = canonical_root(root)?;
    let regex = Regex::new(pattern).context("invalid regex pattern")?;
    let max_results = max_results.max(1);

    // The walk is lazy, so no file after the last needed match is read.
    let matches: Vec<String> = walker(&directory, &canonical_root, GREP_MAX_DEPTH)
        .map(|entry| entry.context("walkdir error"))
        .filter(is_file_or_error)
        .flat_map(|entry| entry_matches(entry, &regex, root, &canonical_root))
        .take(max_results)
        .collect::<Result<_>>()?;

    let mut output = matches.concat();
    output.push_str(&closing_note(
        matches.len(),
        max_results,
        "no matches",
        "matches",
    ));

    Ok(truncate(output))
}

/// The matching lines of one walked file, or the walk error in its place.
fn entry_matches(
    entry: Result<DirEntry>,
    regex: &Regex,
    root: &Path,
    canonical_root: &Path,
) -> Vec<Result<String>> {
    match entry {
        Ok(file) => file_matches(&file, regex, root, canonical_root),
        Err(error) => vec![Err(error)],
    }
}

/// `path:line: text` for every line of `file` that matches `regex`. Binary
/// files and files that are not UTF-8 text have no matches.
fn file_matches(
    file: &DirEntry,
    regex: &Regex,
    root: &Path,
    canonical_root: &Path,
) -> Vec<Result<String>> {
    let Some(content) = text_content(file.path()) else {
        return Vec::new();
    };

    let relative = relative_to_root(file.path(), root, canonical_root).to_string_lossy();

    content
        .lines()
        .enumerate()
        .filter(|(_line_index, line)| regex.is_match(line))
        .map(|(line_index, line)| Ok(format!("{relative}:{}: {}\n", line_index + 1, line.trim())))
        .collect()
}

/// The text of the file at `path`, or `None` when it cannot be read, holds a
/// NUL byte near its start (a binary file), or is not UTF-8.
fn text_content(path: &Path) -> Option<String> {
    fs::read(path)
        .ok()
        .filter(|bytes| !is_binary(bytes))
        .and_then(|bytes| String::from_utf8(bytes).ok())
}

/// Whether the first [`BINARY_SNIFF_BYTES`] bytes hold a NUL byte.
fn is_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(BINARY_SNIFF_BYTES).any(|&byte| byte == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    /// A new empty directory to use as the workspace of one test.
    fn temp_dir() -> PathBuf {
        crate::test_support::unique_temp_dir("openbatrangs-tools-test")
    }

    #[test]
    fn an_edit_made_twice_is_reported_as_already_done() -> Result<()> {
        let root = temp_dir();
        fs::write(
            root.join("guide.md"),
            "## Bird 12\n\nThe bird number 12 lives in parks.\n",
        )?;
        let edit = |root: &Path| {
            edit_file(
                root,
                "guide.md",
                "The bird number 12 lives in",
                "Bird 12 makes its home in",
                false,
            )
        };

        edit(&root)?;
        let repeated = edit(&root);

        assert!(format!("{repeated:?}").contains("this edit is already in guide.md"));
        let short = edit_file(&root, "guide.md", "missing text", "Bird", false);
        assert!(format!("{short:?}").contains("old_string was not found"));
        assert_eq!(
            fs::read_to_string(root.join("guide.md"))?,
            "## Bird 12\n\nBird 12 makes its home in parks.\n"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_returns_relative_paths_and_sizes() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("a.txt"), "hello")?;
        fs::create_dir_all(root.join("sub"))?;
        fs::write(root.join("sub/b.txt"), "world")?;

        let output = list_files(&root, ".", 5)?;

        assert!(output.contains("a.txt (5 bytes)"));
        assert!(output.contains("sub/b.txt (5 bytes)"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_rejects_missing_directory() -> Result<()> {
        let root = temp_dir();

        assert!(list_files(&root, "missing", 5).is_err());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn source_folders_named_like_build_output_are_listed_below_the_root() -> Result<()> {
        let root = temp_dir();
        fs::create_dir_all(root.join("src/models"))?;
        fs::create_dir_all(root.join("src/data"))?;
        fs::create_dir_all(root.join("data"))?;
        fs::write(root.join("src/models/mod.rs"), "pub struct Model;\n")?;
        fs::write(root.join("src/data/mod.rs"), "pub struct Row;\n")?;
        fs::write(root.join("data/rows.csv"), "1,2\n")?;

        let listed = list_files(&root, ".", 5)?;
        let only_data = list_files(&root, "data", 5)?;
        let found = grep_files(&root, "pub struct", ".", 10)?;

        assert!(listed.contains("src/models/mod.rs"), "{listed}");
        assert!(listed.contains("src/data/mod.rs"), "{listed}");
        assert!(!listed.contains("data/rows.csv"), "{listed}");
        assert!(only_data.contains("data/rows.csv"), "{only_data}");
        assert!(
            found.contains("src/models/mod.rs:1: pub struct Model;"),
            "{found}"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_skips_heavy_dirs() -> Result<()> {
        let root = temp_dir();
        fs::create_dir_all(root.join("target"))?;
        fs::create_dir_all(root.join(".agent/cache"))?;
        fs::create_dir_all(root.join("data/text"))?;
        fs::write(root.join("target/ignored.txt"), "x")?;
        fs::write(root.join(".agent/cache/secret.txt"), "x")?;
        fs::write(root.join("data/text/book.txt"), "x")?;
        fs::write(root.join("keep.txt"), "y")?;

        let output = list_files(&root, ".", 5)?;

        assert!(output.contains("keep.txt"));
        assert!(!output.contains("target/ignored.txt"));
        assert!(!output.contains(".agent/cache/secret.txt"));
        assert!(!output.contains("data/text/book.txt"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_stops_at_the_listing_limit() -> Result<()> {
        let root = temp_dir();

        let write_file_number = |index| fs::write(root.join(format!("file-{index}.txt")), "x");
        (0..=MAX_LISTED_FILES).try_for_each(write_file_number)?;

        let output = list_files(&root, ".", 1)?;
        let listed_count = output
            .lines()
            .filter(|line| line.ends_with("bytes)"))
            .count();

        assert_eq!(listed_count, MAX_LISTED_FILES);
        assert!(output.contains(&format!("truncated at {MAX_LISTED_FILES} files")));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_directory_fails_the_walk() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let root = temp_dir();
        let locked = root.join("locked");
        fs::create_dir_all(&locked)?;
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000))?;

        // root can read any directory, so the walk only fails for other users.
        let lock_holds = fs::read_dir(&locked).is_err();
        let listed = list_files(&root, ".", 5);
        let found = grep_files(&root, "x", ".", 10);

        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755))?;
        fs::remove_dir_all(&root)?;

        assert_eq!(listed.is_err(), lock_holds);
        assert_eq!(found.is_err(), lock_holds);
        Ok(())
    }

    #[test]
    fn read_file_returns_header_and_content() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("main.rs"), "fn main() {}")?;
        fs::write(root.join("empty.rs"), "")?;

        let output = read_file(&root, "main.rs", LineRange::default(), 100)?;
        let empty = read_file(&root, "empty.rs", LineRange::default(), 100)?;

        assert_eq!(output, "--- main.rs (lines 1-1 of 1) ---\nfn main() {}");
        assert_eq!(empty, "--- empty.rs (empty file) ---\n");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn read_file_reads_a_long_file_in_parts_with_its_exact_text() -> Result<()> {
        let root = temp_dir();
        let lines: String = (1..=10)
            .map(|number| format!("line {number}\r\n"))
            .collect();
        fs::write(root.join("long.txt"), &lines)?;
        let range = |offset, limit| LineRange { offset, limit };

        let first = read_file(&root, "long.txt", range(1, Some(4)), 1_000)?;
        let middle = read_file(&root, "long.txt", range(5, None), 24)?;
        let last = read_file(&root, "long.txt", range(10, Some(0)), 1_000)?;

        assert_eq!(
            first,
            concat!(
                "--- long.txt (lines 1-4 of 10) ---\n",
                "line 1\r\nline 2\r\nline 3\r\nline 4\r\n",
                "... 6 more lines; read on with offset=5",
            )
        );
        assert_eq!(
            middle,
            concat!(
                "--- long.txt (lines 5-7 of 10) ---\n",
                "line 5\r\nline 6\r\nline 7\r\n",
                "... 3 more lines; read on with offset=8",
            )
        );
        assert_eq!(last, "--- long.txt (lines 10-10 of 10) ---\nline 10\r\n");
        assert!(read_file(&root, "long.txt", range(11, None), 1_000).is_err());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn read_file_rejects_missing_file() -> Result<()> {
        let root = temp_dir();

        assert!(read_file(&root, "nope.rs", LineRange::default(), 100).is_err());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn append_file_creates_a_file_then_adds_to_its_end() -> Result<()> {
        let root = temp_dir();

        let created = append_file(&root, "docs/ch1.md", "# Part 1\n")?;
        let appended = append_file(&root, "docs/ch1.md", "# Part 2\n")?;

        assert!(created.contains("appended 9 bytes") && created.contains("(9 bytes now)"));
        assert!(appended.contains("(18 bytes now)"));
        assert_eq!(
            fs::read_to_string(root.join("docs/ch1.md"))?,
            "# Part 1\n# Part 2\n"
        );
        assert!(append_file(&root, "../outside.md", "x").is_err());
        assert!(
            append_file(&root, "docs", "x").is_err(),
            "a directory cannot be opened"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_creates_parent_dirs() -> Result<()> {
        let root = temp_dir();

        let confirmation = write_file(&root, "src/deep/lib.rs", "pub fn f() {}")?;

        assert_eq!(confirmation, "✅ wrote src/deep/lib.rs (13 bytes)");
        assert!(root.join("src/deep/lib.rs").exists());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_fails_when_a_parent_is_a_file() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("a.txt"), "x")?;

        let written = write_file(&root, "a.txt/b.txt", "y");

        assert!(format!("{written:?}").contains("failed to create parent dirs"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_to_a_path_with_no_parent_fails_to_write() {
        let written = write_file(Path::new("/"), "", "x");

        assert!(written.is_err());
    }

    #[test]
    fn edit_file_replaces_a_unique_match() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lib.rs"), "fn old() {}\n")?;

        let confirmation = edit_file(&root, "lib.rs", "old", "new", false)?;

        assert_eq!(confirmation, "✅ edited lib.rs (1 replacement)");
        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, "fn new() {}\n");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_replaces_every_match_with_replace_all() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lib.rs"), "a a a")?;

        let confirmation = edit_file(&root, "lib.rs", "a", "b", true)?;

        assert_eq!(confirmation, "✅ edited lib.rs (3 replacements)");
        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, "b b b");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn a_missed_edit_shows_the_closest_text_in_the_file() -> Result<()> {
        let root = temp_dir();
        let code = concat!(
            "fn convert() {\n",
            "    if lang.is_empty() {\n",
            "        html.push_str(\"<code>\");\n",
            "    }\n",
            "}\n",
        );
        fs::write(root.join("lib.rs"), code)?;
        // From a real run: the model's own notes in place of the file's text.
        let remembered = concat!(
            "    if lang.is_empty() {\n",
            "        html.push_str(\"<code\");\n",
            "        // Wait, I missed the closing bracket\n",
        );
        let indented = "  if lang.is_empty() {\n      html.push_str(\"<code>\");";

        let stale = edit_file(&root, "lib.rs", remembered, "x", false);
        let spaces = edit_file(&root, "lib.rs", indented, "x", false);
        let unrelated = edit_file(&root, "lib.rs", "struct Other;", "x", false);

        let stale = format!("{:#}", stale.err().context("the stale edit misses")?);
        assert_eq!(
            stale,
            concat!(
                "old_string was not found in lib.rs. The closest text in the file, lines 2-4, is:\n",
                "    if lang.is_empty() {\n",
                "        html.push_str(\"<code>\");\n",
                "    }\n",
                "First difference at line 3: old_string has \"        html.push_str(\\\"<code\\\");\", file has \"        html.push_str(\\\"<code>\\\");\".\n",
                "Copy old_string exactly from the file.",
            )
        );
        assert!(format!("{spaces:?}").contains("lines 2-3"));
        assert!(format!("{spaces:?}").contains("only in whitespace"));
        assert!(format!("{unrelated:?}").contains("none of its lines are in the file"));
        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, code);

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_refuses_missing_ambiguous_and_empty_matches() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lib.rs"), "a a")?;

        let missing = edit_file(&root, "lib.rs", "zzz", "b", false);
        let ambiguous = edit_file(&root, "lib.rs", "a", "b", false);
        let empty = edit_file(&root, "lib.rs", "", "b", false);
        let not_a_file = edit_file(&root, "nope.rs", "a", "b", false);

        assert!(format!("{missing:?}").contains("was not found"));
        assert!(format!("{ambiguous:?}").contains("appears 2 times"));
        assert!(format!("{empty:?}").contains("must not be empty"));
        assert!(format!("{not_a_file:?}").contains("does not exist; use write_file"));
        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, "a a");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_counts_overlapping_matches() -> Result<()> {
        let root = temp_dir();
        let content = "fn f() {\n    }\n}\n}\n";
        fs::write(root.join("lib.rs"), content)?;

        let ambiguous = edit_file(&root, "lib.rs", "}\n}\n", "", false);

        assert!(format!("{ambiguous:?}").contains("appears 2 times"));
        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, content);

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn replace_all_reports_the_replacements_it_makes() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lib.rs"), "aaa")?;

        let confirmation = edit_file(&root, "lib.rs", "aa", "b", true)?;

        assert_eq!(confirmation, "✅ edited lib.rs (1 replacement)");
        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, "ba");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_edits_a_crlf_file_with_a_multi_line_old_string() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lib.rs"), "fn a() {\r\n    old();\r\n}\r\n")?;

        edit_file(
            &root,
            "lib.rs",
            "{\n    old();\n}",
            "{\n    new();\n}",
            false,
        )?;

        assert_eq!(
            fs::read_to_string(root.join("lib.rs"))?,
            "fn a() {\r\n    new();\r\n}\r\n"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_keeps_an_exact_match_in_a_mixed_line_ending_file() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lib.rs"), "a\r\nold\nline\n")?;

        edit_file(&root, "lib.rs", "old\nline", "new\nline", false)?;

        assert_eq!(fs::read_to_string(root.join("lib.rs"))?, "a\r\nnew\nline\n");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn edit_file_reports_a_file_it_cannot_write() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let root = temp_dir();
        let file = root.join("locked.rs");
        fs::write(&file, "old")?;
        fs::set_permissions(&file, fs::Permissions::from_mode(0o444))?;

        // root can write any file, so the edit only fails for other users.
        let lock_holds = fs::OpenOptions::new().write(true).open(&file).is_err();
        let edited = edit_file(&root, "locked.rs", "old", "new", false);

        fs::remove_dir_all(&root)?;

        assert_eq!(
            format!("{edited:?}").contains("failed to write"),
            lock_holds
        );
        Ok(())
    }

    #[test]
    fn grep_files_finds_matches_and_reports_missing() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("a.txt"), "hello world\nfoo bar\n")?;
        fs::write(root.join("b.rs"), "fn hello() {}\n")?;

        let output = grep_files(&root, "hello", ".", 10)?;
        let none = grep_files(&root, "zzz", ".", 10)?;

        assert!(output.contains("a.txt:1: hello world"));
        assert!(output.contains("b.rs:1: fn hello() {}"));
        assert!(none.contains("(no matches)"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn grep_files_rejects_invalid_regex() -> Result<()> {
        let root = temp_dir();

        assert!(grep_files(&root, "(", ".", 10).is_err());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn grep_files_honors_max_results() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("many.txt"), "match\n".repeat(100))?;

        let output = grep_files(&root, "match", ".", 3)?;

        assert!(output.contains("truncated at 3 matches"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn grep_files_zero_max_results_is_clamped_to_one() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("a.txt"), "match\n")?;

        let output = grep_files(&root, "match", ".", 0)?;

        assert!(output.contains("a.txt:1: match"));
        assert!(output.contains("truncated at 1 match"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn grep_files_skips_binary_and_non_utf8_files() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("bin.dat"), b"\x00\x01\x02match")?;
        fs::write(root.join("latin1.txt"), b"match \xe9t\xe9")?;

        let output = grep_files(&root, "match", ".", 10)?;

        assert!(output.contains("(no matches)"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_rejects_parent_dir_traversal() -> Result<()> {
        let root = temp_dir();

        assert!(write_file(&root, "../evil.txt", "x").is_err());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn read_file_rejects_parent_dir_traversal() -> Result<()> {
        let root = temp_dir();

        assert!(read_file(&root, "../etc/passwd", LineRange::default(), 100).is_err());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn file_tools_reject_symlink_escape() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = temp_dir();
        let outside = temp_dir();
        fs::write(outside.join("secret.txt"), "secret")?;
        symlink(&outside, root.join("escape"))?;

        assert!(read_file(&root, "escape/secret.txt", LineRange::default(), 100).is_err());
        assert!(list_files(&root, "escape", 5).is_err());
        assert!(grep_files(&root, "secret", "escape", 10).is_err());
        assert!(write_file(&root, "escape/new.txt", "x").is_err());
        assert!(edit_file(&root, "escape/secret.txt", "secret", "x", false).is_err());

        fs::remove_dir_all(root)?;
        fs::remove_dir_all(outside)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_refused_write_creates_no_folders_outside_the_workspace() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = temp_dir();
        let outside = temp_dir();
        symlink(&outside, root.join("link"))?;

        let written = write_file(&root, "link/made/by/agent/x.txt", "x");

        assert!(format!("{written:?}").contains("escapes the workspace"));
        assert!(!outside.join("made").exists());

        fs::remove_dir_all(root)?;
        fs::remove_dir_all(outside)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn write_file_rejects_symlink_file_escape() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = temp_dir();
        let outside = temp_dir();
        fs::write(outside.join("secret.txt"), "original")?;
        symlink(outside.join("secret.txt"), root.join("link.txt"))?;

        let written = write_file(&root, "link.txt", "pwned");

        assert!(written.is_err());
        assert_eq!(
            fs::read_to_string(outside.join("secret.txt"))?,
            "original",
            "writing through a symlink must not touch the target"
        );

        fs::remove_dir_all(root)?;
        fs::remove_dir_all(outside)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn write_file_rejects_dangling_symlink_file() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = temp_dir();
        let outside = temp_dir();
        symlink(outside.join("new.txt"), root.join("dangling.txt"))?;

        assert!(write_file(&root, "dangling.txt", "x").is_err());
        assert!(
            !outside.join("new.txt").exists(),
            "dangling symlink target must not be created outside the workspace"
        );

        fs::remove_dir_all(root)?;
        fs::remove_dir_all(outside)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn refuse_symlink_names_the_refused_action() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = temp_dir();
        fs::write(root.join("real.txt"), "x")?;
        symlink(root.join("real.txt"), root.join("link.txt"))?;

        let refused = refuse_symlink(root.join("link.txt"), "edit");
        let allowed = refuse_symlink(root.join("real.txt"), "edit")?;

        assert!(format!("{refused:?}").contains("refusing to edit through symlink"));
        assert_eq!(allowed, root.join("real.txt"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn relative_to_root_prefers_canonical_root() {
        let root = Path::new(".");
        let canonical_root = Path::new("/tmp/project");

        assert_eq!(
            relative_to_root(Path::new("/tmp/project/src/main.rs"), root, canonical_root),
            Path::new("src/main.rs")
        );
        assert_eq!(
            relative_to_root(Path::new("/tmp/project"), root, canonical_root),
            Path::new("")
        );
    }

    #[test]
    fn relative_to_root_falls_back_to_raw_root() {
        let root = Path::new(".");
        let canonical_root = Path::new("/tmp/project");

        // A non-canonical relative entry (rare) still resolves against `root`.
        assert_eq!(
            relative_to_root(Path::new("./src/main.rs"), root, canonical_root),
            Path::new("src/main.rs")
        );
    }

    #[test]
    fn grep_files_with_anchored_regex() -> Result<()> {
        let root = temp_dir();
        let content = "hello world\ngoodbye world\nhello again\n";
        fs::write(root.join("a.txt"), content)?;

        let output = grep_files(&root, r"^hello", ".", 10)?;

        assert!(output.contains("a.txt:1: hello world"));
        assert!(output.contains("a.txt:3: hello again"));
        assert!(!output.contains("goodbye"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn grep_files_with_complex_regex_pattern() -> Result<()> {
        let root = temp_dir();
        let code = "fn foo() {}\nfn bar(x: i32) -> bool {}\nlet y = 42;\nfn baz()\n";
        fs::write(root.join("code.rs"), code)?;

        let output = grep_files(&root, r"fn \w+\(", ".", 10)?;

        assert!(output.contains("code.rs:1: fn foo() {}"));
        assert!(output.contains("fn bar(x: i32) -> bool {}"));
        assert!(output.contains("fn baz()"));
        assert!(!output.contains("let y = 42"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn grep_files_max_results_one_returns_single_match() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("lines.txt"), "aaa\nbbb\naaa\nccc\naaa\n")?;

        let output = grep_files(&root, "aaa", ".", 1)?;
        let match_lines = output
            .lines()
            .filter(|line| line.contains("lines.txt"))
            .count();

        assert_eq!(match_lines, 1);
        assert!(output.contains("truncated at 1 match"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn read_file_detects_binary_via_read_error() -> Result<()> {
        let root = temp_dir();
        // read_file uses read_to_string, which succeeds on valid UTF-8, so
        // this checks that max_chars truncation works on a long file.
        fs::write(root.join("big.txt"), "x".repeat(500))?;

        let output = read_file(&root, "big.txt", LineRange::default(), 50)?;

        assert!(output.contains("--- big.txt (lines 1-1 of 1) ---"));
        assert!(output.len() < 500);

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn read_file_max_chars_truncates_content() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("data.txt"), "line1\nline2\nline3\nline4\nline5\n")?;

        let output = read_file(&root, "data.txt", LineRange::default(), 10)?;

        // Whole lines that fit, then where to read on.
        assert_eq!(
            output,
            "--- data.txt (lines 1-1 of 5) ---\nline1\n... 4 more lines; read on with offset=2"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_creates_deeply_nested_parent_directories() -> Result<()> {
        let root = temp_dir();

        let confirmation = write_file(&root, "a/b/c/d/e.txt", "deep")?;

        assert!(confirmation.contains("e.txt"));
        assert_eq!(fs::read_to_string(root.join("a/b/c/d/e.txt"))?, "deep");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_depth_one_shows_only_top_level() -> Result<()> {
        let root = temp_dir();
        fs::create_dir_all(root.join("sub/nested"))?;
        fs::write(root.join("top.txt"), "top")?;
        fs::write(root.join("sub/mid.txt"), "mid")?;
        fs::write(root.join("sub/nested/deep.txt"), "deep")?;

        let output = list_files(&root, ".", 1)?;

        // depth=1 means only the root itself; no subdirectory contents
        assert!(output.contains("top.txt"));
        assert!(!output.contains("sub/mid.txt"));
        assert!(!output.contains("deep.txt"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_depth_two_shows_one_level_of_subdirectories() -> Result<()> {
        let root = temp_dir();
        fs::create_dir_all(root.join("sub/nested"))?;
        fs::write(root.join("top.txt"), "top")?;
        fs::write(root.join("sub/mid.txt"), "mid")?;
        fs::write(root.join("sub/nested/deep.txt"), "deep")?;

        let output = list_files(&root, ".", 2)?;

        assert!(output.contains("top.txt"));
        assert!(output.contains("sub/mid.txt"));
        assert!(!output.contains("deep.txt"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_empty_directory_shows_no_files_message() -> Result<()> {
        let root = temp_dir();

        let output = list_files(&root, ".", 5)?;

        assert!(output.contains("(no files found)"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_overwrites_existing_file() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join("file.txt"), "original")?;

        let confirmation = write_file(&root, "file.txt", "replaced")?;

        assert!(confirmation.contains("file.txt"));
        assert_eq!(fs::read_to_string(root.join("file.txt"))?, "replaced");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_files_with_relative_root_returns_relative_paths() -> Result<()> {
        // `cargo test` runs with the crate root as the working directory, so
        // `"."` is a valid relative workspace root. Regression: the walker uses
        // the canonical absolute path, which used to leak absolute paths into
        // the agent's file listing when the root was relative.
        let output = list_files(Path::new("."), "src", 1)?;
        let first = output.lines().next().unwrap_or_default();

        assert!(
            !first.starts_with('/'),
            "expected relative path, got: {first}"
        );
        assert!(
            first.starts_with("src/"),
            "expected src/ prefix, got: {first}"
        );

        Ok(())
    }

    #[test]
    fn edit_file_refuses_prefix_swap_that_duplicates_html_document() -> Result<()> {
        let root = temp_dir();
        let original = "<!DOCTYPE html>\n<html>\n<body>\n<h1>Old</h1>\n</body>\n</html>\n";
        fs::write(root.join("index.html"), original)?;

        let err = edit_file(
            &root,
            "index.html",
            "<!DOCTYPE html>\n<html>",
            "<!DOCTYPE html>\n<html>\n<body>\n<h1>New</h1>\n</body>\n</html>",
            false,
        );

        assert!(err.is_err());
        assert!(format!("{err:?}").contains("duplicate old lines"));
        assert_eq!(fs::read_to_string(root.join("index.html"))?, original);

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_allows_inline_svg_edits_inside_html_with_other_svgs() -> Result<()> {
        let root = temp_dir();
        let original = "<!DOCTYPE html>\n<html><body>\n<svg id=\"a\"><rect/></svg>\n<svg id=\"b\"><circle/></svg>\n</body></html>\n";
        fs::write(root.join("index.html"), original)?;

        edit_file(
            &root,
            "index.html",
            "<svg id=\"a\"><rect/></svg>",
            "<svg id=\"a\"><rect fill=\"red\"/></svg>",
            false,
        )?;

        let updated = fs::read_to_string(root.join("index.html"))?;
        assert!(updated.contains("fill=\"red\""));
        assert!(updated.contains("<svg id=\"b\">"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_refuses_prefix_swap_that_duplicates_script_ending() -> Result<()> {
        let root = temp_dir();
        let mut original = String::from("import math\nimport sys\n");
        for idx in 1..=25 {
            original.push_str(&format!("def helper_{idx}():\n    return {idx}\n"));
        }
        original
            .push_str("def main():\n    print('done')\n\nif __name__ == '__main__':\n    main()\n");
        fs::write(root.join("gen.py"), &original)?;

        let err = edit_file(
            &root,
            "gen.py",
            "import math\nimport sys",
            &original.replace("return 1", "return 99"),
            false,
        );

        assert!(err.is_err());
        assert!(format!("{err:?}").contains("duplicate old lines"));
        assert_eq!(fs::read_to_string(root.join("gen.py"))?, original);

        fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn list_files_shows_existing_directories_including_empty_ones() -> Result<()> {
        let root = temp_dir();
        fs::create_dir_all(root.join("src/parser"))?;
        fs::create_dir_all(root.join("src/tools/parser"))?;
        fs::write(root.join("src/main.rs"), "fn main() {}")?;

        let output = list_files(&root, ".", 2)?;

        assert!(output.contains("src/parser/ (directory)"), "{output}");
        assert!(output.contains("src/tools/ (directory)"), "{output}");
        assert!(output.contains("src/main.rs (12 bytes)"), "{output}");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn edit_file_on_missing_file_points_to_write_file() -> Result<()> {
        let root = temp_dir();
        let error = edit_file(&root, "src/new.rs", "", "content", false);
        let message = format!("{error:?}");

        assert!(
            message.contains("does not exist; use write_file"),
            "{message}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn missed_multi_line_edit_pinpoints_the_first_differing_line() -> Result<()> {
        let root = temp_dir();
        fs::write(
            root.join("cache.rs"),
            "fn put() {\n    remove();\n\n    evicted += 1;\n}\n",
        )?;

        let error = edit_file(
            &root,
            "cache.rs",
            "fn put() {\n    remove();\n    evicted += 1;\n}",
            "fn put() {}",
            false,
        );
        let message = format!("{error:?}");

        assert!(message.contains("First difference at line 3:"), "{message}");
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn list_and_grep_skip_gitignored_paths_unless_requested_directly() -> Result<()> {
        let root = temp_dir();
        fs::write(root.join(".gitignore"), "/book/book/\n*.generated.js\n")?;
        fs::create_dir_all(root.join("book/src"))?;
        fs::create_dir_all(root.join("book/book"))?;
        fs::write(root.join("book/src/ch01.md"), "needle in source\n")?;
        fs::write(root.join("book/book/print.html"), "needle in generated\n")?;
        fs::write(root.join("searchindex.generated.js"), "needle in js\n")?;

        let listed = list_files(&root, ".", 3)?;
        assert!(listed.contains("book/src/ch01.md"), "{listed}");
        assert!(!listed.contains("book/book/print.html"), "{listed}");
        assert!(!listed.contains("searchindex.generated.js"), "{listed}");

        let grepped = grep_files(&root, "needle", ".", 20)?;
        assert!(grepped.contains("book/src/ch01.md"), "{grepped}");
        assert!(!grepped.contains("book/book/print.html"), "{grepped}");
        assert!(!grepped.contains("searchindex.generated.js"), "{grepped}");

        // Explicitly naming an ignored directory still lists it.
        let explicit = list_files(&root, "book/book", 2)?;
        assert!(explicit.contains("book/book/print.html"), "{explicit}");

        fs::remove_dir_all(root)?;
        Ok(())
    }
}
