//! Lightweight `.gitignore` matcher for workspace file walks.
//!
//! Reads the workspace root `.gitignore` (when present) and translates its
//! rules into compiled regular expressions using the existing `regex` crate so
//! `list_files` and `grep_files` skip gitignored generated directories such as
//! `/book/book/` without spawning a subprocess or adding dependencies.

use regex::Regex;
use std::fs;
use std::path::Path;

/// Parsed rules from a workspace `.gitignore` file.
#[derive(Debug, Default)]
pub(super) struct GitIgnore {
    /// Rules in file order; later matching rules override earlier ones.
    rules: Vec<Rule>,
}

/// One compiled `.gitignore` pattern.
#[derive(Debug)]
struct Rule {
    /// True when the rule starts with `!` and re-includes a matched path.
    negated: bool,
    /// True when the rule ended with `/` and matches directories only.
    dir_only: bool,
    /// True when the rule matches against the full workspace-relative path.
    anchored: bool,
    /// Compiled pattern matching either the full relative path or a basename.
    regex: Regex,
}

impl GitIgnore {
    /// Load `.gitignore` from `workspace`; missing or unreadable files yield
    /// an empty matcher that ignores nothing.
    pub(super) fn load(workspace: &Path) -> Self {
        let content = fs::read_to_string(workspace.join(".gitignore")).unwrap_or_default();

        Self::parse(&content)
    }

    /// Parse raw `.gitignore` text into ordered rules.
    pub(super) fn parse(text: &str) -> Self {
        let rules = text.lines().filter_map(parse_rule).collect();

        Self { rules }
    }

    /// Whether `relative` (using `/` separators, relative to the workspace
    /// root) is ignored. `is_dir` is true when `relative` is a directory.
    pub(super) fn is_ignored(&self, relative: &Path, is_dir: bool) -> bool {
        if self.rules.is_empty() {
            return false;
        }

        let normalized = normalize_path(relative);
        let basename = normalized.rsplit('/').next().unwrap_or(&normalized);
        let mut ignored = false;

        for rule in &self.rules {
            if rule.matches(&normalized, basename, is_dir) {
                ignored = !rule.negated;
            }
        }

        ignored
    }
}

impl Rule {
    /// Whether this rule applies to `path` (with final component `basename`).
    fn matches(&self, path: &str, basename: &str, is_dir: bool) -> bool {
        if self.dir_only && !is_dir {
            return false;
        }

        let target = match self.anchored {
            true => path,
            false => basename,
        };

        self.regex.is_match(target)
    }
}

/// Normalize a workspace-relative path to `/`-separated text without a leading
/// `./` or `/`.
fn normalize_path(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");

    raw.trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

/// Parse one line of `.gitignore`; returns `None` for comments, blank lines,
/// or patterns that fail to compile.
fn parse_rule(raw_line: &str) -> Option<Rule> {
    let line = strip_trailing_spaces(raw_line.trim_end_matches('\r'));
    if line.is_empty() || line.starts_with('#') {
        return None;
    }

    let (negated, rest) = match line.strip_prefix('!') {
        Some(rest) => (true, rest),
        None => (false, line),
    };
    let rest = rest.strip_prefix('\\').unwrap_or(rest);
    if rest.is_empty() {
        return None;
    }

    let (dir_only, pattern) = match rest.strip_suffix('/') {
        Some(trimmed) => (true, trimmed),
        None => (false, rest),
    };
    let anchored = pattern.contains('/');
    let pattern = pattern.strip_prefix('/').unwrap_or(pattern);
    if pattern.is_empty() {
        return None;
    }

    let regex = Regex::new(&glob_to_regex(pattern)).ok()?;

    Some(Rule {
        negated,
        dir_only,
        anchored,
        regex,
    })
}

/// Trim unescaped trailing ASCII spaces while preserving `\ `.
fn strip_trailing_spaces(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut end = bytes.len();

    while end > 0 && bytes[end - 1] == b' ' {
        if end >= 2 && bytes[end - 2] == b'\\' {
            break;
        }
        end -= 1;
    }

    &line[..end]
}

/// Convert a `.gitignore` glob pattern into a full-string regular expression.
fn glob_to_regex(pattern: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::from("^");
    let mut index = 0;

    while index < chars.len() {
        index = push_glob_token(&chars, index, &mut out);
    }

    out.push('$');
    out
}

/// Translate the glob token starting at `chars[index]` into `out` and return
/// the next character index.
fn push_glob_token(chars: &[char], index: usize, out: &mut String) -> usize {
    match chars[index] {
        '*' => push_star_token(chars, index, out),
        '?' => {
            out.push_str("[^/]");
            index + 1
        }
        '[' => push_char_class(chars, index, out),
        '\\' if index + 1 < chars.len() => {
            out.push_str(&regex::escape(&chars[index + 1].to_string()));
            index + 2
        }
        other => {
            out.push_str(&regex::escape(&other.to_string()));
            index + 1
        }
    }
}

/// Translate `*`, `**`, and `**/` globs.
fn push_star_token(chars: &[char], index: usize, out: &mut String) -> usize {
    if chars.get(index + 1) != Some(&'*') {
        out.push_str("[^/]*");
        return index + 1;
    }

    if chars.get(index + 2) == Some(&'/') {
        out.push_str("(?:.*/)?");
        return index + 3;
    }

    out.push_str(".*");
    index + 2
}

/// Translate a `[...]` character class, falling back to a literal `[` if
/// unclosed.
fn push_char_class(chars: &[char], start: usize, out: &mut String) -> usize {
    let Some(end_offset) = chars[start + 1..].iter().position(|&ch| ch == ']') else {
        out.push_str(r"\[");
        return start + 1;
    };

    let body = &chars[start + 1..start + 1 + end_offset];
    out.push('[');
    for (pos, &ch) in body.iter().enumerate() {
        if pos == 0 && ch == '!' {
            out.push('^');
        } else {
            out.push(ch);
        }
    }
    out.push(']');

    start + end_offset + 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchored_directory_rule_matches_nested_book_output() {
        let ignore = GitIgnore::parse("# mdBook output\n/book/book/\n");

        assert!(ignore.is_ignored(Path::new("book/book"), true));
        assert!(!ignore.is_ignored(Path::new("book/book"), false));
        assert!(!ignore.is_ignored(Path::new("book/src"), true));
        assert!(!ignore.is_ignored(Path::new("nested/book/book"), true));
    }

    #[test]
    fn unanchored_globs_negation_and_doublestar_work() {
        let ignore = GitIgnore::parse(
            "\
*.log
!important.log
docs/**/*.html
build/
tmp_[0-9].txt
",
        );

        assert!(ignore.is_ignored(Path::new("debug.log"), false));
        assert!(ignore.is_ignored(Path::new("sub/error.log"), false));
        assert!(!ignore.is_ignored(Path::new("important.log"), false));
        assert!(ignore.is_ignored(Path::new("docs/index.html"), false));
        assert!(ignore.is_ignored(Path::new("docs/a/b/page.html"), false));
        assert!(ignore.is_ignored(Path::new("sub/build"), true));
        assert!(!ignore.is_ignored(Path::new("sub/build"), false));
        assert!(ignore.is_ignored(Path::new("tmp_3.txt"), false));
        assert!(!ignore.is_ignored(Path::new("tmp_a.txt"), false));
    }

    #[test]
    fn missing_gitignore_file_ignores_nothing() {
        let dir = crate::test_support::unique_temp_dir("openbatrangs-gitignore-empty");
        let ignore = GitIgnore::load(&dir);

        assert!(!ignore.is_ignored(Path::new("src/main.rs"), false));

        std::fs::remove_dir_all(dir).ok();
    }
}
