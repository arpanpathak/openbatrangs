//! # LL(1) `<calls>` tool-call grammar parser
//!
//! Recognizes deterministic typed tool blocks emitted by models trained on the
//! Tigress Cub `<calls>` grammar:
//!
//! ```text
//! <calls>
//! read_file(path="src/main.rs", offset=1, limit=50);
//! write_file(path="hello.rs", content="""fn main() {
//!     println!("hi");
//! }""");
//! </calls>
//! ```
//!
//! Every production is decided with one token of lookahead in `O(n)` time and
//! zero backtracking. Triple-quoted strings (`"""..."""`) are verbatim, so
//! source code containing quotes and backslashes needs no JSON escaping.

use super::tool::ToolName;
use serde_json::{Map, Number, Value};

/// Opens a `<calls>` block.
pub(super) const CALLS_OPEN: &str = "<calls>";

/// Closes a `<calls>` block.
pub(super) const CALLS_CLOSE: &str = "</calls>";

/// Alternate `<tool_calls>` block opening tag.
const TOOL_CALLS_OPEN: &str = "<tool_calls>";

/// Alternate `<tool_calls>` block closing tag.
const TOOL_CALLS_CLOSE: &str = "</tool_calls>";

/// A validated tool call: tool name and arguments.
pub(super) type ParsedCall = (ToolName, Map<String, Value>);

/// Markers of a tool call written as text in any supported format.
const CALL_MARKERS: [&str; 14] = [
    CALLS_OPEN,
    CALLS_CLOSE,
    TOOL_CALLS_OPEN,
    TOOL_CALLS_CLOSE,
    "<|tool_call>",
    "<tool_call>",
    "｜｜DSML｜｜",
    "<|open|>",
    "<function_calls>",
    "<finish",
    "</finish>",
    "<|thinking|>",
    "</|thinking|>",
    "</thinking>",
];

/// A tool call starting a line in reply text.
pub(super) struct LineCall {
    /// Byte offset where hidden markup starts, including a stray `<`.
    pub(super) hide_start: usize,
    /// Byte offset where the call itself starts.
    pub(super) parse_start: usize,
}

/// Whether `text` holds the start of any supported tool-call format.
pub(super) fn has_calls_marker(text: &str) -> bool {
    CALL_MARKERS.iter().any(|marker| text.contains(marker))
        || has_tool_tag(text)
        || line_tool_call(text).is_some()
}

/// Whether `text` contains a tool-named XML tag such as `<finish>`.
fn has_tool_tag(text: &str) -> bool {
    text.match_indices('<').any(|(index, _)| {
        let after = &text[index + 1..];
        let after = after.strip_prefix('/').unwrap_or(after);
        let end = after
            .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
            .unwrap_or(after.len());
        let (name, rest) = after.split_at(end);

        ToolName::parse(name).is_some() && rest.starts_with(['>', ' ', '\n', '\r', '\t', '/'])
    })
}

/// Finds the first call that begins a line in `text`.
pub(super) fn line_tool_call(text: &str) -> Option<LineCall> {
    std::iter::once(0)
        .chain(text.match_indices('\n').map(|(index, _)| index + 1))
        .find_map(|line_start| tool_call_at_line(text, line_start))
}

/// Finds a call starting on the line at `line_start`.
fn tool_call_at_line(text: &str, line_start: usize) -> Option<LineCall> {
    let rest = &text[line_start..];
    let trimmed = rest.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    let hide_start = line_start + (rest.len() - trimmed.len());
    let (offset, candidate) = match trimmed.strip_prefix('<') {
        Some(candidate) => (1, candidate),
        None => (0, trimmed),
    };

    starts_with_tool_call(candidate).then_some(LineCall {
        hide_start,
        parse_start: hide_start + offset,
    })
}

/// Whether `text` begins with a known tool name followed by `(`.
fn starts_with_tool_call(text: &str) -> bool {
    let end = text
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .unwrap_or(text.len());
    let (name, rest) = text.split_at(end);

    ToolName::parse(name).is_some() && rest.trim_start().starts_with('(')
}

/// Parses every valid typed tool call in `text`.
pub(super) fn parse_calls_text(text: &str) -> Vec<ParsedCall> {
    let normalized = text
        .replace("<|calls>", CALLS_OPEN)
        .replace("</|calls>", CALLS_CLOSE)
        .replace("<|tool_calls>", TOOL_CALLS_OPEN)
        .replace("</|tool_calls>", TOOL_CALLS_CLOSE);
    let text = normalized.as_str();
    if text.contains(CALLS_OPEN) || text.contains(TOOL_CALLS_OPEN) {
        return parse_calls_blocks(text);
    }

    let unwrapped = parse_unwrapped_calls(text);
    if !unwrapped.is_empty() {
        return unwrapped;
    }

    super::calls_compat::parse_compat_calls(text)
}

/// Every valid typed tool call inside `<calls>` or `<tool_calls>` blocks.
///
/// Enforces the closed 11-tool [`ToolName`] terminal alphabet at parse time.
/// A malformed canonical block yields no calls, so nested examples inside a
/// broken block are never executed.
pub(super) fn parse_calls_blocks(mut text: &str) -> Vec<ParsedCall> {
    let mut parsed = Vec::new();

    while let Some((open, opening, closing)) = next_block_open(text) {
        let after_open = &text[open + opening.len()..];
        let mut parser = Parser::new(after_open);

        let Some(calls) = parser.parse_block_body(closing) else {
            return Vec::new();
        };
        parsed.extend(calls);
        text = parser.rest;
    }

    parsed
}

/// Finds the earliest accepted call-block opening tag.
fn next_block_open(text: &str) -> Option<(usize, &'static str, &'static str)> {
    [
        (CALLS_OPEN, CALLS_CLOSE),
        (TOOL_CALLS_OPEN, TOOL_CALLS_CLOSE),
    ]
    .into_iter()
    .filter_map(|(open, close)| text.find(open).map(|index| (index, open, close)))
    .min_by_key(|(index, _, _)| *index)
}

/// Parses a call list written without an opening block tag, either as the
/// whole reply or as a line-start suffix after prose.
fn parse_unwrapped_calls(text: &str) -> Vec<ParsedCall> {
    let body = strip_trailing_closes(strip_outer_fence(text));
    let mut offset = 0;

    while offset < body.len() {
        let Some(call) = line_tool_call(&body[offset..]) else {
            return Vec::new();
        };
        let start = offset + call.parse_start;
        if let Some(calls) = parse_call_suffix(&body[start..]) {
            return calls;
        }
        let Some(newline) = body[offset + call.hide_start..].find('\n') else {
            return Vec::new();
        };
        offset += call.hide_start + newline + 1;
    }

    Vec::new()
}

/// Parses a call list that consumes all of `text`.
fn parse_call_suffix(text: &str) -> Option<Vec<ParsedCall>> {
    let mut parser = Parser::new(text.trim());
    let calls = parser.parse_call_list();

    (!calls.is_empty() && parser.rest.trim().is_empty()).then_some(calls)
}

/// Finds and parses the first call list anywhere in `text`.
pub(super) fn parse_calls_anywhere(text: &str) -> Vec<ParsedCall> {
    for (index, _) in text.char_indices() {
        let at_word_start = text[..index]
            .chars()
            .next_back()
            .is_none_or(|ch| !(ch.is_ascii_alphanumeric() || ch == '_'));
        if !at_word_start || !starts_with_tool_call(&text[index..]) {
            continue;
        }
        let mut parser = Parser::new(&text[index..]);
        let calls = parser.parse_call_list();
        if !calls.is_empty() {
            return calls;
        }
    }

    Vec::new()
}

/// Removes surrounding whitespace and one outer Markdown code fence.
pub(super) fn strip_outer_fence(text: &str) -> &str {
    let trimmed = text.trim();
    let Some(rest) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let body = rest
        .find('\n')
        .map_or(rest, |position| &rest[position + 1..]);

    body.trim_end()
        .strip_suffix("```")
        .map_or(trimmed, str::trim)
}

/// Removes trailing call-block closing tags and whitespace.
fn strip_trailing_closes(mut text: &str) -> &str {
    text = text.trim();
    loop {
        let next = [CALLS_CLOSE, TOOL_CALLS_CLOSE]
            .iter()
            .find_map(|close| text.strip_suffix(close));
        match next {
            Some(rest) => text = rest.trim_end(),
            None => return text,
        }
    }
}

/// Cursor-based LL(1) parser over the body of one `<calls>...</calls>` block.
struct Parser<'a> {
    /// Remaining unparsed input slice.
    rest: &'a str,
}

impl<'a> Parser<'a> {
    /// Create a parser positioned at the start of `input`.
    fn new(input: &'a str) -> Self {
        Self { rest: input }
    }

    /// Parse one or more `name(key=value, ...);` calls until `closing`.
    fn parse_block_body(&mut self, closing: &str) -> Option<Vec<ParsedCall>> {
        let mut calls = Vec::new();
        self.skip_ws();

        while !self.rest.is_empty() && !self.rest.starts_with(closing) {
            calls.push(self.parse_call()?);
            self.skip_ws();

            if self.eat(';') {
                self.skip_ws();
            }
        }

        self.rest = self.rest.strip_prefix(closing)?;

        (!calls.is_empty()).then_some(calls)
    }

    /// Parses consecutive calls, stopping at the first non-call token.
    fn parse_call_list(&mut self) -> Vec<ParsedCall> {
        let mut calls = Vec::new();

        loop {
            self.skip_ws();
            while self.eat(';') {
                self.skip_ws();
            }
            if self.rest.is_empty() {
                break;
            }
            let Some(call) = self.parse_call() else {
                break;
            };
            calls.push(call);
        }

        calls
    }

    /// Parse one `name(arg1=val1, arg2=val2)` invocation against [`ToolName`].
    fn parse_call(&mut self) -> Option<(ToolName, Map<String, Value>)> {
        let name = ToolName::parse(self.parse_ident()?)?;
        self.skip_ws();

        if !self.eat('(') {
            return None;
        }

        let args = self.parse_args()?;
        self.skip_ws();

        if !self.eat(')') {
            return None;
        }

        Some((name, args))
    }

    /// Parse comma-separated `key=value` arguments up to `)`.
    fn parse_args(&mut self) -> Option<Map<String, Value>> {
        let mut map = Map::new();
        self.skip_ws();

        if self.peek() == Some(')') {
            return Some(map);
        }

        loop {
            self.skip_ws();
            let key = self.parse_ident()?.to_string();
            self.skip_ws();

            if !self.eat('=') {
                return None;
            }

            self.skip_ws();
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();

            if self.eat(',') {
                self.skip_ws();
                if self.peek() == Some(')') {
                    break;
                }
                continue;
            }

            break;
        }

        Some(map)
    }

    /// Parse one typed argument value: triple-quoted string, quoted string,
    /// array, boolean, or number.
    fn parse_value(&mut self) -> Option<Value> {
        if self.rest.starts_with("\"\"\"") {
            return self.parse_triple_quoted().map(Value::String);
        }

        match self.peek()? {
            '"' | '\'' => self.parse_quoted(self.peek()?).map(Value::String),
            '[' => self.parse_array().map(Value::Array),
            't' | 'f' => self.parse_bool().map(Value::Bool),
            'n' => self.parse_null().map(|()| Value::Null),
            '-' | '0'..='9' => self.parse_number().map(Value::Number),
            _ => None,
        }
    }

    /// Parse a verbatim `"""..."""` string, stripping a single leading newline
    /// immediately after the opening delimiter if present.
    fn parse_triple_quoted(&mut self) -> Option<String> {
        let after_open = self.rest.strip_prefix("\"\"\"")?;
        let end = after_open.find("\"\"\"")?;
        let raw = &after_open[..end];
        let trimmed = raw
            .strip_prefix("\r\n")
            .or_else(|| raw.strip_prefix('\n'))
            .unwrap_or(raw);

        self.rest = &after_open[end + 3..];

        Some(trimmed.to_string())
    }

    /// Parse a quoted string with standard backslash escapes.
    fn parse_quoted(&mut self, quote: char) -> Option<String> {
        self.rest = self.rest.strip_prefix(quote)?;
        let mut out = String::new();
        let mut chars = self.rest.char_indices();

        while let Some((idx, ch)) = chars.next() {
            if ch == quote {
                self.rest = &self.rest[idx + ch.len_utf8()..];
                return Some(out);
            }
            if ch == '\\' {
                let (_, escaped) = chars.next()?;
                push_unescaped(&mut out, escaped);
                continue;
            }
            out.push(ch);
        }

        None
    }

    /// Parse a bracketed array `[v1, v2, ...]`.
    fn parse_array(&mut self) -> Option<Vec<Value>> {
        self.rest = self.rest.strip_prefix('[')?;
        let mut items = Vec::new();
        self.skip_ws();

        if self.eat(']') {
            return Some(items);
        }

        loop {
            self.skip_ws();
            items.push(self.parse_value()?);
            self.skip_ws();

            if self.eat(',') {
                self.skip_ws();
                if self.eat(']') {
                    return Some(items);
                }
                continue;
            }

            if self.eat(']') {
                return Some(items);
            }

            return None;
        }
    }

    /// Parse `true` or `false`.
    fn parse_bool(&mut self) -> Option<bool> {
        for (keyword, val) in [("true", true), ("false", false)] {
            if let Some(after) = self.rest.strip_prefix(keyword)
                && !after
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            {
                self.rest = after;
                return Some(val);
            }
        }

        None
    }

    /// Parse the `null` literal.
    fn parse_null(&mut self) -> Option<()> {
        let after = self.rest.strip_prefix("null")?;
        if after
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        {
            return None;
        }
        self.rest = after;
        Some(())
    }

    /// Parse an integer or floating-point number.
    fn parse_number(&mut self) -> Option<Number> {
        let len = self
            .rest
            .bytes()
            .take_while(|byte| {
                byte.is_ascii_digit() || matches!(byte, b'-' | b'.' | b'e' | b'E' | b'+')
            })
            .count();

        let (token, after) = self.rest.split_at(len);
        self.rest = after;

        if let Ok(integer) = token.parse::<i64>() {
            return Some(Number::from(integer));
        }

        token.parse::<f64>().ok().and_then(Number::from_f64)
    }

    /// Parse an identifier `[A-Za-z_][A-Za-z0-9_]*`.
    fn parse_ident(&mut self) -> Option<&'a str> {
        let mut chars = self.rest.char_indices();
        let (_, first) = chars.next()?;

        if !first.is_ascii_alphabetic() && first != '_' {
            return None;
        }

        let end = chars
            .find(|(_, ch)| !ch.is_ascii_alphanumeric() && *ch != '_')
            .map_or(self.rest.len(), |(idx, _)| idx);

        let (ident, after) = self.rest.split_at(end);
        self.rest = after;

        Some(ident)
    }

    /// Advance past ASCII whitespace.
    fn skip_ws(&mut self) {
        self.rest = self.rest.trim_start();
    }

    /// Inspect the next character without consuming it.
    fn peek(&self) -> Option<char> {
        self.rest.chars().next()
    }

    /// Consume `expected` if it is the next character.
    fn eat(&mut self, expected: char) -> bool {
        if let Some(after) = self.rest.strip_prefix(expected) {
            self.rest = after;
            return true;
        }

        false
    }
}

/// Appends one backslash-escaped character inside a quoted string.
fn push_unescaped(out: &mut String, ch: char) {
    match ch {
        'n' => out.push('\n'),
        'r' => out.push('\r'),
        't' => out.push('\t'),
        '"' | '\'' | '\\' => out.push(ch),
        other => {
            out.push('\\');
            out.push(other);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_multiple_calls_with_all_value_types() {
        let text = r#"<calls>
read_file(path="src/main.rs", offset=1, limit=50);
write_file(path="a.rs", content="""
fn main() {
    println!("hello \"world\"");
}""");
ask_user(question="Pick one:\nA\tB\r", options=["db", "codec"], multiple=true, ratio=0.5, neg=-2, empty=[]);
list_files();
</calls>"#;

        let calls = parse_calls_blocks(text);

        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].0, ToolName::ReadFile);
        assert_eq!(calls[0].1["path"], json!("src/main.rs"));
        assert_eq!(calls[0].1["offset"], json!(1));
        assert_eq!(calls[1].0, ToolName::WriteFile);
        assert_eq!(
            calls[1].1["content"],
            json!("fn main() {\n    println!(\"hello \\\"world\\\"\");\n}")
        );
        assert_eq!(calls[2].0, ToolName::AskUser);
        assert_eq!(calls[2].1["options"], json!(["db", "codec"]));
        assert_eq!(calls[2].1["multiple"], json!(true));
        assert_eq!(calls[2].1["ratio"], json!(0.5));
        assert_eq!(calls[2].1["neg"], json!(-2));
        assert_eq!(calls[2].1["empty"], json!([]));
        assert_eq!(calls[3].0, ToolName::ListFiles);
        assert!(calls[3].1.is_empty());
    }

    #[test]
    fn parses_false_bool_and_rejects_malformed_or_unknown_tools() {
        let valid =
            parse_calls_blocks("<calls>edit_file(path=\"a.rs\", replace_all=false)</calls>");

        assert_eq!(valid.len(), 1);
        assert_eq!(valid[0].0, ToolName::EditFile);
        assert_eq!(valid[0].1["replace_all"], json!(false));

        for broken in [
            "<calls>read_file(path=\"a.rs\")",
            "<calls></calls>",
            "<calls>read_file</calls>",
            "<calls>read_file(path=\"a.rs\"</calls>",
            "<calls>read_file(path \"a.rs\")</calls>",
            "<calls>read_file(path=@)</calls>",
            "<calls>read_file(path=\"unclosed)</calls>",
            "<calls>read_file(options=[1 2])</calls>",
            "<calls>read_file(flag=tru)</calls>",
            "<calls>123bad()</calls>",
            "<calls>rm_rf(path=\"/\");</calls>",
        ] {
            assert!(parse_calls_blocks(broken).is_empty(), "{broken}");
        }
    }

    #[test]
    fn detects_calls_marker_in_raw_text() {
        assert!(has_calls_marker("<calls>list_files();"));
        assert!(!has_calls_marker("plain answer without tags"));
    }

    #[test]
    fn handles_closing_tag_inside_strings_and_trailing_commas() {
        let text = r#"<calls>
write_file(path="doc.md", content="""
Example: <calls>list_files();</calls>
""",);
edit_file(path="parser.rs", old_string="</calls>", new_string="</calls>",);
</calls>"#;

        let calls = parse_calls_blocks(text);

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, ToolName::WriteFile);
        assert_eq!(
            calls[0].1["content"],
            json!("Example: <calls>list_files();</calls>\n")
        );
        assert_eq!(calls[1].0, ToolName::EditFile);
        assert_eq!(calls[1].1["old_string"], json!("</calls>"));
        assert!(parse_calls_blocks("<calls>edit_file(replace_all=true_flag)</calls>").is_empty());
    }
    #[test]
    fn parses_tool_calls_alias_and_unwrapped_prose_calls() {
        let calls =
            parse_calls_text("<tool_calls>\nread_file(path=\"a.rs\", offset=null);\n</tool_calls>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, ToolName::ReadFile);
        assert_eq!(calls[0].1["offset"], Value::Null);

        let calls =
            parse_calls_text("I'll check first.\n list_files(path=\"src\"); </calls>\n</calls>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, ToolName::ListFiles);

        let calls = parse_calls_text("The file is done.\n\nfinish(summary=\"ok\");\n</tool_calls>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1["summary"], json!("ok"));

        let calls = parse_calls_text("<|calls>\nlist_files(path=\"src\");\n</|calls>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, ToolName::ListFiles);
    }

    #[test]
    fn malformed_block_does_not_execute_nested_example_calls() {
        let broken = concat!(
            "<calls>\n",
            "write_file(path=\"a.rs\", content=\"let x = r#\"\n",
            "<calls>\nread_file(path=\"b.rs\");\n</calls>\n",
            "\"#;\");\n",
            "</calls>",
        );
        assert!(parse_calls_text(broken).is_empty());
        assert!(has_calls_marker(broken));
        assert!(has_calls_marker("plain <finish>tag</finish>"));
        assert!(!has_calls_marker("don't list the calls"));
    }
}
