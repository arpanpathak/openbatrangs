//! # LL(1) `<calls>` tool-call grammar parser
//!
//! Recognizes deterministic typed tool blocks:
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

/// A validated tool call: tool name and typed argument map.
pub(super) type ParsedCall = (ToolName, Map<String, Value>);

/// Whether `text` contains a `<calls>` or `</calls>` block marker.
pub(super) fn has_calls_marker(text: &str) -> bool {
    text.contains(CALLS_OPEN) || text.contains(CALLS_CLOSE)
}

/// Whether `text` holds a tool call outside `<calls>...</calls>`: wrapped in a
/// tag (such as `<read_file_cont>`, `<web_search>`, or `<finish summary="...">`)
/// or written alone without surrounding text.
///
/// Ordinary text and fenced code examples return `false`.
pub(super) fn has_tool_call_outside_calls_block(text: &str) -> bool {
    let trimmed = text.trim();
    let stripped = super::tool::strip_code_fence(trimmed).trim();

    parses_only_calls(stripped)
        || trimmed
            .split("```")
            .step_by(2)
            .any(|part| angle_tags(part).any(|(tag, rest)| is_unwrapped_tool_tag(tag, rest)))
}

/// Whether `input` parses completely from start to end as one or more valid
/// LL(1) tool calls.
fn parses_only_calls(input: &str) -> bool {
    !input.is_empty() && Parser::new(input).parse_calls_until_end().is_some()
}

/// Lazy iterator over `(tag_content, remaining_text)` for every `<...>` in
/// `text`.
fn angle_tags(text: &str) -> impl Iterator<Item = (&str, &str)> {
    std::iter::successors(next_angle_tag(text), |(_, rest)| next_angle_tag(rest))
}

/// Whether `<tag>` with trailing text `rest` is a tool invocation outside
/// `<calls>`: a tag naming a known [`ToolName`] (bare `<web_search>`,
/// `<finish summary="...">`, or `<function=web_search>`), or any tag wrapping
/// valid LL(1) calls (`<read_file_cont>read_file(...);</read_file_cont>`).
fn is_unwrapped_tool_tag(tag: &str, rest: &str) -> bool {
    let clean = tag.trim().trim_end_matches('/').trim();
    let head = clean
        .strip_prefix("function=")
        .unwrap_or(clean)
        .split_whitespace()
        .next()
        .unwrap_or("");

    ToolName::parse(head).is_some()
        || (is_tag_name(clean) && parses_only_calls(tag_body(clean, rest)))
}

/// Find the next `<tag>` in `text`, returning `(tag, remaining_text)`.
fn next_angle_tag(text: &str) -> Option<(&str, &str)> {
    let (_, after_lt) = text.split_once('<')?;
    after_lt.split_once('>')
}

/// Body after `<tag>`, trimmed up to `</tag>` when present or to the end of
/// `after_tag` otherwise.
fn tag_body<'a>(tag: &str, after_tag: &'a str) -> &'a str {
    let close_tag = format!("</{tag}>");
    let body = after_tag
        .split_once(&close_tag)
        .map_or(after_tag, |(inner, _)| inner);

    body.trim()
}

/// Whether `tag` is a tag identifier `[A-Za-z_][A-Za-z0-9_-]*`.
fn is_tag_name(tag: &str) -> bool {
    let mut chars = tag.chars();
    let Some(first) = chars.next() else {
        return false;
    };

    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

/// Every valid typed tool call inside `<calls>...</calls>` blocks in `text`.
///
/// Enforces the closed 11-tool [`ToolName`] terminal alphabet at parse time.
/// A malformed block yields no calls, so nested examples inside a broken block
/// are never executed.
pub(super) fn parse_calls_blocks(mut text: &str) -> Vec<ParsedCall> {
    let mut parsed = Vec::new();

    while let Some(open) = text.find(CALLS_OPEN) {
        let after_open = &text[open + CALLS_OPEN.len()..];
        let mut parser = Parser::new(after_open);

        let Some(calls) = parser.parse_block_body() else {
            return Vec::new();
        };

        parsed.extend(calls);
        text = parser.rest;
    }

    parsed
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

    /// Parse one or more `name(key=value, ...);` calls until `</calls>`.
    fn parse_block_body(&mut self) -> Option<Vec<ParsedCall>> {
        let calls = self.parse_calls_while(|rest| rest.starts_with(CALLS_CLOSE))?;
        self.rest = self.rest.strip_prefix(CALLS_CLOSE)?;

        Some(calls)
    }

    /// Parse one or more `name(key=value, ...);` calls consuming the entire
    /// remaining input.
    fn parse_calls_until_end(&mut self) -> Option<Vec<ParsedCall>> {
        self.parse_calls_while(|_| false)
    }

    /// Parse one or more `name(key=value, ...);` calls until `stop` matches or
    /// input ends.
    fn parse_calls_while(&mut self, stop: impl Fn(&str) -> bool) -> Option<Vec<ParsedCall>> {
        let mut calls = Vec::new();
        self.skip_ws();

        while !self.rest.is_empty() && !stop(self.rest) {
            calls.push(self.parse_call()?);
            self.skip_ws();
            self.eat(';');
            self.skip_ws();
        }

        (!calls.is_empty()).then_some(calls)
    }

    /// Parse one `name(arg1=val1, arg2=val2)` invocation against [`ToolName`].
    fn parse_call(&mut self) -> Option<ParsedCall> {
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
    /// array, boolean, null, or number.
    fn parse_value(&mut self) -> Option<Value> {
        if self.rest.starts_with("\"\"\"") {
            return self.parse_triple_quoted().map(Value::String);
        }

        match self.peek()? {
            quote @ ('"' | '\'') => self.parse_quoted(quote).map(Value::String),
            '[' => self.parse_array().map(Value::Array),
            't' | 'f' => self.parse_bool().map(Value::Bool),
            'n' => self.parse_null().map(|()| Value::Null),
            '-' | '0'..='9' => self.parse_number().map(Value::Number),
            _ => None,
        }
    }

    /// Parse a verbatim `"""..."""` string, stripping a single leading newline
    /// immediately after the opening delimiter if present. Trailing double
    /// quotes adjacent to the closing `"""` (such as `""""`) stay part of the
    /// string value.
    fn parse_triple_quoted(&mut self) -> Option<String> {
        let after_open = self.rest.strip_prefix("\"\"\"")?;
        let first_close = after_open.find("\"\"\"")?;
        let extra_quotes = after_open[first_close + 3..]
            .bytes()
            .take_while(|&byte| byte == b'"')
            .count();
        let end = first_close + extra_quotes;
        let raw = &after_open[..end];
        let trimmed = raw
            .strip_prefix("\r\n")
            .or_else(|| raw.strip_prefix('\n'))
            .unwrap_or(raw);

        self.rest = &after_open[end + 3..];

        Some(trimmed.to_string())
    }

    /// Parse a quoted string with standard backslash escapes, preserving
    /// unknown escapes such as `\d` or `\s` in regular expressions.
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
            if self.eat_keyword(keyword) {
                return Some(val);
            }
        }

        None
    }

    /// Parse the `null` literal.
    fn parse_null(&mut self) -> Option<()> {
        self.eat_keyword("null").then_some(())
    }

    /// Consume `keyword` only when not immediately followed by an identifier character.
    fn eat_keyword(&mut self, keyword: &str) -> bool {
        let Some(after) = self.rest.strip_prefix(keyword) else {
            return false;
        };
        if after
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        {
            return false;
        }
        self.rest = after;
        true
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

/// Append one backslash-escaped character inside a quoted string, preserving
/// regex escapes such as `\d` and `\s`.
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
grep_files(pattern="\d+\s+items", path='src');
read_file(path="b.rs", offset=null);
list_files();
</calls>"#;

        let calls = parse_calls_blocks(text);

        assert_eq!(calls.len(), 6);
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
        assert_eq!(calls[3].0, ToolName::GrepFiles);
        assert_eq!(calls[3].1["pattern"], json!(r"\d+\s+items"));
        assert_eq!(calls[3].1["path"], json!("src"));
        assert_eq!(calls[4].0, ToolName::ReadFile);
        assert_eq!(calls[4].1["offset"], Value::Null);
        assert_eq!(calls[5].0, ToolName::ListFiles);
        assert!(calls[5].1.is_empty());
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
            "<calls>read_file(offset=nullable)</calls>",
            "<calls>123bad()</calls>",
            "<calls>rm_rf(path=\"/\");</calls>",
        ] {
            assert!(parse_calls_blocks(broken).is_empty(), "{broken}");
        }
    }

    #[test]
    fn detects_calls_marker_without_false_positives() {
        assert!(has_calls_marker("<calls>list_files();"));
        assert!(has_calls_marker("list_files();</calls>"));
        assert!(!has_calls_marker("plain answer without tags"));
        assert!(!has_calls_marker("Call read_file(path) in docs."));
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
    fn malformed_block_does_not_execute_nested_example_calls() {
        let broken = concat!(
            "<calls>\n",
            "write_file(path=\"a.rs\", content=\"let x = r#\"\n",
            "<calls>\nread_file(path=\"b.rs\");\n</calls>\n",
            "\"#;\");\n",
            "</calls>",
        );

        assert!(parse_calls_blocks(broken).is_empty());
        assert!(has_calls_marker(broken));
    }

    #[test]
    fn detects_tool_calls_outside_calls_block_without_false_positives() {
        let wrapped = "<read_file_cont>\nread_file(path=\"gpu-accelerated-kubernetes/src/01-informers.md\", offset=340, limit=100);\n</read_file_cont>";
        let tag_finish = "Summary.\n\n<finish summary=\"\"\"done\"\"\"></finish>";
        let tag_search = "<web_search>\nquery=\"Orange Pi 6B\"\n</web_search>\n</web_search>";
        let fn_search = "<function=web_search>\n<parameter=query>docs</parameter>\n</function>";
        let standalone = "read_file(path=\"src/main.rs\", offset=1, limit=50);";
        let fenced = "```\nlist_files(path=\".\");\n```";
        let unclosed = "<call>\nread_file(path=\"src/main.rs\");";

        assert!(has_tool_call_outside_calls_block(wrapped));
        assert!(has_tool_call_outside_calls_block(tag_finish));
        assert!(has_tool_call_outside_calls_block(tag_search));
        assert!(has_tool_call_outside_calls_block(fn_search));
        assert!(has_tool_call_outside_calls_block(standalone));
        assert!(has_tool_call_outside_calls_block(fenced));
        assert!(has_tool_call_outside_calls_block(unclosed));

        assert!(!has_tool_call_outside_calls_block(
            "Example:\n```\n<web_search>\nquery=\"docs\"\n</web_search>\n```\nDone."
        ));

        assert!(!has_tool_call_outside_calls_block(
            "Use:\nread_file(path=\"a.rs\")\nto inspect files."
        ));
        assert!(!has_tool_call_outside_calls_block(
            "Call read_file(path) in docs."
        ));
        assert!(!has_tool_call_outside_calls_block("<div>Hello world</div>"));
        assert!(!has_tool_call_outside_calls_block("Plain answer text."));
    }

    #[test]
    fn triple_quoted_string_keeps_trailing_quote_before_closing_delimiter() {
        let text = "<calls>\nwrite_file(path=\"a.txt\", content=\"\"\"say \"hi\"\"\"\");\n</calls>";
        let calls = parse_calls_blocks(text);

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1["content"], json!("say \"hi\""));
    }
}
