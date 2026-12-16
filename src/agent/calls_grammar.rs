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
const CALLS_OPEN: &str = "<calls>";

/// Closes a `<calls>` block.
const CALLS_CLOSE: &str = "</calls>";

/// Whether `model` uses the LL(1) `<calls>` grammar natively instead of
/// OpenAI `tools` JSON schemas.
pub(super) fn uses_calls_grammar(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();

    lower.contains("tigress_cub") || lower.contains("tigress-cub")
}

/// Whether `text` contains a `<calls>` block marker.
pub(super) fn has_calls_marker(text: &str) -> bool {
    text.contains(CALLS_OPEN)
}

/// Every valid typed tool call inside `<calls>...</calls>` blocks in `text`.
///
/// Enforces the closed 11-tool [`ToolName`] terminal alphabet at parse time.
/// Returns an empty list when no complete block is present or a block is
/// malformed.
pub(super) fn parse_calls_blocks(mut text: &str) -> Vec<(ToolName, Map<String, Value>)> {
    let mut parsed = Vec::new();

    while let Some(open) = text.find(CALLS_OPEN) {
        let after_open = &text[open + CALLS_OPEN.len()..];
        let mut parser = Parser::new(after_open);

        if let Some(calls) = parser.parse_block_body() {
            parsed.extend(calls);
            text = parser.rest;
            continue;
        }

        let Some(close) = after_open.find(CALLS_CLOSE) else {
            break;
        };

        text = &after_open[close + CALLS_CLOSE.len()..];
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
    fn parse_block_body(&mut self) -> Option<Vec<(ToolName, Map<String, Value>)>> {
        let mut calls = Vec::new();
        self.skip_ws();

        while !self.rest.is_empty() && !self.rest.starts_with(CALLS_CLOSE) {
            calls.push(self.parse_call()?);
            self.skip_ws();

            if self.eat(';') {
                self.skip_ws();
            }
        }

        self.rest = self.rest.strip_prefix(CALLS_CLOSE)?;

        (!calls.is_empty()).then_some(calls)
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
            '"' => self.parse_quoted().map(Value::String),
            '[' => self.parse_array().map(Value::Array),
            't' | 'f' => self.parse_bool().map(Value::Bool),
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

    /// Parse a double-quoted string with standard backslash escapes.
    fn parse_quoted(&mut self) -> Option<String> {
        self.rest = self.rest.strip_prefix('"')?;
        let mut out = String::new();
        let mut chars = self.rest.char_indices();

        while let Some((idx, ch)) = chars.next() {
            match ch {
                '"' => {
                    self.rest = &self.rest[idx + 1..];
                    return Some(out);
                }
                '\\' => {
                    let (_, escaped) = chars.next()?;
                    out.push(unescape(escaped));
                }
                other => out.push(other),
            }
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

/// Decode one backslash-escaped character inside a quoted string.
fn unescape(ch: char) -> char {
    match ch {
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        other => other,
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
    fn selects_calls_grammar_for_tigress_cub_models() {
        assert!(uses_calls_grammar("tigress_cub"));
        assert!(uses_calls_grammar("tigress_cub-fp8"));
        assert!(uses_calls_grammar("arpanpathak/tigress-cub"));
        assert!(!uses_calls_grammar("gemma4:26b"));
        assert!(!uses_calls_grammar("deepseek-chat"));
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
}
