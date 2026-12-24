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

/// Whether `text` holds a malformed or unparsed tool-call construct outside
/// `<calls>...</calls>` so the agent loop never mistakes raw tool syntax for a
/// final answer.
///
/// Ordinary prose and fenced code examples return `false`.
pub(super) fn has_malformed_tool_call(text: &str) -> bool {
    let trimmed = text.trim();
    let stripped = super::tool::strip_code_fence(trimmed).trim();

    if parses_only_calls(stripped) {
        return true;
    }

    outside_code_fences(trimmed).any(|segment| {
        segment.contains("<tool_call>")
            || segment.contains("</tool_call>")
            || segment.contains("<function=")
            || xml_tags(segment).any(|(tag, rest)| is_xml_tool_tag(tag, rest))
    })
}

/// Recover unambiguous tool calls written outside `<calls>...</calls>` across
/// the closed 11-tool [`ToolName`] alphabet:
///
/// - Standalone or single-fenced LL(1) calls (`read_file(path="a.rs");`)
/// - Qwen3-Coder / Nemotron XML calls (`<function=web_search><parameter=query>...</parameter></function>`)
/// - Tool-named XML blocks with `key=value` bodies (`<web_search>\nquery="..."\n</web_search>`)
/// - Tool-named XML attribute tags (`<finish summary="..."/>`)
/// - Invented XML wrappers around valid LL(1) calls (`<read_file_cont>read_file(...);</read_file_cont>`)
///
/// Code fences inside mixed prose are skipped so documentation examples never
/// execute as tool calls.
pub(super) fn parse_recovered_calls(text: &str) -> Vec<ParsedCall> {
    let trimmed = text.trim();
    let stripped = super::tool::strip_code_fence(trimmed).trim();

    if let Some(calls) = Parser::new(stripped).parse_calls_until_end() {
        return calls;
    }

    let mut recovered = Vec::new();
    for segment in outside_code_fences(trimmed) {
        collect_xml_calls(segment, &mut recovered);
    }

    recovered
}

/// Byte offset where the first `<calls>` block or recovered XML tool tag begins
/// in `text`, used to separate preceding prose from tool markup.
pub(super) fn first_call_offset(text: &str) -> Option<usize> {
    if let Some(open) = text.find(CALLS_OPEN) {
        return Some(open);
    }

    let base = text.as_ptr() as usize;
    for segment in outside_code_fences(text) {
        let seg_offset = segment.as_ptr() as usize - base;
        if let Some(rel) = first_xml_call_offset(segment) {
            return Some(seg_offset + rel);
        }
    }

    None
}

/// Byte offset of the first XML tool invocation tag within a non-fenced
/// `segment`.
fn first_xml_call_offset(segment: &str) -> Option<usize> {
    let mut cursor = 0;
    while let Some(lt_rel) = segment[cursor..].find('<') {
        let lt = cursor + lt_rel;
        let after_lt = &segment[lt + 1..];
        let Some((tag, rest)) = after_lt.split_once('>') else {
            break;
        };
        let tag_trim = tag.trim();
        if tag_trim == "tool_call"
            || tag_trim.starts_with("function=")
            || is_xml_tool_tag(tag_trim, rest)
        {
            return Some(lt);
        }
        cursor = lt + 1 + tag.len() + 1;
    }

    None
}

/// Collect every valid XML-formatted tool call from a non-fenced `segment`.
fn collect_xml_calls(segment: &str, out: &mut Vec<ParsedCall>) {
    let mut rest = segment;

    while let Some(lt) = rest.find('<') {
        let after_lt = &rest[lt + 1..];
        let Some((raw_tag, after_gt)) = after_lt.split_once('>') else {
            break;
        };
        let tag = raw_tag.trim();

        if let Some((call, next)) = parse_qwen_function_tag(tag, after_gt) {
            out.push(call);
            rest = next;
            continue;
        }

        if let Some((call, next)) = parse_xml_attr_call(tag, after_gt) {
            out.push(call);
            rest = next;
            continue;
        }

        if let Some((call, next)) = parse_xml_named_kv_call(tag, after_gt) {
            out.push(call);
            rest = next;
            continue;
        }

        if is_xml_tag_name(tag)
            && let Some((calls, next)) = parse_xml_wrapped_ll1_calls(tag, after_gt)
        {
            out.extend(calls);
            rest = next;
            continue;
        }

        rest = after_gt;
    }
}

/// Parse `<function=tool_name><parameter=k>v</parameter>...</function>`.
fn parse_qwen_function_tag<'a>(tag: &str, after_gt: &'a str) -> Option<(ParsedCall, &'a str)> {
    let name_str = tag.strip_prefix("function=")?.trim();
    let name = ToolName::parse(name_str)?;
    let (body, next) = split_close_tag("function", after_gt)?;
    let mut args = Map::new();
    let mut scan = body;

    while let Some(open) = scan.find("<parameter=") {
        let after_open = &scan[open + "<parameter=".len()..];
        let (param_name, after_param_gt) = after_open.split_once('>')?;
        let key = param_name.trim();
        let (val_raw, after_close) = after_param_gt.split_once("</parameter>")?;
        let val = val_raw
            .strip_prefix("\r\n")
            .or_else(|| val_raw.strip_prefix('\n'))
            .unwrap_or(val_raw);
        let val = val
            .strip_suffix("\r\n")
            .or_else(|| val.strip_suffix('\n'))
            .unwrap_or(val);
        args.insert(key.to_string(), parse_xml_param_value(val));
        scan = after_close;
    }

    Some(((name, args), next))
}

/// Convert an XML `<parameter=...>` text value to a typed JSON [`Value`]:
/// JSON arrays/booleans/numbers when valid, otherwise a literal string.
fn parse_xml_param_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed.starts_with('[')
        && let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed)
    {
        return Value::Array(items);
    }
    if let Ok(integer) = trimmed.parse::<i64>() {
        return Value::Number(Number::from(integer));
    }

    Value::String(raw.to_string())
}

/// Parse `<tool_name key=value .../>` or `<tool_name key=value ...></tool_name>`.
fn parse_xml_attr_call<'a>(tag: &str, after_gt: &'a str) -> Option<(ParsedCall, &'a str)> {
    let self_closing = tag.ends_with('/');
    let clean = tag.strip_suffix('/').unwrap_or(tag).trim();
    let (name_str, attrs) = clean.split_once(char::is_whitespace)?;
    let name = ToolName::parse(name_str)?;
    let args = Parser::new(attrs.trim()).parse_kv_pairs_until_end()?;
    let next = if self_closing {
        after_gt
    } else {
        let close = format!("</{name_str}>");
        after_gt
            .split_once(&close)
            .map_or(after_gt, |(_, tail)| tail)
    };

    Some(((name, args), next))
}

/// Parse `<tool_name>\nkey=value\n</tool_name>` (for example
/// `<web_search>\nquery="..."\n</web_search>`).
fn parse_xml_named_kv_call<'a>(tag: &str, after_gt: &'a str) -> Option<(ParsedCall, &'a str)> {
    let name = ToolName::parse(tag)?;
    let (body, next) = split_close_tag(tag, after_gt)?;
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Some(((name, Map::new()), next));
    }

    let args = Parser::new(trimmed).parse_kv_pairs_until_end()?;
    Some(((name, args), next))
}

/// Parse `<wrapper_tag>\ntool_name(...);\n</wrapper_tag>`.
fn parse_xml_wrapped_ll1_calls<'a>(
    tag: &str,
    after_gt: &'a str,
) -> Option<(Vec<ParsedCall>, &'a str)> {
    let (body, next) = split_close_tag(tag, after_gt)?;
    let calls = Parser::new(body.trim()).parse_calls_until_end()?;

    Some((calls, next))
}

/// Split `after_gt` at the matching `</tag>` close tag, consuming any duplicate
/// consecutive `</tag>` lines emitted by models.
fn split_close_tag<'a>(tag: &str, after_gt: &'a str) -> Option<(&'a str, &'a str)> {
    let close = format!("</{tag}>");
    let (body, mut tail) = after_gt.split_once(&close)?;
    while let Some(rest) = tail.trim_start().strip_prefix(&close) {
        tail = rest;
    }

    Some((body, tail))
}

/// Yield non-fenced text segments of `text`, skipping ```` ```...``` ```` blocks
/// so code examples in prose never trigger tool parsing or rejection.
fn outside_code_fences(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    let mut in_fence = false;

    std::iter::from_fn(move || {
        while !rest.is_empty() {
            if let Some(idx) = rest.find("```") {
                let before = &rest[..idx];
                rest = &rest[idx + 3..];
                if !in_fence {
                    in_fence = true;
                    if !before.is_empty() {
                        return Some(before);
                    }
                } else {
                    in_fence = false;
                }
            } else {
                let tail = rest;
                rest = "";
                if !in_fence {
                    return Some(tail);
                }
            }
        }
        None
    })
}

/// Whether `input` parses completely from start to end as one or more valid
/// LL(1) tool calls.
fn parses_only_calls(input: &str) -> bool {
    !input.is_empty() && Parser::new(input).parse_calls_until_end().is_some()
}

/// Lazy iterator over `(tag_content, remaining_text)` for every `<...>` in
/// `text`.
fn xml_tags(text: &str) -> impl Iterator<Item = (&str, &str)> {
    std::iter::successors(next_xml_tag(text), |(_, rest)| next_xml_tag(rest))
}

/// Whether an XML tag `<tag>` with trailing text `rest` is a tool invocation
/// outside `<calls>`: a tag naming a known [`ToolName`] (either bare
/// `<web_search>...</web_search>` or attribute-style `<finish summary="...">`),
/// or any XML tag wrapping LL(1) tool calls such as `<read_file_cont>...</read_file_cont>`.
fn is_xml_tool_tag(tag: &str, rest: &str) -> bool {
    let clean = tag.trim().strip_suffix('/').unwrap_or(tag.trim()).trim();

    ToolName::parse(clean).is_some()
        || is_xml_attr_tool_tag(clean)
        || (is_xml_tag_name(clean) && parses_only_calls(xml_tag_body(clean, rest)))
}

/// Whether `tag` begins with a known [`ToolName`] followed by an attribute
/// assignment (`name key=...`), such as `finish summary="""..."""`.
fn is_xml_attr_tool_tag(tag: &str) -> bool {
    let Some((name, attrs)) = tag.trim().split_once(char::is_whitespace) else {
        return false;
    };

    ToolName::parse(name).is_some() && attrs.contains('=')
}

/// Find the next `<tag>` in `text`, returning `(tag, remaining_text)`.
fn next_xml_tag(text: &str) -> Option<(&str, &str)> {
    let (_, after_lt) = text.split_once('<')?;
    after_lt.split_once('>')
}

/// Body after `<tag>`, trimmed up to `</tag>` when present or to the end of
/// `after_tag` otherwise.
fn xml_tag_body<'a>(tag: &str, after_tag: &'a str) -> &'a str {
    let close_tag = format!("</{tag}>");
    let body = after_tag
        .split_once(&close_tag)
        .map_or(after_tag, |(inner, _)| inner);

    body.trim()
}

/// Whether `tag` is an XML-style identifier `[A-Za-z_][A-Za-z0-9_-]*`.
fn is_xml_tag_name(tag: &str) -> bool {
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

    /// Parse one or more `key=value` pairs (separated by commas, semicolons, or
    /// whitespace/newlines) consuming the entire remaining input.
    fn parse_kv_pairs_until_end(&mut self) -> Option<Map<String, Value>> {
        let mut map = Map::new();
        self.skip_ws();

        while !self.rest.is_empty() {
            let key = self.parse_ident()?.to_string();
            self.skip_ws();
            if !self.eat('=') {
                return None;
            }
            self.skip_ws();
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            let _ = self.eat(',') || self.eat(';');
            self.skip_ws();
        }

        (!map.is_empty()).then_some(map)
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
    fn recovers_unambiguous_xml_and_standalone_tool_calls_without_false_positives() {
        let nemotron_xml = "<web_search>\nquery=\"Orange Pi 6B specifications GPU Mali AMD\"\n</web_search>\n</web_search>";
        let qwen_xml = "<tool_call>\n<function=web_search>\n<parameter=query>\nOrange Pi 6B Panfrost\n</parameter>\n</function>\n</tool_call>";
        let wrapped = "<read_file_cont>\nread_file(path=\"gpu-accelerated-kubernetes/src/01-informers.md\", offset=340, limit=100);\n</read_file_cont>";
        let xml_finish = "Prose.\n\n<finish summary=\"\"\"done\"\"\"></finish>";
        let xml_self_close = "<web_search query=\"rk3588 panthor\"/>";
        let standalone = "read_file(path=\"src/main.rs\", offset=1, limit=50);";
        let fenced = "```\nlist_files(path=\".\");\n```";

        let c1 = parse_recovered_calls(nemotron_xml);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].0, ToolName::WebSearch);
        assert_eq!(
            c1[0].1["query"],
            json!("Orange Pi 6B specifications GPU Mali AMD")
        );

        let c2 = parse_recovered_calls(qwen_xml);
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].0, ToolName::WebSearch);
        assert_eq!(c2[0].1["query"], json!("Orange Pi 6B Panfrost"));

        let c3 = parse_recovered_calls(wrapped);
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].0, ToolName::ReadFile);
        assert_eq!(c3[0].1["offset"], json!(340));

        let c4 = parse_recovered_calls(xml_finish);
        assert_eq!(c4.len(), 1);
        assert_eq!(c4[0].0, ToolName::Finish);
        assert_eq!(c4[0].1["summary"], json!("done"));
        assert_eq!(first_call_offset(xml_finish), Some(8));

        let c5 = parse_recovered_calls(xml_self_close);
        assert_eq!(c5.len(), 1);
        assert_eq!(c5[0].0, ToolName::WebSearch);
        assert_eq!(c5[0].1["query"], json!("rk3588 panthor"));

        assert_eq!(parse_recovered_calls(standalone).len(), 1);
        assert_eq!(parse_recovered_calls(fenced).len(), 1);

        // Code examples inside prose must not trigger recovery or rejection.
        let doc_example =
            "Example XML:\n```xml\n<web_search>\nquery=\"docs\"\n</web_search>\n```\nDone.";
        assert!(parse_recovered_calls(doc_example).is_empty());
        assert!(!has_malformed_tool_call(doc_example));

        // Malformed tool tags outside code fences are still flagged so they never become Answer.
        let unclosed = "<call>\nread_file(path=\"src/main.rs\");";
        let broken_xml = "<web_search>\nnot valid kv\n</web_search>";
        assert!(parse_recovered_calls(unclosed).is_empty());
        assert!(has_malformed_tool_call(unclosed));
        assert!(parse_recovered_calls(broken_xml).is_empty());
        assert!(has_malformed_tool_call(broken_xml));

        assert!(!has_malformed_tool_call(
            "Use:\nread_file(path=\"a.rs\")\nto inspect files."
        ));
        assert!(!has_malformed_tool_call("Call read_file(path) in docs."));
        assert!(!has_malformed_tool_call("<div>Hello world</div>"));
        assert!(!has_malformed_tool_call("Plain answer text."));
    }

    #[test]
    fn triple_quoted_string_keeps_trailing_quote_before_closing_delimiter() {
        let text = "<calls>\nwrite_file(path=\"a.txt\", content=\"\"\"say \"hi\"\"\"\");\n</calls>";
        let calls = parse_calls_blocks(text);

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1["content"], json!("say \"hi\""));
    }
}
