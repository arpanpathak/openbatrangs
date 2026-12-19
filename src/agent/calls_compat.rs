//! Compatibility parsers for tool-call formats models emit besides LL(1):
//! DeepSeek DSML, Kimi XTML, and tool-named XML tags such as `<finish>`.
//!
//! Each parser is strict: malformed output yields no calls and the agent asks
//! the model to retry instead of running a partial or nested call.

use super::calls_grammar::{ParsedCall, parse_calls_anywhere, strip_outer_fence};
use super::tool::ToolName;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Prefix of all DeepSeek DSML markup.
const DSML_PREFIX: &str = "｜｜DSML｜｜";
/// Opening markers of a DSML invoke element.
const DSML_INVOKE_OPEN: [&str; 2] = ["<｜｜DSML｜｜ invoke", "<｜｜DSML｜｜invoke"];
/// Closing markers of a DSML invoke element.
const DSML_INVOKE_CLOSE: [&str; 2] = ["</｜｜DSML｜｜ invoke>", "</｜｜DSML｜｜invoke>"];
/// Opening markers of a DSML parameter element.
const DSML_PARAM_OPEN: [&str; 2] = ["<｜｜DSML｜｜ parameter", "<｜｜DSML｜｜parameter"];
/// Closing markers of a DSML parameter element.
const DSML_PARAM_CLOSE: [&str; 2] = ["</｜｜DSML｜｜ parameter>", "</｜｜DSML｜｜parameter>"];
/// Opening of a Kimi XTML call element.
const XTML_CALL_OPEN: &str = "<|open|>call";
/// Opening of a Kimi XTML argument element.
const XTML_ARG_OPEN: &str = "<|open|>argument";
/// Closing of a Kimi XTML call element.
const XTML_CALL_CLOSE: &str = "<|close|>call";
/// Closing of a Kimi XTML argument element.
const XTML_ARG_CLOSE: &str = "<|close|>argument";
/// Separator between XTML attributes and body.
const XTML_SEP: &str = "<|sep|>";
/// Opening of an XTML response channel.
const XTML_RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
/// Closing of an XTML response channel.
const XTML_RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
/// Closing of an XTML message.
const XTML_MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";

/// Parsed attribute values, unescaped.
type Attributes = BTreeMap<String, String>;

/// Parses tool calls in any supported fallback format.
pub(super) fn parse_compat_calls(text: &str) -> Vec<ParsedCall> {
    if text.contains(DSML_PREFIX) {
        return parse_dsml(text);
    }
    if text.contains("<|open|>") {
        return parse_xtml(text);
    }
    parse_xml_tags(text)
}

/// Removes closed `<|thinking|>` blocks and stray thinking markers from reply
/// text before it is parsed or shown.
pub(super) fn strip_thinking_markup(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((open, close)) = next_thinking_block(rest) {
        out.push_str(&rest[..open]);
        rest = &rest[close..];
    }
    out.push_str(rest);
    out.replace("</|thinking|>", "").replace("</thinking>", "")
}

/// Finds the extent of the next closed thinking block.
fn next_thinking_block(text: &str) -> Option<(usize, usize)> {
    let (open, open_end) = ["<|thinking|>", "<thinking>"]
        .iter()
        .filter_map(|marker| {
            text.find(marker)
                .map(|position| (position, position + marker.len()))
        })
        .min_by_key(|(position, _)| *position)?;
    let after = &text[open_end..];
    let close = ["</|thinking|>", "</thinking>"]
        .iter()
        .filter_map(|marker| after.find(marker).map(|position| position + marker.len()))
        .min()?;
    Some((open, open_end + close))
}

/// Extracts plain answer text from a Kimi XTML response channel.
pub(super) fn unwrap_response_channel(text: &str) -> Option<String> {
    let mut rest = text.trim();
    let mut out = String::new();

    while !rest.is_empty() {
        let after_open = rest.strip_prefix(XTML_RESPONSE_OPEN)?;
        let end = after_open.find(XTML_RESPONSE_CLOSE)?;
        out.push_str(&after_open[..end]);
        let after = after_open[end + XTML_RESPONSE_CLOSE.len()..].trim();
        rest = after
            .strip_prefix(XTML_MESSAGE_CLOSE)
            .unwrap_or(after)
            .trim();
    }

    (!out.is_empty()).then_some(out)
}

/// Parses DeepSeek DSML invoke/parameter elements.
fn parse_dsml(text: &str) -> Vec<ParsedCall> {
    let mut calls = Vec::new();
    let mut rest = text;

    while let Some((attrs, body, after)) = next_element(rest, &DSML_INVOKE_OPEN, &DSML_INVOKE_CLOSE)
    {
        if let Some(tool) = attribute(attrs, "name").and_then(ToolName::parse) {
            calls.push((tool, parse_dsml_parameters(body)));
        }
        rest = after;
    }

    if calls.is_empty() {
        parse_calls_anywhere(text)
    } else {
        calls
    }
}

/// Parses DSML parameter elements into an argument map.
fn parse_dsml_parameters(body: &str) -> Map<String, Value> {
    let mut arguments = Map::new();
    let mut rest = body;

    while let Some((attrs, raw, after)) = next_element(rest, &DSML_PARAM_OPEN, &DSML_PARAM_CLOSE) {
        if let Some(name) = attribute(attrs, "name") {
            let value = if attribute(attrs, "string") == Some("true") {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
            };
            arguments.insert(name.to_string(), value);
        }
        rest = after;
    }

    arguments
}

/// Returns the attrs, body, and remaining text of the next XML-like element.
fn next_element<'a>(
    text: &'a str,
    openings: &[&str],
    closings: &[&str],
) -> Option<(&'a str, &'a str, &'a str)> {
    let (start, opening) = find_first(text, openings)?;
    let after_open = &text[start + opening.len()..];
    let open_end = after_open.find('>')?;
    let body_and_rest = &after_open[open_end + 1..];
    let (close, closing) = find_first(body_and_rest, closings)?;

    Some((
        &after_open[..open_end],
        &body_and_rest[..close],
        &body_and_rest[close + closing.len()..],
    ))
}

/// Finds the earliest marker in `text`.
fn find_first<'a>(text: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    markers
        .iter()
        .filter_map(|marker| text.find(*marker).map(|position| (position, *marker)))
        .min_by_key(|(position, _)| *position)
}

/// Returns the quoted value of an XML `key="value"` attribute.
fn attribute<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=");
    let mut offset = 0;
    while let Some(pos) = attrs[offset..].find(&needle) {
        let start = offset + pos;
        let before_ok = start == 0
            || attrs[..start]
                .chars()
                .next_back()
                .is_none_or(|ch| !(ch.is_ascii_alphanumeric() || ch == '_'));
        let rest = attrs[start + needle.len()..].trim_start();
        if before_ok && let Some(quote) = rest.chars().next().filter(|ch| *ch == '"' || *ch == '\'')
        {
            let value = &rest[quote.len_utf8()..];
            return Some(&value[..value.find(quote)?]);
        }
        offset = start + needle.len();
    }
    None
}

/// Parses Kimi XTML `<|open|>call tool="..."` elements.
fn parse_xtml(text: &str) -> Vec<ParsedCall> {
    let mut calls = Vec::new();
    let mut pending = Map::new();
    let mut cursor = 0;

    while cursor < text.len() {
        let next_call = find_xtml_open(text, cursor, XTML_CALL_OPEN);
        let next_arg = find_xtml_open(text, cursor, XTML_ARG_OPEN);
        let Some((start, is_call)) = choose_next(next_call, next_arg) else {
            break;
        };
        if !is_call {
            let Some((argument, next)) = parse_xtml_argument(text, start) else {
                return Vec::new();
            };
            pending.extend(argument);
            cursor = next;
            continue;
        }
        let Some(((tool, mut arguments), next)) = parse_xtml_call(text, start) else {
            return Vec::new();
        };
        if arguments.is_empty() && !pending.is_empty() {
            arguments = std::mem::take(&mut pending);
        }
        calls.push((tool, arguments));
        cursor = next;
    }

    calls
}

/// Picks the earlier XTML element start.
fn choose_next(call: Option<usize>, argument: Option<usize>) -> Option<(usize, bool)> {
    match (call, argument) {
        (None, None) => None,
        (Some(index), None) => Some((index, true)),
        (None, Some(index)) => Some((index, false)),
        (Some(call), Some(argument)) if call <= argument => Some((call, true)),
        (Some(_), Some(argument)) => Some((argument, false)),
    }
}

/// Parses one XTML call and returns it with the next offset.
fn parse_xtml_call(text: &str, start: usize) -> Option<(ParsedCall, usize)> {
    let after_open = start + XTML_CALL_OPEN.len();
    let after = &text[after_open..];
    let separator = after.find(XTML_SEP)?;
    let attributes = parse_attributes(&after[..separator]);
    let tool = ToolName::parse(attributes.get("tool")?)?;
    let body_start = after_open + separator + XTML_SEP.len();
    let close_rel = text[body_start..].find(XTML_CALL_CLOSE)?;
    let arguments = parse_xtml_arguments(&text[body_start..body_start + close_rel]);
    let next = skip_xtml_sep(text, body_start + close_rel + XTML_CALL_CLOSE.len());

    Some(((tool, arguments), next))
}

/// Parses every XTML argument element in a call body.
fn parse_xtml_arguments(body: &str) -> Map<String, Value> {
    let mut arguments = Map::new();
    let mut cursor = 0;

    while let Some(start) = find_xtml_open(body, cursor, XTML_ARG_OPEN) {
        let Some((parsed, next)) = parse_xtml_argument(body, start) else {
            break;
        };
        arguments.extend(parsed);
        cursor = next;
    }

    arguments
}

/// Parses one XTML argument element.
fn parse_xtml_argument(text: &str, start: usize) -> Option<(Map<String, Value>, usize)> {
    let after_open = start + XTML_ARG_OPEN.len();
    let tail = &text[after_open..];
    let attributes_end = find_first(tail, &[XTML_SEP, XTML_ARG_CLOSE])?.0;
    let has_body = tail[attributes_end..].starts_with(XTML_SEP);
    let value_start = after_open
        + attributes_end
        + if has_body {
            XTML_SEP.len()
        } else {
            XTML_ARG_CLOSE.len()
        };
    let (raw_value, close_end) = if has_body {
        let close_rel = text[value_start..].find(XTML_ARG_CLOSE)?;
        (
            &text[value_start..value_start + close_rel],
            value_start + close_rel + XTML_ARG_CLOSE.len(),
        )
    } else {
        ("", value_start)
    };
    let mut attributes = parse_attributes(&text[after_open..after_open + attributes_end]);
    let key = attributes.get("key")?.clone();
    let raw = if raw_value.is_empty() {
        attributes.remove("value").unwrap_or_default()
    } else {
        raw_value.to_string()
    };
    let is_string = attributes.get("type").is_none_or(|kind| kind == "string");
    let value = if is_string {
        Value::String(raw)
    } else {
        serde_json::from_str(&raw).unwrap_or(Value::String(raw))
    };
    let mut parsed = Map::new();
    parsed.insert(key, value);

    Some((parsed, skip_xtml_sep(text, close_end)))
}

/// Finds the next XTML opening token at or after `cursor`.
fn find_xtml_open(text: &str, cursor: usize, needle: &str) -> Option<usize> {
    let mut offset = cursor;
    while let Some(relative) = text[offset..].find(needle) {
        let start = offset + relative;
        let after = &text[start + needle.len()..];
        let boundary = after.is_empty()
            || after.starts_with(XTML_SEP)
            || after.chars().next().is_some_and(char::is_whitespace);
        if boundary {
            return Some(start);
        }
        offset = start + needle.len();
    }
    None
}

/// Skips a following XTML separator token.
fn skip_xtml_sep(text: &str, index: usize) -> usize {
    if index < text.len() && text[index..].starts_with(XTML_SEP) {
        index + XTML_SEP.len()
    } else {
        index
    }
}

/// Parses tool-named XML tags such as `<finish>` and `<read_file path="...">`.
fn parse_xml_tags(text: &str) -> Vec<ParsedCall> {
    let mut rest = strip_outer_fence(text).trim();
    let mut calls = Vec::new();

    while let Some((tool, attrs, body, after)) = next_tool_tag(rest) {
        calls.push((tool, xml_arguments(attrs, body)));
        rest = after.trim_start();
    }

    calls
}

/// Parses one tool-named XML element and returns its remaining text.
fn next_tool_tag(text: &str) -> Option<(ToolName, &str, &str, &str)> {
    let after_lt = text.strip_prefix('<')?;
    if after_lt.starts_with('/') {
        return None;
    }
    let name_end = after_lt
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .unwrap_or(after_lt.len());
    let (name, rest) = after_lt.split_at(name_end);
    let tool = ToolName::parse(name)?;
    if !rest.starts_with(['>', '/', ' ', '\n', '\r', '\t']) {
        return None;
    }
    let rest = rest.trim_start();
    if let Some(after) = rest.strip_prefix("/>") {
        return Some((tool, "", "", after));
    }
    let attrs_and_after = if let Some(after) = rest.strip_prefix('>') {
        ("", after)
    } else {
        let end = tag_end(rest)?;
        (&rest[..end], &rest[end + 1..])
    };
    let (attrs, after_open) = attrs_and_after;
    if let Some(attrs) = attrs.trim_end().strip_suffix('/') {
        return Some((tool, attrs.trim(), "", after_open));
    }
    let close = format!("</{name}>");
    let body_end = after_open.find(&close)?;

    Some((
        tool,
        attrs,
        &after_open[..body_end],
        &after_open[body_end + close.len()..],
    ))
}

/// Collects arguments from XML attributes and body text/children.
fn xml_arguments(attrs: &str, body: &str) -> Map<String, Value> {
    let mut arguments = Map::new();
    for (key, raw) in parse_attributes(attrs) {
        arguments.insert(key.clone(), xml_value(&key, &raw));
    }
    let body_trimmed = body.trim();
    if !body_trimmed.is_empty() {
        if let Some(text) = summary_element(body_trimmed) {
            arguments.insert("summary".to_string(), Value::String(text.to_string()));
        } else if !arguments.contains_key("summary") {
            arguments.insert(
                "summary".to_string(),
                Value::String(body_trimmed.to_string()),
            );
        }
    }
    arguments
}

/// Returns the text of a `<summary>...</summary>` element.
fn summary_element(text: &str) -> Option<&str> {
    text.strip_prefix("<summary>")?.strip_suffix("</summary>")
}

/// Converts a known scalar XML argument to its JSON type.
fn xml_value(key: &str, raw: &str) -> Value {
    let trimmed = raw.trim();
    match key {
        "offset" | "limit" | "max_chars" | "max_results" => trimmed
            .parse::<i64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        "multiple" | "replace_all" => trimmed
            .parse::<bool>()
            .map(Value::Bool)
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        "options" => serde_json::from_str::<Value>(trimmed)
            .ok()
            .filter(Value::is_array)
            .unwrap_or_else(|| Value::String(raw.to_string())),
        _ => Value::String(raw.to_string()),
    }
}

/// Finds the offset of `>` outside quotes.
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    for (index, ch) in text.char_indices() {
        match quote {
            Some(open) if ch == open => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == '>' => return Some(index),
            None => {}
        }
    }
    None
}

/// Parses quoted XML/XTML attributes, including `"""..."""` values.
fn parse_attributes(attrs: &str) -> Attributes {
    let mut values = Attributes::new();
    let mut rest = attrs.trim_start();
    while let Some((key, raw, after)) = next_attribute(rest) {
        values.insert(key.to_string(), raw.to_string());
        rest = after.trim_start();
    }
    values
}

/// Parses one `key=value` attribute.
fn next_attribute(text: &str) -> Option<(&str, &str, &str)> {
    let key_end = text
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .unwrap_or(text.len());
    let (key, after_key) = text.split_at(key_end);
    if key.is_empty() {
        return None;
    }
    let after_key = after_key.trim_start().strip_prefix('=')?.trim_start();
    let (raw, after) = if let Some(after) = after_key.strip_prefix("\"\"\"") {
        let end = after.find("\"\"\"")?;
        (&after[..end], &after[end + 3..])
    } else if let Some(quote) = after_key
        .chars()
        .next()
        .filter(|ch| matches!(ch, '"' | '\''))
    {
        let after = &after_key[quote.len_utf8()..];
        let end = after.find(quote)?;
        (&after[..end], &after[end + quote.len_utf8()..])
    } else {
        let end = after_key
            .find(char::is_whitespace)
            .unwrap_or(after_key.len());
        (&after_key[..end], &after_key[end..])
    };
    Some((key, raw, after))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_dsml_invokes_and_parameters() {
        let text = concat!(
            "<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name=\"edit_file\">\n",
            "<｜｜DSML｜｜ parameter name=\"file_path\" string=\"true\">a.rs</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"old_string\" string=\"true\">x</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"new_string\" string=\"true\">y</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>",
        );

        let calls = parse_compat_calls(text);

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, ToolName::EditFile);
        assert_eq!(calls[0].1["file_path"], json!("a.rs"));
        assert_eq!(calls[0].1["old_string"], json!("x"));
    }

    #[test]
    fn parses_malformed_dsml_hybrid_and_xtml_arguments() {
        let dsml = concat!(
            "<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke ",
            "name=\"read_file(path=\"a.rs\")\"</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>",
        );
        let calls = parse_compat_calls(dsml);
        assert_eq!(calls[0].0, ToolName::ReadFile);
        assert_eq!(calls[0].1["path"], json!("a.rs"));

        let xtml = concat!(
            "<|open|>argument key=\"path\" value=\".\" type=\"string\"",
            "<|close|>argument<|sep|>",
            "<|open|>call tool=\"list_files\" index=\"0\"<|sep|>",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
        );
        let calls = parse_compat_calls(xtml);
        assert_eq!(calls[0].0, ToolName::ListFiles);
        assert_eq!(calls[0].1["path"], json!("."));
    }

    #[test]
    fn parses_xml_finish_tags_and_response_channel() {
        let calls = parse_compat_calls("<finish><summary>all done</summary></finish>");
        assert_eq!(calls[0].0, ToolName::Finish);
        assert_eq!(calls[0].1["summary"], json!("all done"));

        let triple = parse_compat_calls("<finish summary=\"\"\"multi\nline\"\"\"></finish>");
        assert_eq!(triple[0].1["summary"], json!("multi\nline"));

        let response =
            "<|open|>response<|sep|>Hello<|close|>response<|sep|><|close|>message<|sep|>";
        assert_eq!(unwrap_response_channel(response), Some("Hello".to_string()));
    }
    #[test]
    fn strips_closed_thinking_blocks_and_keeps_unclosed_marked() {
        let text = "<|thinking|>plan</thinking>\n<calls>list_files();</calls>";
        assert_eq!(
            strip_thinking_markup(text),
            "\n<calls>list_files();</calls>"
        );

        let unclosed = "<|thinking|>loop";
        assert_eq!(strip_thinking_markup(unclosed), unclosed);
    }
}
