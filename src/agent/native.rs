//! # Native tool-calling agent loop
//!
//! OpenAI-compatible servers — llama-server in router mode and TensorRT
//! Edge-LLM — accept a `tools` array and reply with structured `tool_calls`.
//! This loop sends the schemas with `tool_choice: "required"` (or `"auto"`
//! once a server answers `"required"` with HTTP 400), streams the
//! reply, executes every call, and feeds the `tool` results back. Served
//! models that answer with their JSON tool call as plain text instead of the
//! structured channel are detected and executed anyway; anything else is the
//! answer.
//!
//! Tool execution, confirmation, and the file-work gate are shared with the
//! JSON loop in [`super`], so writes and commands behave the same either way.
//!
//! ## References
//!
//! - llama.cpp server, router mode: <https://github.com/ggml-org/llama.cpp/tree/master/tools/server>

use super::Question;
use super::calls_compat::{strip_thinking_markup, unwrap_response_channel};
use super::calls_grammar::{
    CALLS_CLOSE, CALLS_OPEN, has_calls_marker, line_tool_call, parse_calls_text,
};
use super::context::{context_use, max_prompt_chars, truncate_chars};
use super::environment::{environment_facts, project_has_build_manifest};
use super::execute::{absolute_paths, run_tool_call};
use super::file_log::FileLog;
use super::gemma_call::parse_gemma_calls;
use super::quality::{FinishGate, command_succeeded};
use super::repeats::RepeatGuard;
use super::research::task_with_documentation;
use super::runaway::ends_in_a_loop;
use super::tool::{Tool, ToolCall, ToolName, strip_code_fence};
use super::{
    AgentConfig, AgentEvent, Confirmer, HistorySink, LoopKind, Reporter, RunContinuation, TextKind,
    earlier_turns_section, effective_context, ensure_workspace_exists,
};
use crate::constants::agent::{
    BROKEN_CALL_NOTE, CALLS_SYSTEM_PROMPT, CHARS_PER_TOKEN, CONTEXT_RESERVE_TOKENS, CUT_REPLY_NOTE,
    EMPTY_TURN_NUDGE, MAX_OUTPUT_TOKENS, MIN_OUTPUT_TOKENS, MIN_TOOL_RESULT_CHARS,
    NATIVE_SYSTEM_PROMPT, PROMISE_NOTE, PROMISE_PHRASES, RUNAWAY_NOTE,
};
use crate::ollama::{Delta, OllamaClient, ToolCallDelta};
use crate::sampling::Sampling;
use anyhow::{Context, Result};
use futures_util::{Stream, TryStreamExt};
use serde_json::{Value, json};

/// Number of empty model turns answered with a nudge before an empty turn
/// counts as the answer.
const MAX_EMPTY_RETRIES: u8 = 2;

/// Number of replies in a row cut off at the output limit that are answered
/// with [`CUT_REPLY_NOTE`] before the run ends.
const MAX_CUT_RETRIES: u8 = 2;

/// Number of replies in a row that announce work without a tool call and are
/// answered with [`PROMISE_NOTE`]; the next one counts as the answer.
const MAX_PROMISE_RETRIES: u8 = 2;

/// The text of the tool result that answers an `ask_user` call.
const QUESTION_SHOWN: &str =
    "The question is shown to the user; their answer follows as the next message.";

/// The states of one native run. [`Run::run`] moves from state to state
/// until the run is over.
enum State {
    /// Start the next step, or give up when the step budget is spent.
    Ask,
    /// Stream the model's reply for the current step.
    Stream,
    /// The reply has no structured tool calls: run a call written as text, or
    /// take the text as the answer.
    Reply(Turn),
    /// Run the reply's tool calls.
    RunTools(Turn),
    /// The reply was empty.
    EmptyTurn,
    /// The server cut the reply off at the output limit.
    Cut,
    /// The reply fell into repeating one short piece of text and was stopped.
    Runaway,
    /// The reply holds a tool call written as text that cannot be read.
    BrokenCall,
    /// The reply text is the answer.
    Answer(String),
    /// The model called `finish` with this summary.
    Finish(String),
    /// The model asked the user this question.
    AskUser(Question),
    /// The step budget ran out before an answer.
    GiveUp,
    /// The run is over.
    Done,
}

/// What the tool calls of one turn asked for besides their results.
#[derive(Default)]
struct CallOutcome {
    /// Summary of the last `finish` call.
    summary: Option<String>,
    /// Question of the last `ask_user` call.
    question: Option<Question>,
}

impl CallOutcome {
    /// Ask the user when a call asked a question, finish when a call
    /// finished, and take another step otherwise.
    fn next_state(self) -> State {
        match (self.question, self.summary) {
            (Some(question), _) => State::AskUser(question),
            (None, Some(summary)) => State::Finish(summary),
            (None, None) => State::Ask,
        }
    }
}

/// One message in the native conversation, mapped to the OpenAI chat shape.
#[derive(Debug, Clone)]
enum Message {
    /// System instructions.
    System(String),
    /// A user turn: the task, or feedback the loop adds.
    User(String),
    /// An assistant turn, optionally requesting tool calls.
    Assistant {
        /// Assistant text; often empty when the turn only calls tools.
        content: String,
        /// The model's reasoning for this turn, sent back as
        /// `reasoning_content` so later steps continue from it instead of
        /// planning the task again.
        reasoning: String,
        /// Tool calls the assistant requested.
        calls: Vec<Invocation>,
    },
    /// The result of one tool call.
    Tool {
        /// Id of the call this result answers.
        id: String,
        /// Result text handed back to the model.
        content: String,
    },
}

impl Message {
    /// Render this message in the OpenAI `/chat/completions` shape.
    fn to_json(&self) -> Value {
        match self {
            Self::System(text) => json!({ "role": "system", "content": text }),
            Self::User(text) => json!({ "role": "user", "content": text }),
            Self::Assistant {
                content,
                reasoning,
                calls,
            } => assistant_json(content, reasoning, calls),
            Self::Tool { id, content } => {
                json!({ "role": "tool", "tool_call_id": id, "content": content })
            }
        }
    }

    /// Rebuild a message from its OpenAI `/chat/completions` shape.
    ///
    /// Unknown roles and malformed entries yield `None`, so a resumed
    /// conversation drops them instead of failing the request.
    fn from_json(value: &Value) -> Option<Self> {
        let role = value
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let content = string_field(value, "content");

        match role {
            "system" => Some(Self::System(content)),
            "user" => Some(Self::User(content)),
            "assistant" => Some(Self::Assistant {
                content,
                reasoning: string_field(value, "reasoning_content"),
                calls: invocations(value),
            }),
            "tool" => Some(Self::Tool {
                id: string_field(value, "tool_call_id"),
                content,
            }),
            _ => None,
        }
    }

    /// Rebuild a stored conversation, dropping entries that do not parse;
    /// `None` when nothing survives, so the caller can start fresh instead.
    fn conversation(values: &[Value]) -> Option<Vec<Self>> {
        let messages: Vec<Self> = values
            .iter()
            .filter_map(Self::from_json)
            .filter(|message| {
                !matches!(
                    message,
                    Self::Assistant { content, calls, .. }
                        if calls.is_empty() && has_calls_marker(content)
                )
            })
            .collect();

        (!messages.is_empty()).then_some(messages)
    }

    /// The tool calls of this message, when it is an assistant turn.
    fn calls(&self) -> Option<&[Invocation]> {
        match self {
            Self::Assistant { calls, .. } => Some(calls),
            _ => None,
        }
    }

    /// Approximate character size, used to budget output tokens.
    fn char_len(&self) -> usize {
        match self {
            Self::System(text) | Self::User(text) => text.len(),
            Self::Assistant {
                content,
                reasoning,
                calls,
            } => {
                let calls_len: usize = calls.iter().map(Invocation::char_len).sum();

                content.len() + reasoning.len() + calls_len
            }
            Self::Tool { content, .. } => content.len(),
        }
    }

    /// True for a tool result.
    fn is_tool_result(&self) -> bool {
        matches!(self, Self::Tool { .. })
    }

    /// Shorten a tool result to at most `max_chars` characters; other
    /// messages stay as they are.
    fn shorten_tool_result(&mut self, max_chars: usize) {
        let Self::Tool { content, .. } = self else {
            return;
        };

        *content = truncate_chars(content, max_chars);
    }

    /// The text of a tool result.
    fn tool_content(&self) -> Option<&str> {
        match self {
            Self::Tool { content, .. } => Some(content),
            _ => None,
        }
    }
}

/// An assistant message in the OpenAI shape; `tool_calls` is present only
/// when the turn calls tools, and `reasoning_content` only when the
/// reasoning has visible text.
///
/// Gemma's chat template renders `reasoning_content` as a thought block, so
/// reasoning that is only whitespace would put empty thoughts in the prompt.
fn assistant_json(content: &str, reasoning: &str, calls: &[Invocation]) -> Value {
    let mut message = json!({ "role": "assistant", "content": content });

    if !reasoning.trim().is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }

    if !calls.is_empty() {
        message["tool_calls"] = calls.iter().map(Invocation::to_json).collect();
    }

    message
}

/// The string under `key`, or an empty string when it is missing or not a
/// string.
fn string_field(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// The parsable `tool_calls` items of an assistant message.
fn invocations(value: &Value) -> Vec<Invocation> {
    value
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| calls.iter().filter_map(Invocation::from_json).collect())
        .unwrap_or_default()
}

/// A fully assembled tool call, ready to execute.
#[derive(Debug, Clone, Default)]
struct Invocation {
    /// Call id from the server; [`identified_calls`] fills it in when the
    /// server omits it.
    id: String,
    /// Tool (function) name.
    name: String,
    /// JSON-encoded arguments.
    arguments: String,
}

impl Invocation {
    /// Render this invocation in the OpenAI `tool_calls` item shape.
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": { "name": self.name, "arguments": self.arguments },
        })
    }

    /// Rebuild an invocation from an OpenAI `tool_calls` item.
    fn from_json(value: &Value) -> Option<Self> {
        let function = value.get("function")?;

        Some(Self {
            id: string_field(value, "id"),
            name: string_field(function, "name"),
            arguments: string_field(function, "arguments"),
        })
    }

    /// Character size of the name and arguments.
    fn char_len(&self) -> usize {
        self.name.len() + self.arguments.len()
    }

    /// This call with `fallback` as its id when it has none.
    fn with_id(mut self, fallback: String) -> Self {
        if self.id.is_empty() {
            self.id = fallback;
        }

        self
    }

    /// Merge one streamed chunk: a non-empty id or name replaces the stored
    /// one, and argument text is appended.
    fn merge(&mut self, delta: ToolCallDelta) {
        replace_when_present(&mut self.id, delta.id);
        replace_when_present(&mut self.name, delta.name);
        self.arguments.push_str(&delta.arguments);
    }
}

/// Replace `field` with `value` when `value` is present and not empty.
fn replace_when_present(field: &mut String, value: Option<String>) {
    if let Some(value) = value.filter(|value| !value.is_empty()) {
        *field = value;
    }
}

/// Accumulates the streamed text and tool-call fragments of one model turn.
#[derive(Debug, Default)]
struct Turn {
    /// Assistant text streamed so far.
    content: String,
    /// Reasoning streamed so far.
    reasoning: String,
    /// Tool calls, assembled by their streamed `index`.
    calls: Vec<Invocation>,
    /// Whether the server stopped the reply at its output limit.
    is_cut: bool,
    /// Whether the reply fell into repeating one short piece of text.
    is_runaway: bool,
}

impl Turn {
    /// Merge one incremental tool-call chunk into the turn.
    fn absorb(&mut self, delta: ToolCallDelta) {
        let call = self.call_at(delta.index as usize);

        call.merge(delta);
    }

    /// The call at `index`, adding empty calls up to it when needed.
    fn call_at(&mut self, index: usize) -> &mut Invocation {
        if self.calls.len() <= index {
            self.calls.resize_with(index + 1, Invocation::default);
        }

        &mut self.calls[index]
    }
}

/// Tool-call markup hidden from visible prose.
const HIDDEN_MARKERS: &[&str] = &[
    "<calls>",
    "</calls>",
    "<tool_calls>",
    "</tool_calls>",
    "<|tool_call>",
    "<tool_call>",
    "<function_calls>",
    "<｜｜DSML｜｜",
    "<|open|>",
    "<|calls>",
    "<finish",
    "</finish>",
];

/// Collects one streamed turn and prints its text and reasoning live.
struct TurnPrinter {
    /// The turn received so far.
    turn: Turn,
    /// Whether reasoning text is printed.
    show_thinking: bool,
    /// Whether reasoning text is being printed right now.
    is_thinking: bool,
    /// Whether tool-call markup has started and the rest is hidden.
    hidden: bool,
    /// Whether streaming is inside a closed thinking block.
    in_thinking: bool,
    /// Whether visible answer text has been emitted.
    visible_started: bool,
    /// Buffered text that may hold a partial tool-call marker.
    pending: String,
    /// Bytes received inside the active tool-call markup.
    calls_bytes: usize,
    /// Tool name parsed from hidden markup, if seen.
    calls_name: String,
    /// Raw head buffered until a tool name is found.
    calls_head: String,
}

impl TurnPrinter {
    /// A printer that has received nothing yet.
    fn new(show_thinking: bool) -> Self {
        Self {
            turn: Turn::default(),
            show_thinking,
            is_thinking: false,
            hidden: false,
            in_thinking: false,
            visible_started: false,
            pending: String::new(),
            calls_bytes: 0,
            calls_name: String::new(),
            calls_head: String::new(),
        }
    }

    /// Add one delta to the turn and print its text.
    fn take<R: Reporter>(&mut self, delta: Delta, reporter: &mut R) {
        match delta {
            Delta::Thinking(text) => self.think(&text, reporter),
            Delta::Content(text) => self.content(&text, reporter),
            Delta::ToolCalls(calls) => self.tool_calls(calls, reporter),
            Delta::Cut => self.turn.is_cut = true,
        }
    }

    /// Keep reasoning text for the conversation and print it when shown.
    fn think<R: Reporter>(&mut self, text: &str, reporter: &mut R) {
        self.turn.reasoning.push_str(text);
        self.turn.is_runaway = ends_in_a_loop(&self.turn.reasoning);

        let is_hidden = !self.show_thinking || self.turn.reasoning.trim().is_empty();
        if is_hidden {
            return;
        }

        self.is_thinking = true;
        reporter.report(AgentEvent::Text {
            kind: TextKind::Reasoning,
            text: text.to_string(),
        });
    }

    /// End the reasoning line, if one is open.
    fn end_thinking<R: Reporter>(&mut self, reporter: &mut R) {
        if !self.is_thinking {
            return;
        }
        reporter.report(AgentEvent::TextEnded(TextKind::Reasoning));
        self.is_thinking = false;
    }

    /// Add reply text to the turn, hiding tool-call markup and reporting
    /// drafting progress instead.
    fn content<R: Reporter>(&mut self, text: &str, reporter: &mut R) {
        self.end_thinking(reporter);
        self.turn.content.push_str(text);
        self.turn.is_runaway = ends_in_a_loop(&self.turn.content);
        self.pending.push_str(text);
        self.flush(reporter);
    }

    /// Emits visible prose or reports hidden tool-call bytes.
    fn flush<R: Reporter>(&mut self, reporter: &mut R) {
        if self.hidden {
            let chunk = std::mem::take(&mut self.pending);
            self.report_calls_progress(&chunk, reporter);
            return;
        }
        if self.in_thinking {
            self.flush_thinking();
            return;
        }
        if let Some(position) = self.thinking_block_start() {
            let before: String = self.pending.drain(..position).collect();
            self.emit_visible(&before, reporter);
            self.drain_thinking_marker();
            self.in_thinking = true;
            self.flush_thinking();
            return;
        }
        if let Some(position) = earliest_hidden_start(&self.pending) {
            let before: String = self.pending.drain(..position).collect();
            self.emit_visible(&before, reporter);
            let consumed = std::mem::take(&mut self.pending);
            self.hidden = true;
            self.reset_progress();
            self.report_calls_progress(&consumed, reporter);
            return;
        }
        let keep = trailing_hidden_prefix(&self.pending);
        let emit_len = self.pending.len().saturating_sub(keep);
        if emit_len > 0 {
            let visible: String = self.pending.drain(..emit_len).collect();
            self.emit_visible(&visible, reporter);
        }
    }

    /// Finds a closed thinking block opening in pending text.
    fn thinking_block_start(&self) -> Option<usize> {
        ["<|thinking|>", "<thinking>"]
            .iter()
            .filter_map(|marker| self.pending.find(marker))
            .min()
    }

    /// Removes the opening marker of a thinking block from pending.
    fn drain_thinking_marker(&mut self) {
        let len = ["<|thinking|>", "<thinking>"]
            .iter()
            .find_map(|marker| self.pending.strip_prefix(marker).map(|_| marker.len()))
            .unwrap_or(0);
        self.pending.drain(..len);
    }

    /// Discards pending text through the end of the current thinking block.
    fn flush_thinking(&mut self) {
        const CLOSES: [&str; 2] = ["</|thinking|>", "</thinking>"];
        if let Some(end) = CLOSES
            .iter()
            .filter_map(|marker| self.pending.find(marker).map(|pos| pos + marker.len()))
            .min()
        {
            self.pending.drain(..end);
            self.in_thinking = false;
        } else {
            let keep = trailing_prefix_len(&self.pending, &CLOSES);
            let discard = self.pending.len().saturating_sub(keep);
            self.pending.drain(..discard);
        }
    }

    /// Emits visible prose when it contains a non-whitespace glyph.
    fn emit_visible<R: Reporter>(&mut self, text: &str, reporter: &mut R) {
        if text.is_empty() || (!self.visible_started && text.trim().is_empty()) {
            return;
        }
        self.visible_started = true;
        reporter.report(AgentEvent::Text {
            kind: TextKind::Answer,
            text: text.to_string(),
        });
    }

    /// Resets draft progress counters for a new hidden block.
    fn reset_progress(&mut self) {
        self.calls_bytes = 0;
        self.calls_name.clear();
        self.calls_head.clear();
    }

    /// Reports live drafting progress while a tool call streams.
    fn report_calls_progress<R: Reporter>(&mut self, chunk: &str, reporter: &mut R) {
        let delta_chars = chunk.chars().count();
        self.calls_bytes += chunk.len();
        if self.calls_name.is_empty() {
            self.calls_head.push_str(chunk);
            if let Some(name) = first_tool_name(&self.calls_head) {
                self.calls_name = name.to_string();
                self.calls_head.clear();
            }
        }
        if delta_chars > 0 {
            reporter.report(AgentEvent::ToolCallProgress {
                name: self.calls_name.clone(),
                bytes: self.calls_bytes,
                delta_chars,
            });
        }
    }

    /// Add structured tool-call chunks and report drafting progress.
    fn tool_calls<R: Reporter>(&mut self, calls: Vec<ToolCallDelta>, reporter: &mut R) {
        self.end_thinking(reporter);
        for delta in calls {
            let delta_chars = delta.arguments.chars().count()
                + delta.name.as_deref().map_or(0, |name| name.chars().count());
            let index = delta.index as usize;
            self.turn.absorb(delta);
            let call = &self.turn.calls[index];
            if ends_in_a_loop(&call.arguments) {
                self.turn.is_runaway = true;
            }
            if delta_chars > 0 || !call.name.is_empty() {
                reporter.report(AgentEvent::ToolCallProgress {
                    name: call.name.clone(),
                    bytes: call.arguments.len(),
                    delta_chars,
                });
            }
        }
    }

    /// Close any open reasoning line and return the turn.
    fn finish<R: Reporter>(mut self, reporter: &mut R) -> Turn {
        if !self.hidden && !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            self.emit_visible(&rest, reporter);
        }
        self.end_thinking(reporter);
        self.turn
    }
}

/// Finds the earliest hidden markup start, including unwrapped call lines.
fn earliest_hidden_start(text: &str) -> Option<usize> {
    let marker = HIDDEN_MARKERS
        .iter()
        .filter_map(|marker| text.find(marker))
        .min();
    let tool = first_tool_tag(text);
    let line = line_tool_call(text).map(|call| call.hide_start);

    [marker, tool, line].into_iter().flatten().min()
}

/// Finds the earliest tool-named XML tag in `text`.
fn first_tool_tag(text: &str) -> Option<usize> {
    text.char_indices().find_map(|(index, ch)| {
        if ch != '<' {
            return None;
        }
        let after = &text[index + 1..];
        let after = after.strip_prefix('/').unwrap_or(after);
        let end = after
            .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
            .unwrap_or(after.len());
        let (name, rest) = after.split_at(end);
        (ToolName::parse(name).is_some() && rest.starts_with(['>', ' ', '\n', '\r', '\t', '/']))
            .then_some(index)
    })
}

/// Byte length of a suffix that may still become tool-call markup.
fn trailing_hidden_prefix(text: &str) -> usize {
    let marker = trailing_prefix_len(text, HIDDEN_MARKERS).max(trailing_prefix_len(
        text,
        &["<|thinking|>", "<thinking>", "</|thinking|>", "</thinking>"],
    ));
    let line = trailing_line_call_prefix_len(text);
    let tag = text
        .rfind('<')
        .filter(|index| !text[*index..].contains('>'))
        .filter(|index| is_tool_tag_prefix(&text[*index + 1..]))
        .map_or(0, |index| text.len() - index);

    marker.max(line).max(tag)
}

/// Byte length of the longest suffix that is a strict marker prefix.
fn trailing_prefix_len(text: &str, markers: &[&str]) -> usize {
    let longest = markers.iter().map(|marker| marker.len()).max().unwrap_or(0);
    let max_len = text.len().min(longest.saturating_sub(1));

    (1..=max_len)
        .rev()
        .find(|&len| {
            text.is_char_boundary(text.len() - len)
                && markers
                    .iter()
                    .any(|marker| marker.starts_with(&text[text.len() - len..]))
        })
        .unwrap_or(0)
}

/// Whether `text` can still grow into a tool-named XML tag.
fn is_tool_tag_prefix(text: &str) -> bool {
    let text = text.trim_start();
    let text = text.strip_prefix('/').unwrap_or(text);
    if text.is_empty() {
        return true;
    }
    ToolName::ALL.iter().any(|tool| {
        let name = tool.as_str();
        name.starts_with(text) || text.starts_with(name)
    })
}

/// Byte length of a trailing line that may still become an unwrapped call.
fn trailing_line_call_prefix_len(text: &str) -> usize {
    let line_start = text.rfind('\n').map_or(0, |index| index + 1);
    let line = &text[line_start..];
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return 0;
    }
    let candidate = trimmed.strip_prefix('<').unwrap_or(trimmed);
    let possible = candidate.is_empty()
        || ToolName::ALL.iter().any(|tool| {
            let name = tool.as_str();
            name.starts_with(candidate)
                || candidate
                    .strip_prefix(name)
                    .is_some_and(|rest| rest.chars().all(char::is_whitespace))
        });

    if possible { line.len() } else { 0 }
}

/// First tool name appearing in hidden markup, if any.
fn first_tool_name(head: &str) -> Option<&'static str> {
    ToolName::ALL
        .iter()
        .filter_map(|tool| {
            let name = tool.as_str();
            head.find(name).map(|index| (index, name))
        })
        .min_by_key(|(index, _)| *index)
        .map(|(_, name)| name)
}

/// One run of the native loop, holding the conversation and its limits.
struct Run<'a, R, C> {
    /// Agent runtime configuration.
    config: &'a AgentConfig,
    /// OpenAI-compatible client.
    client: &'a OllamaClient,
    /// Model name to request.
    model: &'a str,
    /// Context window, in tokens.
    num_ctx: u64,
    /// Characters the messages may use, so the prompt, the tool schema and
    /// the reply fit in `num_ctx`.
    prompt_budget: usize,
    /// Whether the model is asked to think, from `--no-think` on the client.
    think: bool,
    /// Whether the project has a build or test manifest, so changed files
    /// need a passing check before the run may finish.
    needs_check: bool,
    /// Number of the current step; 0 before the first.
    step: usize,
    /// Number of consecutive empty model turns answered with a nudge message.
    empty_retries: u8,
    /// Replies in a row cut off at the output limit.
    cut_retries: u8,
    /// Replies in a row that announced work without a tool call.
    promise_retries: u8,
    /// Messages sent to the model, trimmed to fit the context window.
    messages: Vec<Message>,
    /// Full message history, never trimmed; written to the transcript.
    full_conversation: Vec<Message>,
    /// Files changed by tools so far, and the files the run has read.
    files: FileLog,
    /// Gate that rejects a finish before changed files are checked.
    finish_gate: FinishGate,
    /// Stops a model that repeats the same tool call.
    repeat_guard: RepeatGuard,
    /// Sink receiving conversation snapshots, so an interrupted run can resume.
    sink: Option<&'a mut dyn HistorySink>,
    /// Receives the untrimmed history when the run ends.
    transcript: Option<&'a mut dyn HistorySink>,
    /// Receives the run's events.
    reporter: &'a mut R,
    /// Human-in-the-loop gate for writes and commands.
    confirmer: &'a mut C,
}

impl<R: Reporter, C: Confirmer> Run<'_, R, C> {
    /// Move from state to state until the run is over.
    async fn run(&mut self) -> Result<()> {
        let mut state = State::Ask;

        loop {
            state = match state {
                State::Ask => self.ask(),
                State::Stream => self.stream().await?,
                State::Reply(turn) => self.reply(turn),
                State::RunTools(turn) => self.run_tools(turn).await?,
                State::EmptyTurn => self.empty_turn(),
                State::Cut => self.cut_turn(),
                State::Runaway => self.runaway_turn(),
                State::BrokenCall => self.broken_call(),
                State::Answer(text) => self.answer(&text),
                State::Finish(summary) => self.finish(&summary),
                State::AskUser(question) => self.ask_user(question),
                State::GiveUp => self.give_up(),
                State::Done => return Ok(()),
            };
        }
    }

    /// Save the conversation and start the next step, or give up when the
    /// budget is spent.
    fn ask(&mut self) -> State {
        self.save_conversation();
        self.step += 1;

        if self.config.max_steps.is_some_and(|limit| self.step > limit) {
            return State::GiveUp;
        }

        self.reporter.report(AgentEvent::StepStarted {
            step: self.step,
            max_steps: self.config.max_steps,
            model: self.model.to_string(),
            loop_kind: LoopKind::Native,
        });
        fit_to_budget(&mut self.messages, self.prompt_budget);

        let prompt_chars = total_chars(&self.messages);
        self.reporter
            .report(AgentEvent::Context(context_use(prompt_chars, self.num_ctx)));

        State::Stream
    }

    /// Stream the model's reply; a reply with tool calls runs them.
    async fn stream(&mut self) -> Result<State> {
        // After a reply cut off at the output limit, the retry spends the
        // whole budget on the answer instead of thinking first.
        let think = self.think && self.cut_retries == 0;
        let mut body = request_body(self.model, &self.messages, self.num_ctx, think);
        Sampling::for_model(self.model, self.config.temperature).write_to(&mut body);

        let turn = stream_turn(self.client, body, self.reporter, self.config.show_thinking)
            .await
            .with_context(|| format!("model call failed at step {}", self.step))?;

        Ok(state_after_turn(turn))
    }

    /// Run tool calls the model wrote as text; otherwise the text is the
    /// answer, an empty turn, or a broken call when it holds a call marker.
    fn reply(&mut self, turn: Turn) -> State {
        let cleaned = strip_thinking_markup(&turn.content);
        let turn = match unwrap_response_channel(&cleaned) {
            Some(content) => Turn { content, ..turn },
            None => Turn {
                content: cleaned,
                ..turn
            },
        };
        let calls = parse_text_tool_calls(&turn.content);

        if calls.is_empty() {
            return state_for_text(turn.content);
        }

        State::RunTools(Turn { calls, ..turn })
    }

    /// Answer the first two empty turns in a row with a nudge message; the
    /// next one ends the run.
    fn empty_turn(&mut self) -> State {
        if self.empty_retries >= MAX_EMPTY_RETRIES {
            self.reporter
                .notice("\n⚠️  The model returned an empty reply.".to_string());
            return self.done();
        }

        self.empty_retries += 1;
        self.record(Message::User(EMPTY_TURN_NUDGE.to_string()));
        self.reporter
            .notice("\n⚠️ Empty model turn; prompting it to continue with tools.".to_string());

        State::Ask
    }

    /// Tell the model its reply was cut off at the output limit, without
    /// running the cut-off call or keeping the reply; after
    /// [`MAX_CUT_RETRIES`] cut replies in a row the next one ends the run.
    fn cut_turn(&mut self) -> State {
        if self.cut_retries >= MAX_CUT_RETRIES {
            self.reporter
                .notice("\n⚠️  The model's replies keep reaching the output limit.".to_string());
            return self.done();
        }

        self.cut_retries += 1;
        self.record(Message::User(CUT_REPLY_NOTE.to_string()));
        self.reporter.notice(
            "\n⚠️  The reply reached the output limit and was cut off; asking for smaller parts."
                .to_string(),
        );

        State::Ask
    }

    /// Drop a reply that fell into a loop and ask again; it counts toward
    /// the same limit as empty turns, so a model that keeps looping ends the
    /// run.
    fn runaway_turn(&mut self) -> State {
        if self.empty_retries >= MAX_EMPTY_RETRIES {
            self.reporter
                .notice("\n⚠️  The model keeps repeating the same text.".to_string());
            return self.done();
        }

        self.empty_retries += 1;
        self.record(Message::User(RUNAWAY_NOTE.to_string()));
        self.reporter.notice(
            "\n⚠️  The reply kept repeating the same text and was stopped; asking again."
                .to_string(),
        );

        State::Ask
    }

    /// Ask again for a tool call the model wrote as text that cannot be
    /// read; it counts toward the same limit as empty turns, so a model that
    /// keeps doing it ends the run.
    fn broken_call(&mut self) -> State {
        if self.empty_retries >= MAX_EMPTY_RETRIES {
            self.reporter.notice(
                "\n⚠️  The model keeps writing tool calls as text that cannot be read.".to_string(),
            );
            return self.done();
        }

        self.empty_retries += 1;
        self.record(Message::User(BROKEN_CALL_NOTE.to_string()));
        self.reporter.notice(
            "\n⚠️  The model wrote a tool call as text that cannot be read; asking again."
                .to_string(),
        );

        State::Ask
    }

    /// End the run with the reply text, unless the finish gate rejects it; a
    /// rejected answer stays in the conversation with the feedback after it.
    fn answer(&mut self, text: &str) -> State {
        let answer = text.trim();
        self.empty_retries = 0;
        self.cut_retries = 0;

        // The answer stays in the conversation either way: a resumed run
        // needs it, and a rejected one needs it before the feedback.
        self.record(Message::Assistant {
            content: answer.to_string(),
            reasoning: String::new(),
            calls: Vec::new(),
        });

        if self.is_unkept_promise(answer) {
            return self.ask_for_the_promised_call();
        }

        let Some(feedback) = self.finish_feedback() else {
            return self.report_done(answer, true);
        };

        self.reject_finish(feedback)
    }

    /// Whether `answer` announces work the model has not started, in a run
    /// that may change files, with retries left. A read-only run's plan is
    /// its answer.
    fn is_unkept_promise(&self, answer: &str) -> bool {
        let has_retries = self.promise_retries < MAX_PROMISE_RETRIES;

        !self.config.is_read_only && has_retries && announces_work(answer)
    }

    /// Ask the model to make the call its last reply only announced.
    fn ask_for_the_promised_call(&mut self) -> State {
        self.promise_retries += 1;
        self.record(Message::User(PROMISE_NOTE.to_string()));
        self.reporter.notice(
            "\n⚠️  The model described its next step without doing it; asking it to act."
                .to_string(),
        );

        State::Ask
    }

    /// Run every tool call of the turn, then finish, ask the user, or take
    /// another step; stop when the model keeps repeating one call.
    async fn run_tools(&mut self, turn: Turn) -> Result<State> {
        let mut outcome = CallOutcome::default();
        let calls = identified_calls(turn.calls, self.step);
        self.empty_retries = 0;
        self.cut_retries = 0;
        self.promise_retries = 0;
        self.record(Message::Assistant {
            content: turn.content,
            reasoning: turn.reasoning,
            calls: calls.clone(),
        });

        for call in &calls {
            self.execute_one(call, &mut outcome).await;
        }

        self.repeat_guard.allow(outcome.next_state())
    }

    /// End the run with the `finish` summary, unless the finish gate rejects it.
    fn finish(&mut self, summary: &str) -> State {
        let Some(feedback) = self.finish_feedback() else {
            return self.report_done(summary, false);
        };

        self.reject_finish(feedback)
    }

    /// Show the question and end the run; the user's answer resumes it.
    fn ask_user(&mut self, question: Question) -> State {
        self.reporter.report(AgentEvent::AskUser { question });

        self.done()
    }

    /// Warn that the step budget ran out without an answer.
    fn give_up(&mut self) -> State {
        // The run gives up on the step after the last one allowed.
        self.reporter.report(AgentEvent::StepLimitReached {
            max_steps: self.step - 1,
        });

        State::Done
    }

    /// Save the conversation and end the run.
    fn done(&mut self) -> State {
        self.save_conversation();

        State::Done
    }

    /// Send the gate's feedback to the model and take another step.
    fn reject_finish(&mut self, feedback: &str) -> State {
        self.record(Message::User(feedback.to_string()));
        self.reporter
            .notice("\n⚠️  Finish rejected: the task is not done.".to_string());

        State::Ask
    }

    /// Report the answer and the changed files, and end the run.
    fn report_done(&mut self, answer: &str, answer_was_streamed: bool) -> State {
        let changed_files = absolute_paths(&self.config.cwd, &self.files.changed);

        self.reporter.report(AgentEvent::Finished {
            answer: answer.to_string(),
            answer_was_streamed,
            changed_files,
        });

        self.done()
    }

    /// Run one call and append its result to the conversation; a `finish`
    /// or `ask_user` call is recorded in `outcome`.
    async fn execute_one(&mut self, call: &Invocation, outcome: &mut CallOutcome) {
        let id = call.id.clone();

        match parse_call(call) {
            Ok(Tool::Finish { summary }) => {
                outcome.summary = Some(self.acknowledge_finish(id, summary))
            }
            Ok(Tool::AskUser { question }) => {
                outcome.question = Some(self.acknowledge_question(id, question))
            }
            Ok(tool) => self.run_tool(id, call, tool).await,
            Err(error) => self.reject(id, call, &error),
        }
    }

    /// Answer a `finish` call so every call has its result, and return its
    /// summary.
    fn acknowledge_finish(&mut self, id: String, summary: String) -> String {
        self.record(Message::Tool {
            id,
            content: "acknowledged".to_string(),
        });

        summary
    }

    /// Answer an `ask_user` call so every call has its result, and return the
    /// question.
    fn acknowledge_question(&mut self, id: String, question: Question) -> Question {
        self.record(Message::Tool {
            id,
            content: QUESTION_SHOWN.to_string(),
        });

        question
    }

    /// Execute one tool, report it, and append its result to the conversation.
    async fn run_tool(&mut self, id: String, call: &Invocation, tool: Tool) {
        self.reporter.report(AgentEvent::ToolCall {
            id: id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        });

        let changes_before = self.files.changed.len();
        let cwd = &self.config.cwd;
        let report = run_tool_call(self.config, cwd, &tool, &mut self.files, self.confirmer).await;
        let files_changed = self.files.changed.len() > changes_before;
        self.finish_gate
            .record_tool_result(&tool, &report.output, files_changed);

        self.reporter.report(AgentEvent::ToolResult {
            id: id.clone(),
            success: report.success,
            summary: report.summary,
            output: report.output.clone(),
        });
        let content = self
            .repeat_guard
            .model_result(&call.name, &call.arguments, &report.output);
        self.record(Message::Tool { id, content });
    }

    /// Record a rejected call with its expected signature so the model can
    /// fix the argument names on its next step, and feed it to the repeat
    /// guard so identical bad calls cannot loop indefinitely.
    fn reject(&mut self, id: String, call: &Invocation, error: &anyhow::Error) {
        self.reporter
            .notice(format!("\n⚠️  Tool call rejected: {error}"));
        let feedback = rejection_feedback(call, error);
        let content = self
            .repeat_guard
            .model_result(&call.name, &call.arguments, &feedback);
        self.record(Message::Tool { id, content });
    }

    /// The finish gate's feedback when a finish now would be premature;
    /// `None` when the finish may pass.
    fn finish_feedback(&mut self) -> Option<&'static str> {
        self.finish_gate.reject_finish(self.needs_check)
    }

    /// Appends `message` to both the model-facing history and the untrimmed
    /// history.
    fn record(&mut self, message: Message) {
        self.full_conversation.push(message.clone());
        self.messages.push(message);
    }

    /// Send the current conversation to the snapshot sink, if one is attached.
    fn save_conversation(&mut self) {
        let Some(sink) = &mut self.sink else {
            return;
        };

        let snapshot: Vec<Value> = self.messages.iter().map(Message::to_json).collect();
        sink.save(snapshot);
    }
}

/// The state after a streamed turn: a turn stopped in a loop or cut off is
/// dropped, else its tool calls run, else its text is read.
fn state_after_turn(turn: Turn) -> State {
    match (turn.is_runaway, turn.is_cut, turn.calls.is_empty()) {
        (true, _, _) => State::Runaway,
        (false, true, _) => State::Cut,
        (false, false, true) => State::Reply(turn),
        (false, false, false) => State::RunTools(turn),
    }
}

/// Whether `text` announces work to come, such as "I will rewrite the file".
fn announces_work(text: &str) -> bool {
    let lower = text.to_lowercase();

    PROMISE_PHRASES.iter().any(|phrase| lower.contains(phrase))
}

/// The state for a reply without tool calls: blank text is an empty turn,
/// text with a tool-call marker is a broken call, and other text the answer.
fn state_for_text(text: String) -> State {
    match (text.trim().is_empty(), has_calls_marker(&text)) {
        (true, _) => State::EmptyTurn,
        (false, true) => State::BrokenCall,
        (false, false) => State::Answer(text),
    }
}

/// Run the native tool-calling loop until the model answers or steps run out.
///
/// # Arguments
/// - `config`: agent runtime configuration.
/// - `client`: an OpenAI-compatible client.
/// - `model`: model name to request.
/// - `task`: the user's task, or the correction when resuming.
/// - `continuation`: prior conversation, resume sink and transcript sink.
///   One-shot mode sets only the transcript sink.
/// - `reporter`: output sink.
/// - `confirmer`: human-in-the-loop gate for writes and commands.
///
/// # Returns
/// `Ok(())` when the agent finishes, or an error if the working directory is
/// missing or a model call fails.
pub(super) async fn run_native_agent<'a, R: Reporter, C: Confirmer>(
    config: &'a AgentConfig,
    client: &'a OllamaClient,
    model: &'a str,
    task: &str,
    continuation: Option<RunContinuation<'a>>,
    reporter: &'a mut R,
    confirmer: &'a mut C,
) -> Result<()> {
    ensure_workspace_exists(&config.cwd)?;

    let RunContinuation {
        messages: resume,
        earlier,
        seen_files,
        sink,
        transcript,
    } = continuation.unwrap_or_default();
    let think = config.think;
    let resuming = resume.is_some();
    let context_cap = config.max_ctx.or(client.default_context_cap());
    let num_ctx = effective_context(config.model_context, context_cap);

    let opening_task = opening_task(task, config, resuming, reporter).await;
    let opening = Opening {
        task: &opening_task,
        earlier: &earlier_turns_section(&earlier, num_ctx),
        think,
    };
    let messages = seed_messages(config, &opening, resume);

    // Carry the prior run's state forward so the gate does not demand a
    // check that already passed before the interrupt, and so files read
    // earlier in the session stay known while they are unchanged.
    let files = FileLog::with_changed(previously_changed_files(&messages), seen_files);
    let finish_gate = gate_for_run(&messages);

    let mut run = Run {
        config,
        client,
        model,
        num_ctx,
        prompt_budget: prompt_budget(num_ctx),
        think,
        needs_check: project_has_build_manifest(&config.cwd),
        step: 0,
        empty_retries: 0,
        cut_retries: 0,
        promise_retries: 0,
        full_conversation: messages.clone(),
        messages,
        files,
        finish_gate,
        repeat_guard: RepeatGuard::default(),
        sink,
        transcript,
        reporter,
        confirmer,
    };

    let result = run.run().await;

    if let Some(transcript) = run.transcript {
        transcript.save(run.full_conversation.iter().map(Message::to_json).collect());
    }

    result
}

/// The task for the first user turn. A resumed run already carries its
/// documentation in the conversation; repeating the lookup would fetch the
/// same pages for nothing.
async fn opening_task<R: Reporter>(
    task: &str,
    config: &AgentConfig,
    resuming: bool,
    reporter: &mut R,
) -> String {
    if resuming {
        return task.to_string();
    }

    task_with_documentation(task, config, reporter).await
}

/// What the first user turn of a run is made of.
struct Opening<'a> {
    /// The task, or the correction when resuming.
    task: &'a str,
    /// The earlier turns of the session as a section of the first message;
    /// empty when there are none.
    earlier: &'a str,
    /// Whether the model is asked to think.
    think: bool,
}

/// System prompt matching the active tool protocol.
fn system_prompt() -> String {
    format!("{CALLS_SYSTEM_PROMPT}\n\n{NATIVE_SYSTEM_PROMPT}")
}

/// The opening messages: the stored conversation plus the new task when
/// resuming, or the fresh system + task pair otherwise.
fn seed_messages(
    config: &AgentConfig,
    opening: &Opening,
    resume: Option<Vec<Value>>,
) -> Vec<Message> {
    let Some(mut messages) = resume.as_deref().and_then(Message::conversation) else {
        return fresh_messages(config, opening);
    };

    messages.push(Message::User(opening.task.to_string()));
    messages
}

/// The system prompt and initial user turn for a fresh run.
fn fresh_messages(config: &AgentConfig, opening: &Opening) -> Vec<Message> {
    vec![
        Message::System(system_prompt()),
        Message::User(initial_user_message(config, opening)),
    ]
}

/// The finish gate for a run, replaying a resumed run's history: a file
/// written there needs a passing check after it, as in a fresh run.
fn gate_for_run(messages: &[Message]) -> FinishGate {
    let mut gate = FinishGate::default();

    for message in messages {
        gate.record(writes_a_file(message), reports_a_passing_command(message));
    }

    gate
}

/// True for an assistant turn that calls `write_file` or `edit_file`.
fn writes_a_file(message: &Message) -> bool {
    message
        .calls()
        .is_some_and(|calls| calls.iter().any(|call| written_path(call).is_some()))
}

/// True for a tool result that reports a zero exit code.
fn reports_a_passing_command(message: &Message) -> bool {
    message.tool_content().is_some_and(command_succeeded)
}

/// Files the prior conversation already wrote, so a resumed run's finish gate
/// does not complain that nothing changed.
fn previously_changed_files(messages: &[Message]) -> Vec<String> {
    let mut files: Vec<String> = Vec::new();
    let written_paths = messages
        .iter()
        .filter_map(Message::calls)
        .flatten()
        .filter_map(written_path);

    for path in written_paths {
        add_once(&mut files, path);
    }

    files
}

/// Add `path` to `files` unless it is already there.
fn add_once(files: &mut Vec<String>, path: String) {
    if !files.contains(&path) {
        files.push(path);
    }
}

/// The file an invocation writes, when it is a file-mutating tool call.
fn written_path(call: &Invocation) -> Option<String> {
    if !ToolName::parse(&call.name).is_some_and(ToolName::mutates_file) {
        return None;
    }

    parse_arguments(&call.arguments)
        .get("path")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// The heading [`initial_user_message`] puts before the task.
const TASK_HEADING: &str = "\n\nTask:\n";

/// The user turn that opens a fresh conversation.
///
/// With `enable_thinking: false`, Nemotron-3-Nano ignores rules that appear
/// only in the system turn: it writes to the workspace root although the
/// system prompt says to use `out/`, and it writes to `out/` again once the
/// same text is in the user turn. So the task carries the instructions
/// whenever thinking is off.
fn initial_user_message(config: &AgentConfig, opening: &Opening) -> String {
    let task = format!(
        "Workspace root: {}\n\nEnvironment:\n{}{}{TASK_HEADING}{}",
        config.cwd.display(),
        environment_facts(&config.cwd),
        opening.earlier,
        opening.task
    );

    match opening.think {
        true => task,
        false => format!(
            "Instructions (highest priority):\n{}\n\n{task}",
            system_prompt()
        ),
    }
}

/// The calls of the turn at `step`, each with an id: the server's, or
/// `call_<step>_<position>` when the server sent none.
///
/// The ids are set once, before the assistant message is stored, so the
/// message and each tool result carry the same id, and two calls to the same
/// tool get different ids.
fn identified_calls(calls: Vec<Invocation>, step: usize) -> Vec<Invocation> {
    calls
        .into_iter()
        .enumerate()
        .map(|(position, call)| call.with_id(format!("call_{step}_{position}")))
        .collect()
}

/// Actionable error message for a rejected tool call: states what failed,
/// what argument keys the model sent, the expected parameter signature, and
/// any tool-specific recovery hint from [`ToolName::rejection_hint`].
fn rejection_feedback(call: &Invocation, error: &anyhow::Error) -> String {
    let mut message = format!("Error: {error}.");
    let sent_keys = sent_argument_keys(&call.arguments);

    if !sent_keys.is_empty() {
        message.push_str(&format!(" You sent keys: {}.", sent_keys.join(", ")));
    }

    if let Some(tool) = ToolName::parse(&call.name) {
        message.push_str(&format!(
            " Expected arguments for {}: {}.",
            call.name,
            tool.expected_arguments()
        ));

        if let Some(hint) = tool.rejection_hint(&sent_keys) {
            message.push(' ');
            message.push_str(hint);
        }
    }

    message
}

/// Top-level JSON object keys present in raw tool `arguments`, sorted for
/// deterministic error messages; empty when `arguments` is not a JSON object.
fn sent_argument_keys(raw: &str) -> Vec<String> {
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw.trim()) else {
        return Vec::new();
    };
    let mut keys: Vec<String> = map.keys().cloned().collect();
    keys.sort();
    keys
}

/// Turn a streamed invocation into a typed [`Tool`]; arguments that are not
/// valid JSON are an error that says so.
fn parse_call(call: &Invocation) -> Result<Tool> {
    let arguments = call_arguments(&call.arguments)?;

    Tool::from_call(ToolCall {
        name: call.name.clone(),
        arguments,
    })
}

/// The JSON arguments of a call: empty text is `{}`, and text that is not
/// valid JSON is an error naming its length and the parse failure.
fn call_arguments(raw: &str) -> Result<Value> {
    let raw = raw.trim();

    if raw.is_empty() {
        return Ok(json!({}));
    }

    serde_json::from_str(raw).with_context(|| {
        format!(
            "the arguments ({} characters) are not valid JSON; send one complete JSON object",
            raw.len()
        )
    })
}

/// Parse a tool call's JSON arguments; empty or invalid input becomes `{}`.
fn parse_arguments(raw: &str) -> Value {
    serde_json::from_str(raw.trim())
        .ok()
        .unwrap_or_else(|| json!({}))
}

/// Build the `/chat/completions` body for one turn.
///
/// Models trained on the LL(1) `<calls>` grammar omit `tools` and `tool_choice`
/// so the server does not inject a competing tool-call template, and serialize
/// tool results as `<results>...</results>` user messages.
fn request_body(model: &str, messages: &[Message], num_ctx: u64, think: bool) -> Value {
    let max_tokens = reply_max_tokens(total_chars(messages), num_ctx);

    json!({
        "model": model,
        "messages": calls_messages_json(messages),
        "max_tokens": max_tokens,
        "stream": true,
        "chat_template_kwargs": { "enable_thinking": think },
    })
}

/// Remaining output token budget for a prompt of `prompt_chars`.
fn reply_max_tokens(prompt_chars: usize, num_ctx: u64) -> u64 {
    let prompt_tokens = (prompt_chars as f64 / CHARS_PER_TOKEN).ceil() as u64;

    num_ctx
        .saturating_sub(prompt_tokens)
        .saturating_sub(CONTEXT_RESERVE_TOKENS)
        .clamp(MIN_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS)
}

/// Render `messages` for an LL(1) `<calls>` model: assistant turns carry raw
/// `<calls>` content without `tool_calls`, and consecutive tool results fold
/// into one `<results>...</results>` user message.
fn calls_messages_json(messages: &[Message]) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    let mut call_names: Vec<(String, String)> = Vec::new();
    let mut pending_results: Vec<String> = Vec::new();

    for message in messages {
        match message {
            Message::Tool { id, content } => {
                let name = call_names
                    .iter()
                    .find(|(call_id, _)| call_id == id)
                    .map_or("tool", |(_, name)| name.as_str());
                pending_results.push(format!("{name}: {content}"));
            }
            other => {
                flush_calls_results(&mut out, &mut pending_results);
                match other {
                    Message::Assistant {
                        content,
                        reasoning,
                        calls,
                    } => {
                        call_names = calls
                            .iter()
                            .map(|call| (call.id.clone(), call.name.clone()))
                            .collect();
                        let history = if calls.is_empty() {
                            content.clone()
                        } else {
                            render_calls_history(calls)
                        };
                        out.push(assistant_json(&history, reasoning, &[]));
                    }
                    _ => out.push(other.to_json()),
                }
            }
        }
    }

    flush_calls_results(&mut out, &mut pending_results);
    out
}

/// Append queued `<calls>` tool results as a single `<results>` user message.
fn flush_calls_results(out: &mut Vec<Value>, pending: &mut Vec<String>) {
    if pending.is_empty() {
        return;
    }

    let body = format!("<results>\n{}\n</results>", pending.join("\n"));
    pending.clear();
    out.push(json!({ "role": "user", "content": body }));
}

/// Renders parsed calls as one canonical LL(1) block for model history.
fn render_calls_history(calls: &[Invocation]) -> String {
    let mut out = String::from(CALLS_OPEN);
    out.push('\n');
    for call in calls {
        out.push_str(&render_call(call));
        out.push('\n');
    }
    out.push_str(CALLS_CLOSE);
    out
}

/// Renders one invocation as `name(key=value, ...);`.
fn render_call(call: &Invocation) -> String {
    let arguments = parse_arguments(&call.arguments);
    let rendered = arguments
        .as_object()
        .map(render_arguments)
        .unwrap_or_default();
    format!("{}({rendered});", call.name)
}

/// Formats object entries in LL(1) argument notation.
fn render_arguments(arguments: &serde_json::Map<String, Value>) -> String {
    arguments
        .iter()
        .map(|(key, value)| format!("{key}={}", grammar_value(value)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Converts a JSON value to LL(1) argument notation.
fn grammar_value(value: &Value) -> String {
    match value {
        Value::String(text) => grammar_string(text),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(grammar_value)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(_) => grammar_string(&value.to_string()),
        other => other.to_string(),
    }
}

/// Renders a string as an LL(1) string literal, preserving source verbatim.
fn grammar_string(text: &str) -> String {
    let verbatim = !text.contains("\"\"\"")
        && !text.ends_with('"')
        && (text.contains('\\')
            || text.contains('"')
            || text.contains('\n')
            || text.contains('\r'));
    if verbatim {
        return format!("\"\"\"\n{text}\"\"\"");
    }
    serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""))
}

/// Parse tool calls the model wrote as plain text instead of using the
/// server's structured `tool_calls` channel.
///
/// Some served models put `{"name": ..., "arguments": ...}` in the reply
/// text, and Gemma writes its own call syntax there when the server's
/// parser misses it; the loop would otherwise treat either as the final
/// answer. Every valid known call is extracted and executed; anything else is
/// left to the answer path.
fn parse_text_tool_calls(content: &str) -> Vec<Invocation> {
    if let Some(invocation) = serde_json::from_str::<Value>(strip_code_fence(content))
        .ok()
        .and_then(|value| text_invocation(&value))
        .filter(|invocation| parse_call(invocation).is_ok())
    {
        return vec![invocation];
    }

    let llm = calls_grammar_invocations(content);
    if !llm.is_empty() {
        return llm;
    }

    gemma_invocations(content)
}

/// First valid tool call written as plain text, if any.
#[cfg(test)]
fn parse_text_tool_call(content: &str) -> Option<Invocation> {
    parse_text_tool_calls(content).into_iter().next()
}

/// Every complete Gemma tool call in `content`, in Gemma's own
/// `<|tool_call>call:name{...}<tool_call|>` syntax.
fn gemma_invocations(content: &str) -> Vec<Invocation> {
    parse_gemma_calls(content)
        .into_iter()
        .map(|(name, arguments)| Invocation {
            id: String::new(),
            name: name.to_string(),
            arguments: Value::Object(arguments).to_string(),
        })
        .collect()
}

/// Every complete LL(1) `<calls> name(param="value"); </calls>` tool call in
/// `content`.
fn calls_grammar_invocations(content: &str) -> Vec<Invocation> {
    parse_calls_text(content)
        .into_iter()
        .map(|(tool_name, arguments)| Invocation {
            id: String::new(),
            name: tool_name.as_str().to_string(),
            arguments: Value::Object(arguments).to_string(),
        })
        .collect()
}

/// The invocation in a parsed `{"name": ..., "arguments": ...}` object.
///
/// The id is left empty on purpose: `identified_calls` gives one to calls the
/// server did not identify.
fn text_invocation(value: &Value) -> Option<Invocation> {
    let name = value.get("name").and_then(Value::as_str)?;
    let arguments = value.get("arguments").cloned().unwrap_or_else(|| json!({}));

    Some(Invocation {
        id: String::new(),
        name: name.to_string(),
        arguments: arguments.to_string(),
    })
}

/// Stream one model turn, forwarding text to the reporter.
async fn stream_turn<R: Reporter>(
    client: &OllamaClient,
    body: Value,
    reporter: &mut R,
    show_thinking: bool,
) -> Result<Turn> {
    let stream = client.chat_stream_body(body).await?;

    collect_turn(stream, reporter, show_thinking).await
}

/// Collect every delta of `stream` into a turn, printing text as it
/// arrives; stop at once when the text falls into a loop.
async fn collect_turn<R: Reporter>(
    stream: impl Stream<Item = Result<Delta>>,
    reporter: &mut R,
    show_thinking: bool,
) -> Result<Turn> {
    let mut printer = TurnPrinter::new(show_thinking);
    let mut stream = std::pin::pin!(stream);

    while let Some(delta) = stream.try_next().await? {
        printer.take(delta, reporter);

        // Returning drops the stream, which closes the request.
        if printer.turn.is_runaway {
            break;
        }
    }

    Ok(printer.finish(reporter))
}

/// Length of the first turn: its first message and the tool results after it.
fn first_turn_length(messages: &[Message]) -> usize {
    let results = messages
        .iter()
        .skip(1)
        .take_while(|message| message.is_tool_result())
        .count();

    1 + results
}

/// Characters the messages may use in a `num_ctx` window.
fn prompt_budget(num_ctx: u64) -> usize {
    max_prompt_chars(num_ctx)
}

/// Make the messages fit in `budget` characters: drop the oldest turns after
/// the system prompt and the task, keeping at least the newest turn, then
/// shorten tool results when that is not enough.
///
/// Turns are dropped whole, so no tool call loses its result.
fn fit_to_budget(messages: &mut Vec<Message>, budget: usize) {
    if total_chars(messages) <= budget {
        return;
    }

    let mut recent = messages.split_off(messages.len().min(2));
    let room = budget.saturating_sub(total_chars(messages));

    drop_turns_over_room(&mut recent, room);
    drop_orphan_results(&mut recent);
    messages.append(&mut recent);
    shorten_tool_results(messages, budget);
}

/// Drop whole turns from the front of `recent` until it fits in `room`
/// characters or only one turn is left.
fn drop_turns_over_room(recent: &mut Vec<Message>, room: usize) {
    while has_turn_to_drop(recent, room) {
        let turn_length = first_turn_length(recent);
        recent.drain(..turn_length);
    }
}

/// True while `recent` is over `room` characters and holds more than one turn.
fn has_turn_to_drop(recent: &[Message], room: usize) -> bool {
    total_chars(recent) > room && first_turn_length(recent) < recent.len()
}

/// Shorten every tool result to an equal share of what the other messages
/// leave of `budget`, when the messages are still over it.
fn shorten_tool_results(messages: &mut [Message], budget: usize) {
    if total_chars(messages) <= budget {
        return;
    }

    let share = tool_result_share(messages, budget);

    messages
        .iter_mut()
        .for_each(|message| message.shorten_tool_result(share));
}

/// The characters each tool result may keep: what the other messages leave
/// of `budget`, split evenly, and never below [`MIN_TOOL_RESULT_CHARS`].
fn tool_result_share(messages: &[Message], budget: usize) -> usize {
    let results: Vec<&str> = messages.iter().filter_map(Message::tool_content).collect();
    let result_chars: usize = results.iter().map(|content| content.len()).sum();
    let other_chars = total_chars(messages) - result_chars;
    let room = budget.saturating_sub(other_chars);

    (room / results.len().max(1)).max(MIN_TOOL_RESULT_CHARS)
}

/// Combined character size of `messages`.
fn total_chars(messages: &[Message]) -> usize {
    messages.iter().map(Message::char_len).sum()
}

/// A tail that starts with a tool result has lost its assistant message;
/// drop the orphans so the conversation stays valid.
fn drop_orphan_results(messages: &mut Vec<Message>) {
    let orphans = messages
        .iter()
        .take_while(|message| message.is_tool_result())
        .count();

    messages.drain(..orphans);
}

/// JSON schemas for the tools offered to the model.
///
/// The web tools are always present: the system prompt advertises them, and a
/// call to a tool that is not in the schema is rejected as unknown.
pub(crate) fn tools_schema() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files under a directory, recursively, skipping build and cache directories.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Directory relative to the workspace root; defaults to \".\"." }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read whole lines of a text file, exactly as stored. The header gives the lines returned and the file's line count; when lines are left, the result ends with the offset to read on from. Read a long file in parts this way before you edit it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path relative to the workspace root." },
                        "offset": { "type": "integer", "description": "First line to read, counting from 1; defaults to 1." },
                        "limit": { "type": "integer", "description": "Most lines to read; defaults to the rest of the file." },
                        "max_chars": { "type": "integer", "description": "Maximum characters to return; defaults to 20000." }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "grep_files",
                "description": "Search file contents with a regular expression.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Regular expression to match on each line." },
                        "path": { "type": "string", "description": "Directory to search; defaults to \".\"." },
                        "max_results": { "type": "integer", "description": "Maximum matches to return; defaults to 200." }
                    },
                    "required": ["pattern"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for documentation. Use it whenever you are unsure about an API, a library or crate version, a command-line flag, a configuration key or an error message, before writing code from memory. Prefer official sources. Returns URLs and snippets. Search once or twice, then use web_read on the best result; do not repeat near-identical queries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Focused search query; include the vendor or project and API/version." }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "web_read",
                "description": "Read a public web page, such as documentation found by web_search. Pages are capped at 128 KiB; addresses on this machine or a private network are refused.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "HTTP or HTTPS URL of a public page, usually from a web_search result." }
                    },
                    "required": ["url"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create a new file, or cleanly overwrite an existing file you have already read or created in this run. For files longer than about 300 lines, write in parts: write_file with the first part, then append_file with each next part. Parent directories are created as needed.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path relative to the workspace root." },
                        "text": { "type": "string", "description": "Complete file contents." }
                    },
                    "required": ["path", "text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "append_file",
                "description": "Add text to the end of a file you created or read in this run. Write a long file in parts: write_file with the first part, then append_file with each next part.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path relative to the workspace root." },
                        "text": { "type": "string", "description": "Text to add at the end of the file." }
                    },
                    "required": ["path", "text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace a literal string inside an existing file you have read in this run, copying old_string exactly from what read_file returned. Prefer this over write_file for changes to existing files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "File path relative to the workspace root." },
                        "old_string": { "type": "string", "description": "Exact text to find; must be unique unless replace_all is true." },
                        "new_string": { "type": "string", "description": "Replacement text." },
                        "replace_all": { "type": "boolean", "description": "Replace every occurrence instead of requiring a unique match." }
                    },
                    "required": ["file_path", "old_string", "new_string"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a shell command in the workspace and return its combined output.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Shell command line, run with bash -lc." }
                    },
                    "required": ["command"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "ask_user",
                "description": "Ask the user one short question when the request is unclear and the workspace cannot settle it. When the answer is one of a few known choices, list them in options; the user picks from a dialog. The run stops; the user's reply arrives as the next message.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "The question, in plain words." },
                        "options": { "type": "array", "items": { "type": "string" }, "description": "Answers to choose from, each a few words. Leave out for an open question." },
                        "multiple": { "type": "boolean", "description": "true when the user may pick several options; false or absent for one." }
                    },
                    "required": ["question"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Signal that the task is complete. Call it only after the work is done and verified.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": { "type": "string", "description": "The only text the user reads. For a question, the complete answer, with its quotes and URLs; for a change, what was done and what the checks reported." }
                    },
                    "required": ["summary"]
                }
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::SeenFiles;
    use crate::agent::fakes::{
        FixedConfirmer, RecordingReporter, RecordingSink, Reply, serve_and_record, serve_replies,
        test_config, text_delta, thinking_delta, tool_call_delta,
    };
    use crate::ollama::ChatMessage;
    use std::path::{Path, PathBuf};

    /// A `read_file` invocation with id `id`.
    fn read_call(id: &str) -> Invocation {
        Invocation {
            id: id.to_string(),
            name: "read_file".to_string(),
            arguments: "{}".to_string(),
        }
    }

    /// An assistant turn that calls `read_file` with id `id`.
    fn assistant_call(id: &str) -> Message {
        Message::Assistant {
            content: String::new(),
            reasoning: String::new(),
            calls: vec![read_call(id)],
        }
    }

    /// A tool result for call `id`.
    fn tool_result(id: &str) -> Message {
        Message::Tool {
            id: id.to_string(),
            content: "x".to_string(),
        }
    }

    /// The system prompt and task that open every conversation.
    fn opening() -> Vec<Message> {
        vec![
            Message::System("system".to_string()),
            Message::User("task".to_string()),
        ]
    }

    /// The output of a native run of `task` in `root` with `max_steps` steps
    /// against a server that sends `replies` in order, and the run's result.
    async fn run_in(
        root: &Path,
        task: &str,
        max_steps: usize,
        replies: Vec<Reply>,
    ) -> Result<(String, Result<()>)> {
        let url = serve_replies(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(root, max_steps);
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        let result = run_native_agent(
            &config,
            &client,
            "m",
            task,
            None,
            &mut reporter,
            &mut confirmer,
        )
        .await;

        Ok((reporter.output, result))
    }

    /// The request bodies a native run of `task` by `model` sent, with the
    /// step limit and temperature of `config`, against a server that sends
    /// `replies`; and the run's output.
    async fn requests_of_run(
        config: &AgentConfig,
        model: &str,
        task: &str,
        replies: Vec<Reply>,
    ) -> Result<(Vec<String>, String)> {
        let (url, server) = serve_and_record(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            config,
            &client,
            model,
            task,
            None,
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        // A run that sends fewer requests than there are replies leaves the
        // server waiting; fail instead of hanging.
        let bodies = tokio::time::timeout(std::time::Duration::from_secs(5), server)
            .await
            .context("the run sent fewer requests than the server had replies")???;

        Ok((bodies, reporter.output))
    }

    #[tokio::test]
    async fn a_run_without_a_step_limit_goes_past_forty_steps() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-no-step-limit");
        let mut config = test_config(&root, 1);
        config.max_steps = None;

        // Each call reads a different missing file, so the repeat guard,
        // which stops five identical calls, never fires.
        let mut replies: Vec<Reply> = (0..45)
            .map(|index| {
                let arguments = json!({ "path": format!("missing-{index}.rs") });
                Reply::openai_stream(&[tool_call_delta(
                    &format!("c{index}"),
                    "read_file",
                    &arguments,
                )])
            })
            .collect();
        replies.push(Reply::openai_stream(&[text_delta("Done.")]));

        let (requests, output) = requests_of_run(&config, "m", "read files", replies).await?;

        assert_eq!(requests.len(), 46);
        assert!(output.contains("── step 46 ──"));
        assert!(!output.contains("Reached max steps"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_long_run_on_a_large_window_still_sends_its_first_read() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-long-run-context");
        let mut config = test_config(&root, 1);
        config.max_steps = None;
        config.model_context = 262_144;

        for index in 0..60 {
            std::fs::write(
                root.join(format!("part-{index}.md")),
                format!("marker-{index}"),
            )?;
        }

        let mut replies: Vec<Reply> = (0..60)
            .map(|index| {
                let arguments = json!({ "path": format!("part-{index}.md") });
                Reply::openai_stream(&[tool_call_delta(
                    &format!("c{index}"),
                    "read_file",
                    &arguments,
                )])
            })
            .collect();
        replies.push(Reply::openai_stream(&[text_delta("Done.")]));

        let (requests, _output) = requests_of_run(&config, "m", "read every part", replies).await?;
        let last_request = requests.last().map(String::as_str).unwrap_or_default();

        assert_eq!(requests.len(), 61);
        assert!(last_request.contains("marker-0"));
        assert!(last_request.contains("marker-59"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// A `write_file` call for `path` whose JSON arguments stop partway
    /// through the content, as a reply cut at `max_tokens` leaves it.
    fn cut_write_delta(path: &str) -> Value {
        json!({ "tool_calls": [{
            "index": 0,
            "id": "cut",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": format!(r#"{{"path": "{path}", "content": "fn main() {{"#),
            },
        }] })
    }

    #[tokio::test]
    async fn a_cut_off_write_is_not_run_and_the_model_is_told_why() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-cut-reply");
        let config = test_config(&root, 5);
        let replies = vec![
            Reply::openai_stream_cut(&[cut_write_delta("main.rs")]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "m", "write main.rs", replies).await?;

        assert!(
            !root.join("main.rs").exists(),
            "the cut-off call never runs"
        );
        assert!(requests[1].contains("reached the output limit and was cut off"));
        assert!(
            !requests[1].contains("fn main()"),
            "the cut-off reply is not sent back"
        );
        assert!(output.contains("cut off; asking for smaller parts"));
        assert!(requests[0].contains(r#""enable_thinking":true"#));
        assert!(
            requests[1].contains(r#""enable_thinking":false"#),
            "the retry spends its budget on the answer"
        );

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn the_third_cut_reply_in_a_row_ends_the_run() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-cut-thrice");
        let config = test_config(&root, 10);
        let replies = (0..3)
            .map(|_attempt| Reply::openai_stream_cut(&[cut_write_delta("main.rs")]))
            .collect();

        let (requests, output) = requests_of_run(&config, "m", "write main.rs", replies).await?;

        assert_eq!(requests.len(), 3);
        assert!(output.contains("keep reaching the output limit"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn arguments_that_are_not_json_are_reported_as_such() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-bad-arguments");
        let config = test_config(&root, 5);
        let replies = vec![
            Reply::openai_stream(&[cut_write_delta("main.rs")]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, _output) = requests_of_run(&config, "m", "write main.rs", replies).await?;

        assert!(!root.join("main.rs").exists());
        assert!(requests[1].contains("are not valid JSON"));
        assert!(
            !requests[1].contains("missing"),
            "not reported as a missing argument"
        );

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn empty_arguments_are_an_empty_object() -> Result<()> {
        assert_eq!(call_arguments("  ")?, json!({}));
        assert_eq!(call_arguments(r#"{"path": "a"}"#)?, json!({ "path": "a" }));

        Ok(())
    }

    #[tokio::test]
    async fn a_complete_gemma_call_in_the_text_is_run() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-gemma-call");
        let config = test_config(&root, 5);
        let call = "<|tool_call>call:write_file{path:<|\"|>a.py<|\"|>,content:<|\"|>print(1)\n<|\"|>}<tool_call|>";
        let replies = vec![
            Reply::openai_stream(&[text_delta(call)]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert_eq!(std::fs::read_to_string(root.join("a.py"))?, "print(1)\n");
        assert_eq!(requests.len(), 2);
        assert!(output.contains("Done."));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_cut_off_gemma_call_in_the_text_is_not_the_answer() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-broken-call");
        let config = test_config(&root, 5);
        // The reply of a real run: a call cut off partway, then a second one.
        let broken = "<|tool_call>call:write_file{content:<|\"|>import json\n```\n<|tool_call>call:write_file{content:<|\"|>from typing import List";
        let replies = vec![
            Reply::openai_stream(&[text_delta(broken)]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert_eq!(requests.len(), 2, "the broken call is not the answer");
        assert!(requests[1].contains("it could not be read, so nothing ran"));
        assert!(output.contains("cannot be read; asking again"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_complete_calls_block_in_the_text_is_run() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-ll1-calls");
        let config = test_config(&root, 5);
        let call =
            "<calls>\nwrite_file(path=\"a.py\", content=\"\"\"\nprint(1)\n\"\"\");\n</calls>";
        let replies = vec![
            Reply::openai_stream(&[text_delta(call)]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert_eq!(std::fs::read_to_string(root.join("a.py"))?, "print(1)\n");
        assert_eq!(requests.len(), 2);
        assert!(output.contains("Done."));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_cut_off_calls_block_in_the_text_is_not_the_answer() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-broken-ll1-calls");
        let config = test_config(&root, 5);
        let broken = "<calls>\nwrite_file(path=\"a.py\", content=\"\"\"print(1)";
        let replies = vec![
            Reply::openai_stream(&[text_delta(broken)]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert_eq!(
            requests.len(),
            2,
            "the broken <calls> block is not the answer"
        );
        assert!(requests[1].contains("it could not be read, so nothing ran"));
        assert!(output.contains("cannot be read; asking again"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_model_that_keeps_writing_broken_calls_is_stopped() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-broken-calls");
        let config = test_config(&root, 10);
        let replies = (0..3)
            .map(|_attempt| Reply::openai_stream(&[text_delta("<tool_call>{\"name\": ")]))
            .collect();

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert_eq!(requests.len(), 3);
        assert!(output.contains("keeps writing tool calls as text"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_reply_that_repeats_itself_is_stopped_and_dropped() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-runaway");
        let config = test_config(&root, 5);
        let write = json!({ "path": "a.py", "content": "print(1)\n" });
        let mut looping: Vec<Value> = (0..5)
            .map(|_chunk| thinking_delta(&"^".repeat(100)))
            .collect();
        looping.push(tool_call_delta("after", "write_file", &write));
        let replies = vec![
            Reply::openai_stream(&looping),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert!(
            !root.join("a.py").exists(),
            "nothing after the loop is used"
        );
        assert!(requests[1].contains("kept repeating the same text"));
        assert!(!requests[1].contains("^^^^"), "the loop is not sent back");
        assert!(output.contains("was stopped; asking again"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_model_that_keeps_looping_is_stopped() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-runaways");
        let config = test_config(&root, 10);
        let replies = (0..3)
            .map(|_attempt| Reply::openai_stream(&[text_delta(&"wait, ".repeat(80))]))
            .collect();

        let (requests, output) = requests_of_run(&config, "m", "write a.py", replies).await?;

        assert_eq!(requests.len(), 3);
        assert!(output.contains("keeps repeating the same text"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn every_step_reports_how_full_the_context_is() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-context");
        let config = test_config(&root, 3);
        let arguments = json!({ "path": "missing.rs" });
        let url = serve_replies(vec![
            Reply::openai_stream(&[tool_call_delta("c1", "read_file", &arguments)]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ])
        .await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "read it",
            None,
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        let reported: Vec<crate::agent::ContextUse> = reporter
            .events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::Context(context) => Some(*context),
                _ => None,
            })
            .collect();
        assert_eq!(reported.len(), 2, "one report per step");
        assert!(
            reported[1].used > reported[0].used,
            "the tool result adds to the prompt"
        );
        assert!(
            reported
                .iter()
                .all(|context| context.used < context.compact_at)
        );

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn each_request_carries_the_model_family_sampling() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-sampling");
        let mut config = test_config(&root, 2);
        let answer = || vec![Reply::openai_stream(&[text_delta("Done.")])];

        let (card, _output) = requests_of_run(&config, "gemma-4-26b", "hi", answer()).await?;
        config.temperature = Some(0.3);
        let (chosen, _output) = requests_of_run(&config, "gemma-4-26b", "hi", answer()).await?;
        let card: Value = serde_json::from_str(&card[0])?;
        let chosen: Value = serde_json::from_str(&chosen[0])?;

        assert_eq!(card["temperature"], 1.0);
        assert_eq!(card["top_p"], 0.95);
        assert_eq!(card["top_k"], 64);
        assert_eq!(chosen["temperature"], 0.3);
        assert_eq!(chosen["top_k"], 64);

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_model_without_a_known_card_gets_the_server_defaults() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-no-sampling");
        let config = test_config(&root, 2);
        let answer = vec![Reply::openai_stream(&[text_delta("Done.")])];

        let (requests, _output) = requests_of_run(&config, "llama3.2", "hi", answer).await?;
        let request: Value = serde_json::from_str(&requests[0])?;

        assert!(request.get("temperature").is_none());
        assert!(request.get("top_p").is_none());
        assert!(request.get("top_k").is_none());

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// Like [`run_in`], in a new empty workspace that is removed afterwards.
    async fn run_with_replies(
        task: &str,
        max_steps: usize,
        replies: Vec<Reply>,
    ) -> Result<(String, Result<()>)> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-loop");

        let outcome = run_in(&root, task, max_steps, replies).await?;

        std::fs::remove_dir_all(root)?;
        Ok(outcome)
    }

    #[test]
    fn assembles_tool_call_fragments_by_index() {
        let mut turn = Turn::default();

        turn.absorb(ToolCallDelta {
            index: 0,
            id: Some("call_a".to_string()),
            name: Some("read_file".to_string()),
            arguments: String::new(),
        });
        turn.absorb(ToolCallDelta {
            index: 0,
            id: Some(String::new()),
            arguments: "{\"path\":".to_string(),
            ..ToolCallDelta::default()
        });
        turn.absorb(ToolCallDelta {
            index: 0,
            arguments: "\"a.rs\"}".to_string(),
            ..ToolCallDelta::default()
        });

        assert_eq!(turn.calls.len(), 1);
        assert_eq!(turn.calls[0].id, "call_a");
        assert_eq!(turn.calls[0].name, "read_file");
        assert_eq!(turn.calls[0].arguments, "{\"path\":\"a.rs\"}");
    }

    #[test]
    fn parallel_tool_calls_keep_their_index() {
        let mut turn = Turn::default();

        turn.absorb(ToolCallDelta {
            index: 1,
            name: Some("run_command".to_string()),
            arguments: "{}".to_string(),
            ..ToolCallDelta::default()
        });

        assert_eq!(turn.calls.len(), 2);
        assert_eq!(turn.calls[1].name, "run_command");
        assert_eq!(turn.calls[0].name, "");
    }

    #[test]
    fn a_piece_of_an_earlier_call_keeps_the_later_ones() {
        let mut turn = Turn::default();
        let piece = |index, arguments: &str| ToolCallDelta {
            index,
            arguments: arguments.to_string(),
            ..ToolCallDelta::default()
        };

        turn.absorb(piece(0, "{\"path\":"));
        turn.absorb(piece(1, "{}"));
        turn.absorb(piece(0, "\"a.rs\"}"));

        assert_eq!(turn.calls.len(), 2);
        assert_eq!(turn.calls[0].arguments, "{\"path\":\"a.rs\"}");
        assert_eq!(turn.calls[1].arguments, "{}");
    }

    #[test]
    fn a_long_conversation_within_the_budget_keeps_every_turn() {
        let mut messages = opening();

        for index in 0..60 {
            messages.push(assistant_call(&format!("c{index}")));
            messages.push(tool_result(&format!("c{index}")));
        }

        fit_to_budget(&mut messages, prompt_budget(262_144));

        assert_eq!(messages.len(), 122);
    }

    #[test]
    fn the_budget_drops_whole_turns_and_orphan_results() {
        let mut messages = opening();
        messages.push(tool_result("lost"));

        for index in 0..6 {
            messages.push(assistant_call(&format!("c{index}")));
            messages.push(tool_result(&format!("c{index}")));
            messages.push(tool_result(&format!("c{index}b")));
        }

        let budget = total_chars(&messages[..2]) + total_chars(&messages[messages.len() - 3..]);
        fit_to_budget(&mut messages, budget);

        assert_eq!(messages.len(), 5);
        assert_eq!(
            messages[2].calls().map(|calls| calls[0].id.as_str()),
            Some("c5")
        );
        assert!(messages[3].is_tool_result());
        assert!(messages[4].is_tool_result());
    }

    #[test]
    fn the_schema_offers_every_tool() {
        let schema = tools_schema();
        let names: Vec<&str> = schema
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|tool| tool.pointer("/function/name").and_then(Value::as_str))
            .collect();

        for name in [
            "web_search",
            "web_read",
            "edit_file",
            "run_command",
            "read_file",
            "ask_user",
            "finish",
        ] {
            assert!(names.contains(&name), "{name} is missing");
        }
    }

    #[test]
    fn file_mutator_schemas_sort_path_first_alphabetically() {
        let schema = tools_schema();
        let tools = schema.as_array().expect("tools array");

        for (tool_name, expected_first) in [
            ("write_file", "path"),
            ("append_file", "path"),
            ("edit_file", "file_path"),
        ] {
            let properties = tools
                .iter()
                .find(|tool| {
                    tool.pointer("/function/name").and_then(Value::as_str) == Some(tool_name)
                })
                .and_then(|tool| tool.pointer("/function/parameters/properties"))
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{tool_name} properties missing"));
            let mut keys: Vec<&str> = properties.keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(
                keys.first().copied(),
                Some(expected_first),
                "{tool_name} should sort its path parameter first alphabetically, got {keys:?}"
            );
        }
    }

    #[test]
    fn invalid_arguments_become_an_empty_object() {
        assert_eq!(parse_arguments("not json"), json!({}));
        assert_eq!(parse_arguments(""), json!({}));
        assert_eq!(parse_arguments(" {\"path\":\"a\"} "), json!({"path": "a"}));
    }

    #[test]
    fn tool_result_messages_carry_the_call_id() {
        let message = tool_result("call_1");

        assert_eq!(message.to_json()["role"].as_str(), Some("tool"));
        assert_eq!(message.to_json()["tool_call_id"].as_str(), Some("call_1"));
    }

    #[test]
    fn the_task_carries_the_rules_only_when_thinking_is_off() {
        let config = test_config(Path::new("/tmp/workspace"), 4);

        let opening = |think| Opening {
            task: "write it",
            earlier: "",
            think,
        };

        let thinking = initial_user_message(&config, &opening(true));
        assert!(thinking.starts_with("Workspace root: /tmp/workspace"));
        assert!(!thinking.contains(NATIVE_SYSTEM_PROMPT));

        let not_thinking = initial_user_message(&config, &opening(false));
        assert!(not_thinking.contains(NATIVE_SYSTEM_PROMPT));
        assert!(not_thinking.ends_with("Task:\nwrite it"));
    }

    #[test]
    fn the_request_carries_the_thinking_flag_without_openai_tools() {
        let messages = vec![Message::System("rules".to_string())];
        let flag = |think| {
            request_body("m", &messages, 8192, think)["chat_template_kwargs"]["enable_thinking"]
                .clone()
        };

        assert_eq!(flag(false), json!(false));
        assert_eq!(flag(true), json!(true));

        let body = request_body("m", &messages, 8192, true);
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn reasoning_is_sent_back_only_when_there_is_some() {
        let thought = Message::Assistant {
            content: String::new(),
            reasoning: "Read the file first.".to_string(),
            calls: vec![read_call("call_1")],
        };
        let silent = Message::Assistant {
            content: "done".to_string(),
            reasoning: String::new(),
            calls: Vec::new(),
        };
        let blank = Message::Assistant {
            content: String::new(),
            reasoning: "\n\n\n".to_string(),
            calls: vec![read_call("call_2")],
        };

        assert_eq!(
            thought.to_json()["reasoning_content"],
            "Read the file first."
        );
        assert!(silent.to_json().get("reasoning_content").is_none());
        assert!(blank.to_json().get("reasoning_content").is_none());
    }

    #[test]
    fn every_message_round_trips_through_json() {
        let originals = [
            Message::System("rules".to_string()),
            Message::User("task".to_string()),
            Message::Assistant {
                content: "plain answer".to_string(),
                reasoning: String::new(),
                calls: Vec::new(),
            },
            Message::Assistant {
                content: "reading".to_string(),
                reasoning: "Read the file first.".to_string(),
                calls: vec![read_call("call_1")],
            },
            tool_result("call_1"),
        ];

        for original in originals {
            let restored = Message::from_json(&original.to_json());
            assert_eq!(format!("{restored:?}"), format!("{:?}", Some(original)));
        }
    }

    #[test]
    fn from_json_drops_unknown_roles_and_bad_calls() {
        assert!(Message::from_json(&json!({"role": "oracle", "content": "x"})).is_none());
        assert!(Message::from_json(&json!({"content": "x"})).is_none());

        let assistant = json!({"role": "assistant", "tool_calls": [{"id": "c1"}]});
        let restored = Message::from_json(&assistant);
        assert_eq!(
            restored.as_ref().and_then(Message::calls).map(<[_]>::len),
            Some(0)
        );
    }

    #[test]
    fn text_tool_calls_are_parsed_when_the_tool_is_known() -> Result<()> {
        let call = parse_text_tool_call(r#"{"name": "read_file", "arguments": {"path": "a.rs"}}"#)
            .context("known tool in text form")?;
        assert_eq!(call.name, "read_file");
        assert_eq!(call.arguments, r#"{"path":"a.rs"}"#);

        let fenced = parse_text_tool_call("```json\n{\"name\": \"list_files\"}\n```")
            .context("fenced tool call")?;
        assert_eq!(fenced.name, "list_files");
        assert_eq!(fenced.arguments, "{}");

        Ok(())
    }

    #[test]
    fn text_tool_calls_ignore_unknown_tools_and_plain_answers() {
        assert!(parse_text_tool_call(r#"{"name": "rm_rf", "arguments": {}}"#).is_none());
        assert!(parse_text_tool_call("the build failed because of x").is_none());
        assert!(parse_text_tool_call(r#"{"answer": "done"}"#).is_none());
    }

    #[test]
    fn tool_call_with_bad_arguments_is_parsed_for_rejection_feedback() {
        let calls = parse_text_tool_calls("<calls>edit_file(path=\"a.rs\");</calls>");

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "edit_file");
        assert!(parse_call(&calls[0]).is_err());
    }

    #[test]
    fn resumed_messages_append_the_correction_as_a_user_turn() -> Result<()> {
        let prior = vec![
            json!({"role": "system", "content": "rules"}),
            json!({"role": "user", "content": "original task"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "file contents"}),
        ];
        let config = test_config(Path::new("/tmp"), 4);

        let opening = Opening {
            task: "use the other API instead",
            earlier: "",
            think: true,
        };

        let messages = seed_messages(&config, &opening, Some(prior));

        assert_eq!(messages.len(), 5);
        assert!(matches!(messages[0], Message::System(_)));
        assert_eq!(
            format!("{:?}", messages[4]),
            r#"User("use the other API instead")"#
        );

        Ok(())
    }

    #[test]
    fn resumed_messages_with_bad_history_fall_back_to_a_fresh_start() {
        let config = test_config(Path::new("/tmp"), 4);
        let bad_history = vec![json!({"role": "oracle", "content": "x"})];

        let opening = Opening {
            task: "task",
            earlier: "",
            think: true,
        };

        let messages = seed_messages(&config, &opening, Some(bad_history));

        assert_eq!(messages.len(), 2);
        assert!(matches!(messages[0], Message::System(_)));
        assert!(matches!(messages[1], Message::User(_)));
    }

    #[test]
    fn resumed_messages_drop_poisoned_assistant_markup() {
        let prior = vec![
            json!({"role": "system", "content": "rules"}),
            json!({"role": "user", "content": "old task"}),
            json!({"role": "assistant", "content": "<|open|>call tool=\"list_files\""}),
            json!({"role": "assistant", "content": "<finish><summary>old</summary></finish>"}),
        ];
        let config = test_config(Path::new("/tmp"), 4);
        let opening = Opening {
            task: "new task",
            earlier: "",
            think: true,
        };

        let messages = seed_messages(&config, &opening, Some(prior));
        let wire: Vec<Value> = messages.iter().map(Message::to_json).collect();
        let wire = serde_json::to_string(&wire).unwrap_or_default();

        assert_eq!(messages.len(), 3);
        assert!(!wire.contains("list_files"));
        assert!(!wire.contains("<finish"));
    }

    #[test]
    fn previously_changed_files_reads_write_calls_from_history() {
        let call = |id: &str, name: &str, arguments: &str| Invocation {
            id: id.to_string(),
            name: name.to_string(),
            arguments: arguments.to_string(),
        };
        let messages = vec![Message::Assistant {
            content: String::new(),
            reasoning: String::new(),
            calls: vec![
                call("c1", "write_file", r#"{"path":"src/lib.rs","content":"x"}"#),
                call("c2", "edit_file", r#"{"path":"README.md"}"#),
                call("c3", "read_file", r#"{"path":"Cargo.toml"}"#),
                call("c4", "edit_file", r#"{"path":"src/lib.rs"}"#),
            ],
        }];

        assert_eq!(
            previously_changed_files(&messages),
            ["src/lib.rs", "README.md"]
        );
    }

    #[test]
    fn the_gate_replays_writes_and_checks_from_history() {
        let write = Invocation {
            id: "c1".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"path":"a.rs","content":"x"}"#.to_string(),
        };
        let written = Message::Assistant {
            content: String::new(),
            reasoning: String::new(),
            calls: vec![write],
        };
        let passed = Message::Tool {
            id: "c2".to_string(),
            content: "compiled\n[exit code 0]\n".to_string(),
        };

        let mut checked = gate_for_run(&[written.clone(), passed]);
        assert_eq!(checked.reject_finish(true), None);

        let mut unchecked = gate_for_run(&[written, Message::User("task".to_string())]);
        assert!(unchecked.reject_finish(true).is_some());
    }

    #[tokio::test]
    async fn reasoning_is_printed_on_its_own_line_when_shown() -> Result<()> {
        let deltas = || {
            futures_util::stream::iter([
                Ok(Delta::Thinking("plan".to_string())),
                Ok(Delta::Thinking(" more".to_string())),
                Ok(Delta::Content("Hi".to_string())),
                Ok(Delta::Thinking("again".to_string())),
                Ok(Delta::ToolCalls(vec![ToolCallDelta::default()])),
                Ok(Delta::Thinking("last".to_string())),
            ])
        };

        let native_step = || AgentEvent::StepStarted {
            step: 1,
            max_steps: Some(1),
            model: "m".to_string(),
            loop_kind: LoopKind::Native,
        };

        let mut shown = RecordingReporter::default();
        shown.report(native_step());
        let turn = collect_turn(deltas(), &mut shown, true).await?;
        assert!(
            shown
                .output
                .ends_with(" m\n💭 plan more\nHi💭 again\n💭 last\n")
        );
        assert_eq!(turn.content, "Hi");
        assert_eq!(turn.calls.len(), 1);

        let mut hidden = RecordingReporter::default();
        hidden.report(native_step());
        let turn = collect_turn(deltas(), &mut hidden, false).await?;
        assert!(hidden.output.ends_with(" m\nHi"));
        assert_eq!(turn.reasoning, "plan moreagainlast");

        Ok(())
    }

    #[tokio::test]
    async fn blank_reasoning_opens_no_reasoning_line() -> Result<()> {
        let deltas = futures_util::stream::iter([
            Ok(Delta::Thinking("\n".to_string())),
            Ok(Delta::Thinking("\n".to_string())),
            Ok(Delta::ToolCalls(vec![ToolCallDelta::default()])),
        ]);
        let mut reporter = RecordingReporter::default();

        let turn = collect_turn(deltas, &mut reporter, true).await?;

        assert_eq!(reporter.output, "");
        assert_eq!(turn.reasoning, "\n\n");
        assert_eq!(turn.calls.len(), 1);

        Ok(())
    }

    #[tokio::test]
    async fn a_tool_call_and_a_finish_complete_the_task() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-write");
        let write = json!({"path": "a.txt", "content": "hello"});
        let replies = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "write_file", &write)]),
            Reply::openai_stream(&[tool_call_delta(
                "c2",
                "finish",
                &json!({"summary": "wrote it"}),
            )]),
        ];

        let (output, result) = run_in(&root, "write a.txt", 3, replies).await?;

        result?;
        assert!(output.contains("🔧 write_file → a.txt"));
        assert!(output.contains("✅ wrote it"));
        assert_eq!(std::fs::read_to_string(root.join("a.txt"))?, "hello");

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// Run a native task in `root` that knows the files in `seen_files`,
    /// against a server that sends `replies`.
    async fn run_knowing(root: &Path, seen_files: &SeenFiles, replies: Vec<Reply>) -> Result<()> {
        let url = serve_replies(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(root, 3);
        let continuation = RunContinuation {
            seen_files: seen_files.clone(),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "change notes.md",
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await
    }

    #[tokio::test]
    async fn a_file_read_in_an_earlier_run_may_be_written_until_it_changes() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-seen");
        let notes = root.join("notes.md");
        std::fs::write(&notes, "old")?;
        let seen_files = SeenFiles::default();
        let read = json!({"path": "notes.md"});
        let write = json!({"path": "notes.md", "content": "new"});

        let reading = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "read_file", &read)]),
            Reply::openai_stream(&[text_delta("read it")]),
        ];
        run_knowing(&root, &seen_files, reading).await?;

        let writing = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "write_file", &write)]),
            Reply::openai_stream(&[text_delta("wrote it")]),
        ];
        run_knowing(&root, &seen_files, writing).await?;
        assert_eq!(std::fs::read_to_string(&notes)?, "new");

        std::fs::write(&notes, "changed in the user's editor")?;
        let overwriting = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "write_file", &write)]),
            Reply::openai_stream(&[text_delta("wrote it")]),
        ];
        run_knowing(&root, &seen_files, overwriting).await?;
        assert_eq!(
            std::fs::read_to_string(&notes)?,
            "changed in the user's editor"
        );

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn calls_without_an_id_get_unique_ids() {
        let calls = vec![read_call(""), read_call("server_id"), read_call("")];

        let ids: Vec<String> = identified_calls(calls, 3)
            .into_iter()
            .map(|call| call.id)
            .collect();

        assert_eq!(ids, vec!["call_3_0", "server_id", "call_3_2"]);
    }

    #[tokio::test]
    async fn a_call_without_an_id_and_its_result_share_one_id() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-ids");
        let replies = vec![
            Reply::openai_stream(&[text_delta(r#"{"name":"list_files","arguments":{}}"#)]),
            Reply::openai_stream(&[text_delta("nothing here")]),
        ];
        let url = serve_replies(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(&root, 3);
        let mut sink = RecordingSink::default();
        let continuation = RunContinuation {
            sink: Some(&mut sink),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "look around",
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        let last = sink.snapshots.last().context("a saved conversation")?;
        assert_eq!(last[2]["tool_calls"][0]["id"], "call_1_0");
        assert_eq!(last[3]["tool_call_id"], "call_1_0");

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_tool_call_written_as_text_is_executed() -> Result<()> {
        let replies = vec![
            Reply::openai_stream(&[text_delta(r#"{"name":"list_files","arguments":{}}"#)]),
            Reply::openai_stream(&[text_delta("nothing here")]),
        ];

        let (output, result) = run_with_replies("look around", 3, replies).await?;

        result?;
        assert!(output.contains("🔧 list_files → ."));
        assert!(output.contains("✅ nothing here"));

        Ok(())
    }

    #[tokio::test]
    async fn a_tool_call_with_missing_arguments_gets_rejection_feedback() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-bad-args");
        let config = test_config(&root, 3);
        let replies = vec![
            Reply::openai_stream(&[text_delta("<calls>edit_file(path=\"a.rs\");</calls>")]),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (requests, output) = requests_of_run(&config, "tigress_cub", "fix it", replies).await?;

        assert!(output.contains("Tool call rejected"));
        assert!(!output.contains("wrote a tool call as text"));
        assert!(requests[1].contains("Expected arguments for edit_file"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn empty_turns_are_nudged_twice_then_accepted() -> Result<()> {
        let replies = vec![
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[text_delta("  ")]),
            Reply::openai_stream(&[]),
        ];

        let (output, result) = run_with_replies("say hi", 5, replies).await?;

        result?;
        assert_eq!(output.matches("Empty model turn").count(), 2);
        assert!(output.contains("The model returned an empty reply."));

        Ok(())
    }

    #[tokio::test]
    async fn a_tool_call_resets_the_empty_turn_count() -> Result<()> {
        let list = tool_call_delta("c1", "list_files", &json!({}));
        let replies = vec![
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[list]),
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[text_delta("done")]),
        ];

        let (output, result) = run_with_replies("look around", 5, replies).await?;

        result?;
        assert_eq!(output.matches("Empty model turn").count(), 3);
        assert!(output.contains("✅ done"));

        Ok(())
    }

    #[tokio::test]
    async fn a_tool_call_written_as_text_resets_the_empty_turn_count() -> Result<()> {
        let list = text_delta(r#"{"name":"list_files","arguments":{}}"#);
        let replies = vec![
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[list]),
            Reply::openai_stream(&[]),
            Reply::openai_stream(&[text_delta("done")]),
        ];

        let (output, result) = run_with_replies("look around", 5, replies).await?;

        result?;
        assert_eq!(output.matches("Empty model turn").count(), 3);
        assert!(output.contains("✅ done"));

        Ok(())
    }

    #[tokio::test]
    async fn a_change_in_a_cargo_project_is_checked_before_finishing() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-check");
        std::fs::write(root.join("Cargo.toml"), "[package]")?;
        let write = json!({"path": "a.txt", "content": "hello"});
        let finish = tool_call_delta("c2", "finish", &json!({"summary": "done"}));
        let replies = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "write_file", &write)]),
            Reply::openai_stream(&[text_delta("all done")]),
            Reply::openai_stream(&[finish]),
        ];

        let (output, result) = run_in(&root, "change a.txt", 3, replies).await?;

        result?;
        assert_eq!(
            output
                .matches("Finish rejected: the task is not done.")
                .count(),
            2
        );
        assert!(output.contains("Reached max steps (3) without a final answer."));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_question_with_work_words_is_answered_at_once() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-question");
        std::fs::write(root.join("Cargo.toml"), "[package]")?;
        let code = "```rust\nfn main() {}\n```";
        let finish = tool_call_delta("c1", "finish", &json!({"summary": code}));
        let task = "show me how to write and add tests for a directory walker, just the code";

        let (output, result) =
            run_in(&root, task, 3, vec![Reply::openai_stream(&[finish])]).await?;

        result?;
        assert!(output.contains("✅ ```rust"));
        assert!(!output.contains("🔧"));
        assert!(!output.contains("Finish rejected"));

        let answered = vec![Reply::openai_stream(&[text_delta("Use walkdir.")])];
        let (output, result) = run_in(&root, task, 3, answered).await?;

        result?;
        assert!(output.contains("✅ Use walkdir."));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_reply_that_only_announces_work_is_asked_to_act() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-promise");
        let promise = text_delta("I will start by rewriting the chapter now.");
        let write = tool_call_delta(
            "c1",
            "write_file",
            &json!({"path": "chapter.md", "content": "# Chapter\n"}),
        );
        let finish = tool_call_delta("c2", "finish", &json!({"summary": "Wrote the chapter."}));
        let replies = vec![
            Reply::openai_stream(&[promise]),
            Reply::openai_stream(&[write]),
            Reply::openai_stream(&[finish]),
        ];

        let (output, result) = run_in(&root, "rewrite the chapter", 5, replies).await?;

        result?;
        assert!(output.contains("described its next step without doing it"));
        assert!(output.contains("✅ Wrote the chapter."));
        assert_eq!(
            std::fs::read_to_string(root.join("chapter.md"))?,
            "# Chapter\n"
        );

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_third_announcement_in_a_row_is_the_answer() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-promises");
        let replies = vec![
            Reply::openai_stream(&[text_delta("I'll begin now.")]),
            Reply::openai_stream(&[text_delta("Let me start.")]),
            Reply::openai_stream(&[text_delta("I will do it.")]),
        ];

        let (output, result) = run_in(&root, "rewrite the chapter", 5, replies).await?;

        result?;
        assert_eq!(output.matches("described its next step").count(), 2);
        assert!(output.contains("✅ I will do it."));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn ask_user_ends_the_run_after_one_model_call() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-ask");
        let ask = tool_call_delta("c1", "ask_user", &json!({"question": "Which file?"}));
        let url = serve_replies(vec![Reply::openai_stream(&[ask])]).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(&root, 5);
        let mut sink = RecordingSink::default();
        let continuation = RunContinuation {
            sink: Some(&mut sink),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "fix it",
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        let question = AgentEvent::AskUser {
            question: crate::agent::Question {
                text: "Which file?".to_string(),
                ..crate::agent::Question::default()
            },
        };
        assert_eq!(reporter.events.last(), Some(&question));
        assert!(reporter.output.contains("❓ Which file?"));
        assert!(!reporter.output.contains("step 2/5"));
        let last = sink.snapshots.last().context("a saved conversation")?;
        assert_eq!(last.len(), 4);
        assert_eq!(last[3]["content"], QUESTION_SHOWN);

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn an_unknown_tool_is_rejected_for_a_retry() -> Result<()> {
        let replies = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "rm_rf", &json!({}))]),
            Reply::openai_stream(&[text_delta("ok")]),
        ];

        let (output, result) = run_with_replies("clean up", 3, replies).await?;

        result?;
        assert!(output.contains("Tool call rejected: unknown tool: rm_rf"));
        assert!(output.contains("✅ ok"));

        Ok(())
    }

    /// `count` replies that each call `list_files` on the workspace root.
    fn identical_list_calls(count: usize) -> Vec<Reply> {
        (0..count)
            .map(|index| {
                let id = format!("c{index}");
                Reply::openai_stream(&[tool_call_delta(&id, "list_files", &json!({}))])
            })
            .collect()
    }

    #[tokio::test]
    async fn the_fifth_identical_call_stops_the_run() -> Result<()> {
        let replies = identical_list_calls(5);

        let (output, result) = run_with_replies("look around", 10, replies).await?;

        let error = result.err().map(|error| error.to_string());
        assert_eq!(
            error.as_deref(),
            Some("stopped: the model repeated the same tool call 5 times")
        );
        assert!(output.contains("step 5/10"));
        assert!(!output.contains("step 6/10"));

        Ok(())
    }

    #[tokio::test]
    async fn the_third_identical_call_tells_the_model_to_change_approach() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-repeat");
        let mut replies = identical_list_calls(3);
        let finish = tool_call_delta("done", "finish", &json!({"summary": "looked"}));
        replies.push(Reply::openai_stream(&[finish]));
        let url = serve_replies(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(&root, 10);
        let mut sink = RecordingSink::default();
        let continuation = RunContinuation {
            sink: Some(&mut sink),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "look around",
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        let last = sink.snapshots.last().context("a saved conversation")?;
        let tool_results: Vec<&str> = last
            .iter()
            .filter(|message| message["role"] == "tool")
            .filter_map(|message| message["content"].as_str())
            .collect();
        assert!(!tool_results[1].contains("same result"));
        assert!(tool_results[2].contains("same result 3 times in a row"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn another_bad_request_is_not_asked_again() -> Result<()> {
        let replies = vec![
            Reply::bad_request(&json!({"error": {"message": "context too long"}})),
            Reply::openai_stream(&[text_delta("Done.")]),
        ];

        let (output, result) = run_with_replies("say hi", 3, replies).await?;

        assert!(format!("{result:?}").contains("context too long"));
        assert!(!output.contains("Done."));
        Ok(())
    }

    #[tokio::test]
    async fn a_failed_model_call_names_the_step() -> Result<()> {
        let replies = vec![Reply::server_error("no model")];

        let (_output, result) = run_with_replies("say hi", 3, replies).await?;

        assert!(format!("{result:?}").contains("model call failed at step 1"));

        Ok(())
    }

    #[tokio::test]
    async fn a_missing_workspace_is_an_error() -> Result<()> {
        let missing = PathBuf::from("/definitely/not/a/workspace");

        let (_output, result) = run_in(&missing, "say hi", 1, Vec::new()).await?;

        assert!(result.is_err());

        Ok(())
    }

    #[tokio::test]
    async fn a_resumed_run_continues_the_stored_conversation() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-resume");
        let url = serve_replies(vec![Reply::openai_stream(&[text_delta("switched")])]).await?;
        let client = OllamaClient::openai(&url, None, false)?;
        let config = test_config(&root, 2);
        let prior = vec![
            json!({"role": "system", "content": "rules"}),
            json!({"role": "user", "content": "explain the parser"}),
            json!({"role": "assistant", "content": "it parses"}),
        ];
        let mut sink = RecordingSink::default();
        let continuation = RunContinuation {
            messages: Some(prior),
            sink: Some(&mut sink),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "use the other docs API",
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        // The prior three messages, the correction, and the answer.
        assert_eq!(sink.snapshots.len(), 2);
        let last = sink.snapshots.last().cloned().unwrap_or_default();
        assert_eq!(last.len(), 5);
        assert_eq!(last[4], json!({"role": "assistant", "content": "switched"}));
        assert!(!reporter.output.contains("web_search"));
        assert!(reporter.output.contains("✅ switched"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_new_run_gets_the_earlier_turns_in_its_first_message() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-earlier");
        let url = serve_replies(vec![Reply::openai_stream(&[text_delta("done")])]).await?;
        let client = OllamaClient::openai(&url, None, false)?;
        let config = test_config(&root, 2);
        let earlier = vec![
            ChatMessage {
                role: crate::ollama::Role::User,
                content: "rename the parser".to_string(),
            },
            ChatMessage {
                role: crate::ollama::Role::Assistant,
                content: "Renamed it to reader.".to_string(),
            },
        ];
        let mut sink = RecordingSink::default();
        let continuation = RunContinuation {
            earlier,
            sink: Some(&mut sink),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "m",
            "print our conversation so far",
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        let first = sink.snapshots.first().cloned().unwrap_or_default();
        let task = first[1]["content"].as_str().unwrap_or_default();
        assert!(task.contains("Earlier in this conversation:"));
        assert!(task.contains("User: rename the parser\nAssistant: Renamed it to reader."));
        assert!(task.ends_with("Task:\nprint our conversation so far"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// An assistant turn that calls `read_file` with call id `id`.
    fn read_turn(id: &str) -> Message {
        Message::Assistant {
            content: String::new(),
            reasoning: String::new(),
            calls: vec![Invocation {
                id: id.to_string(),
                name: "read_file".to_string(),
                arguments: "{}".to_string(),
            }],
        }
    }

    #[test]
    fn large_tool_results_are_cut_to_fit_the_context_window() {
        let mut messages = vec![
            Message::System("rules".to_string()),
            Message::User("task".to_string()),
        ];

        for index in 0..19 {
            let id = format!("c{index}");
            messages.push(read_turn(&id));
            messages.push(Message::Tool {
                id,
                content: "x".repeat(20_000),
            });
        }

        let budget = prompt_budget(8_192);
        fit_to_budget(&mut messages, budget);

        let body = request_body("m", &messages, 8_192, true);
        let prompt_chars = total_chars(&messages);
        let prompt_tokens = (prompt_chars as f64 / CHARS_PER_TOKEN).ceil() as u64;
        let max_tokens = body["max_tokens"].as_u64().unwrap_or(u64::MAX);
        assert!(prompt_tokens + max_tokens <= 8_192);

        // The newest turn is kept, with its call and its result.
        assert!(matches!(messages[2], Message::Assistant { .. }));
        assert!(messages.last().is_some_and(Message::is_tool_result));
    }

    #[test]
    fn a_turn_too_large_alone_keeps_its_call_and_a_shortened_result() {
        let mut messages = vec![
            Message::System("rules".to_string()),
            Message::User("task".to_string()),
            read_turn("c1"),
            Message::Tool {
                id: "c1".to_string(),
                content: "y".repeat(100_000),
            },
        ];

        fit_to_budget(&mut messages, 4_000);

        assert_eq!(messages.len(), 4);
        assert!(total_chars(&messages) < 4_000 + 100);
    }

    #[test]
    fn messages_within_the_budget_stay_as_they_are() {
        let mut messages = vec![
            Message::System("rules".to_string()),
            Message::User("task".to_string()),
        ];

        fit_to_budget(&mut messages, 1_000);

        assert_eq!(messages.len(), 2);
    }

    /// Runs `task` in `root` with a limit of `max_steps` against a mock server
    /// that streams `replies`. Returns both sinks and the run's result.
    async fn run_with_transcript(
        root: &Path,
        task: &str,
        max_steps: usize,
        replies: Vec<Reply>,
    ) -> Result<(RecordingSink, RecordingSink, Result<()>)> {
        let url = serve_replies(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(root, max_steps);
        let mut sink = RecordingSink::default();
        let mut transcript = RecordingSink::default();
        let continuation = RunContinuation {
            sink: Some(&mut sink),
            transcript: Some(&mut transcript),
            ..RunContinuation::default()
        };
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        let result = run_native_agent(
            &config,
            &client,
            "m",
            task,
            Some(continuation),
            &mut reporter,
            &mut confirmer,
        )
        .await;

        Ok((sink, transcript, result))
    }

    /// The roles of `messages`, in order.
    fn roles(messages: &[Value]) -> Vec<&str> {
        messages
            .iter()
            .map(|message| message["role"].as_str().unwrap_or("none"))
            .collect()
    }

    #[tokio::test]
    async fn the_transcript_keeps_what_the_context_budget_trims() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-transcript");
        std::fs::write(root.join("big.txt"), "x".repeat(7_000))?;
        let read = json!({"path": "big.txt"});
        let mut replies: Vec<Reply> = (0..4)
            .map(|index| {
                Reply::openai_stream(&[tool_call_delta(&format!("c{index}"), "read_file", &read)])
            })
            .collect();
        replies.push(Reply::openai_stream(&[text_delta("big.txt is all x")]));

        let (sink, transcript, result) =
            run_with_transcript(&root, "read big.txt", 6, replies).await?;

        result?;
        let saved = transcript.snapshots.concat();
        let resumable = sink.snapshots.last().context("a saved conversation")?;
        let expected = vec![
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
        ];
        assert_eq!(transcript.snapshots.len(), 1);
        assert_eq!(roles(&saved), expected);
        assert!(
            saved[3]["content"]
                .as_str()
                .is_some_and(|text| text.len() >= 7_000)
        );
        assert!(roles(resumable).len() < saved.len());

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn the_transcript_is_saved_when_a_model_call_fails() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-transcript-error");
        let replies = vec![
            Reply::openai_stream(&[tool_call_delta("c1", "list_files", &json!({}))]),
            Reply::server_error("model crashed"),
        ];

        let (_sink, transcript, result) =
            run_with_transcript(&root, "look around", 5, replies).await?;

        assert!(result.is_err());
        let saved = transcript.snapshots.concat();
        assert_eq!(roles(&saved), vec!["system", "user", "assistant", "tool"]);
        assert_eq!(saved[2]["tool_calls"][0]["function"]["name"], "list_files");
        assert_eq!(saved[3]["tool_call_id"], "c1");

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn every_model_gets_the_ll1_protocol_without_openai_tools() {
        let messages = vec![
            Message::System(system_prompt()),
            Message::User("task".to_string()),
        ];
        let body = request_body("m", &messages, 8_192, true);

        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
        let system = body["messages"][0]["content"].as_str().unwrap_or_default();
        assert!(system.starts_with("Tool-call protocol (LL(1) grammar)"));
        assert!(system.contains("<calls> name(param=\"value\"); </calls>"));
    }

    #[test]
    fn rejection_feedback_names_sent_keys_expected_args_and_write_file_hint() {
        let call = Invocation {
            id: "c1".to_string(),
            name: "edit_file".to_string(),
            arguments: r#"{"path":"index.html","content":"<html/>"}"#.to_string(),
        };
        let error = anyhow::anyhow!("edit_file requires 'old_string'");

        let message = rejection_feedback(&call, &error);

        assert!(message.contains("edit_file requires 'old_string'"));
        assert!(message.contains("You sent keys: content, path."));
        assert!(
            message.contains("Expected arguments for edit_file: file_path, old_string, new_string")
        );
        assert!(message.contains("call write_file instead of edit_file"));
    }

    #[tokio::test]
    async fn repeated_rejected_calls_trip_the_repeat_guard() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-native-reject-repeat");
        let bad_call = tool_call_delta("c1", "edit_file", &json!({"path": "a.py", "content": "x"}));
        let replies = vec![
            Reply::openai_stream(std::slice::from_ref(&bad_call)),
            Reply::openai_stream(std::slice::from_ref(&bad_call)),
            Reply::openai_stream(std::slice::from_ref(&bad_call)),
            Reply::openai_stream(std::slice::from_ref(&bad_call)),
            Reply::openai_stream(std::slice::from_ref(&bad_call)),
        ];

        let (_sink, _transcript, result) =
            run_with_transcript(&root, "fix a.py", 10, replies).await?;

        let err = result
            .err()
            .context("5 identical rejected calls must stop")?;
        assert!(format!("{err:#}").contains("repeated the same tool call 5 times"));

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_file_missing_path_hint_suggests_path_first_or_run_command() {
        let call = Invocation {
            id: "c1".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"content":"<html></html>"}"#.to_string(),
        };
        let error = anyhow::anyhow!("write_file requires 'path'");

        let message = rejection_feedback(&call, &error);

        assert!(message.contains("You sent keys: content."));
        assert!(message.contains("Put 'path' first before 'text'"));
        assert!(message.contains("run_command"));
    }

    #[test]
    fn streaming_tool_calls_emit_progress_and_catch_runaway_loops() {
        struct EventLog(Vec<AgentEvent>);
        impl Reporter for EventLog {
            fn report(&mut self, event: AgentEvent) {
                self.0.push(event);
            }
        }

        let mut printer = TurnPrinter::new(true);
        let mut log = EventLog(Vec::new());
        printer.take(
            Delta::ToolCalls(vec![ToolCallDelta {
                index: 0,
                id: Some("c1".to_string()),
                name: Some("write_file".to_string()),
                arguments: r#"{"path":"a.py","content":""#.to_string(),
            }]),
            &mut log,
        );

        assert!(log.0.iter().any(|event| matches!(
            event,
            AgentEvent::ToolCallProgress { name, bytes, delta_chars }
                if name == "write_file" && *bytes > 0 && *delta_chars > 0
        )));
        assert!(!printer.turn.is_runaway);

        printer.take(
            Delta::ToolCalls(vec![ToolCallDelta {
                index: 0,
                id: None,
                name: None,
                arguments: "repeat_loop_".repeat(50),
            }]),
            &mut log,
        );
        assert!(printer.turn.is_runaway);
    }

    #[test]
    fn tigress_cub_request_omits_openai_tools_and_folds_results_into_xml() {
        let messages = vec![
            Message::System(CALLS_SYSTEM_PROMPT.to_string()),
            Message::User("list files".to_string()),
            Message::Assistant {
                content: "<calls>\nlist_files();\n</calls>".to_string(),
                reasoning: "Check workspace.".to_string(),
                calls: vec![Invocation {
                    id: "call_1_0".to_string(),
                    name: "list_files".to_string(),
                    arguments: "{}".to_string(),
                }],
            },
            Message::Tool {
                id: "call_1_0".to_string(),
                content: "src/main.rs".to_string(),
            },
        ];

        let body = request_body("tigress_cub", &messages, 8_192, true);

        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
        let wire = body["messages"].as_array().expect("messages array");
        assert_eq!(wire.len(), 4);
        assert!(wire[2].get("tool_calls").is_none());
        assert_eq!(wire[2]["reasoning_content"], json!("Check workspace."));
        assert_eq!(wire[3]["role"], json!("user"));
        assert_eq!(
            wire[3]["content"],
            json!("<results>\nlist_files: src/main.rs\n</results>")
        );
    }

    #[tokio::test]
    async fn tigress_cub_runs_end_to_end_with_calls_grammar() -> Result<()> {
        let root = crate::test_support::unique_temp_dir("openbatrangs-calls-e2e");
        std::fs::write(root.join("hello.rs"), "fn main() {}\n")?;
        let replies = vec![
            Reply::openai_stream(&[text_delta("<calls>\nlist_files();\n</calls>")]),
            Reply::openai_stream(&[text_delta(
                "<calls>\nfinish(summary=\"Found hello.rs\");\n</calls>",
            )]),
        ];
        let (url, recorded) = serve_and_record(replies).await?;
        let client = OllamaClient::openai(&url, None, true)?;
        let config = test_config(&root, 4);
        let mut reporter = RecordingReporter::default();
        let mut confirmer = FixedConfirmer::new(true);

        run_native_agent(
            &config,
            &client,
            "tigress_cub",
            "check files",
            None,
            &mut reporter,
            &mut confirmer,
        )
        .await?;

        assert!(reporter.output.contains("Found hello.rs"));
        assert!(!reporter.output.contains("<calls>"));
        assert!(!reporter.output.contains("list_files();"));
        assert!(
            !reporter
                .output
                .contains("The model wrote its tool call as text")
        );
        let requests = recorded.await??;
        assert_eq!(requests.len(), 2);
        let first: Value = serde_json::from_str(&requests[0])?;
        assert!(first.get("tools").is_none());
        assert!(first.get("tool_choice").is_none());
        assert!(
            first["messages"][0]["content"]
                .as_str()
                .is_some_and(|s| s.contains("<calls> name(param=\"value\"); </calls>"))
        );
        let second: Value = serde_json::from_str(&requests[1])?;
        assert!(
            second["messages"]
                .as_array()
                .is_some_and(|msgs| msgs.iter().any(|m| {
                    m["role"] == json!("user")
                        && m["content"].as_str().is_some_and(|c| {
                            c.contains("<results>\nlist_files:") && c.contains("hello.rs")
                        })
                }))
        );

        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn calls_grammar_printer_hides_split_calls_tag_and_flushes_literal_angle_bracket() {
        let mut reporter = RecordingReporter::default();
        let mut printer = TurnPrinter::new(true);

        printer.take(Delta::Content("<cal".to_string()), &mut reporter);
        printer.take(
            Delta::Content("ls>\nlist_files();\n</calls>".to_string()),
            &mut reporter,
        );
        let turn = printer.finish(&mut reporter);

        assert_eq!(turn.content, "<calls>\nlist_files();\n</calls>");
        assert!(reporter.output.is_empty());

        let mut plain_reporter = RecordingReporter::default();
        let mut plain_printer = TurnPrinter::new(true);

        plain_printer.take(Delta::Content("x <cal".to_string()), &mut plain_reporter);
        let plain_turn = plain_printer.finish(&mut plain_reporter);

        assert_eq!(plain_turn.content, "x <cal");
        assert!(plain_reporter.output.ends_with("x <cal"));
    }
}
