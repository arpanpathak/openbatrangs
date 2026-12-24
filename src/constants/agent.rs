//! Agent loop tuning constants and the agent system prompt.

/// Minimum context window used for agent requests.
pub const MIN_CONTEXT_TOKENS: u64 = 4_096;

/// Depth of the initial workspace listing injected into the first agent turn.
///
/// Kept shallow so starting a task never recursively scans the whole repo;
/// the model can call `list_files` on specific directories when needed.
pub const INITIAL_LIST_DEPTH: usize = 1;

/// Default number of characters read by the `read_file` tool: as many as
/// one tool result may hold, so a file of a few hundred lines is read whole.
pub const DEFAULT_READ_CHARS: usize = 20_000;

/// Default maximum results for the `grep_files` tool.
pub const DEFAULT_GREP_MAX_RESULTS: usize = 200;

/// Timeout for shell commands launched by the agent, in seconds.
pub const COMMAND_TIMEOUT_SECONDS: u64 = 120;

/// Number of the most recent messages kept verbatim before older tool
/// exchanges are rolled into the compacted context note.
pub const KEEP_RECENT_MESSAGES: usize = 4;

/// Maximum characters retained for one message in the recent verbatim window.
pub const MAX_RECENT_MESSAGE_CHARS: usize = 6_000;

/// Maximum characters in the automatically compacted older-context note.
pub const COMPACT_NOTE_MAX_CHARS: usize = 3_000;

/// Conservative characters-per-token fallback used for prompt budgeting when
/// the server does not expose a `/tokenize` endpoint. Code, JSON, HTML, and
/// SVG tokenize near 1.7–2.2 chars/token on Gemma/Tigress tokenizers, so 2.0
/// avoids overrunning the model's context window.
pub const CHARS_PER_TOKEN: f64 = 2.0;

/// Minimum output tokens reserved for a model response.
pub const MIN_OUTPUT_TOKENS: u64 = 1_024;

/// Upper cap for `num_predict` and `max_tokens`; the server also stops at
/// the context window. A thinking model writing a whole file needs room for
/// its reasoning and the file in one reply: a 60 KB chapter is about 15,000
/// tokens before any thinking.
pub const MAX_OUTPUT_TOKENS: u64 = 32_768;

/// Share of the prompt budget, in percent, that the earlier turns of the
/// conversation may use in a new task's first message.
pub const EARLIER_TURNS_BUDGET_PERCENT: usize = 25;

/// Heading of the earlier turns in a new task's first message.
pub const EARLIER_TURNS_HEADING: &str = "Earlier in this conversation:";

/// Fewest characters a tool result is shortened to when the prompt is over
/// its budget.
pub const MIN_TOOL_RESULT_CHARS: usize = 512;

/// Prefix of the user messages that carry a tool's output in the JSON loop.
pub const TOOL_RESULT_PREFIX: &str = "Tool result:";

/// Feedback injected when the model produced an empty turn in the native loop.
pub const EMPTY_TURN_NUDGE: &str = "Your previous turn produced no answer or tool call. \
     Continue the task now: call the necessary tools to inspect or change files; \
     do not repeat your plan or ask the user to do the work.";

/// Feedback injected when the server cut the model's reply off at the output
/// limit; the cut-off tool call is not run.
pub const CUT_REPLY_NOTE: &str = "Your previous reply reached the output limit and was cut off, \
     so its tool call was not run and nothing was written. Write a long file in parts of at \
     most about 200 lines: call write_file with the first part, then append_file with each \
     next part, one call per reply. Do not repeat parts already written.";

/// Feedback injected when the model's reply holds a tool call that cannot be
/// read.
pub const BROKEN_CALL_NOTE: &str = "Your previous reply wrote a tool call as text, and it could \
     not be read, so nothing ran. Respond with one valid `<calls>` block like:\n\
     <calls>\n\
     read_file(path=\"src/main.rs\");\n\
     </calls>\n\
     End every call with `;`, use `\"\"\"...\"\"\"` for multi-line values or strings containing \
     quotes, and write nothing after `</calls>`.";

/// Feedback injected when the model's reply says what it will do next but
/// calls no tool, so the plan is not mistaken for the final answer.
pub const PROMISE_NOTE: &str = "Your previous reply said what you will do but called no tool, \
     so nothing ran. Do it now with a tool call. If the task is already done, call finish \
     with a summary.";

/// Phrases, in lowercase, with which a reply announces work it has not done
/// yet, such as "I will start by rewriting the file now."
pub const PROMISE_PHRASES: [&str; 6] = [
    "i will ",
    "i'll ",
    "let me ",
    "i am going to ",
    "i'm going to ",
    "i am now going to ",
];

/// Feedback injected when the model's reply fell into repeating one short
/// piece of text and was stopped.
pub const RUNAWAY_NOTE: &str = "Your previous reply kept repeating the same text, so it was \
     stopped and dropped. Continue the task with one tool call, and do not repeat text.";

/// Small safety margin left unused so prompt + output fit inside `num_ctx`.
pub const CONTEXT_RESERVE_TOKENS: u64 = 128;

/// System prompt for the JSON tool loop.
pub const SYSTEM_PROMPT: &str = r#"You are a coding agent for the current workspace.

Respond with exactly one JSON object:

1. Tool call:
{"tool": {"name": "tool_name", "arguments": {...}}}

2. Answer:
{"answer": "the complete answer"}

Tools:
- list_files(path)
- read_file(path, offset=1, limit, max_chars=20000) — whole lines from line offset; a long file is read in parts, and the result says the offset to read on from
- grep_files(pattern, path, max_results=200)
- web_search(query) — search the web for documentation and return source URLs and snippets; search once or twice, then read the best result
- web_read(url) — read a public web page, such as documentation found by web_search
- write_file(path, content)
- append_file(path, content) — add text to the end of a file; write a long file in parts with write_file, then append_file
- run_command(command)
- ask_user(question, options, multiple) — ask the user one short question when the request is unclear and the workspace cannot settle it; list known choices in options (multiple: true to allow several); the user's reply arrives as the next message
- finish(summary)

Behavior:
- Decide first whether the request needs this workspace. A general question, an explanation, or a request for example code does not: answer at once with {"answer": ...}, put any code in the answer, and call no tool.
- When the request is about this project, use the tools: read the relevant files before editing them.
- Write complete, working files. No stubs or placeholders unless explicitly requested.
- After changing files in a project with a build or test setup, run a check command; the change is done when it exits with code 0.
- When you are not sure about an API, a library or crate version, a command-line flag, a configuration key or an error message, call web_search and read the best result with web_read before you write code; do not write it from memory. Prefer official documentation and cite the URLs in your answer.
- Use paths relative to the workspace. Do not read build, cache, data, or generated directories."#;

/// System prompt for the LL(1) `<calls>` tool grammar.
///
/// Every OpenAI-compatible provider gets this concise prompt without OpenAI
/// `tools` JSON schemas, so the server does not inject a competing template.
pub const CALLS_SYSTEM_PROMPT: &str = r#"You are a Staff Engineer working in the user's workspace. Think concisely, then emit one `<calls>` block per turn to call tools.

Format:
<calls>
list_files(path=".");
read_file(path="Cargo.toml");
</calls>
Every tool call must use `name(param="value");` inside `<calls>...</calls>`. Use `"""..."""` for multi-line verbatim strings or strings containing quotes. Write nothing after `</calls>`.

Tools:
list_files(path?) - List files and directories under path.
read_file(path, offset?, limit?) - Read lines of a file.
grep_files(pattern, path?, max_results?) - Regex-search files under one directory path.
web_search(query) - Search the web with a short query (3-6 keywords; run separate searches for distinct topics).
web_read(url) - Read a web page.
write_file(path, content) - Create a new file.
append_file(path, content) - Append to a file.
edit_file(path, old_string, new_string, replace_all?) - Deterministic exact-match edit.
run_command(command) - Run a shell command.
ask_user(question, options?, multiple?) - Ask the user a concise question.
finish(summary) - End the task with the final summary.

Rules:
- Only edit files or run build/test commands when the user asks you to make changes. For analysis, research, or explanation requests, inspect with read-only tools and answer via `finish` without modifying files.
- Use paths relative to the workspace root. Read files before changing them.
- Edit existing files with `edit_file`; use `write_file` for new files.
- After editing code in a project with a build or test setup, run the check with `run_command` and verify exit code 0 before finishing.
- Always deliver the final answer inside `finish(summary="""...""")` using standard Markdown (pipe tables, fenced code blocks; never `<svg>`, raw HTML, or ASCII-art box tables)."#;

/// Number of identical tool calls in a row, each with the same result, after
/// which the model is told to read the file again or change its approach.
pub const REPEATED_CALL_WARNING: usize = 3;

/// Number of identical tool calls in a row, each with the same result, that
/// stops the run.
pub const REPEATED_CALL_LIMIT: usize = 5;
