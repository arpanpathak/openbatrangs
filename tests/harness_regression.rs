//! End-to-end black-box regression suite for the `openbatrangs` harness.
//!
//! Spawns the compiled `openbatrangs` binary against a local programmable
//! OpenAI-compatible mock server supporting `/v1/models`, optional `/tokenize`,
//! arbitrary SSE chunk fragmentation, and `"cut": "repeat"` events. Every test
//! asserts external invariants rather than internal helper implementation.

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

/// One scripted SSE reply from the mock OpenAI server.
#[derive(Clone)]
struct ScriptedReply {
    /// Assistant content text streamed in `chunk_size`-byte UTF-8 slices.
    content: String,
    /// Optional reasoning text streamed before `content`.
    reasoning: String,
    /// Number of bytes per streamed `delta.content` SSE chunk.
    chunk_size: usize,
    /// Optional stop mode: `None` -> `"stop"`, `Some("length")` -> cut,
    /// `Some("repeat")` -> Thor repeat cut (`"finish_reason":"length","cut":"repeat"`).
    cut: Option<&'static str>,
}

impl ScriptedReply {
    /// Normal reply streamed in 17-byte chunks ending with `finish_reason: "stop"`.
    fn text(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            reasoning: String::new(),
            chunk_size: 17,
            cut: None,
        }
    }

    /// Override the SSE chunk size (in characters) to stress split-tag parsing.
    fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size.max(1);
        self
    }

    /// End the reply with a `"cut": "repeat"` event.
    fn with_repeat_cut(mut self) -> Self {
        self.cut = Some("repeat");
        self
    }
}

/// Optional `/tokenize` endpoint behavior for the mock server.
#[derive(Clone, Copy)]
enum TokenizeMode {
    /// Return `404 Not Found`, simulating servers without `/tokenize`.
    Unsupported,
    /// Return `ceil(total_chars * num / den)` tokens, simulating dense
    /// code/HTML tokenization (e.g. `10 / 17` ≈ 1.7 chars/token).
    CharsPerToken {
        /// Numerator for token count calculation.
        num: u64,
        /// Denominator for token count calculation.
        den: u64,
    },
}

/// Shared state captured by the mock OpenAI server.
struct MockServerState {
    /// Model context window reported by `GET /v1/models`.
    max_model_len: u64,
    /// Scripted replies served to `POST /v1/chat/completions` in order.
    replies: Vec<ScriptedReply>,
    /// Index of the next reply to serve.
    next_reply: AtomicUsize,
    /// How `POST /tokenize` responds.
    tokenize: TokenizeMode,
    /// Number of `POST /tokenize` requests received.
    tokenize_hits: AtomicUsize,
    /// Recorded JSON request bodies sent to `POST /v1/chat/completions`.
    chat_requests: Mutex<Vec<Value>>,
}

/// Running local mock OpenAI server.
struct MockOpenAiServer {
    /// Base URL ending in `/v1`.
    base_url: String,
    /// Shared captured state.
    state: Arc<MockServerState>,
}

impl MockOpenAiServer {
    /// Start a local mock OpenAI server on an ephemeral port.
    fn start(
        max_model_len: u64,
        tokenize: TokenizeMode,
        replies: Vec<ScriptedReply>,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let base_url = format!("http://{}/v1", listener.local_addr()?);
        let state = Arc::new(MockServerState {
            max_model_len,
            replies,
            next_reply: AtomicUsize::new(0),
            tokenize,
            tokenize_hits: AtomicUsize::new(0),
            chat_requests: Mutex::new(Vec::new()),
        });

        let thread_state = Arc::clone(&state);
        thread::spawn(move || {
            for stream in listener.incoming().map_while(Result::ok) {
                let s = Arc::clone(&thread_state);
                thread::spawn(move || handle_connection(stream, &s));
            }
        });

        Ok(Self { base_url, state })
    }

    /// Snapshot of every chat completion request JSON sent to the server.
    fn chat_requests(&self) -> Vec<Value> {
        self.state
            .chat_requests
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Count of `POST /tokenize` requests received.
    fn tokenize_hits(&self) -> usize {
        self.state.tokenize_hits.load(Ordering::SeqCst)
    }
}

/// Handle one HTTP/1.1 connection.
fn handle_connection(stream: TcpStream, state: &MockServerState) {
    let mut reader = BufReader::new(stream);
    let mut head = String::new();
    while let Ok(read) = reader.read_line(&mut head) {
        if read <= 2 {
            break;
        }
    }

    let request_line = head.lines().next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let path = parts.next().unwrap_or_default();
    let content_length = parse_content_length(&head);
    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    let mut socket = reader.into_inner();
    match (method, path) {
        ("GET", "/v1/models") => {
            let payload = json!({
                "object": "list",
                "data": [{
                    "id": "tigress_cub",
                    "object": "model",
                    "max_model_len": state.max_model_len,
                }],
            });
            write_json(&mut socket, "200 OK", &payload);
        }
        ("POST", "/tokenize") => handle_tokenize(&mut socket, &body, state),
        ("POST", "/v1/chat/completions") => handle_chat(&mut socket, &body, state),
        _ => write_text(&mut socket, "404 Not Found", "not found"),
    }
    socket.shutdown(Shutdown::Write).ok();
}

/// Handle `POST /tokenize` according to `state.tokenize`.
fn handle_tokenize(socket: &mut TcpStream, body: &[u8], state: &MockServerState) {
    state.tokenize_hits.fetch_add(1, Ordering::SeqCst);

    match state.tokenize {
        TokenizeMode::Unsupported => write_text(socket, "404 Not Found", "not found"),
        TokenizeMode::CharsPerToken { num, den } => {
            let parsed: Value = serde_json::from_slice(body).unwrap_or_default();
            let total_chars = count_message_chars(&parsed);
            let tokens = (total_chars as u64 * num).div_ceil(den);
            let payload = json!({
                "count": tokens,
                "max_model_len": state.max_model_len,
            });
            write_json(socket, "200 OK", &payload);
        }
    }
}

/// Handle `POST /v1/chat/completions` by recording the request and streaming SSE.
fn handle_chat(socket: &mut TcpStream, body: &[u8], state: &MockServerState) {
    let parsed: Value = serde_json::from_slice(body).unwrap_or_default();
    if let Ok(mut guard) = state.chat_requests.lock() {
        guard.push(parsed);
    }

    let index = state.next_reply.fetch_add(1, Ordering::SeqCst);
    let reply = state
        .replies
        .get(index)
        .or_else(|| state.replies.last())
        .cloned()
        .unwrap_or_else(|| ScriptedReply::text(""));

    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if socket.write_all(headers.as_bytes()).is_err() {
        return;
    }

    if !reply.reasoning.is_empty() {
        for chunk in split_utf8_chunks(&reply.reasoning, reply.chunk_size) {
            let event = format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"reasoning_content":chunk},"finish_reason":null}]})
            );
            if socket.write_all(event.as_bytes()).is_err() {
                return;
            }
        }
    }

    for chunk in split_utf8_chunks(&reply.content, reply.chunk_size) {
        let event = format!(
            "data: {}\n\n",
            json!({"choices":[{"index":0,"delta":{"content":chunk},"finish_reason":null}]})
        );
        if socket.write_all(event.as_bytes()).is_err() {
            return;
        }
    }

    let closing = match reply.cut {
        Some("repeat") => json!({
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            "cut": "repeat",
        }),
        Some("length") => json!({
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }),
        _ => json!({
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }),
    };
    let tail = format!("data: {closing}\n\ndata: [DONE]\n\n");
    socket.write_all(tail.as_bytes()).ok();
}

/// Split `text` into valid UTF-8 chunks of at most `chunk_chars` characters.
fn split_utf8_chunks(text: &str, chunk_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(chunk_chars.max(1))
        .map(|slice| slice.iter().collect())
        .collect()
}

/// Count characters across `messages[*].content` and `reasoning_content`.
fn count_message_chars(payload: &Value) -> usize {
    payload
        .get("messages")
        .and_then(Value::as_array)
        .map(|msgs| {
            msgs.iter()
                .map(|m| {
                    let c = m.get("content").and_then(Value::as_str).map_or(0, str::len);
                    let r = m
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .map_or(0, str::len);
                    c + r
                })
                .sum()
        })
        .unwrap_or(0)
}

/// Parse `Content-Length` from raw HTTP headers.
fn parse_content_length(head: &str) -> usize {
    head.lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0)
}

/// Write a JSON HTTP/1.1 response.
fn write_json(socket: &mut TcpStream, status: &str, body: &Value) {
    let text = body.to_string();
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
    socket.write_all(response.as_bytes()).ok();
}

/// Write a plain-text HTTP/1.1 response.
fn write_text(socket: &mut TcpStream, status: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    socket.write_all(response.as_bytes()).ok();
}

/// Result of running the real compiled `openbatrangs` binary.
struct BinaryRun {
    /// Exit status code.
    success: bool,
    /// Captured stdout.
    stdout: String,
    /// Captured stderr.
    stderr: String,
    /// Parsed JSON transcript written via `--transcript-out`.
    transcript: Value,
}

/// Create a unique temporary workspace directory.
fn temp_workspace(label: &str) -> Result<PathBuf> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "openbatrangs-reg-{label}-{}-{id}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Run the compiled `openbatrangs` binary against `server` in `cwd`.
fn run_binary(
    server: &MockOpenAiServer,
    cwd: &Path,
    max_steps: usize,
    task: &str,
) -> Result<BinaryRun> {
    let transcript_path = cwd.join(".test-transcript.json");
    let output = Command::new(env!("CARGO_BIN_EXE_openbatrangs"))
        .args([
            "--no-update-check",
            "--openai-url",
            &server.base_url,
            "--model",
            "tigress_cub",
            "--cwd",
        ])
        .arg(cwd)
        .args(["--max-steps", &max_steps.to_string(), "--transcript-out"])
        .arg(&transcript_path)
        .arg(task)
        .output()
        .context("failed to execute openbatrangs binary")?;

    let transcript = fs::read_to_string(&transcript_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or(Value::Null);

    Ok(BinaryRun {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        transcript,
    })
}

// ============================================================================
// Layer 1: Protocol & Parser Contracts
// ============================================================================

#[test]
fn hallucinated_xml_wrapper_read_file_cont_executes_and_canonicalizes_history() -> Result<()> {
    let ws = temp_workspace("read-file-cont")?;
    fs::write(ws.join("doc.md"), "line 1\nline 2\n")?;

    let wrapped =
        "<read_file_cont>\nread_file(path=\"doc.md\", offset=1, limit=10);\n</read_file_cont>";
    let done = "<calls>\nfinish(summary=\"Read doc.md cleanly.\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(wrapped), ScriptedReply::text(done)],
    )?;

    let run = run_binary(&server, &ws, 6, "Inspect doc.md")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(
        requests.len(),
        2,
        "valid wrapped call should execute directly without wasting a retry turn"
    );
    let second_req = requests[1].to_string();
    assert!(
        second_req.contains("line 1") && second_req.contains("<calls>"),
        "tool must have executed and history must be canonicalized to <calls>: {second_req}"
    );
    assert!(
        run.stdout.contains("Read doc.md cleanly."),
        "{}",
        run.stdout
    );
    assert!(
        !run.stdout.contains("✅ <read_file_cont>"),
        "raw wrapper must never be accepted as final answer"
    );

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn tool_call_without_calls_wrapper_executes_directly() -> Result<()> {
    let ws = temp_workspace("no-wrapper-call")?;
    fs::write(ws.join("a.txt"), "hello\n")?;

    let call = "read_file(path=\"a.txt\");";
    let fixed = "<calls>\nfinish(summary=\"Read a.txt directly.\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(call), ScriptedReply::text(fixed)],
    )?;

    let run = run_binary(&server, &ws, 5, "Read a.txt")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 2);
    assert!(requests[1].to_string().contains("hello"));
    assert!(run.stdout.contains("Read a.txt directly."));

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn prose_after_calls_visible_and_history_verbatim_across_chunk_sizes() -> Result<()> {
    let turn1 = concat!(
        "Before calls.\n",
        "<calls>\n",
        "read_file(limit=5, path=\"a.txt\");\n",
        "edit_file(path=\"a.txt\", old_string=\"</calls>\", new_string=\"</calls>\");\n",
        "</calls>\n",
        "PROSE AFTER CALLS SHOULD BE VISIBLE"
    );
    let turn2 = "<calls>\nfinish(summary=\"done\");\n</calls>";

    for chunk_size in [1, 3, 17] {
        let ws = temp_workspace(&format!("chunk-{chunk_size}"))?;
        fs::write(ws.join("a.txt"), "example </calls> text\n")?;

        let server = MockOpenAiServer::start(
            262_144,
            TokenizeMode::Unsupported,
            vec![
                ScriptedReply::text(turn1).with_chunk_size(chunk_size),
                ScriptedReply::text(turn2).with_chunk_size(chunk_size),
            ],
        )?;

        let run = run_binary(&server, &ws, 5, "Test chunking")?;
        let requests = server.chat_requests();

        assert!(run.success, "chunk={chunk_size} stderr: {}", run.stderr);
        assert!(
            run.stdout.contains("Before calls."),
            "chunk={chunk_size}: {}",
            run.stdout
        );
        assert!(
            run.stdout.contains("PROSE AFTER CALLS SHOULD BE VISIBLE"),
            "chunk={chunk_size}: {}",
            run.stdout
        );
        assert!(
            !run.stdout.contains("old_string="),
            "chunk={chunk_size}: calls body must remain hidden"
        );
        assert_eq!(
            requests[1]["messages"][2]["content"].as_str(),
            Some(turn1),
            "chunk={chunk_size}: assistant <calls> turn must remain byte-identical for KV cache"
        );

        fs::remove_dir_all(ws)?;
    }

    Ok(())
}

#[test]
fn triple_quoted_trailing_quote_parses_and_writes_end_to_end() -> Result<()> {
    let ws = temp_workspace("triple-quote")?;
    let call = "<calls>\nwrite_file(path=\"out.txt\", content=\"\"\"say \"hi\"\"\"\");\n</calls>";
    let done = "<calls>\nfinish(summary=\"Wrote out.txt\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(call), ScriptedReply::text(done)],
    )?;

    let run = run_binary(&server, &ws, 4, "Write out.txt")?;

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(fs::read_to_string(ws.join("out.txt"))?, "say \"hi\"");

    fs::remove_dir_all(ws)?;
    Ok(())
}

// ============================================================================
// Layer 2: Context & Token-Budget Invariants
// ============================================================================

#[test]
fn gitignore_hides_generated_book_output_from_list_and_grep() -> Result<()> {
    let ws = temp_workspace("gitignore")?;
    fs::write(ws.join(".gitignore"), "/book/book/\n*.generated.js\n")?;
    fs::create_dir_all(ws.join("book/src"))?;
    fs::create_dir_all(ws.join("book/book"))?;
    fs::write(ws.join("book/src/ch01.md"), "unique_marker_src\n")?;
    fs::write(ws.join("book/book/print.html"), "unique_marker_gen\n")?;
    fs::write(ws.join("searchindex.generated.js"), "unique_marker_js\n")?;

    let turn1 = "<calls>\nlist_files(path=\".\");\ngrep_files(pattern=\"unique_marker\", path=\".\");\nlist_files(path=\"book/book\");\n</calls>";
    let turn2 = "<calls>\nfinish(summary=\"checked\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(turn1), ScriptedReply::text(turn2)],
    )?;

    let run = run_binary(&server, &ws, 4, "Inspect workspace")?;
    let requests = server.chat_requests();
    let results = requests[1]["messages"][3]["content"]
        .as_str()
        .unwrap_or_default();

    assert!(run.success, "stderr: {}", run.stderr);
    assert!(results.contains("book/src/ch01.md"), "{results}");
    assert!(results.contains("unique_marker_src"), "{results}");
    assert!(!results.contains("unique_marker_gen"), "{results}");
    assert!(!results.contains("unique_marker_js"), "{results}");
    assert!(!results.contains("searchindex.generated.js"), "{results}");
    assert!(
        results.contains("book/book/print.html"),
        "explicit list_files(\"book/book\") must still work: {results}"
    );

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn batched_fifty_reads_with_vllm_tokenize_never_exceeds_context_window() -> Result<()> {
    let ws = temp_workspace("ctx-vllm-tok")?;
    let mut read_block = String::from("<calls>\n");
    for i in 0..50 {
        let name = format!("f{i:02}.rs");
        fs::write(
            ws.join(&name),
            format!("// file {i}\n{}", "let x = 1;\n".repeat(2_000)),
        )?;
        read_block.push_str(&format!("read_file(path=\"{name}\");\n"));
    }
    read_block.push_str("</calls>");

    let window: u64 = 32_768;
    // Simulate dense tokenization: ~1.67 chars per token (3 tokens per 5 chars).
    let server = MockOpenAiServer::start(
        window,
        TokenizeMode::CharsPerToken { num: 3, den: 5 },
        vec![
            ScriptedReply::text(read_block),
            ScriptedReply::text("<calls>\nfinish(summary=\"summarized\");\n</calls>"),
        ],
    )?;

    let run = run_binary(&server, &ws, 5, "Summarize every file")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 2);
    assert!(
        server.tokenize_hits() >= 1,
        "must query /tokenize when approaching context limit"
    );

    for (idx, req) in requests.iter().enumerate() {
        let chars = count_message_chars(req) as u64;
        let exact_tokens = (chars * 3).div_ceil(5);
        let max_tokens = req["max_tokens"].as_u64().unwrap_or(0);
        assert!(
            exact_tokens + max_tokens <= window,
            "request {idx}: exact_tokens({exact_tokens}) + max_tokens({max_tokens}) > {window}"
        );
    }

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn batched_fifty_reads_without_tokenize_falls_back_safely_and_probes_once() -> Result<()> {
    let ws = temp_workspace("ctx-no-tok")?;
    let mut read_block = String::from("<calls>\n");
    for i in 0..50 {
        let name = format!("f{i:02}.rs");
        fs::write(
            ws.join(&name),
            format!("// file {i}\n{}", "let y = 2;\n".repeat(2_000)),
        )?;
        read_block.push_str(&format!("read_file(path=\"{name}\");\n"));
    }
    read_block.push_str("</calls>");

    let window: u64 = 32_768;
    let server = MockOpenAiServer::start(
        window,
        TokenizeMode::Unsupported,
        vec![
            ScriptedReply::text(read_block),
            ScriptedReply::text("<calls>\nlist_files(path=\".\");\n</calls>"),
            ScriptedReply::text("<calls>\nfinish(summary=\"done\");\n</calls>"),
        ],
    )?;

    let run = run_binary(&server, &ws, 6, "Summarize every file")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 3);
    assert!(
        server.tokenize_hits() <= 1,
        "404 /tokenize must be cached after a single probe, got {}",
        server.tokenize_hits()
    );

    for (idx, req) in requests.iter().enumerate() {
        let chars = count_message_chars(req) as u64;
        let est_tokens = chars.div_ceil(2);
        let max_tokens = req["max_tokens"].as_u64().unwrap_or(0);
        assert!(
            est_tokens + max_tokens <= window,
            "request {idx}: est_tokens({est_tokens}) + max_tokens({max_tokens}) > {window}"
        );
    }

    fs::remove_dir_all(ws)?;
    Ok(())
}

// ============================================================================
// Layer 3: Loop, Repeat & Retry Safety
// ============================================================================

#[test]
fn explanatory_let_me_answer_finishes_in_one_step() -> Result<()> {
    let ws = temp_workspace("let-me-explain")?;
    let answer =
        "Let me explain the kernel loop. The loop body is GLSL source text, not Rust code.";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(answer)],
    )?;

    let run = run_binary(&server, &ws, 6, "Why is the kernel loop C-style?")?;

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(server.chat_requests().len(), 1);
    assert!(!run.stdout.contains("described its next step"));
    assert!(run.stdout.contains(answer));
    assert_eq!(run.transcript["outcome"].as_str(), Some("answered"));

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn identical_repeated_promise_stub_stops_after_one_retry() -> Result<()> {
    let ws = temp_workspace("dup-stub")?;
    let stub = "Let me read the remaining files.";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(stub)],
    )?;

    let run = run_binary(&server, &ws, 6, "Inspect files")?;

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(
        server.chat_requests().len(),
        2,
        "identical retry must stop immediately instead of repeating 3 times"
    );
    assert_eq!(run.stdout.matches("described its next step").count(), 1);

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn long_repeated_paragraph_is_stopped_mid_stream() -> Result<()> {
    let ws = temp_workspace("long-repeat")?;
    let para = "This is a repeated explanation paragraph that is longer than thirty-two bytes and keeps looping. ";
    let looping = format!("Intro.\n{}", para.repeat(30));

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(looping)],
    )?;

    let run = run_binary(&server, &ws, 6, "Explain project")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 3);
    assert!(
        requests[1]
            .to_string()
            .contains("kept repeating the same text")
    );
    assert!(run.stdout.contains("keeps repeating the same text"));

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn thor_cut_repeat_routes_to_runaway_not_output_limit() -> Result<()> {
    let ws = temp_workspace("thor-cut-repeat")?;
    let reply = ScriptedReply::text("Short repeated chunk.").with_repeat_cut();

    let server = MockOpenAiServer::start(262_144, TokenizeMode::Unsupported, vec![reply])?;

    let run = run_binary(&server, &ws, 6, "Explain project")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 3);
    assert!(
        requests[1]
            .to_string()
            .contains("kept repeating the same text")
    );
    assert!(
        !requests[1]
            .to_string()
            .contains("Write a long file in parts"),
        "cut:repeat must never trigger CUT_REPLY_NOTE"
    );

    fs::remove_dir_all(ws)?;
    Ok(())
}

// ============================================================================
// Layer 4: Sandbox & Path Isolation Contracts
// ============================================================================

#[test]
fn sandbox_exposes_host_ssh_read_only_and_file_tools_reject_tilde() -> Result<()> {
    let ws = temp_workspace("ssh-sandbox")?;
    let turn1 = concat!(
        "<calls>\n",
        "list_files(path=\"~/.ssh\");\n",
        "read_file(path=\"~/.ssh/thor_key\");\n",
        "run_command(command=\"test -d ~/.ssh && echo SSH_VISIBLE || echo SSH_MISSING; touch ~/sandbox_write_ok && echo HOME_WRITE_OK\");\n",
        "</calls>"
    );
    let turn2 = "<calls>\nfinish(summary=\"checked\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(turn1), ScriptedReply::text(turn2)],
    )?;

    let run = run_binary(&server, &ws, 4, "Check ssh")?;
    let requests = server.chat_requests();
    let results = requests[1]["messages"][3]["content"]
        .as_str()
        .unwrap_or_default();

    assert!(run.success, "stderr: {}", run.stderr);
    assert!(results.contains("outside the workspace"), "{results}");
    assert!(results.contains("run_command"), "{results}");
    assert!(results.contains("HOME_WRITE_OK"), "{results}");

    if std::env::var_os("HOME")
        .map(PathBuf::from)
        .is_some_and(|h| h.join(".ssh").is_dir())
    {
        assert!(results.contains("SSH_VISIBLE"), "{results}");
    }

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn xml_attribute_finish_tag_finishes_cleanly_in_one_step() -> Result<()> {
    let ws = temp_workspace("xml-attr-finish")?;
    let reply = "Summary prose.\n\n<finish summary=\"\"\"done\"\"\"></finish>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(reply)],
    )?;

    let run = run_binary(&server, &ws, 4, "Summarize")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 1);
    assert!(run.stdout.contains("Summary prose."), "{}", run.stdout);
    assert!(!run.stdout.contains("✅ <finish"), "{}", run.stdout);

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn nemotron_xml_kv_and_qwen_function_tags_execute_directly() -> Result<()> {
    let ws = temp_workspace("nemotron-xml-calls")?;
    fs::write(ws.join("a.txt"), "ALPHA_CONTENT\n")?;
    fs::write(ws.join("b.txt"), "BETA_CONTENT\n")?;

    let xml_kv = "<read_file>\npath=\"a.txt\"\n</read_file>\n</read_file>";
    let qwen_xml = "<tool_call>\n<function=read_file>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>";
    let done = "<calls>\nfinish(summary=\"Read both files.\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![
            ScriptedReply::text(xml_kv),
            ScriptedReply::text(qwen_xml),
            ScriptedReply::text(done),
        ],
    )?;

    let run = run_binary(&server, &ws, 6, "Read a.txt and b.txt")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 3);
    assert!(requests[1].to_string().contains("ALPHA_CONTENT"));
    assert!(requests[2].to_string().contains("BETA_CONTENT"));
    assert!(run.stdout.contains("Read both files."), "{}", run.stdout);

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn malformed_xml_tool_tag_triggers_broken_call_retry() -> Result<()> {
    let ws = temp_workspace("malformed-xml-tool")?;
    let broken = "<web_search>\nnot valid kv syntax\n</web_search>";
    let good = "<calls>\nfinish(summary=\"Recovered cleanly\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(broken), ScriptedReply::text(good)],
    )?;

    let run = run_binary(&server, &ws, 4, "Search docs")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 2);
    assert!(requests[1].to_string().contains("could not be read"));
    assert!(run.stdout.contains("Recovered cleanly"), "{}", run.stdout);
    assert!(!run.stdout.contains("✅ <web_search>"), "{}", run.stdout);

    fs::remove_dir_all(ws)?;
    Ok(())
}

#[test]
fn semi_repetitive_line_template_loop_is_stopped_mid_stream() -> Result<()> {
    let ws = temp_workspace("template-loop")?;
    let targets = [
        "dev-dependencies",
        "all-targets",
        "binaries",
        "benchmarks",
        "examples",
        "doc-tests",
        "doc-test-tests",
        "doctests",
        "ironwooda",
        "tests",
        "libraries",
        "std",
        "doc-rustdoc-dev",
        "doc-rustdoc-bench",
    ];
    let mut looping = String::from("Checking targets:\n");
    for target in targets {
        looping.push_str(&format!(
            "Finished release profile [unoptimized + debug] target(s) for {target}\n"
        ));
    }
    let clean = "<calls>\nfinish(summary=\"Stopped template loop cleanly.\");\n</calls>";

    let server = MockOpenAiServer::start(
        262_144,
        TokenizeMode::Unsupported,
        vec![ScriptedReply::text(looping), ScriptedReply::text(clean)],
    )?;

    let run = run_binary(&server, &ws, 4, "Analyze targets")?;
    let requests = server.chat_requests();

    assert!(run.success, "stderr: {}", run.stderr);
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .to_string()
            .contains("kept repeating the same text")
    );
    assert!(run.stdout.contains("Stopped template loop cleanly."));

    fs::remove_dir_all(ws)?;
    Ok(())
}
