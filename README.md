<div align="center">

<img src="assets/logo.svg" alt="openbatrangs logo" width="160">

# openbatrangs

A terminal coding agent for local language models, on any hardware.

[![CI](https://img.shields.io/github/actions/workflow/status/arpanpathak/openbatrangs/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/arpanpathak/openbatrangs/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Farpanpathak%2Fopenbatrangs%2Fcoverage%2Fcoverage.json&style=for-the-badge&logo=codecov&logoColor=white)](https://github.com/arpanpathak/openbatrangs/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/arpanpathak/openbatrangs?style=for-the-badge&logo=github&logoColor=white&color=9664ff)](https://github.com/arpanpathak/openbatrangs/releases)
[![crates.io](https://img.shields.io/crates/v/openbatrangs?style=for-the-badge&logo=rust&logoColor=white&color=e57324)](https://crates.io/crates/openbatrangs)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-2e8b57?style=for-the-badge&logo=gnu&logoColor=white)](LICENSE)

[![Rust 2024](https://img.shields.io/badge/Rust-2024%20edition-ce422b?style=for-the-badge&logo=rust&logoColor=white)](https://doc.rust-lang.org/edition-guide/rust-2024/)
[![Linux](https://img.shields.io/badge/Linux-x86__64%20%7C%20ARM64-fcc624?style=for-the-badge&logo=linux&logoColor=black)](#install)
[![macOS](https://img.shields.io/badge/macOS-Apple%20silicon%20%7C%20Intel-000000?style=for-the-badge&logo=apple&logoColor=white)](#install)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-f9ab00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/arpanpathak/openbatrangs/blob/main/colab/openbatrangs.ipynb)

<img src="assets/demo.gif" alt="openbatrangs running Gemma 4 31B: the completion gates (lizard, clippy, tests, regression, readability, a human check) block the model's code until every gate passes and the change is merged" width="600">

</div>

## Your model, your hardware, no subscription

You don't need a Claude subscription or any other paid coding assistant for
agentic coding. Serve an open model such as Qwen3-Coder, Gemma 4 or Nemotron on
your own GPU, or on a GPU cloud VM rented by the hour, and run openbatrangs on
your laptop against it. Your code stays on machines you control, and you pay
only for the hardware or the VM time.

- **Engines:** TensorRT Edge-LLM, TensorRT-LLM, vLLM, SGLang, llama.cpp, Ollama,
  and any server with OpenAI's chat completions API.
- **Hardware:** Linux on x86_64 and ARM64, and macOS on Apple silicon and Intel.
- **Agent loop:** one or more tool calls per step, with no step limit unless you set one. Tools for listing,
  reading, searching, writing and editing files, running shell commands, and
  searching the web.
- **LL(1) tool-call grammar & enum state machine:** deterministic `<calls>...</calls>`
  tool blocks parsed in `O(n)` time with single-token lookahead and verbatim
  `"""..."""` strings, paired with an incremental `CallsQuoteState` enum state
  machine (`Plain`, `Quoted(char)`, `Triple`) that hides streamed call bodies,
  reports live drafting progress, and never closes early on `</calls>` inside
  string literals.
- **Modes:** `agent` with every tool, `plan` with read-only tools, and `chat`
  with none.
- **Safety:** a `y` or `n` prompt before each file write and shell command in
  the terminal UI, and with `--confirm` for one-shot tasks. `--read-only` for
  no writes or commands at all. Every command runs in the operating system's
  sandbox, which lets it write only inside the project folder: bubblewrap
  (`bwrap`) on Linux and `sandbox-exec` on macOS. Where neither works, you
  approve each command. Commands that delete or reset files, such as `rm` or
  `git reset --hard`, always ask first. Every command also runs with `$HOME`
  and tool caches inside the project's `.agent/` folder, without keyboard
  input, and under a timeout.
- **Web search:** `web_search` and `web_read` through a
  [SearXNG](https://github.com/searxng/searxng) instance.
- **Folded steps:** one line per step with a title, the model and the time
  taken. Open a step for its reasoning, its decision and each tool call with
  its result, then open those for the full text.
- **Markdown answers:** headings, lists, tables, links and highlighted code.
- **Live server stats:** the model server's GPU utilization, power, temperature
  and memory from servers that publish `/v1/system`, such as
  [thor-tigress-agent](https://github.com/arpanpathak/thor-thunder-tigress-platform),
  or running requests and KV-cache use from vLLM, SGLang and llama.cpp
  `/metrics`, with this machine's CPU, memory and tokens per second below them.
- **Terminal UI:** slash commands and a model picker. Click a step to fold it,
  or press Tab to reach the transcript, the arrow keys to choose a step, and
  Enter to fold it.
- **Reasoning display:** the reasoning of thinking models such as Qwen3 and
  Nemotron, dimmed before each step, or hidden with `--no-think`.

## Engines

| | Engine | Option |
|---|---|---|
| <img src="assets/engines/nvidia.png" alt="" height="28"> | [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) | `--openai-url` |
| <img src="assets/engines/nvidia.png" alt="" height="28"> | [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | `--openai-url` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/engines/vllm-dark.png"><img src="assets/engines/vllm-light.png" alt="" height="24"></picture> | [vLLM](https://github.com/vllm-project/vllm) | `--openai-url` |
| <img src="assets/engines/sglang.svg" alt="" height="28"> | [SGLang](https://github.com/sgl-project/sglang) | `--openai-url` |
| <img src="assets/engines/llamacpp.jpg" alt="" height="28"> | [llama.cpp](https://github.com/ggml-org/llama.cpp) | `--openai-url` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/engines/ollama-dark.png"><img src="assets/engines/ollama.svg" alt="" height="28"></picture> | [Ollama](https://ollama.com) | `--ollama-url` |

The logos belong to their owners. Their sources are listed in
[`assets/engines/README.md`](assets/engines/README.md).

## Agent state machine and LL(1) tool-call grammar

### Agent loop enum state machine (`enum State`)

Every agent run in `openbatrangs` (`Run::run` in `src/agent/native.rs`) is
driven by an explicit 13-state Rust enum state machine—no hidden boolean flag
spaghetti, every recovery path and completion gate is a typed state:

```rust
enum State {
    Ask,                                      // Check step budget & compact context
    Stream,                                   // Stream deltas via TurnPrinter + CallsQuoteState
    Reply(Turn),                              // Parse LL(1) <calls> or classify text reply
    RunTools(Turn),                           // Execute tools in sandbox & evaluate CallOutcome
    EmptyTurn,                                // Empty reply → retry with feedback
    Cut,                                      // Output token limit hit → retry with feedback
    Runaway,                                  // Repeat/template loop stopped → retry with feedback
    BrokenCall,                               // Malformed/unwrapped tool call → retry with feedback
    Answer(String),                           // Text answer → promise/check gate → Done or Ask
    Finish { summary: String, was_streamed: bool }, // finish() tool → check gate → Done or Ask
    AskUser(Question),                        // ask_user() tool → await user reply → Done
    GiveUp,                                   // Step budget exhausted → Done
    Done,                                     // Terminal state
}
```

<div align="center">
<img src="assets/agent-state-machine.svg" alt="openbatrangs full 13-state Rust enum State agent loop diagram" width="960">
</div>

### LL(1) `<calls>` tool-call grammar

openbatrangs supports a deterministic **LL(1) `<calls>` tool-call grammar**
(`src/agent/calls_grammar.rs`) alongside native OpenAI tool calling:

```text
<calls>
read_file(path="src/main.rs", offset=1, limit=50);
write_file(path="hello.rs", content="""fn main() {
    println!("hi");
}""");
</calls>
```

- **LL(1) single-token lookahead:** every production is decided with one token
  of lookahead in `O(n)` time and zero backtracking over the closed 11-tool
  `ToolName` terminal alphabet. Malformed blocks yield no calls, so nested
  examples inside a broken block never execute.
- **Verbatim triple-quoted strings (`"""..."""`):** source code containing
  quotes, newlines, and backslashes is passed verbatim without JSON escaping.

### Streaming quote enum sub-machine (`CallsQuoteState`)

Inside `State::Stream`, `TurnPrinter` (`src/agent/native.rs`) scans `<calls>`
blocks incrementally across arbitrary chunk boundaries using a 3-state Rust
enum:

```rust
enum CallsQuoteState {
    /// Outside any string literal.
    Plain,
    /// Inside a single- or double-quoted string with delimiter `quote`.
    Quoted(char),
    /// Inside a triple-quoted verbatim `"""..."""` string.
    Triple,
}
```

<div align="center">
<img src="assets/calls-state-machine.svg" alt="LL(1) calls streaming enum state machine diagram showing Answer Text and CallsQuoteState variants Plain, Quoted(char), and Triple" width="880">
</div>

It hides raw call bodies from the transcript while reporting live tool drafting
progress, resumes normal answer text immediately after `</calls>`, keeps partial
delimiters across chunk boundaries on UTF-8 char boundaries, and guarantees
that `</calls>` inside a single-, double-, or triple-quoted string never closes
the block early.

## Install

Install openbatrangs on Linux or macOS with one command.

```sh
curl -fsSL https://github.com/arpanpathak/openbatrangs/releases/latest/download/install.sh | sh
```

You get the release binary for your system and architecture, checked against
the release's SHA-256 checksums, in `~/.local/bin`, or in `/usr/local/bin` when
you run the installer as root. To choose another version or folder, set these
two variables.

```sh
curl -fsSL https://github.com/arpanpathak/openbatrangs/releases/latest/download/install.sh \
  | OPENBATRANGS_VERSION=v0.2.3 OPENBATRANGS_INSTALL_DIR=/opt/bin sh
```

Run the same command again to update, or run `openbatrangs update`. Once a day,
openbatrangs checks GitHub for a newer release, and you see a prompt to install
it. To turn the check off, pass `--no-update-check` or set
`OPENBATRANGS_NO_UPDATE_CHECK=1`.

To download a binary yourself, pick the file for your system from the
[latest release](https://github.com/arpanpathak/openbatrangs/releases/latest).

| System | File |
|---|---|
| Linux, x86_64 | `openbatrangs-x86_64-unknown-linux-gnu` |
| Linux, ARM64 | `openbatrangs-aarch64-unknown-linux-gnu` |
| macOS, Apple silicon | `openbatrangs-aarch64-apple-darwin` |
| macOS, Intel | `openbatrangs-x86_64-apple-darwin` |

With Rust installed through [rustup](https://rustup.rs), you can install the
same release from crates.io.

```sh
cargo install openbatrangs --locked
```

To build the latest code from GitHub, run the command below.
`rust-toolchain.toml` pins Rust 1.100.0, and you get that version through
rustup on the first build.

```sh
cargo install --git https://github.com/arpanpathak/openbatrangs --locked
```

## Quick start

Start a model server on your GPU machine, then point openbatrangs at it from
any machine that can reach it. In these examples, you serve Qwen3-Coder
30B-A3B, a coding model with tool calling, or Qwen3.6 35B-A3B on TensorRT
Edge-LLM. On a GPU cloud VM, open the port in its firewall, or forward it over
SSH with `ssh -N -L 8000:127.0.0.1:8000 gpu-vm`.

### TensorRT Edge-LLM

```sh
tensorrt-edgellm-serve ~/models/Qwen3.6-35B-A3B-NVFP4 --host 0.0.0.0 --port 8000 \
  --served-model-name Qwen3.6-35B-A3B-NVFP4 --reasoning-parser qwen3 \
  --tool-call-parser qwen3_xml --enable-auto-tool-choice
openbatrangs --openai-url http://gpu-vm:8000/v1
```

### TensorRT-LLM

```sh
trtllm-serve Qwen/Qwen3-Coder-30B-A3B-Instruct --host 0.0.0.0 --port 8000
openbatrangs --openai-url http://gpu-vm:8000/v1
```

### vLLM

```sh
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --port 8000 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
openbatrangs --openai-url http://gpu-vm:8000/v1
```

### SGLang

```sh
python -m sglang.launch_server --model-path Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --host 0.0.0.0 --port 8000 --tool-call-parser qwen3_coder
openbatrangs --openai-url http://gpu-vm:8000/v1
```

### llama.cpp

```sh
llama-server -m Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --jinja --host 0.0.0.0 --port 8000
openbatrangs --openai-url http://gpu-vm:8000/v1
```

### Ollama

```sh
ollama pull qwen3-coder:30b
openbatrangs --model qwen3-coder:30b
```

Without a server flag or a provider, a task runs on Ollama at
`http://localhost:11434`, and the terminal UI offers it in its provider list. If
Ollama is installed but not running, `ollama serve` is started for you. To
install Ollama and download a coding model, run `openbatrangs setup`. With
`openbatrangs list-models`, you see a score for agentic coding on your hardware
for each installed model.

### Google Colab

You can try openbatrangs on a Colab GPU without installing anything on your
own machine.

**Fastest path (one command in Colab Terminal, vLLM with auto GPU selection):**

```sh
# Tigress Cub v2.1 (26B-A4B MoE fine-tune: NVFP4 / FP8 / BF16 auto-selected, 24 GB+ GPU)
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/tigress_cub_demo.sh | bash

# Stock Gemma 4 (12B / 26B-A4B / 31B auto-selected, works on free T4 16 GB through G4 96 GB)
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gdg_gemma31b_demo.sh | bash
```

Pass a repository URL after `--` to clone it into the workspace automatically.
See [`colab/README.md`](colab/README.md) for the full GPU tier table, when to
pick each script, expected cold-start timing (2-4 minutes for vLLM + weights,
instant reuse after), and notebook-cell mode (`OPENBATRANGS_NO_TUI=1`).

**Notebook walkthrough (Ollama):** open
[`colab/openbatrangs.ipynb`](https://colab.research.google.com/github/arpanpathak/openbatrangs/blob/main/colab/openbatrangs.ipynb),
choose a GPU runtime under Runtime → Change runtime type, and run the cells in
order. The notebook installs openbatrangs and Ollama, downloads a model, clones
a repository and runs one task.

Pick the model by the GPU you get. A small model writes code well but often
loses track of a task with many steps, so use the largest model that fits.

| GPU | Memory | Model | `--max-ctx` |
| --- | --- | --- | --- |
| T4 (free) | 16 GB | `gemma4:12b` | `32768` |
| A100 | 40 GB | `gemma4:26b` | `32768` |
| A100 or H100 | 80 GB | `gemma4:26b` | `65536` |

Set the model in the notebook's `MODEL` field. On a GPU with 40 GB or more,
pass `--max-ctx` to every openbatrangs command for a longer context:

```sh
!ollama pull gemma4:26b
!openbatrangs --no-sandbox --no-update-check --cwd /content/project --model gemma4:26b --max-ctx 65536 "your task"
```

Without `--max-ctx`, openbatrangs asks Ollama for a context window of at most
32,768 tokens. An OpenAI-compatible server gets the model's whole window,
because the server sets its window when it starts. Ollama reserves GPU memory for the whole window it is asked
for. With the 256K-token window of Gemma 4, a 16 GB GPU runs out of memory,
and Ollama moves the model partly or fully to the CPU, where a reply can take
minutes. To check where the model runs, run `!ollama ps` during a task. The
PROCESSOR column should say `100% GPU`.

The commands pass `--no-sandbox` because a Colab runtime is a throwaway
machine and usually can't run bubblewrap. Without the flag, you would approve
every shell command the model runs. Commands that delete or reset files still
ask first.

A notebook cell has no terminal, so the terminal UI can't start there. Open
Colab's terminal from the button at the bottom left, or with the notebook's
`colab-xterm` cell, and run the command without a task:

```sh
cd /content/project
openbatrangs --no-sandbox --model gemma4:26b --max-ctx 65536
```

On an H100, you can use vLLM instead of Ollama. The H100 runs FP8 weights
natively, and vLLM answers faster than Ollama on one large GPU. Skip the
notebook's Ollama cells and start the server in a cell:

```python
!pip -q install vllm

import subprocess

subprocess.Popen(
    ["vllm", "serve", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
     "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"],
    stdout=open("/content/vllm.log", "w"), stderr=subprocess.STDOUT,
    start_new_session=True,
)
```

The first start downloads about 31 GB and takes several minutes. When
`/content/vllm.log` shows that the server is listening on port 8000, connect
to it:

```sh
!openbatrangs --no-sandbox --openai-url http://localhost:8000/v1 --model Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --cwd /content/project "your task"
```

Installing vLLM replaces Colab's PyTorch with its own version, so use a fresh
runtime for it.

#### Gemma 4 31B with its draft model

Gemma 4 31B is a dense model, so every parameter takes part in every token. It
keeps track of long, multi-step tasks better than Gemma 4 26B-A4B, a
mixture-of-experts model that activates about 4B parameters per token and
tends to declare a task done early. Its *draft model*,
`google/gemma-4-31B-it-assistant`, proposes several tokens for the main model
to verify in one pass. On a Jetson AGX Thor, the draft model raises
generation from 7.5 to 17.0 tokens per second on the same 400-token reply.

The checkpoint depends on the GPU. NVFP4 weights need a Blackwell GPU, which
Colab offers as the G4. The A100 predates NVFP4, so it takes the 16-bit
weights, which alone occupy 62 GB and leave room for a shorter context.

| GPU | Memory | Checkpoint | `--max-model-len` |
| --- | --- | --- | --- |
| G4 (RTX PRO 6000) | 96 GB | `nvidia/Gemma-4-31B-IT-NVFP4` | `262144` |
| A100 | 80 GB | `google/gemma-4-31B-it` | `32768` |

Start the server in a fresh runtime. This cell is for the G4; on an A100,
change the checkpoint and the context length to the second row.

```python
!pip -q install vllm

import json, subprocess

draft = {"method": "mtp", "model": "google/gemma-4-31B-it-assistant", "num_speculative_tokens": 3}

subprocess.Popen(
    ["vllm", "serve", "nvidia/Gemma-4-31B-IT-NVFP4",
     "--speculative-config", json.dumps(draft),
     "--max-model-len", "262144",
     "--enable-chunked-prefill", "--enable-prefix-caching",
     "--reasoning-parser", "gemma4",
     "--enable-auto-tool-choice", "--tool-call-parser", "gemma4"],
    stdout=open("/content/vllm.log", "w"), stderr=subprocess.STDOUT,
    start_new_session=True,
)
```

Each option serves the agent loop. `--max-model-len 262144` is Gemma 4's full
context. Chunked prefill reads a long prompt in pieces, so no prompt length
is fixed in advance. openbatrangs sends the whole conversation on every step,
and prefix caching keeps the part the server has already processed, so each
step processes only its new messages. The two `gemma4` parsers return the
model's reasoning and its tool calls in the fields openbatrangs reads.

openbatrangs runs on the same machine as the server, so it connects through
`localhost`. When `/content/vllm.log` shows that the server is listening on
port 8000, run a task from a cell, or start the terminal UI from Colab's
terminal:

```sh
!openbatrangs --no-sandbox --openai-url http://localhost:8000/v1 --model nvidia/Gemma-4-31B-IT-NVFP4 --cwd /content/project "your task"
```

```sh
cd /content/project
openbatrangs --no-sandbox --openai-url http://localhost:8000/v1 --model nvidia/Gemma-4-31B-IT-NVFP4
```

#### Gemma 4 31B on an A100 80 GB with one command

On an A100 80 GB runtime, `colab/gemma31b.sh` does every step above. Open
Colab's terminal from the button at the bottom left, and run:

```sh
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gemma31b.sh | bash
```

The script installs openbatrangs and vLLM, starts vLLM with the draft model and
Gemma 4's whole context of 262,144 tokens, and opens the terminal UI in `/content/project`.
vLLM converts the 16-bit weights to FP8 as it loads them. In FP8, the weights
take 31 GB instead of 62 GB, which leaves most of the GPU for the KV cache, the
memory that holds the context. The A100 has no FP8 arithmetic, so vLLM keeps
the weights in FP8 and computes in 16 bits. The first start downloads about 62 GB and takes 10 to
20 minutes; `tail -f /content/vllm.log` in a second terminal shows its progress.
To work in your own repository, pass its URL:

```sh
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gemma31b.sh | bash -s -- https://github.com/you/your-repo
```

When you quit the terminal UI, the server keeps running, so the same command
opens the UI again at once. If the download stops with a 401 error, accept the
model's license on Hugging Face, run `export HF_TOKEN=<your token>`, and run
the command again. If vLLM stops because the KV cache does not fit the
context, set a shorter one on a fresh runtime:

```sh
curl -fsSL https://raw.githubusercontent.com/arpanpathak/openbatrangs/main/colab/gemma31b.sh | MAX_MODEL_LEN=131072 bash
```

Files in `/content` disappear when the runtime ends, so commit and push your
work, or download it, before you close the tab.

## Usage

```sh
openbatrangs --openai-url http://gpu-vm:8000/v1                          # open the terminal UI
openbatrangs --openai-url http://gpu-vm:8000/v1 "fix the failing test"   # run one task and exit
openbatrangs --openai-url http://gpu-vm:8000/v1 --confirm "update the CLI docs"
openbatrangs --openai-url http://gpu-vm:8000/v1 --read-only "suggest a refactoring plan"
openbatrangs --openai-url https://gpu-vm.example.com/v1 --api-key-file ~/.config/gpu-vm/key
openbatrangs update                                                      # install the latest release
```

| Option | Effect |
|---|---|
| `--openai-url <url>` | the server's base URL, including `/v1` |
| `--api-key-file <path>` | a file whose contents are sent as a bearer token |
| `--provider <name>` | a provider from the config file, for this run |
| `--model <name>` | the model to use, instead of the first one the server lists |
| `--cwd <path>` | the project folder, instead of the current one |
| `--confirm` | a prompt before each file write and shell command |
| `--read-only` | no file writes or shell commands |
| `--no-sandbox` | shell commands without the sandbox, for a machine you can throw away |
| `--max-steps <n>` | stop after this many steps; no limit by default |
| `--max-ctx <tokens>` | an upper limit on the context window, 32768 by default on Ollama |
| `--no-think` | thinking off, for thinking models |
| `--temperature <t>` | sampling temperature; by default each model family gets its model card's temperature, top-p and top-k |
| `--searxng-url <url>` | the SearXNG instance for web search |
| `--no-update-check` | no daily check for a newer release |
| `--transcript-out <path>` | write the run's model, tool definitions, full conversation, outcome and step count to a JSON file (one-shot runs only) |

### Web search

For web search, run a SearXNG instance at `http://127.0.0.1:8888`, or point
`--searxng-url` or `OPENBATRANGS_SEARXNG_URL` at another one.

```sh
ssh -fN -L 18888:127.0.0.1:8888 gpu-vm      # forward SearXNG from a remote machine
openbatrangs --searxng-url http://127.0.0.1:18888
```

### Providers

Run `openbatrangs` with no flags, and the terminal UI lists your providers.
Choose one, or choose "Add a provider…" to add Anthropic, DeepSeek, OpenAI or a
server of your own. For your own server, you type a name and a URL. Then you
type the API key, which the input line shows as dots. openbatrangs writes the
provider to `~/.config/openbatrangs/config.toml` (or under `$XDG_CONFIG_HOME`),
readable only by you, and uses it right away. With one provider in the file,
openbatrangs uses it without asking.

Each provider is one table named after the provider. Anthropic, DeepSeek and
OpenAI need only a key, because openbatrangs knows their URLs. Anthropic is
reached through its OpenAI-compatible endpoint; a native Anthropic backend comes
in a later release.

```toml
search_engine_url = "http://localhost:8888"

[anthropic]
api_key = "sk-ant-..."
think = true
temperature = "auto"

[deepseek]
api_key = "sk-..."
think = false

[openai]
api_key = "sk-..."

[home-gpu]
url = "http://192.168.1.20:8000/v1"
temperature = 0.7

[colab]
url = "http://localhost:8000/v1"
api_key = "..."
```

| Key | Meaning |
|---|---|
| `url` | the server's address; a URL that ends in `/v1` is an OpenAI-compatible server, any other is Ollama. Needed for a name of your own |
| `api_key` | the key sent as a bearer token |
| `think` | whether thinking models reason before they answer; on by default |
| `temperature` | a number, or `"auto"` for each model card's temperature |
| `context` | the context window in tokens, used when the server does not report one. `deepseek` defaults to 1,000,000; Anthropic, vLLM and Edge-LLM report their own |
| `search_engine_url` | the SearXNG instance for web search, outside any table |

When a provider is in use, the changes you make in `/settings` are saved to its
table. Flags such as `--temperature`, `--no-think`, `--searxng-url` and
`--api-key-file` apply to one run and take precedence over the file. A server
flag (`--openai-url` or `--ollama-url`) takes precedence over every provider.

For scripts, the same changes are available as commands:

```sh
openbatrangs provider list                                   # names, URLs, and whether each has a key
echo "$DEEPSEEK_API_KEY" | openbatrangs provider add deepseek
openbatrangs provider add home-gpu --url http://192.168.1.20:8000/v1
openbatrangs provider remove home-gpu
openbatrangs --provider deepseek "fix the failing test"
```

`provider add` asks for the key without showing it, or reads it from standard
input when you pipe it. A task run with several providers in the file needs
`--provider` or `OPENBATRANGS_PROVIDER`.

## Terminal UI commands

| Command | Effect |
|---|---|
| `/help` | list the commands |
| `/status` | show the current settings and model |
| `/mode agent\|plan\|chat` | switch between every tool, read-only planning and plain chat |
| `/model <name>` | switch to another model |
| `/models` | open the model picker |
| `/provider [name]` | switch to a provider, or open the list to choose or add one |
| `/read-only` | turn read-only mode on or off |
| `/confirm` | turn the prompt before writes and commands on or off |
| `/yolo` | turn off every prompt |
| `/thinking on\|off` | show or hide the model's reasoning |
| `/steps <n>\|off` | set or remove the step limit |
| `/temperature <t>\|auto` | set the sampling temperature, or go back to the model card's |
| `/settings` | a dialog with a temperature slider and thinking on or off |
| `/cwd <path>` | change the project folder |
| `/perf` | show or hide the performance panel |
| `/mouse on\|off` | use the mouse wheel, the scrollbar and drag to copy, or the terminal's own text selection |
| `/clear` | clear the transcript |
| `/pull <tag>`, `/setup`, `/doctor` | download a model, install Ollama, or check it (Ollama only) |
| `/exit`, `/quit` | leave openbatrangs |

Press Ctrl+C to stop a running task, then type a correction to continue the same
conversation.

To start a new line in the input, type `\` and press Enter, which works in every
terminal without setup. Alt+Enter and Ctrl+J work too. On a Mac, Option+Enter
works once Option sends Esc: in iTerm2, Settings › Profiles › Keys › Left Option
key › Esc+; in Terminal.app, Settings › Profiles › Keyboard › Use Option as Meta key.

Shift+Enter starts a new line only where the terminal reports it apart from Enter:
kitty, WezTerm, Ghostty, and iTerm2 with "Report keys using CSI u" turned on. GNOME
Terminal, Terminal.app and tmux send Shift+Enter as the same byte as Enter, so no
program can tell them apart. tmux 3.5 and later can report it with these lines in
`~/.tmux.conf`:

```
set -s extended-keys on
set -s extended-keys-format csi-u
```

Drag across the transcript to copy text. The copy reaches your clipboard through
the terminal's OSC 52 support, which also works over SSH:

| Terminal | Setup |
|---|---|
| iTerm2 | Settings › General › Selection › turn on "Applications in terminal may access clipboard" |
| kitty, WezTerm, Ghostty, Windows Terminal | works without setup |
| tmux | the copy also goes to `tmux load-buffer -w`, so tmux 3.2 and later pass it on to the outer terminal |
| Terminal.app | has no OSC 52; use `/mouse off`, then the terminal's own selection |

On macOS, the performance panel stays empty. Its GPU figures are read from
`tegrastats` or `nvidia-smi`, and its CPU and memory figures from `/proc`.

## Development

```sh
cargo test
cargo clippy --all-targets
cargo llvm-cov --summary-only               # line coverage
```

For the development setup and the pull request guidelines, see
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

openbatrangs is licensed under the [GNU Affero General Public License v3.0](LICENSE).
