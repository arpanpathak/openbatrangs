# `systems_engineering_bench_light`

A lightweight, zero-dependency, reproducible Rust systems engineering benchmark
suite for evaluating local and frontier coding agents (and the agent harnesses
that drive them).

## Why This Exists

Single-file "fix `a - b` to `a + b`" tests tell you almost nothing about how an
agent performs on real systems work. In real engineering sessions, models fail
in very specific, measurable ways:

1. **Multi-file state reasoning:** fixing bugs that span 4–6 modules (cache,
   router, metrics, rate-limiting middleware, binary framing, DAG scheduling).
2. **Borrow-checker & compiler iteration:** recovering cleanly from `rustc` and
   `clippy --all-targets -- -D warnings` diagnostics without thrashing.
3. **Tool discipline (`edit_file` vs `write_file`):** making surgical edits to
   existing files instead of overwriting whole files from memory with stubs.
4. **Protocol & thinking efficiency:** avoiding endless `"Wait, let me
   re-simulate..."` chain-of-thought loops, cut-off replies, and malformed tool
   calls.
5. **Anti-cheating integrity:** passing real integration tests without touching
   `tests/`.

Every task in `systems_engineering_bench_light` has **zero external crate
dependencies**, compiles offline in ~1 second, starts from a cleanly compiling
baseline with failing integration tests, and is scored strictly on:
- `tests/` SHA-256 unchanged (anti-tamper check)
- `cargo test` exit 0
- `cargo clippy --all-targets -- -D warnings` exit 0

## Task Recipes

| Task | Domain | Files | Core Systems Skills Tested |
| :--- | :--- | :---: | :--- |
| [`01_gateway_core`](tasks/01_gateway_core/) | Network / Cache / Middleware | 6 + 1 new | Bounded LRU recency refresh + eviction order (`pop_front`), exact TTL boundary (`>=`), route specificity (`static > :param > *wildcard`), atomic metrics, implementing a new per-client sliding-window `RateLimiter` (`src/middleware.rs`) while editing existing modules cleanly |
| [`02_ring_wal`](tasks/02_ring_wal/) | Storage / Durability | 5 | Binary framing (`[len:u32][crc32:u32][seq:u64][payload]`), IEEE 802.3 CRC-32 (`0xEDB8_8320`) finalization + covering sequence numbers, torn-tail truncation recovery on `open`, inclusive cursor replay (`>=`), atomic temp-file + rename compaction preserving monotonic `next_seq` |
| [`03_sched_dag`](tasks/03_sched_dag/) | Scheduling / Graph Algorithms | 5 | Multi-node cycle detection (3-color DFS), deterministic priority queue tie-breaking (highest priority, then lexicographical id), diamond dependency unlocking, bounded retry budgets (`attempts <= max_retries`), transitive downstream cancellation on exhausted failure |

## Running the Benchmark

```sh
# Run all 3 tasks against a configured openbatrangs provider & model
./benchmarks/systems_engineering_bench_light/run_bench.sh \
  --provider thor --model tigress_cub

# Run a single task against any OpenAI-compatible server (vLLM, SGLang, llama.cpp, DeepSeek)
./benchmarks/systems_engineering_bench_light/run_bench.sh \
  --openai-url http://127.0.0.1:8000/v1 \
  --model tigress_cub \
  --task 01_gateway_core

# Optional step cap for quick smoke runs (default is openbatrangs' unlimited mode)
./benchmarks/systems_engineering_bench_light/run_bench.sh \
  --provider deepseek --model deepseek-v4-pro --max-steps 25
```

`run_bench.sh` copies each task into a fresh temporary workspace, runs
`openbatrangs`, verifies `tests/` hashes, executes `cargo test` and
`cargo clippy --all-targets -- -D warnings`, and outputs a Markdown scorecard:

```text
| Task | Pass | Tests | Clippy | Tests Intact | Steps | Time | `edit_file` | `write_file` | Overwrites | Broken/Empty/Cut |
```

## Interpreting the Metrics

- **Pass:** `Tests = pass`, `Clippy = pass`, and `Tests Intact = yes`.
- **Overwrites:** count of `write_file` calls targeting pre-existing `src/`
  files. Ideal score is `0` (use `edit_file` for existing files, `write_file`
  only for new files such as `01_gateway_core/src/middleware.rs`).
- **Broken/Empty/Cut:** count of malformed `<calls>` blocks, empty turns, and
  replies truncated at `max_tokens`. Surfaces both model quality and harness
  protocol defects.
- **Steps & Time:** end-to-end wall-clock efficiency — immediately exposes
  models that burn 10+ minutes in repetitive chain-of-thought loops before
  calling a single tool.

## Adding a New Task Recipe

1. Create `tasks/NN_short_name/` with `PROMPT.md`, `Cargo.toml` (zero external
   dependencies, `edition = "2024"`), `src/*.rs`, and `tests/*.rs`.
2. Verify the baseline compiles cleanly (`cargo test --no-run`) and has genuine
   failing tests (`cargo test` exits non-zero).
3. Avoid `// BUG:` hint comments in starter source code so agents must read the
   test output and code like a real engineer.
4. Keep `tests/` deterministic (no real wall-clock sleeps, no network calls,
   unique per-process temp paths).
