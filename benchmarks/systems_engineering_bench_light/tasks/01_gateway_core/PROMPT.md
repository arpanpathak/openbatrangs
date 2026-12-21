# Task 01: `gateway_core`

Fix all bugs across this multi-file Rust gateway crate, implement the missing
`src/middleware.rs` sliding-window `RateLimiter` and wire it into `Gateway`,
and ensure both `cargo test` and `cargo clippy --all-targets -- -D warnings`
pass with zero warnings.

Requirements:
- Keep edits targeted (`edit_file` on existing files; `write_file` for new `src/middleware.rs`).
- Do not modify `tests/engine.rs`.
- Both `cargo test` and `cargo clippy --all-targets -- -D warnings` must exit 0.
