# Task 02: `ring_wal`

Fix all bugs in this binary framed write-ahead log (WAL) crate and implement
the missing compaction support so both `cargo test` and
`cargo clippy --all-targets -- -D warnings` pass with zero warnings.

Requirements:
- Binary frame wire layout: `[len: u32 LE][crc32: u32 LE][seq: u64 LE][payload: len bytes]`,
  where `crc32` is standard IEEE CRC-32 (`0xEDB8_8320`) computed over `[seq LE bytes || payload]`.
- Corrupt frames mid-log must return `WalError::CorruptFrame { offset }`.
- A truncated / torn tail at EOF on `Wal::open` must truncate the file back to the last
  valid frame boundary and continue assigning monotonic sequence numbers cleanly.
- `Wal::compact_through(seq)` must rewrite the log atomically (via temp file + rename)
  retaining only records with `record.seq > seq`, preserving `next_seq`.
- Keep edits targeted (`edit_file` on existing files). Do not modify `tests/wal.rs`.
