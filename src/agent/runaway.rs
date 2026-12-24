//! # Runaway output
//!
//! A model sometimes falls into a loop and writes one piece of text over and
//! over — either a short token/phrase (`^^^^^^`, `"wait, I should "`) or a
//! whole sentence/paragraph up to 512 bytes — until it reaches the output
//! limit. [`ends_in_a_loop`] finds such a loop at the end of the streamed
//! text, so the native loop can stop the request at once instead of streaming
//! thousands of copies into the transcript and the context.

/// Minimum bytes of repeated text at the end of a reply that count as a loop.
const LOOP_BYTES: usize = 400;

/// Longest short piece, in bytes, checked across [`LOOP_BYTES`].
const SHORT_MAX_PIECE_BYTES: usize = 32;

/// Longest sentence/paragraph piece, in bytes, whose repetition counts as a
/// loop (matching Thor's repeat guard).
const LONG_MAX_PIECE_BYTES: usize = 512;

/// Minimum consecutive repetitions required to classify a long piece
/// (`33..=512` bytes) as a loop.
const LONG_MIN_REPEATS: usize = 4;

/// Minimum consecutive completed lines sharing a long common prefix to
/// classify a semi-repetitive template loop (identical line prefix with only a
/// short varying suffix).
const TEMPLATE_LOOP_LINES: usize = 12;

/// Minimum common line-prefix length in bytes when the prefix also covers at
/// least [`TEMPLATE_MIN_PREFIX_PERCENT`] of the shortest line in the window.
const TEMPLATE_MIN_PREFIX_BYTES: usize = 32;

/// Common line-prefix length in bytes that triggers unconditionally across
/// [`TEMPLATE_LOOP_LINES`] consecutive lines.
const TEMPLATE_STRONG_PREFIX_BYTES: usize = 48;

/// Minimum share of the shortest line in the window covered by the common
/// prefix for [`TEMPLATE_MIN_PREFIX_BYTES`] to trigger.
const TEMPLATE_MIN_PREFIX_PERCENT: usize = 55;

/// Whether `text` ends in a short periodic loop (`1..=32` bytes over the last
/// [`LOOP_BYTES`] bytes), a repeated longer unit (`33..=512` bytes repeated at
/// least [`LONG_MIN_REPEATS`] consecutive times spanning at least
/// [`LOOP_BYTES`] bytes), or a degenerate template list of
/// [`TEMPLATE_LOOP_LINES`] consecutive lines sharing a long fixed prefix.
pub(super) fn ends_in_a_loop(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < LOOP_BYTES {
        return false;
    }

    has_short_loop(bytes) || has_long_loop(bytes) || has_repeated_line_prefix(text)
}

/// Whether the final [`TEMPLATE_LOOP_LINES`] completed non-empty lines all
/// begin with the same long fixed prefix, catching semi-repetitive list loops
/// where only a short trailing suffix changes on each line.
fn has_repeated_line_prefix(text: &str) -> bool {
    let Some((completed, _)) = text.rsplit_once('\n') else {
        return false;
    };
    let window: Vec<&[u8]> = completed
        .lines()
        .rev()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(TEMPLATE_LOOP_LINES)
        .map(str::as_bytes)
        .collect();
    if window.len() < TEMPLATE_LOOP_LINES {
        return false;
    }

    let prefix_len = common_prefix_len(&window);
    let min_len = window
        .iter()
        .map(|line| line.len())
        .min()
        .unwrap_or(1)
        .max(1);

    prefix_len >= TEMPLATE_STRONG_PREFIX_BYTES
        || (prefix_len >= TEMPLATE_MIN_PREFIX_BYTES
            && prefix_len * 100 >= min_len * TEMPLATE_MIN_PREFIX_PERCENT)
}

/// Byte length of the longest prefix shared by every slice in `lines`.
fn common_prefix_len(lines: &[&[u8]]) -> usize {
    let first = lines[0];
    lines[1..].iter().fold(first.len(), |limit, line| {
        first
            .iter()
            .zip(*line)
            .take(limit)
            .take_while(|(a, b)| a == b)
            .count()
    })
}

/// Whether the final [`LOOP_BYTES`] bytes repeat a unit of `1..=32` bytes.
fn has_short_loop(bytes: &[u8]) -> bool {
    let tail = &bytes[bytes.len() - LOOP_BYTES..];

    (1..=SHORT_MAX_PIECE_BYTES).any(|piece| repeats_every(tail, piece))
}

/// Whether `bytes` ends with at least [`LONG_MIN_REPEATS`] consecutive copies
/// (spanning at least [`LOOP_BYTES`] bytes) of a unit of `33..=512` bytes.
fn has_long_loop(bytes: &[u8]) -> bool {
    let last = bytes[bytes.len() - 1];
    let max_piece = LONG_MAX_PIECE_BYTES.min(bytes.len() / LONG_MIN_REPEATS);

    (SHORT_MAX_PIECE_BYTES + 1..=max_piece).any(|piece| {
        let span = (piece * LONG_MIN_REPEATS).max(LOOP_BYTES);
        bytes.len() >= span
            && bytes[bytes.len() - 1 - piece] == last
            && repeats_every(&bytes[bytes.len() - span..], piece)
    })
}

/// Whether every byte of `tail` equals the byte `piece` places before it.
fn repeats_every(tail: &[u8], piece: usize) -> bool {
    tail.iter()
        .zip(&tail[piece..])
        .all(|(earlier, later)| earlier == later)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_piece_repeated_for_400_bytes_is_a_loop() {
        assert!(ends_in_a_loop(&"^".repeat(400)));
        assert!(ends_in_a_loop(&format!(
            "Plan:\n{}",
            "wait, I should ".repeat(30)
        )));
        assert!(ends_in_a_loop(&"é".repeat(200)));
    }

    #[test]
    fn a_repeated_paragraph_up_to_512_bytes_is_a_loop() {
        let paragraph = "This is a repeated explanation paragraph that is longer than thirty-two bytes and keeps looping. ";
        let long_piece = "x".repeat(33) + "y";
        let big_block = "a".repeat(511) + "\n";

        assert!(ends_in_a_loop(&format!("Intro.\n{}", paragraph.repeat(5))));
        assert!(ends_in_a_loop(&long_piece.repeat(20)));
        assert!(ends_in_a_loop(&big_block.repeat(4)));
        assert!(
            !ends_in_a_loop(&paragraph.repeat(3)),
            "fewer than 4 repeats should not trigger"
        );
    }

    #[test]
    fn a_semi_repetitive_line_template_loop_is_detected() {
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
        ];
        let mut loop_text = String::from("Verification:\n");
        for target in targets {
            loop_text.push_str(&format!(
                "Finished release profile [unoptimized + debug] target(s) for {target}\n"
            ));
        }

        assert!(ends_in_a_loop(&loop_text));
    }

    #[test]
    fn ordinary_or_short_text_is_not_a_loop() {
        let prose = "The parser reads one line at a time and keeps the open block. "
            .chars()
            .cycle()
            .take(1_000)
            .collect::<String>()
            + " Then it writes the HTML for the block it closed.";
        let over_limit = "x".repeat(512) + "y";
        let imports = (0..20)
            .map(|i| format!("use crate::module_{i}::SomeLongTypeName{i};\n"))
            .collect::<String>();

        assert!(!ends_in_a_loop(&"^".repeat(399)));
        assert!(!ends_in_a_loop(&format!("{}!", "^".repeat(500))));
        assert!(!ends_in_a_loop(&prose));
        assert!(!ends_in_a_loop(&over_limit.repeat(4)));
        assert!(!ends_in_a_loop(&imports));
    }
}
