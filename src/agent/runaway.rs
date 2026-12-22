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

/// Whether `text` ends in a short periodic loop (`1..=32` bytes over the last
/// [`LOOP_BYTES`] bytes) or a repeated longer unit (`33..=512` bytes repeated
/// at least [`LONG_MIN_REPEATS`] consecutive times spanning at least
/// [`LOOP_BYTES`] bytes).
pub(super) fn ends_in_a_loop(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < LOOP_BYTES {
        return false;
    }

    has_short_loop(bytes) || has_long_loop(bytes)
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
    fn ordinary_or_short_text_is_not_a_loop() {
        let prose = "The parser reads one line at a time and keeps the open block. "
            .chars()
            .cycle()
            .take(1_000)
            .collect::<String>()
            + " Then it writes the HTML for the block it closed.";
        let over_limit = "x".repeat(512) + "y";

        assert!(!ends_in_a_loop(&"^".repeat(399)));
        assert!(!ends_in_a_loop(&format!("{}!", "^".repeat(500))));
        assert!(!ends_in_a_loop(&prose));
        assert!(!ends_in_a_loop(&over_limit.repeat(4)));
    }
}
