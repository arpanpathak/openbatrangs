//! Detects a model that repeats the same tool call with the same result.
//!
//! Both agent loops pass every tool result through a [`RepeatGuard`].
//! Consecutive identical `(name, arguments, result)` calls are counted, and
//! identical failing/rejected calls are also tracked across steps until a file
//! mutation succeeds (`record_progress`) so alternating `read_file` and
//! failing `edit_file` calls or multi-call turns cannot bypass the guard.
//! From the third repeat on, the result carries a warning note; the fifth
//! stops the run.

use crate::constants::agent::{REPEATED_CALL_LIMIT, REPEATED_CALL_WARNING};
use anyhow::{Result, ensure};
use std::collections::HashMap;

/// One tool call and the result it returned.
#[derive(Clone, Hash, PartialEq, Eq)]
struct CallRecord {
    /// Tool name.
    name: String,
    /// Tool arguments as JSON text.
    arguments: String,
    /// Result text the tool returned.
    result: String,
}

/// Counts repeated tool calls: consecutive identical calls, plus repeated
/// identical failures since the last successful file mutation.
#[derive(Default)]
pub(super) struct RepeatGuard {
    /// The most recent tool call.
    last_call: Option<CallRecord>,
    /// Number of consecutive identical calls ending with `last_call`.
    repeats: usize,
    /// Identical failing/rejected calls seen since the last file mutation.
    failure_counts: HashMap<CallRecord, usize>,
    /// Whether any call reached the limit; stays set once it does.
    reached_limit: bool,
}

impl RepeatGuard {
    /// Record a successful tool call and return the result text the model
    /// should see, with a warning note once consecutive repeats reach the
    /// warning threshold.
    pub(super) fn model_result(&mut self, name: &str, arguments: &str, result: &str) -> String {
        let call = CallRecord {
            name: name.to_string(),
            arguments: arguments.to_string(),
            result: result.to_string(),
        };

        self.count_consecutive(call);

        with_repeat_note(result, self.repeats, true)
    }

    /// Record a failing or rejected tool call. Counted both consecutively and
    /// across interleaved read/test turns until [`Self::record_progress`] runs.
    pub(super) fn model_failure(&mut self, name: &str, arguments: &str, result: &str) -> String {
        let call = CallRecord {
            name: name.to_string(),
            arguments: arguments.to_string(),
            result: result.to_string(),
        };

        let failure_entry = self.failure_counts.entry(call.clone()).or_insert(0);
        *failure_entry += 1;
        let failure_repeats = *failure_entry;
        self.count_consecutive(call);
        self.reached_limit |= failure_repeats >= REPEATED_CALL_LIMIT;

        let is_consecutive = self.repeats >= failure_repeats;
        with_repeat_note(result, self.repeats.max(failure_repeats), is_consecutive)
    }

    /// Clear accumulated failure counts after a successful file mutation,
    /// since workspace state changed and later retries are no longer stuck.
    pub(super) fn record_progress(&mut self) {
        self.failure_counts.clear();
    }

    /// `next` while no call reached the limit; an error that stops the run
    /// once one did.
    pub(super) fn allow<T>(&self, next: T) -> Result<T> {
        ensure!(
            !self.reached_limit,
            "stopped: the model repeated the same tool call {REPEATED_CALL_LIMIT} times"
        );

        Ok(next)
    }

    /// Count `call` as a consecutive repeat of `last_call`, or start a new run.
    fn count_consecutive(&mut self, call: CallRecord) {
        let is_repeat = self.last_call.as_ref() == Some(&call);

        self.repeats = match is_repeat {
            true => self.repeats + 1,
            false => 1,
        };
        self.reached_limit |= self.repeats >= REPEATED_CALL_LIMIT;
        self.last_call = Some(call);
    }
}

/// `result` with a note about the repeats once `repeats` reaches the warning
/// count.
fn with_repeat_note(result: &str, repeats: usize, is_consecutive: bool) -> String {
    if repeats < REPEATED_CALL_WARNING {
        return result.to_string();
    }

    let cadence = match is_consecutive {
        true => format!("same result {repeats} times in a row"),
        false => format!("same failure {repeats} times without workspace progress"),
    };

    format!(
        "{result}\n\nNote: this same tool call has returned the {cadence}. \
         Read the file again or change your approach instead of repeating it."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The result text the model sees for `count` identical calls in a row.
    fn results_of_identical_calls(guard: &mut RepeatGuard, count: usize) -> Vec<String> {
        (0..count)
            .map(|_call| guard.model_result("edit_file", r#"{"path":"a.rs"}"#, "no match"))
            .collect()
    }

    #[test]
    fn the_third_identical_call_carries_a_note() {
        let mut guard = RepeatGuard::default();

        let results = results_of_identical_calls(&mut guard, 3);

        assert_eq!(results[0], "no match");
        assert_eq!(results[1], "no match");
        assert!(results[2].starts_with("no match\n\nNote:"));
        assert!(results[2].contains("same result 3 times in a row"));
        assert!(results[2].contains("Read the file again"));
        assert!(guard.allow(()).is_ok());
    }

    #[test]
    fn the_fifth_identical_call_stops_the_run() {
        let mut guard = RepeatGuard::default();

        results_of_identical_calls(&mut guard, 5);

        let error = guard.allow(()).err().map(|error| error.to_string());
        assert_eq!(
            error.as_deref(),
            Some("stopped: the model repeated the same tool call 5 times")
        );
    }

    #[test]
    fn a_different_successful_call_resets_the_consecutive_count() {
        let mut guard = RepeatGuard::default();
        results_of_identical_calls(&mut guard, 4);

        let other = guard.model_result("read_file", r#"{"path":"a.rs"}"#, "fn main() {}");
        let results = results_of_identical_calls(&mut guard, 2);

        assert_eq!(other, "fn main() {}");
        assert_eq!(results, ["no match", "no match"]);
        assert!(guard.allow(()).is_ok());
    }

    #[test]
    fn alternating_reads_do_not_hide_a_stuck_edit_failure_loop() {
        let mut guard = RepeatGuard::default();

        for step in 1..=5 {
            guard.model_result("read_file", r#"{"path":"a.rs"}"#, "fn main() {}");
            let result = guard.model_failure("edit_file", r#"{"path":"a.rs"}"#, "no match");
            assert_eq!(result.contains("Note:"), step >= 3);
        }

        assert!(guard.allow(()).is_err());
    }

    #[test]
    fn recording_progress_resets_accumulated_failure_counts() {
        let mut guard = RepeatGuard::default();

        for _ in 0..4 {
            guard.model_result("read_file", r#"{"path":"a.rs"}"#, "fn main() {}");
            guard.model_failure("edit_file", r#"{"path":"a.rs"}"#, "no match");
        }

        guard.record_progress();
        let next = guard.model_failure("edit_file", r#"{"path":"a.rs"}"#, "no match");

        assert_eq!(next, "no match");
        assert!(guard.allow(()).is_ok());
    }

    #[test]
    fn the_stop_stays_after_progress_or_another_call() {
        let mut guard = RepeatGuard::default();
        results_of_identical_calls(&mut guard, 5);

        guard.record_progress();
        guard.model_result("read_file", "{}", "text");

        assert!(guard.allow(()).is_err());
    }
}
