# Task 03: `sched_dag`

Fix all bugs across this deterministic DAG task scheduler crate so both
`cargo test` and `cargo clippy --all-targets -- -D warnings` pass with zero
warnings.

Requirements:
- `Dag::validate` must reject unknown dependencies (`GraphError::MissingDependency`)
  and cycles (`GraphError::CycleDetected`) including 2-node and 3-node cycles.
- `ReadyQueue::pop` must yield the highest-priority task first, breaking ties
  lexicographically by task id (`"a"` before `"b"`).
- `Scheduler::report_failure(id)` must retry the task (re-enqueueing it as
  ready) while `attempts <= max_retries`; once retries are exhausted, mark the
  task `Failed` and transitively mark all downstream dependents `Cancelled`.
- `Scheduler::report_success(id)` must mark the task `Succeeded` and enqueue
  every downstream dependent whose dependencies have all `Succeeded`.
- Keep edits targeted (`edit_file` on existing files). Do not modify `tests/scheduler.rs`.
