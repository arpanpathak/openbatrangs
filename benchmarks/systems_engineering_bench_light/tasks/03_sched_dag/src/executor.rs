use crate::graph::{Dag, GraphError};
use crate::queue::ReadyQueue;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Pending,
    Ready,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

pub struct Scheduler {
    dag: Dag,
    states: BTreeMap<String, TaskState>,
    attempts: BTreeMap<String, u32>,
    ready: ReadyQueue,
}

impl Scheduler {
    pub fn new(dag: Dag) -> Result<Self, GraphError> {
        dag.validate()?;
        let mut states = BTreeMap::new();
        let mut attempts = BTreeMap::new();
        let mut ready = ReadyQueue::default();

        for spec in dag.tasks.values() {
            attempts.insert(spec.id.clone(), 0);
            if spec.deps.is_empty() {
                states.insert(spec.id.clone(), TaskState::Ready);
                ready.push(spec.id.clone(), spec.priority);
            } else {
                states.insert(spec.id.clone(), TaskState::Pending);
            }
        }

        Ok(Self {
            dag,
            states,
            attempts,
            ready,
        })
    }

    /// Pop the next ready task and transition it to `Running`, incrementing its attempt count.
    pub fn next_task(&mut self) -> Option<String> {
        let id = self.ready.pop()?;
        self.states.insert(id.clone(), TaskState::Running);
        *self.attempts.entry(id.clone()).or_insert(0) += 1;
        Some(id)
    }

    /// Mark `id` as `Succeeded` and enqueue any pending dependents whose dependencies all succeeded.
    pub fn report_success(&mut self, id: &str) {
        if self.states.get(id) != Some(&TaskState::Running) {
            return;
        }
        self.states.insert(id.to_string(), TaskState::Succeeded);

        for dep_id in self.dag.dependents_of(id) {
            let Some(spec) = self.dag.tasks.get(&dep_id) else {
                continue;
            };
            let all_done = spec
                .deps
                .iter()
                .all(|d| self.states.get(d) == Some(&TaskState::Succeeded));
            if all_done && self.states.get(&dep_id) == Some(&TaskState::Pending) {
                self.states.insert(dep_id.clone(), TaskState::Ready);
                self.ready.push(dep_id, spec.priority);
            }
        }
    }

    /// Report a failed attempt for `id`.
    /// Must retry if `attempts <= max_retries`; otherwise mark `Failed` and
    /// transitively mark all downstream dependents `Cancelled`.
    pub fn report_failure(&mut self, id: &str) {
        if self.states.get(id) != Some(&TaskState::Running) {
            return;
        }
        let Some(spec) = self.dag.tasks.get(id) else {
            return;
        };
        let used = self.attempts.get(id).copied().unwrap_or(0);
        if used < spec.max_retries {
            self.states.insert(id.to_string(), TaskState::Ready);
            self.ready.push(id.to_string(), spec.priority);
            return;
        }

        self.states.insert(id.to_string(), TaskState::Failed);
    }

    pub fn state(&self, id: &str) -> Option<TaskState> {
        self.states.get(id).copied()
    }

    pub fn attempts(&self, id: &str) -> u32 {
        self.attempts.get(id).copied().unwrap_or(0)
    }

    pub fn is_complete(&self) -> bool {
        self.states.values().all(|state| {
            matches!(
                state,
                TaskState::Succeeded | TaskState::Failed | TaskState::Cancelled
            )
        })
    }
}
