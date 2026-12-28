use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, PartialEq, Eq)]
struct QueueItem {
    id: String,
    priority: u32,
}

impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic priority queue: highest priority first, then lexicographically smallest id.
#[derive(Debug, Default)]
pub struct ReadyQueue {
    heap: BinaryHeap<QueueItem>,
}

impl ReadyQueue {
    pub fn push(&mut self, id: String, priority: u32) {
        self.heap.push(QueueItem { id, priority });
    }

    pub fn pop(&mut self) -> Option<String> {
        self.heap.pop().map(|item| item.id)
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}
