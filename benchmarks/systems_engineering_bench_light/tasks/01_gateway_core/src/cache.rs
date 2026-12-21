use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
struct Entry {
    value: String,
    expires_at_ms: u64,
}

/// Bounded LRU cache with millisecond TTL.
#[derive(Debug)]
pub struct LruTtlCache {
    capacity: usize,
    entries: HashMap<String, Entry>,
    order: VecDeque<String>,
}

impl LruTtlCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Look up `key` at timestamp `now_ms`.
    /// Must return None and remove the entry if `now_ms >= expires_at_ms`.
    /// On hit, must refresh recency so recently read keys are not evicted first.
    pub fn get(&mut self, key: &str, now_ms: u64) -> Option<&str> {
        let expired = self
            .entries
            .get(key)
            .is_some_and(|e| now_ms > e.expires_at_ms);
        if expired {
            self.remove(key);
            return None;
        }
        self.entries.get(key).map(|e| e.value.as_str())
    }

    /// Insert or update `key` with `ttl_ms`. Returns number of evicted live entries.
    pub fn put(&mut self, key: String, value: String, now_ms: u64, ttl_ms: u64) -> usize {
        self.purge_expired(now_ms);
        let mut evicted = 0;

        if self.entries.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else if self.entries.len() >= self.capacity {
            if let Some(victim) = self.order.pop_back() {
                self.entries.remove(&victim);
                evicted += 1;
            }
        }

        self.order.push_back(key.clone());
        self.entries.insert(
            key,
            Entry {
                value,
                expires_at_ms: now_ms.saturating_add(ttl_ms),
            },
        );
        evicted
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn remove(&mut self, key: &str) {
        self.entries.remove(key);
        self.order.retain(|k| k != key);
    }

    fn purge_expired(&mut self, now_ms: u64) {
        let expired: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, e)| now_ms >= e.expires_at_ms)
            .map(|(k, _)| k.clone())
            .collect();
        for key in expired {
            self.remove(&key);
        }
    }
}
