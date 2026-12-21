#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub max_entries: usize,
    pub default_ttl_ms: u64,
    pub rate_limit_per_window: usize,
    pub rate_window_ms: u64,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            max_entries: 4,
            default_ttl_ms: 1_000,
            rate_limit_per_window: 5,
            rate_window_ms: 1_000,
        }
    }
}
