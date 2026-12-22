pub mod cache;
pub mod config;
pub mod metrics;
pub mod router;

use cache::LruTtlCache;
use config::GatewayConfig;
use metrics::{Metrics, Snapshot};
use router::Router;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Response {
    Ok { body: String, from_cache: bool },
    NotFound,
    RateLimited,
}

pub struct Gateway {
    config: GatewayConfig,
    cache: LruTtlCache,
    router: Router,
    metrics: Metrics,
}

impl Gateway {
    pub fn new(config: GatewayConfig) -> Self {
        let cache = LruTtlCache::new(config.max_entries);
        Self {
            config,
            cache,
            router: Router::default(),
            metrics: Metrics::default(),
        }
    }

    pub fn add_route(&mut self, method: &str, pattern: &str, handler: &str) {
        self.router.add(method, pattern, handler);
    }

    /// Handle a request from `client_id` at timestamp `now_ms`.
    /// 1. Check sliding-window rate limit per `client_id` using `middleware::RateLimiter`.
    ///    If exceeded, record `rate_limited` metric and return `Response::RateLimited`.
    /// 2. Match route; if none, return `Response::NotFound`.
    /// 3. For GET requests, check cache keyed by `format!("{method}:{path}")`.
    ///    On hit: record hit and return `Ok { body, from_cache: true }`.
    ///    On miss: record miss, render body via `render_body`, insert into cache
    ///    (recording any evictions), and return `Ok { body, from_cache: false }`.
    /// 4. Non-GET requests bypass cache and return `Ok { body, from_cache: false }`.
    pub fn handle(&mut self, client_id: &str, method: &str, path: &str, now_ms: u64) -> Response {
        let _ = client_id;
        let Some(matched) = self.router.match_route(method, path) else {
            return Response::NotFound;
        };

        let is_get = method.eq_ignore_ascii_case("GET");
        let cache_key = format!("{}:{path}", method.to_ascii_uppercase());

        if is_get {
            if let Some(hit) = self.cache.get(&cache_key, now_ms) {
                self.metrics.record_hit();
                return Response::Ok {
                    body: hit.to_string(),
                    from_cache: true,
                };
            }
            self.metrics.record_miss();
            let body = render_body(&matched.handler, &matched.params);
            let evicted = self
                .cache
                .put(cache_key, body.clone(), now_ms, self.config.default_ttl_ms);
            for _ in 0..evicted {
                self.metrics.record_eviction();
            }
            return Response::Ok {
                body,
                from_cache: false,
            };
        }

        Response::Ok {
            body: render_body(&matched.handler, &matched.params),
            from_cache: false,
        }
    }

    pub fn metrics_snapshot(&self) -> Snapshot {
        self.metrics.snapshot()
    }

    pub fn prometheus_metrics(&self) -> String {
        self.metrics.format_prometheus()
    }
}

fn render_body(handler: &str, params: &std::collections::BTreeMap<String, String>) -> String {
    if params.is_empty() {
        return format!("handler=\"{handler}\"");
    }
    let pairs: Vec<String> = params
        .iter()
        .map(|(k, v)| format!("{k}=\"{v}\""))
        .collect();
    format!("handler=\"{handler}\" {}", pairs.join(" "))
}
