use gateway_core::config::GatewayConfig;
use gateway_core::{Gateway, Response};

fn gateway_with_routes() -> Gateway {
    let mut gw = Gateway::new(GatewayConfig {
        max_entries: 2,
        default_ttl_ms: 500,
        rate_limit_per_window: 3,
        rate_window_ms: 1_000,
    });
    gw.add_route("GET", "/files/*filepath", "serve_file");
    gw.add_route("GET", "/users/:id", "get_user");
    gw.add_route("GET", "/users/me", "get_current_user");
    gw.add_route("POST", "/users/:id", "update_user");
    gw
}

#[test]
fn static_route_beats_param_route_and_wildcard_captures_tail() {
    let mut gw = gateway_with_routes();

    assert_eq!(
        gw.handle("c1", "GET", "/users/me", 100),
        Response::Ok {
            body: "handler=\"get_current_user\"".to_string(),
            from_cache: false,
        }
    );
    assert_eq!(
        gw.handle("c2", "GET", "/users/42", 100),
        Response::Ok {
            body: "handler=\"get_user\" id=\"42\"".to_string(),
            from_cache: false,
        }
    );
    assert_eq!(
        gw.handle("c3", "GET", "/files/docs/api/v1.md", 100),
        Response::Ok {
            body: "handler=\"serve_file\" filepath=\"docs/api/v1.md\"".to_string(),
            from_cache: false,
        }
    );
    assert_eq!(gw.handle("c3", "GET", "/files", 100), Response::NotFound);
}

#[test]
fn lru_evicts_least_recently_used_and_tracks_eviction_metric() {
    let mut gw = gateway_with_routes();

    gw.handle("c1", "GET", "/users/1", 100);
    gw.handle("c1", "GET", "/users/2", 110);
    assert_eq!(
        gw.handle("c1", "GET", "/users/1", 120),
        Response::Ok {
            body: "handler=\"get_user\" id=\"1\"".to_string(),
            from_cache: true,
        }
    );
    gw.handle("c2", "GET", "/users/3", 130);

    assert_eq!(
        gw.handle("c2", "GET", "/users/1", 140),
        Response::Ok {
            body: "handler=\"get_user\" id=\"1\"".to_string(),
            from_cache: true,
        }
    );
    assert_eq!(
        gw.handle("c2", "GET", "/users/2", 150),
        Response::Ok {
            body: "handler=\"get_user\" id=\"2\"".to_string(),
            from_cache: false,
        }
    );

    let snap = gw.metrics_snapshot();
    assert_eq!(snap.hits, 2);
    assert_eq!(snap.misses, 4);
    assert_eq!(snap.evictions, 2);
}

#[test]
fn ttl_expires_at_exact_boundary() {
    let mut gw = gateway_with_routes();

    gw.handle("c1", "GET", "/users/7", 1_000);
    assert_eq!(
        gw.handle("c1", "GET", "/users/7", 1_499),
        Response::Ok {
            body: "handler=\"get_user\" id=\"7\"".to_string(),
            from_cache: true,
        }
    );
    assert_eq!(
        gw.handle("c1", "GET", "/users/7", 1_500),
        Response::Ok {
            body: "handler=\"get_user\" id=\"7\"".to_string(),
            from_cache: false,
        }
    );
}

#[test]
fn sliding_window_rate_limiter_enforces_per_client_limit() {
    let mut gw = gateway_with_routes();

    assert!(matches!(
        gw.handle("alice", "GET", "/users/1", 100),
        Response::Ok { .. }
    ));
    assert!(matches!(
        gw.handle("alice", "GET", "/users/1", 200),
        Response::Ok { .. }
    ));
    assert!(matches!(
        gw.handle("alice", "GET", "/users/1", 300),
        Response::Ok { .. }
    ));
    assert_eq!(
        gw.handle("alice", "GET", "/users/1", 400),
        Response::RateLimited
    );
    assert!(matches!(
        gw.handle("bob", "GET", "/users/1", 400),
        Response::Ok { .. }
    ));
    assert!(matches!(
        gw.handle("alice", "GET", "/users/1", 1_100),
        Response::Ok { .. }
    ));

    let snap = gw.metrics_snapshot();
    assert_eq!(snap.rate_limited, 1);
}

#[test]
fn post_bypasses_cache_and_prometheus_format_matches_snapshot() {
    let mut gw = gateway_with_routes();

    assert_eq!(
        gw.handle("c1", "POST", "/users/9", 100),
        Response::Ok {
            body: "handler=\"update_user\" id=\"9\"".to_string(),
            from_cache: false,
        }
    );
    assert_eq!(
        gw.handle("c1", "POST", "/users/9", 110),
        Response::Ok {
            body: "handler=\"update_user\" id=\"9\"".to_string(),
            from_cache: false,
        }
    );
    let prom = gw.prometheus_metrics();
    assert!(prom.contains("gateway_hits 0"));
    assert!(prom.contains("gateway_misses 0"));
    assert!(prom.contains("gateway_evictions 0"));
    assert!(prom.contains("gateway_rate_limited 0"));
}
