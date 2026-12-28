use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteMatch {
    pub handler: String,
    pub params: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct Route {
    method: String,
    pattern: String,
    handler: String,
}

#[derive(Debug, Default)]
pub struct Router {
    routes: Vec<Route>,
}

impl Router {
    pub fn add(&mut self, method: &str, pattern: &str, handler: &str) {
        self.routes.push(Route {
            method: method.to_ascii_uppercase(),
            pattern: pattern.to_string(),
            handler: handler.to_string(),
        });
    }

    /// Match `method` and `path`.
    /// Static routes must win over `:param` routes regardless of registration order.
    /// `:param` captures one path segment; `*rest` at the end captures one or more
    /// remaining segments joined by `/`.
    pub fn match_route(&self, method: &str, path: &str) -> Option<RouteMatch> {
        let method = method.to_ascii_uppercase();
        for route in &self.routes {
            if route.method != method {
                continue;
            }
            if let Some(params) = match_pattern(&route.pattern, path) {
                return Some(RouteMatch {
                    handler: route.handler.clone(),
                    params,
                });
            }
        }
        None
    }
}

fn match_pattern(pattern: &str, path: &str) -> Option<BTreeMap<String, String>> {
    let pat_segs: Vec<&str> = pattern
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    let path_segs: Vec<&str> = path
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();

    let mut params = BTreeMap::new();
    for (idx, seg) in pat_segs.iter().enumerate() {
        if let Some(name) = seg.strip_prefix('*') {
            let _ = (idx, name);
            return None;
        }
        let actual = *path_segs.get(idx)?;
        if let Some(name) = seg.strip_prefix(':') {
            params.insert(name.to_string(), actual.to_string());
        } else if *seg != actual {
            return None;
        }
    }

    if pat_segs.len() != path_segs.len() {
        return None;
    }

    Some(params)
}
