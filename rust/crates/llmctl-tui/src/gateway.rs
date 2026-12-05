//! The LiteLLM gateway route that serves a model, for Inspect (owner decision 4).

/// The gateway every machine reaches at the same address.
pub const GATEWAY: &str = "http://127.0.0.1:4000";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatewayRoute {
    /// The name a client sends as `model`.
    pub name: String,
    /// The upstream model ID without the provider prefix.
    pub upstream: String,
    /// The llmctl host that serves it.
    pub host: String,
}

/// Routes from the gateway config; empty when the file is absent (as on the Macs).
pub fn load_routes() -> Vec<GatewayRoute> {
    let path = std::env::var_os("CCL_LITELLM_CONFIG").map(std::path::PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join("AI/llm-router/litellm/config.yaml"))
    });
    path.and_then(|p| std::fs::read_to_string(p).ok()).map(|t| parse_routes(&t)).unwrap_or_default()
}

/// Read only `model_name`, `litellm_params.model` and `model_info.node` of each route.
pub fn parse_routes(text: &str) -> Vec<GatewayRoute> {
    let Ok(doc) = serde_yaml::from_str::<serde_yaml::Value>(text) else { return Vec::new() };
    let Some(list) = doc.get("model_list").and_then(|l| l.as_sequence()) else { return Vec::new() };
    list.iter()
        .filter_map(|row| {
            let name = row.get("model_name")?.as_str()?;
            let model = row.get("litellm_params")?.get("model")?.as_str()?;
            let node = row.get("model_info").and_then(|i| i.get("node")).and_then(|n| n.as_str()).unwrap_or("desktop");
            Some(GatewayRoute {
                name: name.to_string(),
                // LiteLLM prefixes the provider: "openai/qwen35b-m1".
                upstream: model.split_once('/').map_or(model, |(_, m)| m).to_string(),
                host: if node == "desktop" { "workstation".into() } else { node.to_string() },
            })
        })
        .collect()
}

/// The first route for `model` on `host`: the config lists the main role names first.
pub fn route_for<'a>(routes: &'a [GatewayRoute], host: &str, model: &str) -> Option<&'a GatewayRoute> {
    routes.iter().find(|r| r.host == host && r.upstream == model)
}

/// A one-line request through the gateway; the key stays in the caller's environment.
pub fn curl_line(route: &str) -> String {
    format!(
        "curl -s {GATEWAY}/v1/chat/completions -H \"Authorization: Bearer $LLM_GATEWAY_KEY\" -H 'Content-Type: application/json' -d '{{\"model\":\"{route}\",\"max_tokens\":16,\"messages\":[{{\"role\":\"user\",\"content\":\"Reply with just OK.\"}}]}}'"
    )
}

/// OSC 52: the terminal puts the text on the system clipboard, also over SSH.
pub fn osc52(text: &str) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::new();
    for c in text.as_bytes().chunks(3) {
        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            b64.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    format!("\x1b]52;c;{b64}\x07")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_match_by_host_and_upstream() {
        let routes = parse_routes(
            "model_list:\n  - model_name: fast\n    litellm_params: {model: openai/qwen35b-m1, api_base: x}\n    model_info: {node: mbp2}\n  - model_name: local\n    litellm_params: {model: openai/qwen4-35b}\n  - model_name: qwen35b-m1\n    litellm_params: {model: openai/qwen35b-m1}\n    model_info: {node: mbp2}\n",
        );
        assert_eq!(route_for(&routes, "mbp2", "qwen35b-m1").map(|r| r.name.as_str()), Some("fast"));
        assert_eq!(route_for(&routes, "workstation", "qwen4-35b").map(|r| r.name.as_str()), Some("local"));
        assert!(route_for(&routes, "m5", "qwen35b-m1").is_none());
        assert!(parse_routes("not: [yaml").is_empty());
    }

    #[test]
    fn osc52_is_base64() {
        assert_eq!(osc52("Man"), "\x1b]52;c;TWFu\x07");
        assert_eq!(osc52("Ma"), "\x1b]52;c;TWE=\x07");
        assert_eq!(osc52("M"), "\x1b]52;c;TQ==\x07");
    }
}
