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

/// The gateway config and its path; `None` when the file is absent (as on the Macs).
pub fn config_text() -> Option<(std::path::PathBuf, String)> {
    let path = std::env::var_os("CCL_LITELLM_CONFIG").map(std::path::PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join("AI/llm-router/litellm/config.yaml"))
    })?;
    let text = std::fs::read_to_string(&path).ok()?;
    Some((path, text))
}

/// Routes from the gateway config; empty when the file is absent.
pub fn load_routes() -> Vec<GatewayRoute> {
    config_text().map(|(_, t)| parse_routes(&t)).unwrap_or_default()
}

/// Every route for the model inventory (`llmctl models`). A route with a
/// `node` runs on that host. Without one it runs on `gateway_host` when its
/// `api_base` is this machine, else at a cloud provider.
pub fn inventory_routes(text: &str, gateway_host: &str) -> Vec<llmctl_client::inventory::Route> {
    let Ok(doc) = serde_yaml::from_str::<serde_yaml::Value>(text) else { return Vec::new() };
    let Some(list) = doc.get("model_list").and_then(|l| l.as_sequence()) else { return Vec::new() };
    list.iter()
        .filter_map(|row| {
            let params = row.get("litellm_params")?;
            let model = params.get("model")?.as_str()?;
            let (prefix, upstream) = model.split_once('/').unwrap_or(("", model));
            let info = |key: &str| row.get("model_info").and_then(|i| i.get(key)).and_then(|v| v.as_str());
            // "http://api.z.ai/api/anthropic" -> "api.z.ai"
            let api_host = params.get("api_base").and_then(|b| b.as_str()).map(|b| {
                let rest = b.split_once("://").map_or(b, |(_, r)| r);
                rest.split(['/', ':']).next().unwrap_or(rest).to_string()
            });
            let here = api_host.as_deref().is_some_and(|h| h == "127.0.0.1" || h == "localhost");
            let host = match info("node") {
                Some("desktop") => Some("workstation".to_string()),
                Some(node) => Some(node.to_string()),
                None if here => Some(gateway_host.to_string()),
                None => None,
            };
            Some(llmctl_client::inventory::Route {
                name: row.get("model_name")?.as_str()?.to_string(),
                upstream: upstream.to_string(),
                provider: api_host.filter(|_| !here).unwrap_or_else(|| prefix.to_string()),
                host,
                engine: info("engine").map(String::from),
                port: params.get("api_base").and_then(|b| b.as_str()).filter(|_| here).and_then(|b| {
                    b.split_once("://").map_or(b, |(_, r)| r).split('/').next()?.rsplit_once(':')?.1.parse().ok()
                }),
                note: info("role").or(info("desc")).map(String::from),
            })
        })
        .collect()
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

/// The question a test prompt sends: short, so the answer costs a few tokens.
pub const TEST_QUESTION: &str = "Reply with just OK.";

#[derive(Debug, Clone, PartialEq)]
pub struct TestReply {
    pub answer: String,
    pub tokens: Option<u64>,
    pub secs: f64,
}

impl TestReply {
    /// One line for the footer: the answer, tokens and end-to-end speed.
    pub fn summary(&self, route: &str) -> String {
        let answer = if self.answer.trim().is_empty() { "(no text)".to_string() } else { format!("“{}”", self.answer.trim()) };
        match self.tokens {
            Some(n) if self.secs > 0.0 => format!(
                "test {route}: {answer} · {n} tokens in {:.2} s · {:.1} tok/s end to end",
                self.secs,
                n as f64 / self.secs
            ),
            _ => format!("test {route}: {answer} · {:.2} s · no token count", self.secs),
        }
    }
}

pub fn test_body(route: &str) -> String {
    serde_json::json!({
        "model": route,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": TEST_QUESTION}],
        // A fallback would answer from another model and hide a failure.
        "disable_fallbacks": true,
    })
    .to_string()
}

/// Read an OpenAI chat reply, or the gateway's error.
pub fn parse_reply(status: u16, body: &[u8], secs: f64) -> Result<TestReply, String> {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    if status != 200 {
        let why = v
            .pointer("/error/message")
            .and_then(|m| m.as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| String::from_utf8_lossy(body).chars().take(160).collect());
        return Err(format!("HTTP {status}: {}", why.lines().next().unwrap_or("")));
    }
    let msg = v.pointer("/choices/0/message").ok_or("the reply has no choices[0].message")?;
    let answer = msg.get("content").and_then(|c| c.as_str()).unwrap_or("").to_owned();
    let tokens = v.pointer("/usage/completion_tokens").and_then(|n| n.as_u64());
    Ok(TestReply { answer, tokens, secs })
}

/// Send one test prompt for `route` to the local gateway.
// shortcut: plain HTTP to 127.0.0.1:4000 only; upgrade if GATEWAY ever moves or needs TLS.
pub async fn test_prompt(route: String, limit: std::time::Duration) -> Result<TestReply, String> {
    use http_body_util::{BodyExt, Full, Limited};
    use hyper::body::Bytes;
    let started = std::time::Instant::now();
    let call = async {
        let stream = tokio::net::TcpStream::connect(("127.0.0.1", 4000))
            .await
            .map_err(|e| format!("gateway {GATEWAY} does not answer: {e}"))?;
        let (mut sender, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
            .await
            .map_err(|e| format!("gateway handshake failed: {e}"))?;
        let conn = tokio::spawn(conn);
        let mut req = hyper::Request::post("/v1/chat/completions")
            .header(hyper::header::HOST, "127.0.0.1:4000")
            .header(hyper::header::CONTENT_TYPE, "application/json");
        if let Ok(key) = std::env::var("LLM_GATEWAY_KEY") {
            req = req.header(hyper::header::AUTHORIZATION, format!("Bearer {key}"));
        }
        let req = req.body(Full::new(Bytes::from(test_body(&route)))).map_err(|e| e.to_string())?;
        let resp = sender.send_request(req).await.map_err(|e| format!("gateway request failed: {e}"))?;
        let status = resp.status().as_u16();
        let body = Limited::new(resp.into_body(), 1 << 20)
            .collect()
            .await
            .map_err(|e| format!("gateway reply unreadable: {e}"))?
            .to_bytes();
        conn.abort();
        parse_reply(status, &body, started.elapsed().as_secs_f64())
    };
    tokio::time::timeout(limit, call)
        .await
        .unwrap_or_else(|_| Err(format!("no answer within {} s", limit.as_secs())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reply_reads_answer_tokens_and_errors() {
        let ok = br#"{"choices":[{"message":{"content":"OK"}}],"usage":{"completion_tokens":2}}"#;
        let r = parse_reply(200, ok, 0.5).unwrap();
        assert_eq!(r, TestReply { answer: "OK".into(), tokens: Some(2), secs: 0.5 });
        assert_eq!(r.summary("fast"), "test fast: “OK” · 2 tokens in 0.50 s · 4.0 tok/s end to end");
        let err = br#"{"error":{"message":"Invalid model name\nmore"}}"#;
        assert_eq!(parse_reply(400, err, 0.1).unwrap_err(), "HTTP 400: Invalid model name");
        assert_eq!(parse_reply(502, b"bad gateway", 0.1).unwrap_err(), "HTTP 502: bad gateway");
        let thinking = br#"{"choices":[{"message":{"content":null}}],"usage":{"completion_tokens":64}}"#;
        assert!(parse_reply(200, thinking, 1.0).unwrap().summary("x").starts_with("test x: (no text) · 64 tokens"));
        assert!(test_body("fast").contains("\"disable_fallbacks\":true"));
    }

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
    fn inventory_routes_place_each_route_on_a_host_or_in_the_cloud() {
        let cfg = "model_list:\n- model_name: fast\n  litellm_params: {model: openai/qwen35b-m1, api_base: 'http://127.0.0.1:28099/v1'}\n  model_info: {node: mbp2, engine: omlx, role: fast tier}\n- model_name: local\n  litellm_params: {model: openai/qwen4-35b, api_base: 'http://127.0.0.1:4100/v1'}\n  model_info: {node: desktop, desc: default}\n- model_name: embed\n  litellm_params: {model: openai/nomic, api_base: 'http://127.0.0.1:11434/v1'}\n- model_name: glm\n  litellm_params: {model: anthropic/glm-5.4, api_base: 'https://api.z.ai/api/anthropic'}\n- model_name: judge\n  litellm_params: {model: openrouter/google/gemini}\n";
        let got: Vec<_> = inventory_routes(cfg, "workstation")
            .into_iter()
            .map(|r| (r.name, r.upstream, r.host, r.provider, r.note))
            .collect();
        let s = |v: &str| v.to_string();
        assert_eq!(
            got,
            vec![
                (s("fast"), s("qwen35b-m1"), Some(s("mbp2")), s("openai"), Some(s("fast tier"))),
                (s("local"), s("qwen4-35b"), Some(s("workstation")), s("openai"), Some(s("default"))),
                (s("embed"), s("nomic"), Some(s("workstation")), s("openai"), None),
                (s("glm"), s("glm-5.4"), None, s("api.z.ai"), None),
                (s("judge"), s("google/gemini"), None, s("openrouter"), None),
            ]
        );
    }

    #[test]
    fn osc52_is_base64() {
        assert_eq!(osc52("Man"), "\x1b]52;c;TWFu\x07");
        assert_eq!(osc52("Ma"), "\x1b]52;c;TWE=\x07");
        assert_eq!(osc52("M"), "\x1b]52;c;TQ==\x07");
    }
}

#[cfg(test)]
mod live {
    // Manual: cargo test -p llmctl-tui --lib live -- --ignored (sends one request to the local gateway).
    #[tokio::test]
    #[ignore]
    async fn live_test_prompt() {
        let r = super::test_prompt("local-loaded".into(), std::time::Duration::from_secs(60)).await;
        println!("{r:?}");
        assert!(r.is_ok(), "{r:?}");
    }
}
