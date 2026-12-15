//! Serving parameters of the models a workload has loaded (`llmctl engine
//! W`), read on demand from the engine's own read-only endpoints. Never
//! part of the periodic probe. A field the engine does not expose stays
//! `None`; nothing is inferred.
//!
//! - OpenAI protocol (vLLM, Strata, Basalt, llama-server, MLX servers):
//!   `GET /v1/models` (`max_model_len`, `context_length` or `meta.n_ctx`),
//!   then `GET /props` where the server answers it (llama.cpp style).
//! - llama.cpp router: `GET /models`, then `GET /props?model=ID` for the
//!   models in state `loaded` only.
//! - Ollama: `GET /api/ps` (loaded models), then `POST /api/show` for each
//!   (it reads the manifest; it does not load). `:cloud` tags are skipped.
//! - LM Studio: `GET /api/v0/models`, models in state `loaded`.
//! - llama-swap: nothing is sent; see [`LLAMA_SWAP_NOTE`].

use std::time::Duration;

use hyper::Method;
use llmctl_client::wire::ModelParams;
use serde_json::{json, Value};

use crate::engine_api::EngineProtocol;
use crate::probe_http;

const TIMEOUT: Duration = Duration::from_secs(3);

/// A request that reaches a llama-swap lane starts that lane, so only what
/// llama-swap itself holds is safe to read, and it holds no parameters.
pub const LLAMA_SWAP_NOTE: &str =
    "not readable without loading (a request that reaches a llama-swap lane starts it)";

async fn get(port: u16, path: &str) -> Option<Value> {
    match probe_http::request(port, Method::GET, path, None, TIMEOUT).await {
        Ok((status, body)) if (200..300).contains(&status) => serde_json::from_slice(&body).ok(),
        _ => None,
    }
}

/// The parameters of what `port` serves. `local_loaded`: LM Studio's local
/// loaded ids (LM Link lists other devices' models too); `None` elsewhere.
pub async fn read(protocol: EngineProtocol, port: u16, local_loaded: Option<&[String]>) -> Vec<ModelParams> {
    match protocol {
        EngineProtocol::OpenAi => {
            let mut models = get(port, "/v1/models").await.map(|v| from_v1_models(&v)).unwrap_or_default();
            if let Some(props) = get(port, "/props").await {
                for m in &mut models {
                    apply_props(m, &props);
                }
            }
            models
        }
        EngineProtocol::LlamaCppRouter => {
            let Some(rows) = get(port, "/models").await.and_then(|v| llmctl_core::llamacpp::parse_models(&v)) else {
                return Vec::new();
            };
            let mut out = Vec::new();
            // Loaded models only: a model-addressed request to the router may
            // load an unloaded one.
            for r in rows.iter().filter(|r| r.state == llmctl_core::llamacpp::ModelState::Loaded) {
                let mut m = ModelParams { model: r.id.clone(), ..Default::default() };
                if let Some(props) = get(port, &format!("/props?model={}", encode(&r.id))).await {
                    apply_props(&mut m, &props);
                }
                out.push(m);
            }
            out
        }
        EngineProtocol::Ollama => {
            let Some(ps) = get(port, "/api/ps").await else { return Vec::new() };
            let mut out = Vec::new();
            for entry in ps.get("models").and_then(Value::as_array).into_iter().flatten() {
                let Some(name) = entry.get("name").and_then(Value::as_str) else { continue };
                if is_cloud_tag(name) {
                    continue;
                }
                let show = match probe_http::request(port, Method::POST, "/api/show", Some(&json!({"model": name})), TIMEOUT).await {
                    Ok((200, body)) => serde_json::from_slice::<Value>(&body).ok(),
                    _ => None,
                };
                out.push(from_ollama(entry, show.as_ref()));
            }
            out
        }
        EngineProtocol::LmStudio => get(port, "/api/v0/models")
            .await
            .map(|v| from_lmstudio(&v))
            .unwrap_or_default()
            .into_iter()
            .filter(|m| local_loaded.is_none_or(|l| l.contains(&m.model)))
            .collect(),
    }
}

fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// An Ollama cloud tag (`x:cloud`, `x:120b-cloud`) runs remotely.
pub fn is_cloud_tag(name: &str) -> bool {
    name.rsplit_once(':').is_some_and(|(_, tag)| tag.ends_with("cloud"))
}

fn yes_no(b: bool) -> String {
    if b { "yes" } else { "no" }.to_string()
}

/// A short template name is shown; a template body is only `yes`.
pub fn template_label(t: &str) -> String {
    let t = t.trim();
    if t.is_empty() {
        "no".into()
    } else if t.len() <= 80 && !t.contains('\n') && !t.contains("{%") && !t.contains("{{") {
        t.into()
    } else {
        "yes".into()
    }
}

/// `GET /v1/models`: one entry per listed model.
pub fn from_v1_models(v: &Value) -> Vec<ModelParams> {
    let rows = v.get("data").and_then(Value::as_array).into_iter().flatten();
    rows.filter_map(|r| {
        let id = r.get("id")?.as_str()?.to_string();
        let context_length = ["max_model_len", "context_length"]
            .iter()
            .find_map(|k| r.get(*k).and_then(Value::as_u64))
            .or_else(|| r.pointer("/meta/n_ctx").and_then(Value::as_u64));
        Some(ModelParams {
            model: id,
            context_length,
            reasoning: r.get("reasoning").filter(|x| x.is_object()).map(|_| "yes".to_string()),
            ..Default::default()
        })
    })
    .collect()
}

/// llama.cpp-style `GET /props`: generation defaults and template caps.
pub fn apply_props(m: &mut ModelParams, props: &Value) {
    let gen = props.get("default_generation_settings");
    let param = |k: &str| gen.and_then(|g| g.pointer(&format!("/params/{k}")));
    if m.context_length.is_none() {
        m.context_length = gen.and_then(|g| g.get("n_ctx")).and_then(Value::as_u64);
    }
    m.max_tokens = param("n_predict").and_then(Value::as_i64).or(m.max_tokens);
    m.temperature = param("temperature").and_then(Value::as_f64).or(m.temperature);
    m.top_p = param("top_p").and_then(Value::as_f64).or(m.top_p);
    m.top_k = param("top_k").and_then(Value::as_i64).or(m.top_k);
    if let Some(t) = props.get("chat_template").and_then(Value::as_str) {
        m.chat_template = Some(template_label(t));
    }
    let caps = props.get("chat_template_caps");
    if let Some(b) = caps.and_then(|c| c.get("supports_tool_calls")).and_then(Value::as_bool) {
        m.tool_calling = Some(yes_no(b));
    }
    if m.reasoning.is_none() {
        let reasoning = ["supports_reasoning", "supports_reasoning_effort"]
            .iter()
            .filter_map(|k| caps.and_then(|c| c.get(*k)).and_then(Value::as_bool))
            .reduce(|a, b| a || b);
        m.reasoning = reasoning.map(yes_no);
    }
}

/// One `/api/ps` entry, with its `/api/show` answer when it came.
pub fn from_ollama(ps: &Value, show: Option<&Value>) -> ModelParams {
    let mut m = ModelParams {
        model: ps.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
        context_length: ps.get("context_length").and_then(Value::as_u64),
        quantization: ps.pointer("/details/quantization_level").and_then(Value::as_str).map(str::to_owned),
        ..Default::default()
    };
    let Some(show) = show else { return m };
    if let Some(t) = show.get("template").and_then(Value::as_str) {
        m.chat_template = Some(template_label(t));
    }
    if let Some(caps) = show.get("capabilities").and_then(Value::as_array) {
        let has = |c: &str| caps.iter().any(|x| x.as_str() == Some(c));
        m.tool_calling = Some(yes_no(has("tools")));
        m.reasoning = Some(yes_no(has("thinking")));
    }
    // `parameters` is the Modelfile's PARAMETER lines: "name value" per line.
    for line in show.get("parameters").and_then(Value::as_str).unwrap_or_default().lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else { continue };
        match k {
            "temperature" => m.temperature = v.parse().ok(),
            "top_p" => m.top_p = v.parse().ok(),
            "top_k" => m.top_k = v.parse().ok(),
            "num_predict" => m.max_tokens = v.parse().ok(),
            _ => {}
        }
    }
    m
}

/// LM Studio `/api/v0/models`: the models in state `loaded`.
pub fn from_lmstudio(v: &Value) -> Vec<ModelParams> {
    let rows = v.get("data").and_then(Value::as_array).into_iter().flatten();
    rows.filter(|r| r.get("state").and_then(Value::as_str) == Some("loaded"))
        .filter_map(|r| {
            Some(ModelParams {
                model: r.get("id")?.as_str()?.to_string(),
                context_length: ["loaded_context_length", "max_context_length"]
                    .iter()
                    .find_map(|k| r.get(*k).and_then(Value::as_u64)),
                quantization: r.get("quantization").and_then(Value::as_str).map(str::to_owned),
                tool_calling: r
                    .get("capabilities")
                    .and_then(Value::as_array)
                    .map(|c| yes_no(c.iter().any(|x| x.as_str() == Some("tool_use")))),
                ..Default::default()
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basalt_v1_models_and_props() {
        // Trimmed from the live :8031 answers (2026-12-14).
        let models = json!({"object": "list", "data": [{"id": "qwen4-35b-basalt", "meta": {"n_ctx": 131072},
            "reasoning": {"supported_efforts": ["high", "none"]}, "context_length": 131072}]});
        let props = json!({
            "default_generation_settings": {"n_ctx": 131072, "params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "n_predict": -1}},
            "chat_template": "qwen4 encoder (serve/models/qwen4_encoding.py)",
            "chat_template_caps": {"supports_tool_calls": true, "supports_reasoning_effort": true}
        });
        let mut m = from_v1_models(&models);
        apply_props(&mut m[0], &props);
        assert_eq!(
            m[0],
            ModelParams {
                model: "qwen4-35b-basalt".into(),
                context_length: Some(131072),
                max_tokens: Some(-1),
                temperature: Some(1.0),
                top_p: Some(0.95),
                top_k: Some(20),
                chat_template: Some("qwen4 encoder (serve/models/qwen4_encoding.py)".into()),
                tool_calling: Some("yes".into()),
                reasoning: Some("yes".into()),
                quantization: None,
                kv_cache_type: None,
            }
        );
    }

    #[test]
    fn vllm_gives_only_its_context() {
        let m = from_v1_models(&json!({"data": [{"id": "qwen3.8-27b", "max_model_len": 65536, "owned_by": "vllm"}]}));
        assert_eq!(m, vec![ModelParams { model: "qwen3.8-27b".into(), context_length: Some(65536), ..Default::default() }]);
    }

    #[test]
    fn llama_cpp_props_never_carry_the_template_body() {
        let mut m = ModelParams { model: "g".into(), ..Default::default() };
        apply_props(
            &mut m,
            &json!({"default_generation_settings": {"n_ctx": 8192, "params": {"temperature": 0.8}},
                    "chat_template": "{%- for message in messages %}\n{{ message.content }}{% endfor %}"}),
        );
        assert_eq!(m.chat_template.as_deref(), Some("yes"));
        assert_eq!((m.context_length, m.temperature, m.top_k), (Some(8192), Some(0.8), None));
        assert_eq!(template_label(""), "no");
    }

    #[test]
    fn ollama_ps_and_show() {
        // From the live desktop /api/ps and /api/show (2026-12-14), trimmed.
        let ps = json!({"name": "qwen3-embedding:0.6b", "details": {"quantization_level": "Q8_0"}, "context_length": 32768});
        let show = json!({"template": "{%- if tools %}\n...", "parameters": "num_gpu                        0\ntemperature 0.6\ntop_k 20",
                          "capabilities": ["tools", "thinking", "embedding"]});
        let m = from_ollama(&ps, Some(&show));
        assert_eq!(m.model, "qwen3-embedding:0.6b");
        assert_eq!((m.context_length, m.quantization.as_deref()), (Some(32768), Some("Q8_0")));
        assert_eq!((m.chat_template.as_deref(), m.tool_calling.as_deref(), m.reasoning.as_deref()), (Some("yes"), Some("yes"), Some("yes")));
        assert_eq!((m.temperature, m.top_k, m.top_p, m.max_tokens), (Some(0.6), Some(20), None, None));
        // Without /api/show: only what /api/ps holds.
        let bare = from_ollama(&ps, None);
        assert_eq!((bare.chat_template, bare.tool_calling), (None, None));
        assert!(is_cloud_tag("gpt-oss:120b-cloud") && is_cloud_tag("x:cloud") && !is_cloud_tag("qwen3:8b"));
    }

    #[test]
    fn lm_studio_lists_loaded_models_only() {
        let v = json!({"data": [
            {"id": "a", "state": "loaded", "quantization": "4bit", "max_context_length": 131072, "loaded_context_length": 8192, "capabilities": ["tool_use"]},
            {"id": "b", "state": "not-loaded", "quantization": "Q4_K_M", "max_context_length": 32768}
        ]});
        assert_eq!(
            from_lmstudio(&v),
            vec![ModelParams {
                model: "a".into(),
                context_length: Some(8192),
                quantization: Some("4bit".into()),
                tool_calling: Some("yes".into()),
                ..Default::default()
            }]
        );
    }
}
