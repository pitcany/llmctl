//! Model kind (chat, embedding, …) for the Devices sections: a catalog tag
//! when one names a kind, else a rule on the name. Pure functions only.

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModelKind {
    Chat,
    Embedding,
    Reranker,
    Speech,
    Image,
    Ocr,
    Other,
}

const TAGS: [(&str, ModelKind); 7] = [
    ("chat", ModelKind::Chat),
    ("embedding", ModelKind::Embedding),
    ("reranker", ModelKind::Reranker),
    ("speech", ModelKind::Speech),
    ("image", ModelKind::Image),
    ("ocr", ModelKind::Ocr),
    ("other", ModelKind::Other),
];

pub fn model_kind(name: &str, tags: &[String]) -> ModelKind {
    if let Some(k) = tags.iter().find_map(|t| TAGS.iter().find(|(s, _)| s == t).map(|(_, k)| *k)) {
        return k;
    }
    // Runs per row, per frame: lowercase into a stack buffer once, then std's fast `contains`.
    let mut buf = [0u8; 256];
    let owned;
    let lower: &str = if name.len() <= buf.len() {
        let b = &mut buf[..name.len()];
        b.copy_from_slice(name.as_bytes());
        b.make_ascii_lowercase();
        std::str::from_utf8(b).expect("ASCII lowercasing keeps UTF-8")
    } else {
        owned = name.to_ascii_lowercase();
        &owned
    };
    let has = |subs: &[&str]| subs.iter().any(|s| lower.contains(s));
    let token = |toks: &[&str]| lower.split(|c: char| !c.is_ascii_alphanumeric()).any(|t| toks.contains(&t));
    if has(&["rerank", "cross-encoder", "ms-marco"]) {
        ModelKind::Reranker
    } else if has(&["embed", "bge-", "minilm", "sentence-transformers", "colbert"]) || token(&["e5", "gte"]) {
        ModelKind::Embedding
    } else if has(&["ocr", "doclayout", "mineru"]) {
        ModelKind::Ocr
    } else if has(&["whisper", "kokoro", "parakeet", "voice", "audio", "speech"]) || token(&["tts", "asr", "stt"]) {
        ModelKind::Speech
    } else if has(&["image", "flux", "diffusion", "sdxl", "video", "seedvr", "comfy-org"]) {
        ModelKind::Image
    } else if has(&["tokenizer", "classifier", "kernels-community"]) {
        ModelKind::Other
    } else {
        ModelKind::Chat
    }
}

pub fn label(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Chat => "chat",
        ModelKind::Embedding => "embedding",
        ModelKind::Reranker => "reranker",
        ModelKind::Speech => "speech",
        ModelKind::Image => "image",
        ModelKind::Ocr => "OCR",
        ModelKind::Other => "other",
    }
}

pub fn group(kind: ModelKind) -> u8 {
    match kind {
        ModelKind::Chat => 0,
        ModelKind::Embedding | ModelKind::Reranker => 1,
        ModelKind::Speech | ModelKind::Image | ModelKind::Ocr => 2,
        ModelKind::Other => 3,
    }
}

pub fn group_title(group: u8) -> &'static str {
    match group {
        0 => "Chat models",
        1 => "Embeddings and rerankers",
        2 => "Speech, image and OCR",
        _ => "Other",
    }
}

/// A scanned name that is not a model to set up: tokenizers, test fixtures,
/// kernels, training checkpoints (a `checkpoint…` folder, owner decision 2026-12-06).
pub fn is_junk(source: &str) -> bool {
    let lower = source.to_ascii_lowercase();
    ["tokenizer", "tiny-random", "tiny-llamas", "-testing/", "kernels-community/"].iter().any(|j| lower.contains(j))
        || lower.split('/').any(|seg| seg.starts_with("checkpoint"))
}

/// An Ollama cloud tag: `kimi-k3:cloud`, `gpt-oss:120b-cloud`.
pub fn is_cloud(engine_family: &str, id: &str) -> bool {
    engine_family == "ollama"
        && id.rsplit_once(':').is_some_and(|(_, tag)| tag == "cloud" || tag.ends_with("-cloud"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn junk_hides_training_checkpoints() {
        assert!(is_junk("/mnt/storage/models/qwen38-broad-20261105/checkpoint"));
        assert!(is_junk("/mnt/storage/models/qwen38-broad-20261105/checkpoint-quarter"));
        assert!(!is_junk("/mnt/storage/models/deepseek-v4.1-flash/deepseek-v4.1-flash-shared"));
        assert!(!is_junk("mlx-community/Qwen4-35B-A3B-oQ4e-mtp"));
    }

    #[test]
    fn name_rules_give_the_kind() {
        use ModelKind::*;
        let table = [
            ("qwen3-embedding:0.6b", Embedding),
            ("text-embedding-nomic-embed-text-v1.5", Embedding),
            ("BAAI/bge-small-en-v1.5", Embedding),
            ("qwen3-reranker-0.6b", Reranker),
            ("BAAI/bge-reranker-v2-m3", Reranker),
            ("cross-encoder/ms-marco-MiniLM-L-6-v2", Reranker),
            ("Systran/faster-whisper-small", Speech),
            ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", Speech),
            ("Qwen/Qwen3-ASR-1.7B", Speech),
            ("hexgrad/Kokoro-82M", Speech),
            ("Comfy-Org/flux2-klein-4B", Image),
            ("tencent/HunyuanVideo-1.5", Image),
            ("Comfy-Org/Qwen-Image_ComfyUI", Image),
            ("PaddlePaddle/PaddleOCR-VL", Ocr),
            ("datalab-to/surya-ocr-2.5", Ocr),
            ("Xenova/llama-3-tokenizer", Other),
            ("qwen4-35b", Chat),
            ("qwen3-vl-8b-instruct", Chat),
            ("glm-4.6v-flash-mlx", Chat),
            ("gpt-oss:120b-cloud", Chat),
            ("llama3.2:3b", Chat),
        ];
        for (name, want) in table {
            assert_eq!(model_kind(name, &[]), want, "{name}");
        }
    }

    #[test]
    fn a_catalog_tag_wins_over_the_name() {
        assert_eq!(model_kind("qwen3-embedding", &["fast".into(), "chat".into()]), ModelKind::Chat);
    }

    #[test]
    fn cloud_is_an_ollama_tag_that_ends_in_cloud() {
        for id in ["kimi-k3:cloud", "gpt-oss:120b-cloud", "qwen3-coder:480b-cloud", "qwen3-vl:235b-instruct-cloud"] {
            assert!(is_cloud("ollama", id), "{id}");
        }
        assert!(!is_cloud("lm_studio", "kimi-k3:cloud"));
        assert!(!is_cloud("ollama", "cloudy:latest"));
    }
}
