use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::{Path, PathBuf};

use crate::gguf::GgufFile;

/// Model architecture config deserialized from config.json in the model directory.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_false")]
    pub attention_bias: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    1_000_000.0
}
fn default_true() -> bool {
    true
}
fn default_false() -> bool {
    false
}

impl ModelConfig {
    pub fn from_dir(model_path: &Path) -> Result<Self> {
        if model_path.extension().is_some_and(|ext| ext == "gguf") {
            return Self::from_gguf(model_path);
        }

        let config_path = model_path.join("config.json");
        let content = std::fs::read_to_string(&config_path)?;
        let config: Self = serde_json::from_str(&content)?;
        Ok(config)
    }

    fn from_gguf(model_path: &Path) -> Result<Self> {
        let gguf = GgufFile::open(model_path)?;
        let arch = gguf
            .metadata_str("general.architecture")
            .unwrap_or("qwen3")
            .to_string();
        ensure!(
            matches!(arch.as_str(), "qwen3" | "qwen35moe"),
            "unsupported GGUF architecture {arch}; supported architectures are qwen3 and qwen35moe"
        );
        let prefix = arch.clone();

        let get = |suffix: &str| -> Result<usize> {
            gguf.metadata_usize_any(&[&format!("{prefix}.{suffix}")])
                .with_context(|| format!("missing GGUF metadata key {prefix}.{suffix}"))
        };
        let vocab_size = gguf
            .metadata_str_array_len("tokenizer.ggml.tokens")
            .context("missing GGUF tokenizer.ggml.tokens metadata")?;

        let head_dim = gguf.metadata_usize_any(&[
            &format!("{prefix}.attention.key_length"),
            &format!("{prefix}.attention.value_length"),
        ]);

        let total_layers = get("block_count")?;
        let num_mtp_layers = if arch == "qwen35moe" {
            gguf.metadata_usize_any(&[&format!("{prefix}.nextn_predict_layers")])
                .unwrap_or(0)
        } else {
            0
        };
        ensure!(
            num_mtp_layers < total_layers,
            "invalid GGUF MTP layer count"
        );

        Ok(Self {
            model_type: Some(arch.clone()),
            vocab_size,
            hidden_size: get("embedding_length")?,
            num_hidden_layers: total_layers - num_mtp_layers,
            num_attention_heads: get("attention.head_count")?,
            num_key_value_heads: get("attention.head_count_kv")?,
            head_dim,
            intermediate_size: if arch == "qwen35moe" {
                get("expert_feed_forward_length")?
            } else {
                get("feed_forward_length")?
            },
            max_position_embeddings: get("context_length")?,
            rms_norm_eps: gguf
                .metadata_f64(&format!("{prefix}.attention.layer_norm_rms_epsilon"))
                .unwrap_or_else(default_rms_norm_eps),
            rope_theta: gguf
                .metadata_f64(&format!("{prefix}.rope.freq_base"))
                .unwrap_or_else(default_rope_theta),
            tie_word_embeddings: gguf.tensor_info("output.weight").is_err(),
            attention_bias: false,
            bos_token_id: gguf.metadata_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: gguf.metadata_u32("tokenizer.ggml.eos_token_id"),
        })
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

/// Engine-level configuration provided by the user.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub max_model_len: usize,
    pub gpu_memory_utilization: f64,
    pub kvcache_block_size: usize,
    pub num_kvcache_blocks: usize,
    pub eos_token_id: u32,
    pub enable_prefix_cache: bool,
}

impl EngineConfig {
    pub fn new(model_path: PathBuf, model_config: &ModelConfig) -> Result<Self> {
        ensure!(
            model_path.is_dir() || model_path.extension().is_some_and(|ext| ext == "gguf"),
            "model path must be a directory or .gguf file"
        );

        let max_model_len = env_usize(
            "NANO_VLLM_MAX_MODEL_LEN",
            4096.min(model_config.max_position_embeddings),
        )?;

        let config = Self {
            model_path,
            max_num_batched_tokens: env_usize("NANO_VLLM_MAX_BATCHED_TOKENS", 16384)?,
            max_num_seqs: env_usize("NANO_VLLM_MAX_NUM_SEQS", 512)?,
            max_model_len,
            gpu_memory_utilization: env_f64("NANO_VLLM_GPU_MEMORY_UTILIZATION", 0.9)?,
            kvcache_block_size: env_usize("NANO_VLLM_KVCACHE_BLOCK_SIZE", 256)?,
            num_kvcache_blocks: 0, // computed later by model_runner
            eos_token_id: 0,       // set after tokenizer load
            enable_prefix_cache: model_config.model_type.as_deref() != Some("qwen35moe"),
        };

        ensure!(
            config.max_model_len <= model_config.max_position_embeddings,
            "max_model_len must be <= model max_position_embeddings"
        );
        ensure!(config.max_num_seqs > 0, "max_num_seqs must be > 0");
        ensure!(
            config.gpu_memory_utilization > 0.0 && config.gpu_memory_utilization <= 1.0,
            "gpu_memory_utilization must be in (0, 1]"
        );
        ensure!(
            config.kvcache_block_size > 0,
            "kvcache_block_size must be > 0"
        );
        ensure!(
            config.max_num_batched_tokens >= config.max_model_len,
            "max_num_batched_tokens must >= max_model_len"
        );
        ensure!(
            config.kvcache_block_size.is_multiple_of(256),
            "kvcache_block_size must be multiple of 256"
        );

        Ok(config)
    }
}

fn env_usize(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|err| anyhow::anyhow!("invalid {name}={value:?}: {err}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(err) => Err(anyhow::anyhow!("invalid {name}: {err}")),
    }
}

fn env_f64(name: &str, default: f64) -> Result<f64> {
    match std::env::var(name) {
        Ok(value) => value
            .parse::<f64>()
            .map_err(|err| anyhow::anyhow!("invalid {name}={value:?}: {err}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(err) => Err(anyhow::anyhow!("invalid {name}: {err}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a qwen35moe GGUF"]
    fn parses_real_qwen35moe_engine_config() {
        let path = PathBuf::from(
            std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set"),
        );
        let model = ModelConfig::from_dir(&path).unwrap();
        let engine = EngineConfig::new(path, &model).unwrap();

        assert_eq!(model.model_type.as_deref(), Some("qwen35moe"));
        assert_eq!(model.num_hidden_layers, 40);
        assert_eq!(model.head_dim(), 256);
        assert!(!engine.enable_prefix_cache);
    }
}
