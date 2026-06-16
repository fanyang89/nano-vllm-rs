use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::quantized::gguf_file::{Content as GgufContent, Value as GgufValue};
use candle_core::quantized::QTensor;
use candle_core::Device as CandleDevice;
use serde_json::json;
use tokenizers::Tokenizer;

use crate::chat::ChatFormat;
use crate::config::ModelConfig;
use crate::model::common::{SafetensorRepo, TensorBuffer, WeightRepo};

pub(crate) struct LoadedModelAssets {
    pub model_config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub eos_token_id: Option<u32>,
    pub chat_format: ChatFormat,
    pub repo: Box<dyn WeightRepo>,
}

pub(crate) fn load_model_assets(model_path: &Path) -> Result<LoadedModelAssets> {
    if model_path.is_dir() {
        load_hf_model_assets(model_path)
    } else if model_path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        load_gguf_model_assets(model_path)
    } else {
        bail!(
            "unsupported model path {}; expected a HuggingFace model directory or a .gguf file",
            model_path.display()
        )
    }
}

fn load_hf_model_assets(model_path: &Path) -> Result<LoadedModelAssets> {
    let model_config = ModelConfig::from_dir(model_path)?;
    let tokenizer_path = model_path.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow!("failed to load tokenizer: {e}"))?;
    let eos_token_id = load_hf_eos_token_id(model_path, &model_config, &tokenizer)?;
    let chat_format = ChatFormat::from_model_config(&model_config);
    let repo = Box::new(SafetensorRepo::from_model_dir(model_path)?);

    Ok(LoadedModelAssets {
        model_config,
        tokenizer,
        eos_token_id,
        chat_format,
        repo,
    })
}

fn load_hf_eos_token_id(
    model_path: &Path,
    model_config: &ModelConfig,
    tokenizer: &Tokenizer,
) -> Result<Option<u32>> {
    let generation_config_path = model_path.join("generation_config.json");
    if let Ok(content) = std::fs::read_to_string(&generation_config_path) {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(&content) {
            if let Some(eos) = value.get("eos_token_id") {
                if let Some(id) = eos.as_u64() {
                    return Ok(Some(id as u32));
                }
                if let Some(id) = eos
                    .as_array()
                    .and_then(|ids| ids.first())
                    .and_then(|id| id.as_u64())
                {
                    return Ok(Some(id as u32));
                }
            }
        }
    }

    if let Some(id) = model_config.eos_token_id {
        return Ok(Some(id));
    }

    let vocab = tokenizer.get_vocab(true);
    Ok(vocab
        .get("<|im_end|>")
        .or_else(|| vocab.get("<|endoftext|>"))
        .or_else(|| vocab.get("</s>"))
        .copied())
}

fn load_gguf_model_assets(model_path: &Path) -> Result<LoadedModelAssets> {
    let repo = GgufRepo::from_file(model_path)?;
    let architecture = repo.required_string("general.architecture")?;

    if architecture == "qwen3" {
        let model_config = ModelConfig::from_dir(model_path)?;
        let tokenizer = load_sidecar_tokenizer(model_path)?;
        let eos_token_id = model_config.eos_token_id;
        let chat_format = ChatFormat::from_model_config(&model_config);

        return Ok(LoadedModelAssets {
            model_config,
            tokenizer,
            eos_token_id,
            chat_format,
            repo: Box::new(EmptyWeightRepo),
        });
    }

    ensure!(
        architecture == "qwen2",
        "unsupported GGUF architecture: {architecture}; supported architectures are qwen2 and qwen3"
    );
    let model_config = repo.model_config()?;
    let tokenizer = repo.tokenizer()?;
    let eos_token_id = repo.optional_u32("tokenizer.ggml.eos_token_id")?;

    Ok(LoadedModelAssets {
        model_config,
        tokenizer,
        eos_token_id,
        chat_format: ChatFormat::Plain,
        repo: Box::new(repo),
    })
}

fn load_sidecar_tokenizer(model_path: &Path) -> Result<Tokenizer> {
    let model_dir = model_path.parent().unwrap_or_else(|| Path::new("."));
    let tokenizer_path = std::env::var_os("NANO_VLLM_TOKENIZER_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    Tokenizer::from_file(&tokenizer_path).map_err(|e| anyhow!("failed to load tokenizer: {e}"))
}

struct EmptyWeightRepo;

impl WeightRepo for EmptyWeightRepo {
    fn tensor_data(&self, key: &str) -> Result<TensorBuffer> {
        bail!("weight repo is not available for tensor key: {key}")
    }
}

struct GgufRepo {
    path: PathBuf,
    content: GgufContent,
}

impl GgufRepo {
    fn from_file(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open gguf file {}", path.display()))?;
        let mut reader = BufReader::new(file);
        let content = GgufContent::read(&mut reader).context("failed to parse gguf metadata")?;
        Ok(Self {
            path: path.to_path_buf(),
            content,
        })
    }

    fn model_config(&self) -> Result<ModelConfig> {
        let architecture = self.required_string("general.architecture")?;
        ensure!(
            architecture == "qwen2",
            "unsupported GGUF architecture: {architecture}"
        );

        Ok(ModelConfig {
            model_type: Some("qwen2".to_string()),
            vocab_size: self.required_tokens("tokenizer.ggml.tokens")?.len(),
            hidden_size: self.required_usize("qwen2.embedding_length")?,
            num_hidden_layers: self.required_usize("qwen2.block_count")?,
            num_attention_heads: self.required_usize("qwen2.attention.head_count")?,
            num_key_value_heads: self.required_usize("qwen2.attention.head_count_kv")?,
            head_dim: None,
            intermediate_size: self.required_usize("qwen2.feed_forward_length")?,
            max_position_embeddings: self.required_usize("qwen2.context_length")?,
            rms_norm_eps: self.required_f64("qwen2.attention.layer_norm_rms_epsilon")?,
            rope_theta: self.required_f64("qwen2.rope.freq_base")?,
            tie_word_embeddings: false,
            attention_bias: false,
            bos_token_id: self.optional_u32("tokenizer.ggml.bos_token_id")?,
            eos_token_id: self.optional_u32("tokenizer.ggml.eos_token_id")?,
        })
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        let tokens = self.required_tokens("tokenizer.ggml.tokens")?;
        let merges = self.required_strings("tokenizer.ggml.merges")?;
        let token_types = self.required_i64s("tokenizer.ggml.token_type")?;
        ensure!(
            tokens.len() == token_types.len(),
            "GGUF tokenizer tokens/token_type length mismatch"
        );
        ensure!(
            self.required_string("tokenizer.ggml.model")? == "gpt2",
            "only GPT-2 style GGUF tokenizers are supported"
        );
        ensure!(
            self.required_string("tokenizer.ggml.pre")? == "qwen2",
            "only Qwen2 GGUF tokenizers are supported"
        );

        let vocab: HashMap<String, usize> = tokens
            .iter()
            .cloned()
            .enumerate()
            .map(|(id, token)| (token, id))
            .collect();
        let merges = merges
            .into_iter()
            .map(|merge| {
                let (a, b) = merge
                    .split_once(' ')
                    .ok_or_else(|| anyhow!("invalid GGUF merge entry: {merge:?}"))?;
                Ok((a.to_string(), b.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let added_tokens = tokens
            .iter()
            .zip(token_types.iter())
            .enumerate()
            .filter_map(|(id, (token, token_type))| match *token_type {
                3 => Some(json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })),
                4 => Some(json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false
                })),
                _ => None,
            })
            .collect::<Vec<_>>();

        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {
                            "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                        },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": serde_json::Value::Null,
                "unk_token": serde_json::Value::Null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });

        Tokenizer::from_bytes(tokenizer_json.to_string().as_bytes())
            .map_err(|e| anyhow!("failed to build tokenizer from GGUF metadata: {e}"))
    }

    fn required_string(&self, key: &str) -> Result<String> {
        match self.content.metadata.get(key) {
            Some(GgufValue::String(value)) => Ok(value.clone()),
            Some(other) => bail!("expected string GGUF metadata for {key}, got {other:?}"),
            None => bail!("missing GGUF metadata key: {key}"),
        }
    }

    fn required_usize(&self, key: &str) -> Result<usize> {
        Ok(self.required_u64(key)? as usize)
    }

    fn required_u64(&self, key: &str) -> Result<u64> {
        let value = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| anyhow!("missing GGUF metadata key: {key}"))?;
        match value {
            GgufValue::U8(v) => Ok(*v as u64),
            GgufValue::U16(v) => Ok(*v as u64),
            GgufValue::U32(v) => Ok(*v as u64),
            GgufValue::U64(v) => Ok(*v),
            GgufValue::I8(v) if *v >= 0 => Ok(*v as u64),
            GgufValue::I16(v) if *v >= 0 => Ok(*v as u64),
            GgufValue::I32(v) if *v >= 0 => Ok(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Ok(*v as u64),
            other => bail!("expected integer GGUF metadata for {key}, got {other:?}"),
        }
    }

    fn required_f64(&self, key: &str) -> Result<f64> {
        let value = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| anyhow!("missing GGUF metadata key: {key}"))?;
        match value {
            GgufValue::F32(v) => Ok(*v as f64),
            GgufValue::F64(v) => Ok(*v),
            other => bail!("expected float GGUF metadata for {key}, got {other:?}"),
        }
    }

    fn required_tokens(&self, key: &str) -> Result<Vec<String>> {
        self.required_strings(key)
    }

    fn required_strings(&self, key: &str) -> Result<Vec<String>> {
        let value = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| anyhow!("missing GGUF metadata key: {key}"))?;
        match value {
            GgufValue::Array(items) => items
                .iter()
                .map(|item| match item {
                    GgufValue::String(value) => Ok(value.clone()),
                    other => bail!("expected string array GGUF metadata for {key}, got {other:?}"),
                })
                .collect(),
            other => bail!("expected array GGUF metadata for {key}, got {other:?}"),
        }
    }

    fn required_i64s(&self, key: &str) -> Result<Vec<i64>> {
        let value = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| anyhow!("missing GGUF metadata key: {key}"))?;
        match value {
            GgufValue::Array(items) => items
                .iter()
                .map(|item| match item {
                    GgufValue::U8(value) => Ok(*value as i64),
                    GgufValue::U16(value) => Ok(*value as i64),
                    GgufValue::U32(value) => Ok(*value as i64),
                    GgufValue::U64(value) => Ok(*value as i64),
                    GgufValue::I8(value) => Ok(*value as i64),
                    GgufValue::I16(value) => Ok(*value as i64),
                    GgufValue::I32(value) => Ok(*value as i64),
                    GgufValue::I64(value) => Ok(*value),
                    other => bail!("expected integer array GGUF metadata for {key}, got {other:?}"),
                })
                .collect(),
            other => bail!("expected array GGUF metadata for {key}, got {other:?}"),
        }
    }

    fn optional_u32(&self, key: &str) -> Result<Option<u32>> {
        self.content
            .metadata
            .get(key)
            .map(|value| match value {
                GgufValue::U8(v) => Ok(*v as u32),
                GgufValue::U16(v) => Ok(*v as u32),
                GgufValue::U32(v) => Ok(*v),
                GgufValue::U64(v) => Ok(*v as u32),
                GgufValue::I8(v) if *v >= 0 => Ok(*v as u32),
                GgufValue::I16(v) if *v >= 0 => Ok(*v as u32),
                GgufValue::I32(v) if *v >= 0 => Ok(*v as u32),
                GgufValue::I64(v) if *v >= 0 => Ok(*v as u32),
                other => bail!("expected integer GGUF metadata for {key}, got {other:?}"),
            })
            .transpose()
    }

    fn map_tensor_key(key: &str) -> String {
        if key == "model.embed_tokens.weight" {
            return "token_embd.weight".to_string();
        }
        if key == "model.norm.weight" {
            return "output_norm.weight".to_string();
        }
        if key == "lm_head.weight" {
            return "output.weight".to_string();
        }

        if let Some(rest) = key.strip_prefix("model.layers.") {
            let (layer, suffix) = rest.split_once('.').expect("layer suffix must contain '.'");
            return match suffix {
                "self_attn.q_proj.weight" => format!("blk.{layer}.attn_q.weight"),
                "self_attn.q_proj.bias" => format!("blk.{layer}.attn_q.bias"),
                "self_attn.k_proj.weight" => format!("blk.{layer}.attn_k.weight"),
                "self_attn.k_proj.bias" => format!("blk.{layer}.attn_k.bias"),
                "self_attn.v_proj.weight" => format!("blk.{layer}.attn_v.weight"),
                "self_attn.v_proj.bias" => format!("blk.{layer}.attn_v.bias"),
                "self_attn.o_proj.weight" => format!("blk.{layer}.attn_output.weight"),
                "mlp.gate_proj.weight" => format!("blk.{layer}.ffn_gate.weight"),
                "mlp.up_proj.weight" => format!("blk.{layer}.ffn_up.weight"),
                "mlp.down_proj.weight" => format!("blk.{layer}.ffn_down.weight"),
                "input_layernorm.weight" => format!("blk.{layer}.attn_norm.weight"),
                "post_attention_layernorm.weight" => format!("blk.{layer}.ffn_norm.weight"),
                other => format!("blk.{layer}.{other}"),
            };
        }

        key.to_string()
    }
}

impl WeightRepo for GgufRepo {
    fn tensor_data(&self, key: &str) -> Result<TensorBuffer> {
        let mapped_key = Self::map_tensor_key(key);
        let file = File::open(&self.path)
            .with_context(|| format!("failed to reopen gguf file {}", self.path.display()))?;
        let mut reader = BufReader::new(file);
        let qtensor = self
            .content
            .tensor(&mut reader, &mapped_key, &CandleDevice::Cpu)
            .with_context(|| format!("failed to read GGUF tensor {mapped_key}"))?;
        let tensor = qtensor
            .dequantize(&CandleDevice::Cpu)
            .with_context(|| format!("failed to dequantize GGUF tensor {mapped_key}"))?
            .to_dtype(candle_core::DType::F32)?;
        let shape = tensor.dims().to_vec();
        let data = tensor.flatten_all()?.to_vec1::<f32>()?;
        Ok(TensorBuffer { shape, data })
    }

    fn quantized_tensor(&self, key: &str) -> Result<Option<std::sync::Arc<QTensor>>> {
        let mapped_key = Self::map_tensor_key(key);
        let file = File::open(&self.path)
            .with_context(|| format!("failed to reopen gguf file {}", self.path.display()))?;
        let mut reader = BufReader::new(file);
        let qtensor = self
            .content
            .tensor(&mut reader, &mapped_key, &CandleDevice::Cpu)
            .with_context(|| format!("failed to read GGUF tensor {mapped_key}"))?;
        Ok(Some(std::sync::Arc::new(qtensor)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_qwen2_tensor_keys_to_gguf_names() {
        assert_eq!(
            GgufRepo::map_tensor_key("model.embed_tokens.weight"),
            "token_embd.weight"
        );
        assert_eq!(
            GgufRepo::map_tensor_key("model.layers.3.self_attn.q_proj.weight"),
            "blk.3.attn_q.weight"
        );
        assert_eq!(
            GgufRepo::map_tensor_key("model.layers.7.post_attention_layernorm.weight"),
            "blk.7.ffn_norm.weight"
        );
    }
}
