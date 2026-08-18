use anyhow::{Context, Result, ensure};

#[cfg(any(feature = "cpu", feature = "cuda"))]
use burn::tensor::{Element, Tensor, TensorData};

#[cfg(any(feature = "cpu", feature = "cuda", test))]
use crate::gguf::GgmlType;
use crate::gguf::GgufFile;
#[cfg(any(feature = "cpu", feature = "cuda"))]
use crate::quant::cube::{PackedQuantizedExperts, PackedQuantizedWeight, QuantizedMatmulBackend};

#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod causal_lm;
#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod decoder;
#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod full_attention;
pub mod gated_delta;
// This executor is intentionally isolated until the model integration selects it.
#[allow(dead_code)]
pub(crate) mod host_moe;
#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod moe;

const ARCHITECTURE: &str = "qwen35moe";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    GatedDeltaNet,
    FullAttention,
}

#[derive(Debug, Clone)]
pub struct Qwen35MoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_mtp_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_dimension_sections: Vec<usize>,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_token: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_inner_size: usize,
    pub linear_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub layer_kinds: Vec<LayerKind>,
}

impl Qwen35MoeConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let architecture = gguf
            .metadata_str("general.architecture")
            .context("missing GGUF metadata key general.architecture")?;
        ensure!(
            architecture == ARCHITECTURE,
            "expected GGUF architecture {ARCHITECTURE}, found {architecture}"
        );

        let required = |suffix: &str| -> Result<usize> {
            let key = format!("{ARCHITECTURE}.{suffix}");
            gguf.metadata_usize_any(&[&key])
                .with_context(|| format!("missing GGUF metadata key {key}"))
        };
        let total_layers = required("block_count")?;
        let num_mtp_layers = gguf
            .metadata_usize_any(&[&format!("{ARCHITECTURE}.nextn_predict_layers")])
            .unwrap_or(0);
        ensure!(
            num_mtp_layers < total_layers,
            "qwen35moe MTP layer count must be smaller than total block count"
        );
        let num_hidden_layers = total_layers - num_mtp_layers;
        let full_attention_interval = gguf
            .metadata_usize_any(&[&format!("{ARCHITECTURE}.full_attention_interval")])
            .unwrap_or(4);
        let recurrent_layers =
            gguf.metadata_usize_array(&format!("{ARCHITECTURE}.attention.recurrent_layers"));
        let layer_kinds = resolve_layer_kinds(
            recurrent_layers.as_deref(),
            num_hidden_layers,
            full_attention_interval,
        )?;
        let linear_head_dim = required("ssm.state_size")?;
        let linear_num_value_heads = required("ssm.time_step_rank")?;
        let linear_inner_size = required("ssm.inner_size")?;
        ensure!(
            linear_inner_size % linear_num_value_heads == 0,
            "qwen35moe SSM inner size must be divisible by value head count"
        );
        ensure!(
            linear_inner_size / linear_num_value_heads == linear_head_dim,
            "qwen35moe key and value head dimensions must match"
        );

        let config = Self {
            vocab_size: gguf
                .metadata_str_array_len("tokenizer.ggml.tokens")
                .context("missing GGUF tokenizer.ggml.tokens metadata")?,
            hidden_size: required("embedding_length")?,
            num_hidden_layers,
            num_mtp_layers,
            num_attention_heads: required("attention.head_count")?,
            num_key_value_heads: required("attention.head_count_kv")?,
            head_dim: required("attention.key_length")?,
            max_position_embeddings: required("context_length")?,
            rms_norm_eps: gguf
                .metadata_f64(&format!("{ARCHITECTURE}.attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-6),
            rope_theta: gguf
                .metadata_f64(&format!("{ARCHITECTURE}.rope.freq_base"))
                .unwrap_or(10_000_000.0),
            rope_dimension_sections: gguf
                .metadata_usize_array(&format!("{ARCHITECTURE}.rope.dimension_sections"))
                .context("missing GGUF qwen35moe.rope.dimension_sections metadata")?,
            expert_intermediate_size: required("expert_feed_forward_length")?,
            shared_expert_intermediate_size: required("expert_shared_feed_forward_length")?,
            num_experts: required("expert_count")?,
            num_experts_per_token: required("expert_used_count")?,
            linear_conv_kernel_dim: required("ssm.conv_kernel")?,
            linear_inner_size,
            linear_head_dim,
            linear_num_key_heads: required("ssm.group_count")?,
            linear_num_value_heads,
            layer_kinds,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn layer_kind(&self, layer: usize) -> LayerKind {
        self.layer_kinds[layer]
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.num_hidden_layers > 0, "qwen35moe has no layers");
        ensure!(
            self.layer_kinds.len() == self.num_hidden_layers,
            "qwen35moe layer type count mismatch"
        );
        ensure!(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "attention head count must be divisible by KV head count"
        );
        ensure!(
            self.linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads),
            "linear attention value head count must be divisible by key head count"
        );
        ensure!(
            self.num_experts_per_token > 0,
            "qwen35moe must select at least one expert"
        );
        ensure!(
            self.num_experts_per_token <= self.num_experts,
            "selected expert count exceeds total expert count"
        );
        Ok(())
    }
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
pub fn expert_cache_capacity(config: &Qwen35MoeConfig) -> Result<usize> {
    let requested = match std::env::var("NANO_VLLM_EXPERT_CACHE_SLOTS") {
        Ok(value) => value.parse::<usize>().with_context(|| {
            format!("invalid NANO_VLLM_EXPERT_CACHE_SLOTS={value:?}; expected a positive integer")
        })?,
        Err(std::env::VarError::NotPresent) => config.num_experts_per_token,
        Err(err) => anyhow::bail!("invalid NANO_VLLM_EXPERT_CACHE_SLOTS: {err}"),
    };
    ensure!(requested > 0, "expert cache must contain at least one slot");
    Ok(requested.min(config.num_experts))
}

fn resolve_layer_kinds(
    recurrent_layers: Option<&[usize]>,
    num_hidden_layers: usize,
    full_attention_interval: usize,
) -> Result<Vec<LayerKind>> {
    if let Some(recurrent_layers) = recurrent_layers {
        ensure!(
            recurrent_layers.len() >= num_hidden_layers,
            "qwen35moe recurrent layer array is shorter than the main layer count"
        );
        return Ok(recurrent_layers[..num_hidden_layers]
            .iter()
            .map(|recurrent| {
                if *recurrent == 0 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::GatedDeltaNet
                }
            })
            .collect());
    }

    ensure!(
        full_attention_interval > 0,
        "qwen35moe full attention interval must be non-zero"
    );
    Ok((0..num_hidden_layers)
        .map(|layer| {
            if (layer + 1).is_multiple_of(full_attention_interval) {
                LayerKind::FullAttention
            } else {
                LayerKind::GatedDeltaNet
            }
        })
        .collect())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenMixerTensorNames {
    GatedDeltaNet {
        qkv: String,
        gate: String,
        conv1d: String,
        time_step_bias: String,
        decay: String,
        beta: String,
        alpha: String,
        norm: String,
        output: String,
    },
    FullAttention {
        query: String,
        key: String,
        value: String,
        output: String,
        query_norm: String,
        key_norm: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeTensorNames {
    pub router: String,
    pub expert_gate_up: String,
    pub expert_gate: String,
    pub expert_up: String,
    pub expert_down: String,
    pub shared_gate: String,
    pub shared_expert_gate: String,
    pub shared_expert_up: String,
    pub shared_expert_down: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertGateUpTensorNames {
    Combined { gate_up: String },
    Split { gate: String, up: String },
}

impl MoeTensorNames {
    pub fn resolve_expert_gate_up(&self, gguf: &GgufFile) -> Result<ExpertGateUpTensorNames> {
        if gguf.tensor_info(&self.expert_gate_up).is_ok() {
            return Ok(ExpertGateUpTensorNames::Combined {
                gate_up: self.expert_gate_up.clone(),
            });
        }
        gguf.tensor_info(&self.expert_gate)
            .with_context(|| format!("missing routed expert gate tensor {}", self.expert_gate))?;
        gguf.tensor_info(&self.expert_up)
            .with_context(|| format!("missing routed expert up tensor {}", self.expert_up))?;
        Ok(ExpertGateUpTensorNames::Split {
            gate: self.expert_gate.clone(),
            up: self.expert_up.clone(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerTensorNames {
    pub input_norm: String,
    pub post_attention_norm: String,
    pub token_mixer: TokenMixerTensorNames,
    pub moe: MoeTensorNames,
}

impl LayerTensorNames {
    pub fn new(layer: usize, kind: LayerKind) -> Self {
        let prefix = format!("blk.{layer}");
        let tensor = |name: &str| format!("{prefix}.{name}.weight");
        let token_mixer = match kind {
            LayerKind::GatedDeltaNet => TokenMixerTensorNames::GatedDeltaNet {
                qkv: tensor("attn_qkv"),
                gate: tensor("attn_gate"),
                conv1d: tensor("ssm_conv1d"),
                time_step_bias: format!("{prefix}.ssm_dt.bias"),
                decay: format!("{prefix}.ssm_a"),
                beta: tensor("ssm_beta"),
                alpha: tensor("ssm_alpha"),
                norm: tensor("ssm_norm"),
                output: tensor("ssm_out"),
            },
            LayerKind::FullAttention => TokenMixerTensorNames::FullAttention {
                query: tensor("attn_q"),
                key: tensor("attn_k"),
                value: tensor("attn_v"),
                output: tensor("attn_output"),
                query_norm: tensor("attn_q_norm"),
                key_norm: tensor("attn_k_norm"),
            },
        };
        Self {
            input_norm: tensor("attn_norm"),
            post_attention_norm: tensor("post_attention_norm"),
            token_mixer,
            moe: MoeTensorNames {
                router: tensor("ffn_gate_inp"),
                expert_gate_up: tensor("ffn_gate_up_exps"),
                expert_gate: tensor("ffn_gate_exps"),
                expert_up: tensor("ffn_up_exps"),
                expert_down: tensor("ffn_down_exps"),
                shared_gate: tensor("ffn_gate_inp_shexp"),
                shared_expert_gate: tensor("ffn_gate_shexp"),
                shared_expert_up: tensor("ffn_up_shexp"),
                shared_expert_down: tensor("ffn_down_shexp"),
            },
        }
    }
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
#[derive(Clone)]
pub enum GgufLinear<B: QuantizedMatmulBackend> {
    Dense(Tensor<B, 2>),
    Packed(PackedQuantizedWeight<B>),
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
impl<B: QuantizedMatmulBackend> GgufLinear<B> {
    pub fn load(gguf: &GgufFile, name: &str, device: &B::Device) -> Result<Self> {
        let info = gguf.tensor_info(name)?;
        ensure!(
            info.shape.len() == 2,
            "GGUF linear tensor {name} must have rank 2"
        );
        let rows = info.shape[0];
        let cols = info.shape[1];
        match info.kind {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 => Ok(Self::Packed(
                PackedQuantizedWeight::new(
                    gguf.tensor_data(name)?.to_vec(),
                    info.kind,
                    rows,
                    cols,
                    device,
                )
                .with_context(|| format!("failed to load packed GGUF linear tensor {name}"))?,
            )),
            GgmlType::F32 => {
                let data = f32_data(gguf.tensor_data(name)?, rows * cols, name)?;
                let dtype = <B::FloatElem as Element>::dtype();
                Ok(Self::Dense(
                    Tensor::<B, 2>::from_data(TensorData::new(data, [rows, cols]), device)
                        .cast(dtype),
                ))
            }
            kind => anyhow::bail!(
                "unsupported qwen35moe linear tensor type for {name}: {kind:?}; expected F32, Q4K, Q5K, Q6K, or Q8_0"
            ),
        }
    }

    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        match self {
            Self::Dense(weight) => input.matmul(weight.clone().transpose()),
            Self::Packed(weight) => weight.matmul(input),
        }
    }

    pub fn embedding(&self, indices: Tensor<B, 1, burn::tensor::Int>) -> Tensor<B, 2> {
        match self {
            Self::Dense(weight) => weight.clone().select(0, indices),
            Self::Packed(weight) => weight.embedding(indices),
        }
    }
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
pub fn load_packed_experts<B: QuantizedMatmulBackend>(
    gguf: &GgufFile,
    name: &str,
    expected_shape: [usize; 3],
    device: &B::Device,
) -> Result<PackedQuantizedExperts<B>> {
    let info = gguf.tensor_info(name)?;
    ensure!(
        info.shape == expected_shape,
        "GGUF expert tensor {name} shape mismatch: expected {expected_shape:?}, found {:?}",
        info.shape
    );
    ensure!(
        matches!(
            info.kind,
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0
        ),
        "unsupported packed expert tensor type for {name}: {:?}",
        info.kind
    );
    let [experts, rows, cols] = expected_shape;
    PackedQuantizedExperts::new(
        gguf.tensor_data(name)?.to_vec(),
        info.kind,
        experts,
        rows,
        cols,
        device,
    )
    .with_context(|| format!("failed to load packed GGUF expert tensor {name}"))
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
fn f32_data(data: &[u8], element_count: usize, name: &str) -> Result<Vec<f32>> {
    ensure!(
        data.len() == element_count * size_of::<f32>(),
        "F32 GGUF tensor {name} byte size mismatch"
    );
    Ok(data
        .chunks_exact(size_of::<f32>())
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_three_recurrent_layers_between_full_attention_layers() {
        let kinds = resolve_layer_kinds(None, 8, 4).unwrap();
        assert_eq!(
            kinds,
            vec![
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::FullAttention,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::FullAttention,
            ]
        );
    }

    #[test]
    fn recurrent_metadata_takes_precedence_and_ignores_mtp_tail() {
        let kinds = resolve_layer_kinds(Some(&[1, 0, 1]), 2, 4).unwrap();
        assert_eq!(
            kinds,
            vec![LayerKind::GatedDeltaNet, LayerKind::FullAttention]
        );
    }

    #[test]
    fn maps_gdn_and_moe_tensor_names() {
        let names = LayerTensorNames::new(7, LayerKind::GatedDeltaNet);
        assert_eq!(names.input_norm, "blk.7.attn_norm.weight");
        assert_eq!(
            names.token_mixer,
            TokenMixerTensorNames::GatedDeltaNet {
                qkv: "blk.7.attn_qkv.weight".into(),
                gate: "blk.7.attn_gate.weight".into(),
                conv1d: "blk.7.ssm_conv1d.weight".into(),
                time_step_bias: "blk.7.ssm_dt.bias".into(),
                decay: "blk.7.ssm_a".into(),
                beta: "blk.7.ssm_beta.weight".into(),
                alpha: "blk.7.ssm_alpha.weight".into(),
                norm: "blk.7.ssm_norm.weight".into(),
                output: "blk.7.ssm_out.weight".into(),
            }
        );
        assert_eq!(names.moe.expert_gate, "blk.7.ffn_gate_exps.weight");
        assert_eq!(names.moe.shared_gate, "blk.7.ffn_gate_inp_shexp.weight");
    }

    #[test]
    fn maps_full_attention_tensor_names() {
        let names = LayerTensorNames::new(3, LayerKind::FullAttention);
        assert_eq!(
            names.token_mixer,
            TokenMixerTensorNames::FullAttention {
                query: "blk.3.attn_q.weight".into(),
                key: "blk.3.attn_k.weight".into(),
                value: "blk.3.attn_v.weight".into(),
                output: "blk.3.attn_output.weight".into(),
                query_norm: "blk.3.attn_q_norm.weight".into(),
                key_norm: "blk.3.attn_k_norm.weight".into(),
            }
        );
    }

    #[cfg(any(feature = "cpu", feature = "cuda"))]
    #[test]
    fn decodes_little_endian_f32_tensor_data() {
        let bytes = [1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat();
        assert_eq!(f32_data(&bytes, 2, "test.weight").unwrap(), [1.5, -2.0]);
        assert!(f32_data(&bytes, 3, "test.weight").is_err());
    }

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a qwen35moe GGUF"]
    fn parses_real_qwen35moe_manifest() {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();

        assert_eq!(config.hidden_size, 2048);
        assert_eq!(config.num_hidden_layers, 40);
        assert_eq!(config.num_mtp_layers, 1);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_key_value_heads, 2);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.num_experts, 256);
        assert_eq!(config.num_experts_per_token, 8);
        assert_eq!(config.expert_intermediate_size, 512);
        assert_eq!(config.shared_expert_intermediate_size, 512);
        assert_eq!(config.linear_conv_kernel_dim, 4);
        assert_eq!(config.linear_inner_size, 4096);
        assert_eq!(config.linear_head_dim, 128);
        assert_eq!(config.linear_num_key_heads, 16);
        assert_eq!(config.linear_num_value_heads, 32);
        assert_eq!(
            config
                .layer_kinds
                .iter()
                .filter(|kind| **kind == LayerKind::FullAttention)
                .count(),
            10
        );

        let token_embedding = gguf.tensor_info("token_embd.weight").unwrap();
        assert_eq!(
            token_embedding.shape,
            [config.vocab_size, config.hidden_size]
        );
        assert!(matches!(
            token_embedding.kind,
            GgmlType::F32 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0
        ));
        let output_norm = gguf.tensor_info("output_norm.weight").unwrap();
        assert_eq!(output_norm.shape, [config.hidden_size]);
        assert_eq!(output_norm.kind, GgmlType::F32);
        let output = gguf.tensor_info("output.weight").unwrap();
        assert_eq!(output.shape, [config.vocab_size, config.hidden_size]);
        assert!(matches!(
            output.kind,
            GgmlType::F32 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0
        ));

        for layer in 0..config.num_hidden_layers {
            let names = LayerTensorNames::new(layer, config.layer_kind(layer));
            gguf.tensor_info(&names.input_norm).unwrap();
            gguf.tensor_info(&names.post_attention_norm).unwrap();
            gguf.tensor_info(&names.moe.router).unwrap();
            match names.moe.resolve_expert_gate_up(&gguf).unwrap() {
                ExpertGateUpTensorNames::Combined { gate_up } => assert_eq!(
                    gguf.tensor_info(&gate_up).unwrap().shape,
                    [
                        config.num_experts,
                        2 * config.expert_intermediate_size,
                        config.hidden_size
                    ]
                ),
                ExpertGateUpTensorNames::Split { gate, up } => {
                    let expected = [
                        config.num_experts,
                        config.expert_intermediate_size,
                        config.hidden_size,
                    ];
                    assert_eq!(gguf.tensor_info(&gate).unwrap().shape, expected);
                    assert_eq!(gguf.tensor_info(&up).unwrap().shape, expected);
                }
            }
            assert_eq!(
                gguf.tensor_info(&names.moe.expert_down).unwrap().shape,
                [
                    config.num_experts,
                    config.hidden_size,
                    config.expert_intermediate_size,
                ]
            );
            gguf.tensor_info(&names.moe.shared_gate).unwrap();
            gguf.tensor_info(&names.moe.shared_expert_gate).unwrap();
            gguf.tensor_info(&names.moe.shared_expert_up).unwrap();
            gguf.tensor_info(&names.moe.shared_expert_down).unwrap();
            match names.token_mixer {
                TokenMixerTensorNames::GatedDeltaNet {
                    qkv,
                    gate,
                    conv1d,
                    time_step_bias,
                    decay,
                    beta,
                    alpha,
                    norm,
                    output,
                } => {
                    let conv_dim = 2 * config.linear_num_key_heads * config.linear_head_dim
                        + config.linear_inner_size;
                    for (name, shape) in [
                        (qkv, vec![conv_dim, config.hidden_size]),
                        (gate, vec![config.linear_inner_size, config.hidden_size]),
                        (
                            beta,
                            vec![config.linear_num_value_heads, config.hidden_size],
                        ),
                        (
                            alpha,
                            vec![config.linear_num_value_heads, config.hidden_size],
                        ),
                        (output, vec![config.hidden_size, config.linear_inner_size]),
                    ] {
                        let info = gguf.tensor_info(&name).unwrap();
                        assert_eq!(info.shape, shape);
                        assert!(
                            matches!(
                                info.kind,
                                GgmlType::F32
                                    | GgmlType::Q4K
                                    | GgmlType::Q5K
                                    | GgmlType::Q6K
                                    | GgmlType::Q8_0
                            ),
                            "unsupported real tensor kind for {name}: {:?}",
                            info.kind
                        );
                    }
                    let conv = gguf.tensor_info(&conv1d).unwrap();
                    assert_eq!(conv.shape, [conv_dim, config.linear_conv_kernel_dim]);
                    assert_eq!(conv.kind, GgmlType::F32);
                    for (name, length) in [
                        (time_step_bias, config.linear_num_value_heads),
                        (decay, config.linear_num_value_heads),
                        (norm, config.linear_head_dim),
                    ] {
                        let info = gguf.tensor_info(&name).unwrap();
                        assert_eq!(info.shape, [length]);
                        assert_eq!(info.kind, GgmlType::F32);
                    }
                }
                TokenMixerTensorNames::FullAttention {
                    query,
                    key,
                    value,
                    output,
                    query_norm,
                    key_norm,
                } => {
                    let query_dim = config.num_attention_heads * config.head_dim;
                    let kv_dim = config.num_key_value_heads * config.head_dim;
                    for (name, shape) in [
                        (query, vec![2 * query_dim, config.hidden_size]),
                        (key, vec![kv_dim, config.hidden_size]),
                        (value, vec![kv_dim, config.hidden_size]),
                        (output, vec![config.hidden_size, query_dim]),
                    ] {
                        let info = gguf.tensor_info(&name).unwrap();
                        assert_eq!(info.shape, shape);
                        assert!(
                            matches!(
                                info.kind,
                                GgmlType::F32
                                    | GgmlType::Q4K
                                    | GgmlType::Q5K
                                    | GgmlType::Q6K
                                    | GgmlType::Q8_0
                            ),
                            "unsupported real tensor kind for {name}: {:?}",
                            info.kind
                        );
                    }
                    for name in [query_norm, key_norm] {
                        let info = gguf.tensor_info(&name).unwrap();
                        assert_eq!(info.shape, [config.head_dim]);
                        assert_eq!(info.kind, GgmlType::F32);
                    }
                }
            }
        }
    }
}
