use anyhow::{Result, ensure};
use burn::tensor::{DType, Int, Tensor, TensorData, backend::Backend};

use crate::config::ModelConfig;
use crate::engine::kv_cache::KvCache;
use crate::layers::attention::Attention;
use crate::layers::rotary_embedding::RotaryEmbedding;
use crate::model::common::*;
use crate::utils::context::AttentionContext;
use crate::utils::profiler::{self, Scope};

struct LayerWeights<B: Backend> {
    qkv_proj_w: Tensor<B, 2>,
    qkv_proj_bias: Tensor<B, 1>,
    o_proj_w: Tensor<B, 2>,
    o_proj_bias: Option<Tensor<B, 1>>,
    gate_up_w: Tensor<B, 2>,
    down_proj_w: Tensor<B, 2>,
    input_ln_w: Tensor<B, 1>,
    post_ln_w: Tensor<B, 1>,
    attn: Attention,
    rotary: RotaryEmbedding<B>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_size: usize,
    kv_size: usize,
}

pub struct Qwen2ForCausalLM<B: Backend> {
    embed_tokens: Tensor<B, 2>,
    layers: Vec<LayerWeights<B>>,
    norm_w: Tensor<B, 1>,
    lm_head_weight_t: Tensor<B, 2>,
    rms_norm_eps: f64,
}

impl<B: Backend<IntElem = i32>> Qwen2ForCausalLM<B> {
    pub(crate) fn new(
        config: &ModelConfig,
        repo: &dyn WeightRepo,
        device: &B::Device,
    ) -> Result<Self> {
        let embed_tokens = tensor2_from_repo::<B>(repo, "model.embed_tokens.weight", device)?;
        let norm_w = tensor1_from_repo::<B>(repo, "model.norm.weight", device)?;

        let head_dim = config.head_dim();
        let q_size = config.num_attention_heads * head_dim;
        let kv_size = config.num_key_value_heads * head_dim;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let base = format!("model.layers.{i}");

            let qkv_proj_w = cat_tensor2_from_repo::<B>(
                repo,
                &[
                    format!("{base}.self_attn.q_proj.weight"),
                    format!("{base}.self_attn.k_proj.weight"),
                    format!("{base}.self_attn.v_proj.weight"),
                ],
                [q_size + kv_size + kv_size, config.hidden_size],
                device,
            )?;

            let qkv_proj_bias = cat_tensor1_from_repo::<B>(
                repo,
                &[
                    format!("{base}.self_attn.q_proj.bias"),
                    format!("{base}.self_attn.k_proj.bias"),
                    format!("{base}.self_attn.v_proj.bias"),
                ],
                [q_size + kv_size + kv_size],
                device,
            )?;

            let gate_up_w = cat_tensor2_from_repo::<B>(
                repo,
                &[
                    format!("{base}.mlp.gate_proj.weight"),
                    format!("{base}.mlp.up_proj.weight"),
                ],
                [config.intermediate_size * 2, config.hidden_size],
                device,
            )?;

            layers.push(LayerWeights {
                qkv_proj_w,
                qkv_proj_bias,
                o_proj_w: tensor2_from_repo::<B>(
                    repo,
                    &format!("{base}.self_attn.o_proj.weight"),
                    device,
                )?,
                o_proj_bias: tensor1_from_repo::<B>(
                    repo,
                    &format!("{base}.self_attn.o_proj.bias"),
                    device,
                )
                .ok(),
                gate_up_w,
                down_proj_w: tensor2_from_repo::<B>(
                    repo,
                    &format!("{base}.mlp.down_proj.weight"),
                    device,
                )?,
                input_ln_w: tensor1_from_repo::<B>(
                    repo,
                    &format!("{base}.input_layernorm.weight"),
                    device,
                )?,
                post_ln_w: tensor1_from_repo::<B>(
                    repo,
                    &format!("{base}.post_attention_layernorm.weight"),
                    device,
                )?,
                attn: Attention::new(
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    head_dim,
                ),
                rotary: RotaryEmbedding::new(
                    head_dim,
                    config.max_position_embeddings,
                    config.rope_theta,
                    device,
                )?,
                num_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                head_dim,
                q_size,
                kv_size,
            });
        }

        let lm_head_weight_t = if config.tie_word_embeddings {
            tensor2_transposed_from_repo::<B>(repo, "model.embed_tokens.weight", device)?
        } else {
            tensor2_transposed_from_repo::<B>(repo, "lm_head.weight", device)?
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm_w,
            lm_head_weight_t,
            rms_norm_eps: config.rms_norm_eps,
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor<B, 1, Int>,
        positions: &Tensor<B, 1, Int>,
        kv_caches: &mut [KvCache<B>],
        ctx: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        ensure!(
            kv_caches.len() == self.layers.len(),
            "kv cache layer mismatch"
        );

        let mut hidden_states = self.embed_tokens.clone().select(0, input_ids.clone());
        let mut residual: Option<Tensor<B, 2>> = None;

        for (i, layer) in self.layers.iter().enumerate() {
            let (normed, new_residual) = if let Some(res) = &residual {
                let x = hidden_states.clone() + res.clone();
                (rms_norm_2d(&x, &layer.input_ln_w, self.rms_norm_eps)?, x)
            } else {
                (
                    rms_norm_2d(&hidden_states, &layer.input_ln_w, self.rms_norm_eps)?,
                    hidden_states.clone(),
                )
            };

            let _scope = Scope::new("layer_qkv_proj");
            let qkv = linear_2d(&normed, &layer.qkv_proj_w);
            // Add QKV bias
            let qkv = qkv + layer.qkv_proj_bias.clone().unsqueeze_dim::<2>(0);
            profiler::sync_backend::<B>(&qkv.device())?;
            drop(_scope);
            let (q, k, v) = split_qkv(
                &qkv,
                layer.q_size,
                layer.kv_size,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
            )?;

            // Qwen2: no q_norm/k_norm

            let _scope = Scope::new("layer_rope");
            let (q, k) = layer.rotary.forward(positions, &q, &k)?;
            profiler::sync_backend::<B>(&q.device())?;
            drop(_scope);
            let _scope = Scope::new("layer_attention");
            let o = layer.attn.forward(&q, &k, &v, &mut kv_caches[i], ctx)?;
            profiler::sync_backend::<B>(&o.device())?;
            drop(_scope);
            let n = o.shape().as_slice()[0];
            let o = o.reshape([n, layer.num_heads * layer.head_dim]);
            let _scope = Scope::new("layer_o_proj");
            let mut attn_out = linear_2d(&o, &layer.o_proj_w);
            if let Some(bias) = &layer.o_proj_bias {
                attn_out = attn_out + bias.clone().unsqueeze_dim::<2>(0);
            }
            profiler::sync_backend::<B>(&attn_out.device())?;
            drop(_scope);

            let x = attn_out + new_residual.clone();
            let normed = rms_norm_2d(&x, &layer.post_ln_w, self.rms_norm_eps)?;
            let _scope = Scope::new("layer_mlp");
            let gate_up = linear_2d(&normed, &layer.gate_up_w);
            let mlp_act = silu_and_mul_2d(&gate_up)?;
            let mlp_out = linear_2d(&mlp_act, &layer.down_proj_w);
            profiler::sync_backend::<B>(&mlp_out.device())?;
            drop(_scope);

            hidden_states = mlp_out;
            residual = Some(x);
        }

        let hidden_states = if let Some(res) = residual {
            let x = hidden_states + res;
            rms_norm_2d(&x, &self.norm_w, self.rms_norm_eps)?
        } else {
            rms_norm_2d(&hidden_states, &self.norm_w, self.rms_norm_eps)?
        };

        Ok(hidden_states)
    }

    pub fn compute_logits(
        &self,
        hidden_states: &Tensor<B, 2>,
        ctx: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        let hidden = if ctx.is_prefill {
            let cu = &ctx.cu_seqlens_q_host;
            let batch = cu.len().saturating_sub(1);
            let mut indices = Vec::with_capacity(batch);
            for i in 0..batch {
                indices.push(cu[i + 1] - 1);
            }
            let idx = Tensor::<B, 1, Int>::from_data(
                TensorData::new(indices, [batch]),
                &hidden_states.device(),
            );
            hidden_states.clone().select(0, idx)
        } else {
            hidden_states.clone()
        };

        Ok(hidden
            .cast(DType::F32)
            .matmul(self.lm_head_weight_t.clone().cast(DType::F32))
            .cast(native_float_dtype::<B>()))
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}
