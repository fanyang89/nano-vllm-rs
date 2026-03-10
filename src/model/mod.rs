pub mod common;
pub mod qwen2;
pub mod qwen3;

use anyhow::{Result, anyhow};
use burn::tensor::{Int, Tensor, backend::Backend};

use crate::config::ModelConfig;
use crate::engine::kv_cache::KvCache;
use crate::model::common::WeightRepo;
use crate::utils::context::AttentionContext;

pub(crate) enum CausalLMModel<B: Backend<IntElem = i32>> {
    Qwen2(qwen2::Qwen2ForCausalLM<B>),
    Qwen3(qwen3::Qwen3ForCausalLM<B>),
}

impl<B: Backend<IntElem = i32>> CausalLMModel<B> {
    pub(crate) fn from_config(
        config: &ModelConfig,
        model_path: &std::path::Path,
        repo: &dyn WeightRepo,
        device: &B::Device,
    ) -> Result<Self> {
        match config.model_type.as_deref() {
            Some("qwen2") => Ok(Self::Qwen2(qwen2::Qwen2ForCausalLM::new(
                config, repo, device,
            )?)),
            Some("qwen3") => Ok(Self::Qwen3(qwen3::Qwen3ForCausalLM::new(
                config, model_path, device,
            )?)),
            Some(other) => Err(anyhow!("unsupported model_type: {other}")),
            None => Err(anyhow!("model_type not specified in config")),
        }
    }

    pub(crate) fn forward(
        &self,
        input_ids: &Tensor<B, 1, Int>,
        positions: &Tensor<B, 1, Int>,
        kv_caches: &mut [KvCache<B>],
        ctx: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        match self {
            Self::Qwen2(m) => m.forward(input_ids, positions, kv_caches, ctx),
            Self::Qwen3(m) => m.forward(input_ids, positions, kv_caches, ctx),
        }
    }

    pub(crate) fn compute_logits(
        &self,
        hidden_states: &Tensor<B, 2>,
        ctx: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        match self {
            Self::Qwen2(m) => m.compute_logits(hidden_states, ctx),
            Self::Qwen3(m) => m.compute_logits(hidden_states, ctx),
        }
    }

    pub(crate) fn num_layers(&self) -> usize {
        match self {
            Self::Qwen2(m) => m.num_layers(),
            Self::Qwen3(m) => m.num_layers(),
        }
    }
}
