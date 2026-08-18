use anyhow::{ensure, Result};
use burn::tensor::{DType, Element, Int, Tensor, TensorData};

use super::full_attention::FullAttention;
use super::gated_delta::cube::GatedDeltaBackend;
use super::gated_delta::layer::{GatedDeltaCache, GatedDeltaNet};
use super::moe::Moe;
use super::{f32_data, LayerKind, LayerTensorNames, Qwen35MoeConfig, TokenMixerTensorNames};
use crate::backend::CpuBackend;
use crate::engine::kv_cache::KvCache;
use crate::gguf::{GgmlType, GgufFile};
use crate::quant::cube::QuantizedMatmulBackend;
use crate::utils::context::AttentionContext;

enum TokenMixer<B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend> {
    GatedDeltaNet(GatedDeltaNet<B>),
    FullAttention(FullAttention<B>),
}

pub enum LayerCache<B: burn::tensor::backend::Backend<IntElem = i32>> {
    GatedDeltaNet(GatedDeltaCache<B>),
    FullAttention(KvCache<B>),
}

impl<B: burn::tensor::backend::Backend<IntElem = i32>> LayerCache<B> {
    pub fn new(
        kind: LayerKind,
        batch_size: usize,
        num_blocks: usize,
        block_size: usize,
        config: &Qwen35MoeConfig,
        device: &B::Device,
    ) -> Self {
        match kind {
            LayerKind::GatedDeltaNet => {
                Self::GatedDeltaNet(GatedDeltaCache::new(batch_size, config, device))
            }
            LayerKind::FullAttention => Self::FullAttention(KvCache::new(
                num_blocks,
                block_size,
                config.num_key_value_heads,
                config.head_dim,
                device,
            )),
        }
    }
}

pub struct DecoderLayer<B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend> {
    token_mixer: TokenMixer<B>,
    input_norm: Tensor<B, 1>,
    post_attention_norm: Tensor<B, 1>,
    moe: Moe<CpuBackend>,
    hidden_size: usize,
    rms_norm_eps: f64,
}

impl<B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend> DecoderLayer<B> {
    pub fn load(
        gguf: &GgufFile,
        layer_index: usize,
        config: &Qwen35MoeConfig,
        device: &B::Device,
    ) -> Result<Self> {
        let kind = config.layer_kind(layer_index);
        let names = LayerTensorNames::new(layer_index, kind);
        let token_mixer = match &names.token_mixer {
            TokenMixerTensorNames::GatedDeltaNet { .. } => TokenMixer::GatedDeltaNet(
                GatedDeltaNet::load(gguf, &names.token_mixer, config, device)?,
            ),
            TokenMixerTensorNames::FullAttention { .. } => TokenMixer::FullAttention(
                FullAttention::load(gguf, &names.token_mixer, config, device)?,
            ),
        };

        Ok(Self {
            token_mixer,
            input_norm: load_norm(gguf, &names.input_norm, config.hidden_size, device)?,
            post_attention_norm: load_norm(
                gguf,
                &names.post_attention_norm,
                config.hidden_size,
                device,
            )?,
            moe: Moe::load(gguf, &names.moe, config, &Default::default())?,
            hidden_size: config.hidden_size,
            rms_norm_eps: config.rms_norm_eps,
        })
    }

    pub fn forward_decode(
        &self,
        hidden: Tensor<B, 2>,
        positions: &Tensor<B, 1, Int>,
        cache: LayerCache<B>,
        context: &AttentionContext<B>,
    ) -> Result<(Tensor<B, 2>, LayerCache<B>)> {
        ensure!(
            !context.is_prefill,
            "decoder layer only supports single-token decode"
        );
        let [batch_size, hidden_size] = hidden.dims();
        ensure!(
            hidden_size == self.hidden_size,
            "decoder hidden width mismatch"
        );
        ensure!(
            positions.dims() == [batch_size],
            "decoder position shape mismatch"
        );

        let normed = rms_norm(hidden.clone(), self.input_norm.clone(), self.rms_norm_eps);
        let (mixed, cache) = match (&self.token_mixer, cache) {
            (TokenMixer::GatedDeltaNet(layer), LayerCache::GatedDeltaNet(cache)) => {
                let (output, cache) = layer.forward_decode(normed, cache)?;
                (output, LayerCache::GatedDeltaNet(cache))
            }
            (TokenMixer::FullAttention(layer), LayerCache::FullAttention(mut cache)) => {
                let output = layer.forward(normed, positions, &mut cache, context)?;
                (output, LayerCache::FullAttention(cache))
            }
            _ => anyhow::bail!("decoder layer cache type mismatch"),
        };
        let residual = hidden + mixed;
        Ok((self.forward_moe(residual)?, cache))
    }

    pub fn forward_prefill(
        &self,
        hidden: Tensor<B, 2>,
        positions: &Tensor<B, 1, Int>,
        cache: LayerCache<B>,
        context: &AttentionContext<B>,
    ) -> Result<(Tensor<B, 2>, LayerCache<B>)> {
        ensure!(context.is_prefill, "prefill context is required");
        let [tokens, hidden_size] = hidden.dims();
        ensure!(
            hidden_size == self.hidden_size,
            "decoder hidden width mismatch"
        );
        ensure!(
            positions.dims() == [tokens],
            "decoder position shape mismatch"
        );

        let normed = rms_norm(hidden.clone(), self.input_norm.clone(), self.rms_norm_eps);
        let (mixed, cache) = match (&self.token_mixer, cache) {
            (TokenMixer::GatedDeltaNet(layer), LayerCache::GatedDeltaNet(cache)) => {
                ensure!(
                    context.kv_slot_indices.is_none(),
                    "prefix-cache prefill is not supported for Gated DeltaNet layers"
                );
                let (output, cache) =
                    layer.forward_prefill(normed, &context.cu_seqlens_q_host, cache)?;
                (output, LayerCache::GatedDeltaNet(cache))
            }
            (TokenMixer::FullAttention(layer), LayerCache::FullAttention(mut cache)) => {
                let output = layer.forward(normed, positions, &mut cache, context)?;
                (output, LayerCache::FullAttention(cache))
            }
            _ => anyhow::bail!("decoder layer cache type mismatch"),
        };
        let residual = hidden + mixed;
        Ok((self.forward_moe(residual)?, cache))
    }

    fn forward_moe(&self, residual: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        let moe_input = rms_norm(
            residual.clone(),
            self.post_attention_norm.clone(),
            self.rms_norm_eps,
        );
        let moe_output = self.moe.forward(to_cpu(moe_input)?)?;
        let moe_output = from_cpu(moe_output, &residual.device())?;
        Ok(residual + moe_output)
    }
}

fn rms_norm<B: burn::tensor::backend::Backend>(
    input: Tensor<B, 2>,
    weight: Tensor<B, 1>,
    epsilon: f64,
) -> Tensor<B, 2> {
    let native_dtype = <B::FloatElem as Element>::dtype();
    let input = input.cast(DType::F32);
    let inv_rms = input
        .clone()
        .powf_scalar(2.0)
        .mean_dim(1)
        .add_scalar(epsilon as f32)
        .sqrt()
        .recip();
    (input * inv_rms * weight.cast(DType::F32).unsqueeze_dim::<2>(0)).cast(native_dtype)
}

fn to_cpu<B: burn::tensor::backend::Backend>(input: Tensor<B, 2>) -> Result<Tensor<CpuBackend, 2>> {
    let shape = input.dims();
    let data = input.cast(DType::F32).into_data().to_vec::<f32>()?;
    Ok(Tensor::<CpuBackend, 2>::from_data(
        TensorData::new(data, shape),
        &Default::default(),
    ))
}

fn from_cpu<B: burn::tensor::backend::Backend>(
    input: Tensor<CpuBackend, 2>,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let shape = input.dims();
    let data = input.into_data().to_vec::<f32>()?;
    Ok(
        Tensor::<B, 2>::from_data(TensorData::new(data, shape), device)
            .cast(<B::FloatElem as Element>::dtype()),
    )
}

fn load_norm<B: burn::tensor::backend::Backend>(
    gguf: &GgufFile,
    name: &str,
    length: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let info = gguf.tensor_info(name)?;
    ensure!(
        info.shape == [length],
        "GGUF norm tensor {name} shape mismatch"
    );
    ensure!(
        info.kind == GgmlType::F32,
        "GGUF norm tensor {name} must be F32"
    );
    Ok(Tensor::<B, 1>::from_data(
        TensorData::new(f32_data(gguf.tensor_data(name)?, length, name)?, [length]),
        device,
    )
    .cast(DType::F32))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_context<B: burn::tensor::backend::Backend<IntElem = i32>>(
        device: &B::Device,
    ) -> AttentionContext<B> {
        let cumulative = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![0, 1], [2]), device);
        AttentionContext {
            is_prefill: false,
            seq_ids: vec![0],
            cu_seqlens_q: cumulative.clone(),
            cu_seqlens_q_host: vec![0, 1],
            cu_seqlens_k: cumulative,
            cu_seqlens_k_host: vec![0, 1],
            max_seqlen_q: 1,
            max_seqlen_k: 1,
            slot_mapping: Tensor::<B, 1, Int>::zeros([1], device),
            slot_mapping_host: vec![0],
            context_lens: Some(Tensor::<B, 1, Int>::ones([1], device)),
            context_lens_host: Some(vec![1]),
            last_block_ids: Some(vec![0]),
            last_block_lens: Some(vec![1]),
            kv_slot_indices: Some(vec![Tensor::<B, 1, Int>::zeros([1], device)]),
        }
    }

    fn prefill_context<B: burn::tensor::backend::Backend<IntElem = i32>>(
        device: &B::Device,
    ) -> AttentionContext<B> {
        let cumulative = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![0, 2], [2]), device);
        AttentionContext {
            is_prefill: true,
            seq_ids: vec![0],
            cu_seqlens_q: cumulative.clone(),
            cu_seqlens_q_host: vec![0, 2],
            cu_seqlens_k: cumulative,
            cu_seqlens_k_host: vec![0, 2],
            max_seqlen_q: 2,
            max_seqlen_k: 2,
            slot_mapping: Tensor::<B, 1, Int>::from_data(TensorData::new(vec![0, 1], [2]), device),
            slot_mapping_host: vec![0, 1],
            context_lens: None,
            context_lens_host: None,
            last_block_ids: None,
            last_block_lens: None,
            kv_slot_indices: None,
        }
    }

    fn run_real_layer<B>()
    where
        B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend,
        B::Device: Default,
    {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let device = Default::default();
        let layer = DecoderLayer::<B>::load(&gguf, 0, &config, &device).unwrap();
        let hidden = Tensor::<B, 2>::zeros([1, config.hidden_size], &device);
        let positions = Tensor::<B, 1, Int>::zeros([1], &device);
        let cache = LayerCache::new(config.layer_kind(0), 1, 1, 16, &config, &device);
        let (output, _) = layer
            .forward_decode(hidden, &positions, cache, &decode_context::<B>(&device))
            .unwrap();

        assert_eq!(output.dims(), [1, config.hidden_size]);
        let _ = output.into_data();

        let hidden = Tensor::<B, 2>::zeros([2, config.hidden_size], &device);
        let positions = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![0, 1], [2]), &device);
        let cache = LayerCache::new(config.layer_kind(0), 1, 1, 16, &config, &device);
        let (output, _) = layer
            .forward_prefill(hidden, &positions, cache, &prefill_context::<B>(&device))
            .unwrap();
        assert_eq!(output.dims(), [2, config.hidden_size]);
        let _ = output.into_data();
    }

    #[cfg(feature = "cpu")]
    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn runs_real_cpu_decoder_layer() {
        run_real_layer::<CpuBackend>();
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn runs_real_cuda_decoder_layer_with_cpu_moe() {
        run_real_layer::<crate::backend::CudaBackend>();
    }
}
