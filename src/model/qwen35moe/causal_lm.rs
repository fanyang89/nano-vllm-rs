use anyhow::{Result, ensure};
use burn::tensor::{DType, Element, Int, Tensor, TensorData};

use super::decoder::{DecoderLayer, LayerCache};
use super::gated_delta::cube::GatedDeltaBackend;
use super::{GgufLinear, Qwen35MoeConfig, f32_data};
use crate::gguf::{GgmlType, GgufFile};
use crate::quant::cube::QuantizedMatmulBackend;
use crate::utils::context::AttentionContext;

pub struct Qwen35MoeForCausalLM<B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend> {
    embedding: GgufLinear<B>,
    layers: Vec<DecoderLayer<B>>,
    output_norm: Tensor<B, 1>,
    output: GgufLinear<B>,
    config: Qwen35MoeConfig,
}

impl<B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend> Qwen35MoeForCausalLM<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self> {
        let config = Qwen35MoeConfig::from_gguf(gguf)?;
        let embedding = load_linear(
            gguf,
            "token_embd.weight",
            [config.vocab_size, config.hidden_size],
            device,
        )?;
        let output = load_linear(
            gguf,
            "output.weight",
            [config.vocab_size, config.hidden_size],
            device,
        )?;
        let output_norm = load_norm(gguf, "output_norm.weight", config.hidden_size, device)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::load(gguf, layer, &config, device)?);
        }
        Ok(Self {
            embedding,
            layers,
            output_norm,
            output,
            config,
        })
    }

    pub fn create_caches(
        &self,
        batch_size: usize,
        num_blocks: usize,
        block_size: usize,
        device: &B::Device,
    ) -> Vec<LayerCache<B>> {
        self.config
            .layer_kinds
            .iter()
            .copied()
            .map(|kind| {
                LayerCache::new(
                    kind,
                    batch_size,
                    num_blocks,
                    block_size,
                    &self.config,
                    device,
                )
            })
            .collect()
    }

    pub fn forward(
        &self,
        input_ids: Tensor<B, 1, Int>,
        positions: &Tensor<B, 1, Int>,
        caches: Vec<LayerCache<B>>,
        context: &AttentionContext<B>,
    ) -> Result<(Tensor<B, 2>, Vec<LayerCache<B>>)> {
        ensure!(
            caches.len() == self.layers.len(),
            "hybrid cache layer count mismatch"
        );
        let mut hidden = self.embedding.embedding(input_ids);
        let mut next_caches = Vec::with_capacity(caches.len());
        for (layer, cache) in self.layers.iter().zip(caches) {
            let result = if context.is_prefill {
                layer.forward_prefill(hidden, positions, cache, context)?
            } else {
                layer.forward_decode(hidden, positions, cache, context)?
            };
            hidden = result.0;
            next_caches.push(result.1);
        }
        Ok((
            rms_norm(hidden, self.output_norm.clone(), self.config.rms_norm_eps),
            next_caches,
        ))
    }

    pub fn compute_logits(
        &self,
        hidden: Tensor<B, 2>,
        context: &AttentionContext<B>,
    ) -> Tensor<B, 2> {
        let hidden = if context.is_prefill {
            let last_tokens = context
                .cu_seqlens_q_host
                .windows(2)
                .map(|sequence| sequence[1] - 1)
                .collect::<Vec<_>>();
            let device = hidden.device();
            hidden.select(
                0,
                Tensor::<B, 1, Int>::from_data(
                    TensorData::new(last_tokens.clone(), [last_tokens.len()]),
                    &device,
                ),
            )
        } else {
            hidden
        };
        self.output.forward(hidden)
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn config(&self) -> &Qwen35MoeConfig {
        &self.config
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

fn load_linear<B: QuantizedMatmulBackend>(
    gguf: &GgufFile,
    name: &str,
    expected_shape: [usize; 2],
    device: &B::Device,
) -> Result<GgufLinear<B>> {
    let info = gguf.tensor_info(name)?;
    ensure!(
        info.shape == expected_shape,
        "GGUF linear tensor {name} shape mismatch: expected {expected_shape:?}, found {:?}",
        info.shape
    );
    GgufLinear::load(gguf, name, device)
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

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_packed_token_embedding() {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let device = Default::default();
        let embedding = load_linear::<CpuBackend>(
            &gguf,
            "token_embd.weight",
            [config.vocab_size, config.hidden_size],
            &device,
        )
        .unwrap();
        let output = embedding
            .embedding(Tensor::<CpuBackend, 1, Int>::zeros([1], &device))
            .into_data();

        assert_eq!(output.shape, [1, config.hidden_size].into());
    }
}
