use anyhow::{Result, ensure};
use burn::tensor::{DType, Element, Int, Tensor, TensorData};

use crate::engine::kv_cache::KvCache;
use crate::gguf::{GgmlType, GgufFile};
use crate::layers::attention::Attention;
use crate::layers::rotary_embedding::RotaryEmbedding;
use crate::model::qwen35moe::{GgufLinear, Qwen35MoeConfig, TokenMixerTensorNames, f32_data};
use crate::quant::cube::QuantizedMatmulBackend;
use crate::utils::context::AttentionContext;

pub struct FullAttention<B: QuantizedMatmulBackend<IntElem = i32>> {
    query: GgufLinear<B>,
    key: GgufLinear<B>,
    value: GgufLinear<B>,
    output: GgufLinear<B>,
    query_norm: Tensor<B, 1>,
    key_norm: Tensor<B, 1>,
    attention: Attention,
    rotary: RotaryEmbedding<B>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
}

impl<B: QuantizedMatmulBackend<IntElem = i32>> FullAttention<B> {
    pub fn load(
        gguf: &GgufFile,
        names: &TokenMixerTensorNames,
        config: &Qwen35MoeConfig,
        device: &B::Device,
    ) -> Result<Self> {
        let TokenMixerTensorNames::FullAttention {
            query,
            key,
            value,
            output,
            query_norm,
            key_norm,
        } = names
        else {
            anyhow::bail!("cannot load full attention from Gated DeltaNet tensor names");
        };
        let query_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;

        Ok(Self {
            query: load_linear(gguf, query, [2 * query_dim, config.hidden_size], device)?,
            key: load_linear(gguf, key, [kv_dim, config.hidden_size], device)?,
            value: load_linear(gguf, value, [kv_dim, config.hidden_size], device)?,
            output: load_linear(gguf, output, [config.hidden_size, query_dim], device)?,
            query_norm: load_f32_norm(gguf, query_norm, config.head_dim, device)?,
            key_norm: load_f32_norm(gguf, key_norm, config.head_dim, device)?,
            attention: Attention::new(
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
            ),
            rotary: RotaryEmbedding::new_partial(
                config.head_dim,
                2 * config.rope_dimension_sections.iter().sum::<usize>(),
                config.max_position_embeddings,
                config.rope_theta,
                device,
            )?,
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            rms_norm_eps: config.rms_norm_eps,
        })
    }

    pub fn forward(
        &self,
        hidden: Tensor<B, 2>,
        positions: &Tensor<B, 1, Int>,
        kv_cache: &mut KvCache<B>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        let [tokens, _] = hidden.dims();
        ensure!(
            positions.dims() == [tokens],
            "attention position shape mismatch"
        );
        let query_gate =
            self.query
                .forward(hidden.clone())
                .reshape([tokens, self.num_heads, 2 * self.head_dim]);
        let query = rms_norm(
            query_gate
                .clone()
                .slice([0..tokens, 0..self.num_heads, 0..self.head_dim]),
            self.query_norm.clone(),
            self.rms_norm_eps,
        );
        let gate = query_gate
            .slice([
                0..tokens,
                0..self.num_heads,
                self.head_dim..2 * self.head_dim,
            ])
            .reshape([tokens, self.num_heads * self.head_dim]);
        let key = rms_norm(
            self.key
                .forward(hidden.clone())
                .reshape([tokens, self.num_kv_heads, self.head_dim]),
            self.key_norm.clone(),
            self.rms_norm_eps,
        );
        let value = self
            .value
            .forward(hidden)
            .reshape([tokens, self.num_kv_heads, self.head_dim]);
        let (query, key) = self.rotary.forward(positions, &query, &key)?;
        let mixed = self
            .attention
            .forward(&query, &key, &value, kv_cache, context)?
            .reshape([tokens, self.num_heads * self.head_dim])
            * burn::tensor::activation::sigmoid(gate);
        Ok(self.output.forward(mixed))
    }
}

fn rms_norm<B: burn::tensor::backend::Backend>(
    input: Tensor<B, 3>,
    weight: Tensor<B, 1>,
    epsilon: f64,
) -> Tensor<B, 3> {
    let native_dtype = <B::FloatElem as Element>::dtype();
    let input = input.cast(DType::F32);
    let inv_rms = input
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(epsilon as f32)
        .sqrt()
        .recip();
    (input
        * inv_rms
        * weight
            .cast(DType::F32)
            .unsqueeze_dim::<2>(0)
            .unsqueeze_dim::<3>(0))
    .cast(native_dtype)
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

fn load_f32_norm<B: burn::tensor::backend::Backend>(
    gguf: &GgufFile,
    name: &str,
    length: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let info = gguf.tensor_info(name)?;
    ensure!(info.shape == [length], "GGUF tensor {name} shape mismatch");
    ensure!(info.kind == GgmlType::F32, "GGUF tensor {name} must be F32");
    let data = f32_data(gguf.tensor_data(name)?, length, name)?;
    Ok(Tensor::<B, 1>::from_data(TensorData::new(data, [length]), device).cast(DType::F32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::qwen35moe::{LayerKind, LayerTensorNames};

    fn single_token_context<B: burn::tensor::backend::Backend<IntElem = i32>>(
        device: &B::Device,
    ) -> AttentionContext<B> {
        let cumulative = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![0, 1], [2]), device);
        AttentionContext {
            is_prefill: true,
            seq_ids: vec![0],
            cu_seqlens_q: cumulative.clone(),
            cu_seqlens_q_host: vec![0, 1],
            cu_seqlens_k: cumulative,
            cu_seqlens_k_host: vec![0, 1],
            max_seqlen_q: 1,
            max_seqlen_k: 1,
            slot_mapping: Tensor::<B, 1, Int>::zeros([1], device),
            slot_mapping_host: vec![0],
            context_lens: None,
            context_lens_host: None,
            last_block_ids: None,
            last_block_lens: None,
            kv_slot_indices: None,
        }
    }

    fn run_real_attention<B>()
    where
        B: QuantizedMatmulBackend<IntElem = i32>,
        B::Device: Default,
    {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let names = LayerTensorNames::new(3, LayerKind::FullAttention);
        let device = Default::default();
        let layer = FullAttention::<B>::load(&gguf, &names.token_mixer, &config, &device).unwrap();
        let hidden = Tensor::<B, 2>::zeros([1, config.hidden_size], &device);
        let positions = Tensor::<B, 1, Int>::zeros([1], &device);
        let context = single_token_context::<B>(&device);
        let mut cache =
            KvCache::<B>::new(1, 16, config.num_key_value_heads, config.head_dim, &device);
        let output = layer
            .forward(hidden, &positions, &mut cache, &context)
            .unwrap();

        assert_eq!(output.dims(), [1, config.hidden_size]);
        let _ = output.into_data();
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn applies_per_head_query_gate() {
        type B = crate::backend::CpuBackend;
        let device = Default::default();
        let dense = |data, shape| {
            GgufLinear::Dense(Tensor::<B, 2>::from_data(
                TensorData::new(data, shape),
                &device,
            ))
        };
        let layer = FullAttention::<B> {
            query: dense(
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0_f32.ln(), 0.0],
                [4, 2],
            ),
            key: dense(vec![0.0; 4], [2, 2]),
            value: dense(vec![2.0, 0.0, 4.0, 0.0], [2, 2]),
            output: dense(vec![1.0, 0.0, 0.0, 1.0], [2, 2]),
            query_norm: Tensor::<B, 1>::ones([2], &device),
            key_norm: Tensor::<B, 1>::ones([2], &device),
            attention: Attention::new(1, 1, 2),
            rotary: RotaryEmbedding::new(2, 16, 10_000.0, &device).unwrap(),
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            rms_norm_eps: 1e-6,
        };
        let hidden = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0, 0.0], [1, 2]), &device);
        let positions = Tensor::<B, 1, Int>::zeros([1], &device);
        let mut cache = KvCache::<B>::new(1, 16, 1, 2, &device);
        let output = layer
            .forward(
                hidden,
                &positions,
                &mut cache,
                &single_token_context::<B>(&device),
            )
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        assert!((output[0] - 1.0).abs() < 1e-5);
        assert!((output[1] - 3.0).abs() < 1e-5);
    }

    #[cfg(feature = "cpu")]
    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_attention_layer_and_runs_prefill() {
        run_real_attention::<crate::backend::CpuBackend>();
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_attention_layer_and_runs_cuda_prefill() {
        run_real_attention::<crate::backend::CudaBackend>();
    }
}
