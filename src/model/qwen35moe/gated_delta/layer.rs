use anyhow::{ensure, Context, Result};
use burn::tensor::{
    activation::{sigmoid, silu, softplus},
    DType, Element, Tensor, TensorData,
};

use super::cube::{
    causal_conv_scan, causal_conv_step, recurrent_delta_scan, recurrent_delta_step,
    GatedDeltaBackend,
};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::qwen35moe::{f32_data, GgufLinear, Qwen35MoeConfig, TokenMixerTensorNames};
use crate::quant::cube::QuantizedMatmulBackend;

#[derive(Clone)]
pub struct GatedDeltaCache<B: burn::tensor::backend::Backend> {
    pub conv: Tensor<B, 3>,
    pub recurrent: Tensor<B, 4>,
}

impl<B: burn::tensor::backend::Backend> GatedDeltaCache<B> {
    pub fn new(batch_size: usize, config: &Qwen35MoeConfig, device: &B::Device) -> Self {
        let conv_dim =
            2 * config.linear_num_key_heads * config.linear_head_dim + config.linear_inner_size;
        Self {
            conv: Tensor::<B, 3>::zeros(
                [batch_size, conv_dim, config.linear_conv_kernel_dim],
                device,
            )
            .cast(DType::F32),
            recurrent: Tensor::<B, 4>::zeros(
                [
                    batch_size,
                    config.linear_num_value_heads,
                    config.linear_head_dim,
                    config.linear_head_dim,
                ],
                device,
            )
            .cast(DType::F32),
        }
    }
}

#[derive(Clone)]
pub struct GatedDeltaNet<B: QuantizedMatmulBackend + GatedDeltaBackend> {
    qkv: GgufLinear<B>,
    gate: GgufLinear<B>,
    beta: GgufLinear<B>,
    alpha: GgufLinear<B>,
    output: GgufLinear<B>,
    conv_weight: Tensor<B, 2>,
    time_step_bias: Tensor<B, 1>,
    decay: Tensor<B, 1>,
    norm_weight: Tensor<B, 1>,
    num_key_heads: usize,
    num_value_heads: usize,
    head_dim: usize,
    conv_dim: usize,
    rms_norm_eps: f64,
}

impl<B: QuantizedMatmulBackend + GatedDeltaBackend> GatedDeltaNet<B> {
    pub fn load(
        gguf: &GgufFile,
        names: &TokenMixerTensorNames,
        config: &Qwen35MoeConfig,
        device: &B::Device,
    ) -> Result<Self> {
        let TokenMixerTensorNames::GatedDeltaNet {
            qkv,
            gate,
            conv1d,
            time_step_bias,
            decay,
            beta,
            alpha,
            norm,
            output,
        } = names
        else {
            anyhow::bail!("cannot load Gated DeltaNet from full-attention tensor names");
        };
        let key_dim = config.linear_num_key_heads * config.linear_head_dim;
        let conv_dim = 2 * key_dim + config.linear_inner_size;
        ensure!(
            config.linear_inner_size == config.linear_num_value_heads * config.linear_head_dim,
            "Gated DeltaNet inner size mismatch"
        );

        Ok(Self {
            qkv: load_linear(gguf, qkv, [conv_dim, config.hidden_size], device)?,
            gate: load_linear(
                gguf,
                gate,
                [config.linear_inner_size, config.hidden_size],
                device,
            )?,
            beta: load_linear(
                gguf,
                beta,
                [config.linear_num_value_heads, config.hidden_size],
                device,
            )?,
            alpha: load_linear(
                gguf,
                alpha,
                [config.linear_num_value_heads, config.hidden_size],
                device,
            )?,
            output: load_linear(
                gguf,
                output,
                [config.hidden_size, config.linear_inner_size],
                device,
            )?,
            conv_weight: load_f32_2d(
                gguf,
                conv1d,
                [conv_dim, config.linear_conv_kernel_dim],
                device,
            )?,
            time_step_bias: load_f32_1d(
                gguf,
                time_step_bias,
                config.linear_num_value_heads,
                device,
            )?,
            decay: load_f32_1d(gguf, decay, config.linear_num_value_heads, device)?,
            norm_weight: load_f32_1d(gguf, norm, config.linear_head_dim, device)?,
            num_key_heads: config.linear_num_key_heads,
            num_value_heads: config.linear_num_value_heads,
            head_dim: config.linear_head_dim,
            conv_dim,
            rms_norm_eps: config.rms_norm_eps,
        })
    }

    pub fn forward_decode(
        &self,
        hidden: Tensor<B, 2>,
        cache: GatedDeltaCache<B>,
    ) -> Result<(Tensor<B, 2>, GatedDeltaCache<B>)> {
        let [batch_size, hidden_size] = hidden.dims();
        ensure!(
            cache.conv.dims() == [batch_size, self.conv_dim, self.conv_weight.dims()[1]],
            "Gated DeltaNet conv cache shape mismatch"
        );
        ensure!(
            cache.recurrent.dims()
                == [
                    batch_size,
                    self.num_value_heads,
                    self.head_dim,
                    self.head_dim
                ],
            "Gated DeltaNet recurrent cache shape mismatch"
        );
        let mixed = self.qkv.forward(hidden.clone());
        let z = self.gate.forward(hidden.clone()).cast(DType::F32);
        let beta = sigmoid(self.beta.forward(hidden.clone()).cast(DType::F32));
        let alpha = self.alpha.forward(hidden).cast(DType::F32);
        let decay = recurrent_decay(alpha, self.time_step_bias.clone(), self.decay.clone());
        let (gated, cache) = self.forward_recurrent_step(mixed, z, beta, decay, cache);
        let output = self.output.forward(gated);
        ensure!(
            output.dims() == [batch_size, hidden_size],
            "Gated DeltaNet output shape mismatch"
        );
        Ok((output, cache))
    }

    fn forward_recurrent_step(
        &self,
        mixed: Tensor<B, 2>,
        z: Tensor<B, 2>,
        beta: Tensor<B, 2>,
        decay: Tensor<B, 2>,
        cache: GatedDeltaCache<B>,
    ) -> (Tensor<B, 2>, GatedDeltaCache<B>) {
        let batch_size = mixed.dims()[0];
        let (mixed, conv) = causal_conv_step(mixed, self.conv_weight.clone(), cache.conv);

        let key_dim = self.num_key_heads * self.head_dim;
        let query = mixed.clone().slice([0..batch_size, 0..key_dim]).reshape([
            batch_size,
            self.num_key_heads,
            self.head_dim,
        ]);
        let key = mixed
            .clone()
            .slice([0..batch_size, key_dim..2 * key_dim])
            .reshape([batch_size, self.num_key_heads, self.head_dim]);
        let value = mixed
            .slice([0..batch_size, 2 * key_dim..self.conv_dim])
            .reshape([batch_size, self.num_value_heads, self.head_dim]);
        let repeats = self.num_value_heads / self.num_key_heads;
        let query = tile_key_heads(query, repeats);
        let key = tile_key_heads(key, repeats);
        let (core, recurrent) = recurrent_delta_step(
            query,
            key,
            value,
            decay,
            beta,
            cache.recurrent,
            self.rms_norm_eps as f32,
        );

        let gated = self.normalize_and_gate(core, z, batch_size);
        (gated, GatedDeltaCache { conv, recurrent })
    }

    fn normalize_and_gate(&self, core: Tensor<B, 3>, z: Tensor<B, 2>, rows: usize) -> Tensor<B, 2> {
        let native_dtype = <B::FloatElem as Element>::dtype();
        let flat_rows = rows * self.num_value_heads;
        let core = core.reshape([flat_rows, self.head_dim]);
        let inv_rms = core
            .clone()
            .powf_scalar(2.0)
            .mean_dim(1)
            .add_scalar(self.rms_norm_eps as f32)
            .sqrt()
            .recip();
        let normalized = core * inv_rms * self.norm_weight.clone().unsqueeze_dim::<2>(0);
        let gated = normalized * silu(z.reshape([flat_rows, self.head_dim]));
        gated
            .reshape([rows, self.num_value_heads * self.head_dim])
            .cast(native_dtype)
    }

    pub fn forward_prefill(
        &self,
        hidden: Tensor<B, 2>,
        cumulative_lengths: &[i32],
        cache: GatedDeltaCache<B>,
    ) -> Result<(Tensor<B, 2>, GatedDeltaCache<B>)> {
        let [tokens, _] = hidden.dims();
        ensure!(
            cumulative_lengths.len() >= 2 && cumulative_lengths[0] == 0,
            "Gated DeltaNet prefill requires cumulative sequence lengths starting at zero"
        );
        ensure!(
            cumulative_lengths.last().copied() == Some(tokens as i32),
            "Gated DeltaNet cumulative sequence lengths do not cover all tokens"
        );
        ensure!(
            cumulative_lengths.windows(2).all(|pair| pair[0] < pair[1]),
            "Gated DeltaNet prefill sequences must be non-empty"
        );
        let batch_size = cumulative_lengths.len() - 1;
        let [cache_batch, conv_dim, conv_kernel] = cache.conv.dims();
        let [recurrent_batch, value_heads, key_dim, value_dim] = cache.recurrent.dims();
        ensure!(
            [cache_batch, conv_dim, conv_kernel]
                == [batch_size, self.conv_dim, self.conv_weight.dims()[1]]
                && [recurrent_batch, value_heads, key_dim, value_dim]
                    == [
                        batch_size,
                        self.num_value_heads,
                        self.head_dim,
                        self.head_dim,
                    ],
            "Gated DeltaNet prefill cache shape mismatch"
        );

        let mixed = self.qkv.forward(hidden.clone());
        let z = self.gate.forward(hidden.clone()).cast(DType::F32);
        let beta = sigmoid(self.beta.forward(hidden.clone()).cast(DType::F32));
        let alpha = self.alpha.forward(hidden).cast(DType::F32);
        let decay = recurrent_decay(alpha, self.time_step_bias.clone(), self.decay.clone());

        let device = mixed.device();
        let cumulative = Tensor::<B, 1, burn::tensor::Int>::from_data(
            TensorData::new(cumulative_lengths.to_vec(), [batch_size + 1]),
            &device,
        );
        let (mixed, conv) = causal_conv_scan(
            mixed,
            self.conv_weight.clone(),
            cache.conv,
            cumulative.clone(),
        );
        let key_dim = self.num_key_heads * self.head_dim;
        let query = mixed.clone().slice([0..tokens, 0..key_dim]).reshape([
            tokens,
            self.num_key_heads,
            self.head_dim,
        ]);
        let key = mixed
            .clone()
            .slice([0..tokens, key_dim..2 * key_dim])
            .reshape([tokens, self.num_key_heads, self.head_dim]);
        let value = mixed
            .slice([0..tokens, 2 * key_dim..self.conv_dim])
            .reshape([tokens, self.num_value_heads, self.head_dim]);
        let (core, recurrent) = recurrent_delta_scan(
            query,
            key,
            value,
            decay,
            beta,
            cache.recurrent,
            cumulative,
            self.rms_norm_eps as f32,
        );
        let gated = self.normalize_and_gate(core, z, tokens);

        Ok((
            self.output.forward(gated),
            GatedDeltaCache { conv, recurrent },
        ))
    }
}

fn tile_key_heads<B: burn::tensor::backend::Backend>(
    input: Tensor<B, 3>,
    repeats: usize,
) -> Tensor<B, 3> {
    input.repeat(&[1, repeats, 1])
}

fn recurrent_decay<B: burn::tensor::backend::Backend>(
    alpha: Tensor<B, 2>,
    time_step_bias: Tensor<B, 1>,
    decay: Tensor<B, 1>,
) -> Tensor<B, 2> {
    softplus(alpha + time_step_bias.unsqueeze_dim::<2>(0), 1.0) * decay.unsqueeze_dim::<2>(0)
}

fn load_linear<B: QuantizedMatmulBackend>(
    gguf: &GgufFile,
    name: &str,
    expected_shape: [usize; 2],
    device: &B::Device,
) -> Result<GgufLinear<B>> {
    ensure!(
        gguf.tensor_info(name)?.shape == expected_shape,
        "GGUF linear tensor {name} shape mismatch"
    );
    GgufLinear::load(gguf, name, device)
}

fn load_f32_1d<B: burn::tensor::backend::Backend>(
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

fn load_f32_2d<B: burn::tensor::backend::Backend>(
    gguf: &GgufFile,
    name: &str,
    shape: [usize; 2],
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let info = gguf.tensor_info(name)?;
    ensure!(info.shape == shape, "GGUF tensor {name} shape mismatch");
    ensure!(info.kind == GgmlType::F32, "GGUF tensor {name} must be F32");
    let data = f32_data(gguf.tensor_data(name)?, shape[0] * shape[1], name)
        .with_context(|| format!("failed to decode GGUF tensor {name}"))?;
    Ok(Tensor::<B, 2>::from_data(TensorData::new(data, shape), device).cast(DType::F32))
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;
    use crate::model::qwen35moe::{LayerTensorNames, Qwen35MoeConfig};

    #[test]
    fn applies_preconverted_gguf_recurrent_decay() {
        let device = Default::default();
        let alpha = Tensor::<CpuBackend, 2>::zeros([1, 1], &device).cast(DType::F32);
        let bias = Tensor::<CpuBackend, 1>::zeros([1], &device).cast(DType::F32);
        let decay = Tensor::<CpuBackend, 1>::from_data(TensorData::new(vec![-2.0], [1]), &device)
            .cast(DType::F32);
        let actual = recurrent_decay(alpha, bias, decay)
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];

        assert!((actual + 2.0 * 2.0_f32.ln()).abs() < 1e-5);
    }

    #[test]
    fn tiles_key_heads_to_match_converted_value_head_order() {
        let device = Default::default();
        let input = Tensor::<CpuBackend, 3>::from_data(
            TensorData::new(vec![10.0, 20.0], [1, 2, 1]),
            &device,
        );

        let actual = tile_key_heads(input, 2)
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(actual, [10.0, 20.0, 10.0, 20.0]);
    }

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_gdn_layer_and_runs_decode() {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let names = LayerTensorNames::new(0, config.layer_kind(0));
        let device = Default::default();
        let layer =
            GatedDeltaNet::<CpuBackend>::load(&gguf, &names.token_mixer, &config, &device).unwrap();
        let hidden = Tensor::<CpuBackend, 2>::zeros([1, config.hidden_size], &device);
        let cache = GatedDeltaCache::new(1, &config, &device);
        let (output, cache) = layer.forward_decode(hidden, cache).unwrap();

        assert_eq!(output.dims(), [1, config.hidden_size]);
        assert_eq!(
            cache.conv.dims(),
            [1, layer.conv_dim, config.linear_conv_kernel_dim]
        );
        assert_eq!(
            cache.recurrent.dims(),
            [
                1,
                config.linear_num_value_heads,
                config.linear_head_dim,
                config.linear_head_dim,
            ]
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use burn::tensor::{TensorData, Tolerance};

    use super::*;
    use crate::backend::CudaBackend;
    use crate::model::qwen35moe::{LayerTensorNames, Qwen35MoeConfig};

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_gdn_layer_and_runs_cuda_decode() {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let names = LayerTensorNames::new(0, config.layer_kind(0));
        let device = Default::default();
        let layer = GatedDeltaNet::<CudaBackend>::load(&gguf, &names.token_mixer, &config, &device)
            .unwrap();
        let hidden = Tensor::<CudaBackend, 2>::zeros([1, config.hidden_size], &device);
        let cache = GatedDeltaCache::new(1, &config, &device);
        let (output, cache) = layer.forward_decode(hidden, cache).unwrap();

        assert_eq!(output.dims(), [1, config.hidden_size]);
        assert_eq!(
            cache.conv.dims(),
            [1, layer.conv_dim, config.linear_conv_kernel_dim]
        );
        assert_eq!(
            cache.recurrent.dims(),
            [
                1,
                config.linear_num_value_heads,
                config.linear_head_dim,
                config.linear_head_dim,
            ]
        );
    }

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a qwen35moe GGUF"]
    fn batched_cuda_prefill_matches_repeated_decode() {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let names = LayerTensorNames::new(0, config.layer_kind(0));
        let device = Default::default();
        let layer = GatedDeltaNet::<CudaBackend>::load(&gguf, &names.token_mixer, &config, &device)
            .unwrap();
        let tokens = 5;
        let values = (0..tokens * config.hidden_size)
            .map(|index| (index as i32 % 17 - 8) as f32 * 0.01)
            .collect::<Vec<_>>();
        let hidden = Tensor::<CudaBackend, 2>::from_data(
            TensorData::new(values, [tokens, config.hidden_size]),
            &device,
        );

        let (batched, batched_cache) = layer
            .forward_prefill(
                hidden.clone(),
                &[0, 2, tokens as i32],
                GatedDeltaCache::new(2, &config, &device),
            )
            .unwrap();
        let mut outputs = Vec::with_capacity(tokens);
        let mut conv_states = Vec::with_capacity(2);
        let mut recurrent_states = Vec::with_capacity(2);
        for (start, end) in [(0, 2), (2, tokens)] {
            let mut cache = GatedDeltaCache::new(1, &config, &device);
            for token in start..end {
                let token_hidden = hidden
                    .clone()
                    .slice([token..token + 1, 0..config.hidden_size]);
                let (output, next_cache) = layer.forward_decode(token_hidden, cache).unwrap();
                outputs.push(output);
                cache = next_cache;
            }
            conv_states.push(cache.conv);
            recurrent_states.push(cache.recurrent);
        }
        let repeated = Tensor::cat(outputs, 0);
        let repeated_cache = GatedDeltaCache {
            conv: Tensor::cat(conv_states, 0),
            recurrent: Tensor::cat(recurrent_states, 0),
        };

        batched
            .into_data()
            .assert_approx_eq::<f32>(&repeated.into_data(), Tolerance::absolute(0.1));
        batched_cache
            .conv
            .into_data()
            .assert_approx_eq::<f32>(&repeated_cache.conv.into_data(), Tolerance::absolute(1e-4));
        batched_cache.recurrent.into_data().assert_approx_eq::<f32>(
            &repeated_cache.recurrent.into_data(),
            Tolerance::absolute(1e-4),
        );
    }
}
