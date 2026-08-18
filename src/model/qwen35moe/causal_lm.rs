use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use burn::tensor::{DType, Element, Int, Tensor, TensorData};

use super::decoder::{DecoderLayer, LayerCache};
use super::gated_delta::cube::GatedDeltaBackend;
use super::gated_delta::layer::GatedDeltaCache;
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

pub struct Qwen35MoeCache<B: burn::tensor::backend::Backend<IntElem = i32>> {
    layers: Vec<LayerCache<B>>,
    gdn_states: Vec<Option<HashMap<usize, GatedDeltaCache<B>>>>,
}

impl<B: burn::tensor::backend::Backend<IntElem = i32>> Qwen35MoeCache<B> {
    pub fn clear_sequences(&mut self, seq_ids: &[usize]) {
        for (layer, states) in self.layers.iter_mut().zip(&mut self.gdn_states) {
            match (layer, states) {
                (LayerCache::GatedDeltaNet(_), Some(states)) => {
                    for seq_id in seq_ids {
                        states.remove(seq_id);
                    }
                }
                (LayerCache::FullAttention(cache), None) => {
                    for seq_id in seq_ids {
                        cache.clear_sequence(*seq_id);
                    }
                }
                _ => unreachable!("hybrid cache layout mismatch"),
            }
        }
    }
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

    pub fn create_cache(
        &self,
        num_blocks: usize,
        block_size: usize,
        device: &B::Device,
    ) -> Qwen35MoeCache<B> {
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut gdn_states = Vec::with_capacity(self.layers.len());
        for &kind in &self.config.layer_kinds {
            layers.push(LayerCache::new(
                kind,
                1,
                num_blocks,
                block_size,
                &self.config,
                device,
            ));
            gdn_states.push((kind == super::LayerKind::GatedDeltaNet).then(HashMap::new));
        }
        Qwen35MoeCache { layers, gdn_states }
    }

    pub fn forward(
        &mut self,
        input_ids: Tensor<B, 1, Int>,
        positions: &Tensor<B, 1, Int>,
        cache: &mut Qwen35MoeCache<B>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        ensure!(
            cache.layers.len() == self.layers.len(),
            "hybrid cache layer count mismatch"
        );
        ensure!(
            !context.seq_ids.is_empty(),
            "hybrid model requires at least one sequence"
        );
        let mut hidden = self.embedding.embedding(input_ids);
        for (layer_index, layer) in self.layers.iter_mut().enumerate() {
            if let Some(states) = &mut cache.gdn_states[layer_index] {
                prepare_gdn_batch(
                    &mut cache.layers[layer_index],
                    states,
                    &context.seq_ids,
                    context.is_prefill,
                    &self.config,
                    &hidden.device(),
                )?;
            }
            hidden = if context.is_prefill {
                layer.forward_prefill(hidden, positions, &mut cache.layers[layer_index], context)?
            } else {
                layer.forward_decode(hidden, positions, &mut cache.layers[layer_index], context)?
            };
            if let Some(states) = &mut cache.gdn_states[layer_index] {
                store_gdn_batch(&cache.layers[layer_index], states, &context.seq_ids)?;
            }
        }
        Ok(rms_norm(
            hidden,
            self.output_norm.clone(),
            self.config.rms_norm_eps,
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

fn prepare_gdn_batch<B: burn::tensor::backend::Backend<IntElem = i32>>(
    layer_cache: &mut LayerCache<B>,
    states: &mut HashMap<usize, GatedDeltaCache<B>>,
    seq_ids: &[usize],
    is_prefill: bool,
    config: &Qwen35MoeConfig,
    device: &B::Device,
) -> Result<()> {
    let batch = if is_prefill {
        for seq_id in seq_ids {
            states.remove(seq_id);
        }
        GatedDeltaCache::new(seq_ids.len(), config, device)
    } else {
        take_gdn_batch(states, seq_ids)?
    };
    *layer_cache = LayerCache::GatedDeltaNet(batch);
    Ok(())
}

fn take_gdn_batch<B: burn::tensor::backend::Backend>(
    states: &mut HashMap<usize, GatedDeltaCache<B>>,
    seq_ids: &[usize],
) -> Result<GatedDeltaCache<B>> {
    for seq_id in seq_ids {
        ensure!(
            states.contains_key(seq_id),
            "missing Gated DeltaNet state for sequence {seq_id}"
        );
    }
    let mut conv = Vec::with_capacity(seq_ids.len());
    let mut recurrent = Vec::with_capacity(seq_ids.len());
    for seq_id in seq_ids {
        let state = states.remove(seq_id).with_context(|| {
            format!("duplicate Gated DeltaNet state request for sequence {seq_id}")
        })?;
        conv.push(state.conv);
        recurrent.push(state.recurrent);
    }
    Ok(GatedDeltaCache {
        conv: Tensor::cat(conv, 0),
        recurrent: Tensor::cat(recurrent, 0),
    })
}

fn store_gdn_batch<B: burn::tensor::backend::Backend<IntElem = i32>>(
    layer_cache: &LayerCache<B>,
    states: &mut HashMap<usize, GatedDeltaCache<B>>,
    seq_ids: &[usize],
) -> Result<()> {
    let LayerCache::GatedDeltaNet(batch) = layer_cache else {
        anyhow::bail!("hybrid cache layer type mismatch");
    };
    ensure!(
        batch.conv.dims()[0] == seq_ids.len(),
        "Gated DeltaNet batch size mismatch"
    );
    for (index, seq_id) in seq_ids.iter().copied().enumerate() {
        states.insert(
            seq_id,
            GatedDeltaCache {
                #[allow(clippy::single_range_in_vec_init)]
                conv: batch.conv.clone().slice([index..index + 1]),
                #[allow(clippy::single_range_in_vec_init)]
                recurrent: batch.recurrent.clone().slice([index..index + 1]),
            },
        );
    }
    Ok(())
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
    fn gathers_and_splits_gdn_state_by_sequence_id() {
        let device = Default::default();
        let mut states = HashMap::from([
            (
                10,
                GatedDeltaCache {
                    conv: Tensor::<CpuBackend, 3>::ones([1, 2, 2], &device),
                    recurrent: Tensor::<CpuBackend, 4>::ones([1, 1, 2, 2], &device),
                },
            ),
            (
                20,
                GatedDeltaCache {
                    conv: Tensor::<CpuBackend, 3>::ones([1, 2, 2], &device).mul_scalar(2.0),
                    recurrent: Tensor::<CpuBackend, 4>::ones([1, 1, 2, 2], &device).mul_scalar(2.0),
                },
            ),
        ]);

        let batch = take_gdn_batch(&mut states, &[20, 10]).unwrap();
        let layer = LayerCache::GatedDeltaNet(batch);
        let mut stored = HashMap::new();
        store_gdn_batch(&layer, &mut stored, &[20, 10]).unwrap();

        assert!(states.is_empty());
        assert_eq!(
            stored
                .remove(&20)
                .unwrap()
                .conv
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            vec![2.0; 4]
        );
        assert_eq!(
            stored
                .remove(&10)
                .unwrap()
                .conv
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
            vec![1.0; 4]
        );
    }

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
