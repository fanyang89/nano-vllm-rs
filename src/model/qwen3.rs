use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, ensure, Context, Result};
use burn::tensor::activation::silu;
use burn::tensor::{backend::Backend, DType, Element, Int, Tensor, TensorData};
use ggml_quants::{DataBlock, Quantize};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};

use crate::config::ModelConfig;
use crate::engine::kv_cache::KvCache;
use crate::gguf::{GgmlType, GgufFile};
use crate::layers::attention::Attention;
use crate::layers::rotary_embedding::RotaryEmbedding;
use crate::utils::context::AttentionContext;
use crate::utils::profiler::{self, Scope};

struct LayerWeights<B: Backend> {
    qkv_proj_w: Weight2D<B>,
    o_proj_w: Weight2D<B>,
    q_norm_w: Option<Tensor<B, 1>>,
    k_norm_w: Option<Tensor<B, 1>>,
    gate_up_w: Weight2D<B>,
    down_proj_w: Weight2D<B>,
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

pub struct Qwen3ForCausalLM<B: Backend> {
    embed_tokens: Tensor<B, 2>,
    layers: Vec<LayerWeights<B>>,
    norm_w: Tensor<B, 1>,
    lm_head_weight_t: Weight2D<B>,
    rms_norm_eps: f64,
}

enum Weight2D<B: Backend> {
    Dense(Tensor<B, 2>),
    Gguf(GgufWeight2D<B>),
}

struct GgufWeight2D<B: Backend> {
    repo: Arc<GgufRepo>,
    keys: Vec<String>,
    shape: [usize; 2],
    transpose: bool,
    cached_data: Mutex<Option<Arc<MaterializedWeightData>>>,
    _backend: PhantomData<B>,
}

struct MaterializedWeightData {
    data: Vec<f32>,
    shape: [usize; 2],
}

impl<B: Backend<IntElem = i32>> Qwen3ForCausalLM<B> {
    pub fn new(
        config: &ModelConfig,
        model_path: &std::path::Path,
        device: &B::Device,
    ) -> Result<Self> {
        let repo = WeightRepo::from_model_path(model_path)?;

        let embed_tokens = repo.tensor2::<B>("model.embed_tokens.weight", device)?;
        let norm_w = repo.tensor1::<B>("model.norm.weight", device)?;

        let head_dim = config.head_dim();
        let q_size = config.num_attention_heads * head_dim;
        let kv_size = config.num_key_value_heads * head_dim;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let base = format!("model.layers.{i}");

            let qkv_proj_w = repo.cat_weight2::<B>(
                &[
                    format!("{base}.self_attn.q_proj.weight"),
                    format!("{base}.self_attn.k_proj.weight"),
                    format!("{base}.self_attn.v_proj.weight"),
                ],
                [q_size + kv_size + kv_size, config.hidden_size],
                device,
            )?;

            let gate_up_w = repo.cat_weight2::<B>(
                &[
                    format!("{base}.mlp.gate_proj.weight"),
                    format!("{base}.mlp.up_proj.weight"),
                ],
                [config.intermediate_size * 2, config.hidden_size],
                device,
            )?;

            let q_norm_w = if !config.attention_bias {
                Some(repo.tensor1::<B>(&format!("{base}.self_attn.q_norm.weight"), device)?)
            } else {
                None
            };
            let k_norm_w = if !config.attention_bias {
                Some(repo.tensor1::<B>(&format!("{base}.self_attn.k_norm.weight"), device)?)
            } else {
                None
            };

            layers.push(LayerWeights {
                qkv_proj_w,
                o_proj_w: repo.weight2::<B>(&format!("{base}.self_attn.o_proj.weight"), device)?,
                q_norm_w,
                k_norm_w,
                gate_up_w,
                down_proj_w: repo.weight2::<B>(&format!("{base}.mlp.down_proj.weight"), device)?,
                input_ln_w: repo.tensor1::<B>(&format!("{base}.input_layernorm.weight"), device)?,
                post_ln_w: repo
                    .tensor1::<B>(&format!("{base}.post_attention_layernorm.weight"), device)?,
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
            repo.weight2_transposed::<B>("model.embed_tokens.weight", device)?
        } else {
            repo.weight2_transposed::<B>("lm_head.weight", device)?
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
            let qkv = linear_2d(&normed, &layer.qkv_proj_w)?;
            profiler::sync_backend::<B>(&qkv.device())?;
            drop(_scope);
            let (mut q, mut k, v) = split_qkv(
                &qkv,
                layer.q_size,
                layer.kv_size,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
            )?;

            if let (Some(qn), Some(kn)) = (&layer.q_norm_w, &layer.k_norm_w) {
                q = rms_norm_3d(&q, qn, self.rms_norm_eps)?;
                k = rms_norm_3d(&k, kn, self.rms_norm_eps)?;
            }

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
            let attn_out = linear_2d(&o, &layer.o_proj_w)?;
            profiler::sync_backend::<B>(&attn_out.device())?;
            drop(_scope);

            let x = attn_out + new_residual.clone();
            let normed = rms_norm_2d(&x, &layer.post_ln_w, self.rms_norm_eps)?;
            let _scope = Scope::new("layer_mlp");
            let gate_up = linear_2d(&normed, &layer.gate_up_w)?;
            let mlp_act = silu_and_mul_2d(&gate_up)?;
            let mlp_out = linear_2d(&mlp_act, &layer.down_proj_w)?;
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

        let lm_head_weight_t = self.lm_head_weight_t.materialize(&hidden_states.device())?;
        Ok(hidden
            .cast(DType::F32)
            .matmul(lm_head_weight_t.cast(DType::F32))
            .cast(native_float_dtype::<B>()))
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

impl<B: Backend> Weight2D<B> {
    fn materialize(&self, device: &B::Device) -> Result<Tensor<B, 2>> {
        match self {
            Self::Dense(weight) => Ok(weight.clone()),
            Self::Gguf(weight) => weight.materialize(device),
        }
    }
}

impl<B: Backend> GgufWeight2D<B> {
    fn new(repo: Arc<GgufRepo>, keys: Vec<String>, shape: [usize; 2], transpose: bool) -> Self {
        Self {
            repo,
            keys,
            shape,
            transpose,
            cached_data: Mutex::new(None),
            _backend: PhantomData,
        }
    }

    fn materialize(&self, device: &B::Device) -> Result<Tensor<B, 2>> {
        let materialized = self.materialized_data()?;
        tensor2_from_f32_data::<B>(materialized.data.clone(), materialized.shape, device)
    }

    fn materialized_data(&self) -> Result<Arc<MaterializedWeightData>> {
        if let Some(data) = self
            .cached_data
            .lock()
            .map_err(|_| anyhow!("GGUF weight cache lock poisoned"))?
            .clone()
        {
            return Ok(data);
        }

        let mut data = Vec::new();
        for key in &self.keys {
            data.extend(self.repo.tensor_f32_vec(key)?);
        }

        let (data, shape) = if self.transpose {
            ensure!(
                self.keys.len() == 1,
                "cannot transpose concatenated GGUF weight"
            );
            transpose_f32_data(data, self.shape)?
        } else {
            ensure!(
                data.len() == self.shape[0] * self.shape[1],
                "rank-2 tensor data length mismatch: data_len={}, shape={:?}, expected={}",
                data.len(),
                self.shape,
                self.shape[0] * self.shape[1]
            );
            (data, self.shape)
        };

        let materialized = Arc::new(MaterializedWeightData { data, shape });
        *self
            .cached_data
            .lock()
            .map_err(|_| anyhow!("GGUF weight cache lock poisoned"))? = Some(materialized.clone());
        Ok(materialized)
    }
}

fn transpose_f32_data(data: Vec<f32>, shape: [usize; 2]) -> Result<(Vec<f32>, [usize; 2])> {
    let [rows, cols] = shape;
    ensure!(
        data.len() == rows * cols,
        "transposed tensor data length mismatch"
    );
    let mut transposed = vec![0.0f32; data.len()];
    for row in 0..rows {
        let src = row * cols;
        for col in 0..cols {
            transposed[col * rows + row] = data[src + col];
        }
    }
    Ok((transposed, [cols, rows]))
}

fn linear_2d<B: Backend>(x: &Tensor<B, 2>, w_out_in: &Weight2D<B>) -> Result<Tensor<B, 2>> {
    let w_out_in = w_out_in.materialize(&x.device())?;
    Ok(x.clone()
        .cast(DType::F32)
        .matmul(w_out_in.cast(DType::F32).transpose())
        .cast(native_float_dtype::<B>()))
}

fn native_float_dtype<B: Backend>() -> DType {
    <B::FloatElem as Element>::dtype()
}

fn rms_norm_2d<B: Backend>(
    x: &Tensor<B, 2>,
    weight: &Tensor<B, 1>,
    eps: f64,
) -> Result<Tensor<B, 2>> {
    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "rms_norm_2d expects rank-2");
    let h = dims[1];
    ensure!(
        weight.shape().as_slice() == [h],
        "rms_norm_2d weight mismatch"
    );
    let dtype = native_float_dtype::<B>();
    let x_f32 = x.clone().cast(DType::F32);
    let weight_f32 = weight.clone().cast(DType::F32);
    let inv = x_f32
        .clone()
        .powf_scalar(2.0)
        .mean_dim(1)
        .add_scalar(eps as f32)
        .sqrt()
        .recip();
    let w = weight_f32.unsqueeze_dim::<2>(0);
    Ok((x_f32 * inv * w).cast(dtype))
}

fn rms_norm_3d<B: Backend>(
    x: &Tensor<B, 3>,
    weight: &Tensor<B, 1>,
    eps: f64,
) -> Result<Tensor<B, 3>> {
    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 3, "rms_norm_3d expects rank-3");
    let d = dims[2];
    ensure!(
        weight.shape().as_slice() == [d],
        "rms_norm_3d weight mismatch"
    );
    let dtype = native_float_dtype::<B>();
    let x_f32 = x.clone().cast(DType::F32);
    let weight_f32 = weight.clone().cast(DType::F32);
    let inv = x_f32
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(eps as f32)
        .sqrt()
        .recip();
    let w = weight_f32.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
    Ok((x_f32 * inv * w).cast(dtype))
}

fn silu_and_mul_2d<B: Backend>(x: &Tensor<B, 2>) -> Result<Tensor<B, 2>> {
    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "silu_and_mul expects rank-2");
    let n = dims[0];
    let d2 = dims[1];
    ensure!(d2 % 2 == 0, "silu_and_mul last dim must be even");
    let d = d2 / 2;
    let gate = x.clone().slice([0..n, 0..d]);
    let up = x.clone().slice([0..n, d..d2]);
    Ok(silu(gate) * up)
}

fn split_qkv<B: Backend>(
    qkv: &Tensor<B, 2>,
    q_size: usize,
    kv_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<(Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>)> {
    let dims = qkv.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "qkv must be rank-2");
    let n = dims[0];
    ensure!(dims[1] == q_size + kv_size + kv_size, "qkv width mismatch");

    Ok((
        qkv.clone()
            .slice([0..n, 0..q_size])
            .reshape([n, num_heads, head_dim]),
        qkv.clone()
            .slice([0..n, q_size..q_size + kv_size])
            .reshape([n, num_kv_heads, head_dim]),
        qkv.clone()
            .slice([0..n, q_size + kv_size..q_size + kv_size + kv_size])
            .reshape([n, num_kv_heads, head_dim]),
    ))
}

enum WeightRepo {
    Safetensors(SafetensorRepo),
    Gguf(Arc<GgufRepo>),
}

impl WeightRepo {
    fn from_model_path(model_path: &std::path::Path) -> Result<Self> {
        if model_path.extension().is_some_and(|ext| ext == "gguf") {
            Ok(Self::Gguf(Arc::new(GgufRepo::from_model_file(model_path)?)))
        } else {
            Ok(Self::Safetensors(SafetensorRepo::from_model_dir(
                model_path,
            )?))
        }
    }

    fn tensor1<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Tensor<B, 1>> {
        match self {
            Self::Safetensors(repo) => repo.tensor1(key, device),
            Self::Gguf(repo) => repo.tensor1(key, device),
        }
    }

    fn tensor2<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Tensor<B, 2>> {
        match self {
            Self::Safetensors(repo) => repo.tensor2(key, device),
            Self::Gguf(repo) => repo.tensor2(key, device),
        }
    }

    fn weight2<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Weight2D<B>> {
        match self {
            Self::Safetensors(repo) => Ok(Weight2D::Dense(repo.tensor2(key, device)?)),
            Self::Gguf(repo) => {
                let gguf_key = repo.map_key(key);
                let shape = repo.tensor_shape2(&gguf_key)?;
                Ok(Weight2D::Gguf(GgufWeight2D::new(
                    repo.clone(),
                    vec![gguf_key],
                    shape,
                    false,
                )))
            }
        }
    }

    fn weight2_transposed<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Weight2D<B>> {
        match self {
            Self::Safetensors(repo) => Ok(Weight2D::Dense(repo.tensor2_transposed(key, device)?)),
            Self::Gguf(repo) => {
                let gguf_key = repo.map_key(key);
                let shape = repo.tensor_shape2(&gguf_key)?;
                Ok(Weight2D::Gguf(GgufWeight2D::new(
                    repo.clone(),
                    vec![gguf_key],
                    shape,
                    true,
                )))
            }
        }
    }

    fn cat_weight2<B: Backend>(
        &self,
        keys: &[String],
        shape: [usize; 2],
        device: &B::Device,
    ) -> Result<Weight2D<B>> {
        match self {
            Self::Safetensors(repo) => Ok(Weight2D::Dense(repo.cat_tensor2(keys, shape, device)?)),
            Self::Gguf(repo) => Ok(Weight2D::Gguf(GgufWeight2D::new(
                repo.clone(),
                keys.iter().map(|key| repo.map_key(key)).collect(),
                shape,
                false,
            ))),
        }
    }
}

struct GgufRepo {
    file: GgufFile,
}

impl GgufRepo {
    fn from_model_file(model_path: &std::path::Path) -> Result<Self> {
        let file = GgufFile::open(model_path)?;
        if let Some((name, kind)) = file
            .tensors()
            .values()
            .find(|info| !is_supported_gguf_tensor_type(info.kind))
            .map(|info| (info.name.clone(), info.kind))
        {
            return Err(anyhow!(
                "unsupported GGUF tensor type for {name}: {kind:?}; supported GGUF tensor types are F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q4K, Q6K"
            ));
        }
        eprintln!(
            "Loaded GGUF model: path={}, tensors={}, architecture={}",
            file.path().display(),
            file.tensors().len(),
            file.metadata_str("general.architecture")
                .unwrap_or("unknown"),
        );
        Ok(Self { file })
    }

    fn map_key(&self, key: &str) -> String {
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
            let Some((layer, suffix)) = rest.split_once('.') else {
                return key.to_string();
            };
            let mapped_suffix = match suffix {
                "self_attn.q_proj.weight" => "attn_q.weight",
                "self_attn.k_proj.weight" => "attn_k.weight",
                "self_attn.v_proj.weight" => "attn_v.weight",
                "self_attn.o_proj.weight" => "attn_output.weight",
                "self_attn.q_norm.weight" => "attn_q_norm.weight",
                "self_attn.k_norm.weight" => "attn_k_norm.weight",
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => "ffn_norm.weight",
                "mlp.gate_proj.weight" => "ffn_gate.weight",
                "mlp.up_proj.weight" => "ffn_up.weight",
                "mlp.down_proj.weight" => "ffn_down.weight",
                _ => return key.to_string(),
            };
            return format!("blk.{layer}.{mapped_suffix}");
        }

        key.to_string()
    }

    fn tensor_shape2(&self, key: &str) -> Result<[usize; 2]> {
        let info = self.file.tensor_info(key)?;
        ensure!(
            info.shape.len() == 2,
            "expected GGUF rank-2 tensor {key}, got {:?}",
            info.shape
        );
        Ok([info.shape[0], info.shape[1]])
    }

    fn tensor1<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Tensor<B, 1>> {
        let key = self.map_key(key);
        let info = self.file.tensor_info(&key)?;
        ensure!(
            info.shape.len() == 1,
            "expected GGUF rank-1 tensor {key}, got {:?}",
            info.shape
        );
        let data = self.tensor_f32_vec(&key)?;
        Ok(Tensor::<B, 1>::from_data(
            TensorData::new(data, [info.shape[0]]),
            (device, <B::FloatElem as Element>::dtype()),
        ))
    }

    fn tensor2<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Tensor<B, 2>> {
        let key = self.map_key(key);
        let shape = self.tensor_shape2(&key)?;
        let data = self.tensor_f32_vec(&key)?;
        tensor2_from_f32_data::<B>(data, shape, device)
    }

    fn tensor_f32_vec(&self, key: &str) -> Result<Vec<f32>> {
        let info = self.file.tensor_info(key)?;
        let data = self.file.tensor_data(key)?;
        let elem_count = info.shape.iter().product::<usize>();
        match info.kind {
            GgmlType::F32 => {
                ensure!(
                    data.len() == elem_count * 4,
                    "GGUF F32 tensor {key} size mismatch"
                );
                Ok(data
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect())
            }
            GgmlType::F16 => {
                ensure!(
                    data.len() == elem_count * 2,
                    "GGUF F16 tensor {key} size mismatch"
                );
                Ok(data
                    .chunks_exact(2)
                    .map(|chunk| {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        half::f16::from_bits(bits).to_f32()
                    })
                    .collect())
            }
            GgmlType::BF16 => {
                ensure!(
                    data.len() == elem_count * 2,
                    "GGUF BF16 tensor {key} size mismatch"
                );
                Ok(data
                    .chunks_exact(2)
                    .map(|chunk| {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        half::bf16::from_bits(bits).to_f32()
                    })
                    .collect())
            }
            GgmlType::Q4_0 => {
                dequantize_quant_blocks::<ggml_quants::Q4_0, 32>(key, data, elem_count)
            }
            GgmlType::Q4_1 => {
                dequantize_quant_blocks::<ggml_quants::Q4_1, 32>(key, data, elem_count)
            }
            GgmlType::Q5_0 => {
                dequantize_quant_blocks::<ggml_quants::Q5_0, 32>(key, data, elem_count)
            }
            GgmlType::Q5_1 => {
                dequantize_quant_blocks::<ggml_quants::Q5_1, 32>(key, data, elem_count)
            }
            GgmlType::Q8_0 => crate::quant::dequantize_q8_0(data, elem_count)
                .with_context(|| format!("failed to dequantize GGUF tensor {key}")),
            GgmlType::Q8_1 => {
                dequantize_quant_blocks::<ggml_quants::Q8_1, 32>(key, data, elem_count)
            }
            GgmlType::Q4K => crate::quant::dequantize_q4_k(data, elem_count)
                .with_context(|| format!("failed to dequantize GGUF tensor {key}")),
            GgmlType::Q6K => dequantize_q6_k(key, data, elem_count),
            other => Err(anyhow!("unsupported GGUF tensor type for {key}: {other:?}")),
        }
    }
}

fn dequantize_quant_blocks<Blk, const N: usize>(
    key: &str,
    data: &[u8],
    elem_count: usize,
) -> Result<Vec<f32>>
where
    Blk: DataBlock + Quantize<f32, N>,
{
    ensure!(
        Blk::COUNT == N,
        "GGUF tensor {key} quant block size mismatch"
    );
    ensure!(
        elem_count % N == 0,
        "GGUF quant tensor {key} element count must be divisible by {N}"
    );
    let block_size = std::mem::size_of::<Blk>();
    ensure!(
        data.len() == elem_count / N * block_size,
        "GGUF quant tensor {key} byte size mismatch"
    );

    let mut out = Vec::with_capacity(elem_count);
    for chunk in data.chunks_exact(block_size) {
        let block = unsafe { chunk.as_ptr().cast::<Blk>().read_unaligned() };
        out.extend(<Blk as Quantize<f32, N>>::dequantize(&block));
    }
    Ok(out)
}

fn dequantize_q6_k(key: &str, data: &[u8], elem_count: usize) -> Result<Vec<f32>> {
    const ELEMS_PER_BLOCK: usize = 256;
    const BYTES_PER_BLOCK: usize = 128 + 64 + 16 + 2;

    ensure!(
        elem_count % ELEMS_PER_BLOCK == 0,
        "Q6K tensor {key} element count must be divisible by {ELEMS_PER_BLOCK}"
    );
    ensure!(
        data.len() == elem_count / ELEMS_PER_BLOCK * BYTES_PER_BLOCK,
        "Q6K tensor {key} byte size mismatch"
    );

    let mut out = Vec::with_capacity(elem_count);
    for block in data.chunks_exact(BYTES_PER_BLOCK) {
        let (ql, rest) = block.split_at(128);
        let (qh, rest) = rest.split_at(64);
        let (scales, delta_bytes) = rest.split_at(16);
        let delta =
            half::f16::from_bits(u16::from_le_bytes([delta_bytes[0], delta_bytes[1]])).to_f32();

        let mut block_out = [0.0f32; ELEMS_PER_BLOCK];
        for half_block in 0..2 {
            let ql_base = half_block * 64;
            let qh_base = half_block * 32;
            let scale_base = half_block * 8;
            let out_base = half_block * 128;

            for l in 0..32 {
                let scale_pair = l / 16;
                let qh_value = qh[qh_base + l];
                let q1 = ((ql[ql_base + l] & 0x0f) | (((qh_value >> 0) & 0x03) << 4)) as i8 - 32;
                let q2 =
                    ((ql[ql_base + 32 + l] & 0x0f) | (((qh_value >> 2) & 0x03) << 4)) as i8 - 32;
                let q3 = ((ql[ql_base + l] >> 4) | (((qh_value >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 = ((ql[ql_base + 32 + l] >> 4) | (((qh_value >> 6) & 0x03) << 4)) as i8 - 32;

                block_out[out_base + l] =
                    delta * (scales[scale_base + scale_pair] as i8) as f32 * q1 as f32;
                block_out[out_base + 32 + l] =
                    delta * (scales[scale_base + 2 + scale_pair] as i8) as f32 * q2 as f32;
                block_out[out_base + 64 + l] =
                    delta * (scales[scale_base + 4 + scale_pair] as i8) as f32 * q3 as f32;
                block_out[out_base + 96 + l] =
                    delta * (scales[scale_base + 6 + scale_pair] as i8) as f32 * q4 as f32;
            }
        }
        out.extend(block_out);
    }
    Ok(out)
}

fn is_supported_gguf_tensor_type(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1
            | GgmlType::Q4K
            | GgmlType::Q6K
    )
}

struct SafetensorRepo {
    files: Vec<SafeTensors<'static>>,
}

impl SafetensorRepo {
    fn from_model_dir(model_path: &std::path::Path) -> Result<Self> {
        let mut safetensors_files: Vec<_> = std::fs::read_dir(model_path)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        safetensors_files.sort();
        ensure!(
            !safetensors_files.is_empty(),
            "no .safetensors file found under {}",
            model_path.display()
        );

        let mut files = Vec::with_capacity(safetensors_files.len());
        for file in safetensors_files {
            let bytes = std::fs::read(&file)
                .with_context(|| format!("failed to read safetensors file {}", file.display()))?;
            let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            files.push(SafeTensors::deserialize(leaked).context("invalid safetensors")?);
        }
        Ok(Self { files })
    }

    fn tensor_view(&self, key: &str) -> Result<TensorView<'_>> {
        for file in &self.files {
            if let Ok(v) = file.tensor(key) {
                return Ok(v);
            }
        }
        Err(anyhow!("missing tensor key: {key}"))
    }

    fn tensor1<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Tensor<B, 1>> {
        let view = self.tensor_view(key)?;
        tensor_from_view_1d::<B>(view, device)
    }

    fn tensor2<B: Backend>(&self, key: &str, device: &B::Device) -> Result<Tensor<B, 2>> {
        let view = self.tensor_view(key)?;
        tensor_from_view_2d::<B>(view, device)
    }

    fn tensor2_transposed<B: Backend>(
        &self,
        key: &str,
        device: &B::Device,
    ) -> Result<Tensor<B, 2>> {
        let view = self.tensor_view(key)?;
        tensor_from_view_2d_transposed::<B>(view, device)
    }

    fn cat_tensor2<B: Backend>(
        &self,
        keys: &[String],
        shape: [usize; 2],
        device: &B::Device,
    ) -> Result<Tensor<B, 2>> {
        let mut data = Vec::new();
        for key in keys {
            let view = self.tensor_view(key)?;
            data.extend(view_to_f32_vec(view)?);
        }
        tensor2_from_f32_data::<B>(data, shape, device)
    }
}

fn tensor_from_view_1d<B: Backend>(
    view: TensorView<'_>,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let shape = view.shape().to_vec();
    ensure!(
        shape.len() == 1,
        "expected rank-1 tensor, got shape {shape:?}"
    );
    let data = view_to_f32_vec(view)?;
    Ok(Tensor::<B, 1>::from_data(
        TensorData::new(data, [shape[0]]),
        (device, <B::FloatElem as Element>::dtype()),
    ))
}

fn tensor_from_view_2d<B: Backend>(
    view: TensorView<'_>,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let shape = view.shape().to_vec();
    ensure!(
        shape.len() == 2,
        "expected rank-2 tensor, got shape {shape:?}"
    );
    let data = view_to_f32_vec(view)?;
    tensor2_from_f32_data::<B>(data, [shape[0], shape[1]], device)
}

fn tensor_from_view_2d_transposed<B: Backend>(
    view: TensorView<'_>,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let shape = view.shape().to_vec();
    ensure!(
        shape.len() == 2,
        "expected rank-2 tensor, got shape {shape:?}"
    );
    let rows = shape[0];
    let cols = shape[1];
    let data = view_to_f32_vec(view)?;
    let mut transposed = vec![0.0f32; data.len()];
    for row in 0..rows {
        let src = row * cols;
        for col in 0..cols {
            transposed[col * rows + row] = data[src + col];
        }
    }
    tensor2_from_f32_data::<B>(transposed, [cols, rows], device)
}

fn tensor2_from_f32_data<B: Backend>(
    data: Vec<f32>,
    shape: [usize; 2],
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    ensure!(
        data.len() == shape[0] * shape[1],
        "rank-2 tensor data length mismatch: data_len={}, shape={:?}, expected={}",
        data.len(),
        shape,
        shape[0] * shape[1]
    );
    Ok(Tensor::<B, 2>::from_data(
        TensorData::new(data, shape),
        (device, <B::FloatElem as Element>::dtype()),
    ))
}

fn view_to_f32_vec(view: TensorView<'_>) -> Result<Vec<f32>> {
    match view.dtype() {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(view.data().len() / 4);
            for chunk in view.data().chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for chunk in view.data().chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for chunk in view.data().chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => Err(anyhow!("unsupported dtype in safetensors: {other:?}")),
    }
}
