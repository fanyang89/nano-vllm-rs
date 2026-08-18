use anyhow::Result;
use burn::tensor::{Int, Tensor, TensorData, backend::Backend};

use crate::backend::BackendMemoryKind;
use crate::config::{EngineConfig, ModelConfig};
use crate::engine::kv_cache::KvCache;
use crate::engine::sequence::Sequence;
use crate::layers::sampler;
use crate::model::qwen3::Qwen3ForCausalLM;
#[cfg(any(feature = "cpu", feature = "cuda"))]
use crate::model::qwen35moe::causal_lm::{Qwen35MoeCache, Qwen35MoeForCausalLM};
#[cfg(any(feature = "cpu", feature = "cuda"))]
use crate::model::qwen35moe::gated_delta::cube::GatedDeltaBackend;
#[cfg(any(feature = "cpu", feature = "cuda"))]
use crate::quant::cube::QuantizedMatmulBackend;
use crate::utils::context::AttentionContext;
use crate::utils::profiler::{self, Scope};

type PreparedInput<B> = (Tensor<B, 1, Int>, Tensor<B, 1, Int>, AttentionContext<B>);

pub trait RunnableModel<B: Backend<IntElem = i32>>: Send {
    fn forward(
        &mut self,
        input_ids: Tensor<B, 1, Int>,
        positions: Tensor<B, 1, Int>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>>;

    fn compute_logits(
        &self,
        hidden: Tensor<B, 2>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>>;

    fn clear_sequences(&mut self, seq_ids: &[usize]);
}

pub trait ModelRunnerBackend: Backend<IntElem = i32> + BackendMemoryKind + Sized + 'static {
    fn load_qwen35moe(
        model_path: &std::path::Path,
        num_blocks: usize,
        block_size: usize,
        device: &Self::Device,
    ) -> Result<Box<dyn RunnableModel<Self>>>;
}

struct Qwen3Runtime<B: Backend<IntElem = i32>> {
    model: Qwen3ForCausalLM<B>,
    kv_caches: Vec<KvCache<B>>,
}

impl<B: Backend<IntElem = i32>> RunnableModel<B> for Qwen3Runtime<B> {
    fn forward(
        &mut self,
        input_ids: Tensor<B, 1, Int>,
        positions: Tensor<B, 1, Int>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        self.model
            .forward(&input_ids, &positions, &mut self.kv_caches, context)
    }

    fn compute_logits(
        &self,
        hidden: Tensor<B, 2>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        self.model.compute_logits(&hidden, context)
    }

    fn clear_sequences(&mut self, seq_ids: &[usize]) {
        for seq_id in seq_ids {
            for cache in &mut self.kv_caches {
                cache.clear_sequence(*seq_id);
            }
        }
    }
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
struct Qwen35MoeRuntime<B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend> {
    model: Qwen35MoeForCausalLM<B>,
    cache: Qwen35MoeCache<B>,
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
impl<B> RunnableModel<B> for Qwen35MoeRuntime<B>
where
    B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend,
    B::PackedWeight: Send,
{
    fn forward(
        &mut self,
        input_ids: Tensor<B, 1, Int>,
        positions: Tensor<B, 1, Int>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        self.model
            .forward(input_ids, &positions, &mut self.cache, context)
    }

    fn compute_logits(
        &self,
        hidden: Tensor<B, 2>,
        context: &AttentionContext<B>,
    ) -> Result<Tensor<B, 2>> {
        Ok(self.model.compute_logits(hidden, context))
    }

    fn clear_sequences(&mut self, seq_ids: &[usize]) {
        self.cache.clear_sequences(seq_ids);
    }
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
fn load_qwen35moe_runtime<B>(
    model_path: &std::path::Path,
    num_blocks: usize,
    block_size: usize,
    device: &B::Device,
) -> Result<Box<dyn RunnableModel<B>>>
where
    B: QuantizedMatmulBackend<IntElem = i32> + GatedDeltaBackend + 'static,
    B::PackedWeight: Send,
{
    anyhow::ensure!(
        model_path
            .extension()
            .is_some_and(|extension| extension == "gguf"),
        "qwen35moe currently requires a GGUF model file"
    );
    let gguf = crate::gguf::GgufFile::open(model_path)?;
    let model = Qwen35MoeForCausalLM::<B>::load(&gguf, device)?;
    let cache = model.create_cache(num_blocks, block_size, device);
    Ok(Box::new(Qwen35MoeRuntime { model, cache }))
}

#[cfg(feature = "cpu")]
impl ModelRunnerBackend for crate::backend::CpuBackend {
    fn load_qwen35moe(
        model_path: &std::path::Path,
        num_blocks: usize,
        block_size: usize,
        device: &Self::Device,
    ) -> Result<Box<dyn RunnableModel<Self>>> {
        load_qwen35moe_runtime(model_path, num_blocks, block_size, device)
    }
}

#[cfg(feature = "cuda")]
impl ModelRunnerBackend for crate::backend::CudaBackend {
    fn load_qwen35moe(
        model_path: &std::path::Path,
        num_blocks: usize,
        block_size: usize,
        device: &Self::Device,
    ) -> Result<Box<dyn RunnableModel<Self>>> {
        load_qwen35moe_runtime(model_path, num_blocks, block_size, device)
    }
}

#[cfg(feature = "rocm")]
impl ModelRunnerBackend for crate::backend::RocmBackend {
    fn load_qwen35moe(
        _model_path: &std::path::Path,
        _num_blocks: usize,
        _block_size: usize,
        _device: &Self::Device,
    ) -> Result<Box<dyn RunnableModel<Self>>> {
        anyhow::bail!("qwen35moe is not yet supported on ROCm")
    }
}

pub struct ModelRunner<B: ModelRunnerBackend> {
    model: Box<dyn RunnableModel<B>>,
    block_size: usize,
    device: B::Device,
}

impl<B: ModelRunnerBackend> ModelRunner<B> {
    pub fn new(
        engine_config: &mut EngineConfig,
        model_config: &ModelConfig,
        device: B::Device,
    ) -> Result<Self> {
        guard_cuda_runtime_compatibility::<B>()?;
        auto_tune_cuda_memory_plan::<B>(engine_config, model_config)?;
        guard_cuda_memory_plan::<B>(engine_config, model_config)?;
        log_engine_config::<B>(engine_config, model_config);

        let num_blocks = planned_blocks(engine_config);
        let model: Box<dyn RunnableModel<B>> = if model_config.model_type.as_deref()
            == Some("qwen35moe")
        {
            B::load_qwen35moe(
                &engine_config.model_path,
                num_blocks,
                engine_config.kvcache_block_size,
                &device,
            )?
        } else {
            let model =
                Qwen3ForCausalLM::<B>::new(model_config, &engine_config.model_path, &device)?;
            let kv_caches =
                Self::allocate_kv_cache(engine_config, model_config, model.num_layers(), &device);
            Box::new(Qwen3Runtime { model, kv_caches })
        };
        engine_config.num_kvcache_blocks = num_blocks;

        Ok(Self {
            model,
            block_size: engine_config.kvcache_block_size,
            device,
        })
    }

    fn allocate_kv_cache(
        engine_config: &EngineConfig,
        model_config: &ModelConfig,
        num_layers: usize,
        device: &B::Device,
    ) -> Vec<KvCache<B>> {
        let num_kv_heads = model_config.num_key_value_heads;
        let head_dim = model_config.head_dim();
        let block_size = engine_config.kvcache_block_size;

        let max_blocks_per_seq = engine_config.max_model_len.div_ceil(block_size);
        let num_blocks = (max_blocks_per_seq * engine_config.max_num_seqs).min(1024);

        let mut kv_caches = Vec::with_capacity(num_layers);

        for _ in 0..num_layers {
            kv_caches.push(KvCache::new(
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                device,
            ));
        }

        kv_caches
    }

    fn int_tensor_1d(&self, data: Vec<i32>) -> Tensor<B, 1, Int> {
        let n = data.len();
        Tensor::<B, 1, Int>::from_data(TensorData::new(data, [n]), &self.device)
    }

    fn seq_kv_slots(&self, seq: &Sequence, len: usize) -> Vec<i32> {
        let mut slots = Vec::with_capacity(len);
        let full_blocks = len / self.block_size;
        let tail = len % self.block_size;

        for &block_id in seq.block_table.iter().take(full_blocks) {
            let base = block_id * self.block_size;
            slots.extend((base..base + self.block_size).map(|slot| slot as i32));
        }

        if tail > 0 {
            let block_id = seq.block_table[full_blocks];
            let base = block_id * self.block_size;
            slots.extend((base..base + tail).map(|slot| slot as i32));
        }

        slots
    }

    fn prepare_prefill(&self, seqs: &[&Sequence]) -> Result<PreparedInput<B>> {
        let mut input_ids = Vec::new();
        let mut positions = Vec::new();
        let mut cu_seqlens_q = vec![0i32];
        let mut cu_seqlens_k = vec![0i32];
        let mut max_seqlen_q = 0usize;
        let mut max_seqlen_k = 0usize;
        let mut slot_mapping = Vec::new();
        let mut need_block_tables = false;
        let mut kv_slot_indices = Vec::new();

        for seq in seqs {
            let seqlen = seq.len();
            let cached = seq.num_cached_tokens;

            for &t in seq.uncached_token_ids() {
                input_ids.push(t as i32);
            }
            for pos in cached..seqlen {
                positions.push(pos as i32);
            }

            let seqlen_q = seqlen - cached;
            let seqlen_k = seqlen;
            cu_seqlens_q.push(cu_seqlens_q.last().copied().unwrap_or(0) + seqlen_q as i32);
            cu_seqlens_k.push(cu_seqlens_k.last().copied().unwrap_or(0) + seqlen_k as i32);
            max_seqlen_q = max_seqlen_q.max(seqlen_q);
            max_seqlen_k = max_seqlen_k.max(seqlen_k);

            if cached > 0 {
                need_block_tables = true;
            }

            kv_slot_indices.push(self.int_tensor_1d(self.seq_kv_slots(seq, seqlen)));

            if seq.block_table.is_empty() {
                continue;
            }
            for i in seq.num_cached_blocks()..seq.num_blocks() {
                let start = seq.block_table[i] * self.block_size;
                let end = if i != seq.num_blocks() - 1 {
                    start + self.block_size
                } else {
                    start + seq.last_block_num_tokens()
                };
                for slot in start..end {
                    slot_mapping.push(slot as i32);
                }
            }
        }

        let cu_seqlens_q_host = cu_seqlens_q.clone();
        let cu_seqlens_k_host = cu_seqlens_k.clone();
        let input_ids = self.int_tensor_1d(input_ids);
        let positions = self.int_tensor_1d(positions);
        let slot_mapping_host = slot_mapping.clone();
        let slot_mapping = self.int_tensor_1d(slot_mapping);
        let cu_seqlens_q = self.int_tensor_1d(cu_seqlens_q);
        let cu_seqlens_k = self.int_tensor_1d(cu_seqlens_k);

        let ctx = AttentionContext {
            is_prefill: true,
            seq_ids: seqs.iter().map(|seq| seq.seq_id).collect(),
            cu_seqlens_q,
            cu_seqlens_q_host,
            cu_seqlens_k,
            cu_seqlens_k_host,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            slot_mapping_host,
            context_lens: None,
            context_lens_host: None,
            last_block_ids: None,
            last_block_lens: None,
            kv_slot_indices: need_block_tables.then_some(kv_slot_indices),
        };

        Ok((input_ids, positions, ctx))
    }

    fn prepare_decode(&self, seqs: &[&Sequence]) -> Result<PreparedInput<B>> {
        let mut input_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut context_lens = Vec::new();
        let mut kv_slot_indices = Vec::with_capacity(seqs.len());
        let mut last_block_ids = Vec::with_capacity(seqs.len());
        let mut last_block_lens = Vec::with_capacity(seqs.len());

        for seq in seqs {
            input_ids.push(seq.last_token() as i32);
            positions.push((seq.len() - 1) as i32);
            context_lens.push(seq.len() as i32);
            kv_slot_indices.push(self.int_tensor_1d(self.seq_kv_slots(seq, seq.len())));
            let last_block_id = *seq.block_table.last().unwrap();
            let last_block_len = seq.last_block_num_tokens();
            last_block_ids.push(last_block_id);
            last_block_lens.push(last_block_len);
            let last_slot = last_block_id * self.block_size + last_block_len - 1;
            slot_mapping.push(last_slot as i32);
        }

        let n = input_ids.len();
        let input_ids = self.int_tensor_1d(input_ids);
        let positions = self.int_tensor_1d(positions);
        let slot_mapping_host = slot_mapping.clone();
        let slot_mapping = self.int_tensor_1d(slot_mapping);
        let context_lens_t = self.int_tensor_1d(context_lens.clone());

        let cu_seqlens_q: Vec<i32> = (0..=n as i32).collect();
        let cu_seqlens_k = cu_seqlens_q.clone();
        let cu_seqlens_q_host = cu_seqlens_q.clone();
        let cu_seqlens_k_host = cu_seqlens_k.clone();
        let cu_seqlens_q = self.int_tensor_1d(cu_seqlens_q);
        let cu_seqlens_k = self.int_tensor_1d(cu_seqlens_k);

        let ctx = AttentionContext {
            is_prefill: false,
            seq_ids: seqs.iter().map(|seq| seq.seq_id).collect(),
            cu_seqlens_q,
            cu_seqlens_q_host,
            cu_seqlens_k,
            cu_seqlens_k_host,
            max_seqlen_q: 1,
            max_seqlen_k: 1,
            slot_mapping,
            slot_mapping_host,
            context_lens: Some(context_lens_t),
            context_lens_host: Some(context_lens),
            last_block_ids: Some(last_block_ids),
            last_block_lens: Some(last_block_lens),
            kv_slot_indices: Some(kv_slot_indices),
        };

        Ok((input_ids, positions, ctx))
    }

    fn prepare_temperatures(&self, seqs: &[&Sequence]) -> Tensor<B, 1> {
        let temps: Vec<f32> = seqs.iter().map(|s| s.temperature).collect();
        let n = temps.len();
        Tensor::<B, 1>::from_data(TensorData::new(temps, [n]), &self.device)
    }

    pub fn run(&mut self, seqs: &[&Sequence], is_prefill: bool) -> Result<Vec<u32>> {
        let (input_ids, positions, ctx) = if is_prefill {
            let _scope = Scope::new("prepare_prefill");
            self.prepare_prefill(seqs)?
        } else {
            let _scope = Scope::new("prepare_decode");
            self.prepare_decode(seqs)?
        };

        let _scope = Scope::new("model_forward");
        let hidden_states = self.model.forward(input_ids, positions, &ctx)?;
        profiler::sync_backend::<B>(&self.device)?;

        drop(_scope);
        let _scope = Scope::new("compute_logits");
        let logits = self.model.compute_logits(hidden_states, &ctx)?;
        profiler::sync_backend::<B>(&self.device)?;
        let do_sample = seqs.first().is_none_or(|s| s.do_sample);
        debug_assert!(seqs.iter().all(|s| s.do_sample == do_sample));
        drop(_scope);
        let _scope = Scope::new("sample");
        let temperatures = do_sample.then(|| self.prepare_temperatures(seqs));
        let tokens = sampler::sample(&logits, temperatures.as_ref(), do_sample)?;
        profiler::sync_backend::<B>(&self.device)?;
        Ok(tokens)
    }

    pub fn clear_sequences(&mut self, seq_ids: &[usize]) {
        self.model.clear_sequences(seq_ids);
    }
}

fn planned_blocks(engine_config: &EngineConfig) -> usize {
    let max_blocks_per_seq = engine_config
        .max_model_len
        .div_ceil(engine_config.kvcache_block_size);
    (max_blocks_per_seq * engine_config.max_num_seqs).min(1024)
}

#[cfg(feature = "cuda")]
fn planned_kv_blocks(engine_config: &EngineConfig) -> usize {
    let max_blocks_per_seq = engine_config
        .max_model_len
        .div_ceil(engine_config.kvcache_block_size);
    (max_blocks_per_seq * engine_config.max_num_seqs).min(1024)
}

#[cfg(feature = "cuda")]
fn estimate_kv_cache_bytes_for_blocks<B: Backend>(
    num_blocks: usize,
    engine_config: &EngineConfig,
    model_config: &ModelConfig,
) -> u128 {
    let slots = num_blocks as u128 * engine_config.kvcache_block_size as u128;
    let elems_per_cache =
        slots * model_config.num_key_value_heads as u128 * model_config.head_dim() as u128;
    let bytes_per_elem = std::mem::size_of::<B::FloatElem>() as u128;

    elems_per_cache * bytes_per_elem * 2 * model_config.num_hidden_layers as u128
}

#[cfg(feature = "cuda")]
fn estimate_kv_cache_bytes<B: Backend>(
    engine_config: &EngineConfig,
    model_config: &ModelConfig,
) -> u128 {
    estimate_kv_cache_bytes_for_blocks::<B>(
        planned_kv_blocks(engine_config),
        engine_config,
        model_config,
    )
}

#[cfg(feature = "cuda")]
fn estimate_model_weight_bytes<B: Backend>(model_config: &ModelConfig) -> u128 {
    let hidden = model_config.hidden_size as u128;
    let head_dim = model_config.head_dim() as u128;
    let q_size = model_config.num_attention_heads as u128 * head_dim;
    let kv_size = model_config.num_key_value_heads as u128 * head_dim;
    let intermediate = model_config.intermediate_size as u128;
    let bytes_per_elem = std::mem::size_of::<B::FloatElem>() as u128;

    let embeddings = model_config.vocab_size as u128 * hidden;
    let lm_head = model_config.vocab_size as u128 * hidden;
    let layer_weights = (q_size + kv_size + kv_size) * hidden
        + hidden * hidden
        + 2 * intermediate * hidden
        + intermediate * hidden
        + 2 * hidden
        + if model_config.attention_bias {
            0
        } else {
            2 * head_dim
        };
    let final_norm = hidden;

    (embeddings + lm_head + layer_weights * model_config.num_hidden_layers as u128 + final_norm)
        * bytes_per_elem
}

#[cfg(feature = "cuda")]
fn qwen35_memory_components<B: Backend>(
    engine_config: &EngineConfig,
) -> Result<(u128, u128, u128)> {
    let gguf = crate::gguf::GgufFile::open(&engine_config.model_path)?;
    let config = crate::model::qwen35moe::Qwen35MoeConfig::from_gguf(&gguf)?;
    let cache_capacity = crate::model::qwen35moe::expert_cache_capacity(&config)?;
    let device_weights = gguf
        .tensors()
        .values()
        .filter(|tensor| !tensor.name.ends_with("_exps.weight"))
        .map(|tensor| tensor.byte_len.div_ceil(4) as u128 * 4)
        .sum::<u128>();
    let mut cache_by_layer = vec![0u128; config.num_hidden_layers];
    for tensor in gguf
        .tensors()
        .values()
        .filter(|tensor| tensor.name.ends_with("_exps.weight"))
    {
        let Some(layer) = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|name| name.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok())
        else {
            continue;
        };
        if layer < config.num_hidden_layers {
            cache_by_layer[layer] +=
                (tensor.byte_len / config.num_experts * cache_capacity) as u128;
        }
    }
    let expert_cache = cache_by_layer.iter().sum::<u128>();
    // Rebuilding a compact set briefly keeps the previous set alive on one layer.
    let cache_replacement = cache_by_layer.iter().copied().max().unwrap_or(0);
    let device_weights = device_weights + expert_cache + cache_replacement;

    let num_gdn_layers = config
        .layer_kinds
        .iter()
        .filter(|&&kind| kind == crate::model::qwen35moe::LayerKind::GatedDeltaNet)
        .count() as u128;
    let num_attention_layers = config.num_hidden_layers as u128 - num_gdn_layers;
    let conv_dim =
        2 * config.linear_num_key_heads * config.linear_head_dim + config.linear_inner_size;
    let state_elements_per_layer = conv_dim * config.linear_conv_kernel_dim
        + config.linear_num_value_heads * config.linear_head_dim * config.linear_head_dim;
    // One active layer temporarily holds both persistent and batched state.
    let gdn_state_per_seq = (num_gdn_layers + 1) * state_elements_per_layer as u128 * 4;

    let native_bytes = std::mem::size_of::<B::FloatElem>() as u128;
    let kv_per_block = num_attention_layers
        * engine_config.kvcache_block_size as u128
        * config.num_key_value_heads as u128
        * config.head_dim as u128
        * 2
        * native_bytes;
    Ok((device_weights, gdn_state_per_seq, kv_per_block))
}

#[cfg(feature = "cuda")]
fn qwen35_required_bytes<B: Backend>(engine_config: &EngineConfig) -> Result<u128> {
    let (weights, state_per_seq, kv_per_block) = qwen35_memory_components::<B>(engine_config)?;
    Ok(weights
        + state_per_seq * engine_config.max_num_seqs as u128
        + kv_per_block * planned_blocks(engine_config) as u128)
}

#[cfg(feature = "cuda")]
fn format_gib(bytes: u128) -> String {
    format!("{:.2} GiB", bytes as f64 / 1024.0 / 1024.0 / 1024.0)
}

#[cfg(feature = "cuda")]
fn format_cuda_version(version: i32) -> String {
    let major = version / 1000;
    let minor = version % 1000 / 10;
    format!("{major}.{minor}")
}

#[cfg(feature = "cuda")]
fn cuda_memory_reserve_bytes() -> Result<u128> {
    let reserve_gib = match std::env::var("NANO_VLLM_CUDA_MEMORY_RESERVE_GIB") {
        Ok(value) => value.parse::<f64>().map_err(|err| {
            anyhow::anyhow!("invalid NANO_VLLM_CUDA_MEMORY_RESERVE_GIB={value:?}: {err}")
        })?,
        Err(std::env::VarError::NotPresent) => 2.0,
        Err(err) => {
            return Err(anyhow::anyhow!(
                "invalid NANO_VLLM_CUDA_MEMORY_RESERVE_GIB: {err}"
            ));
        }
    };

    anyhow::ensure!(
        reserve_gib >= 0.0,
        "NANO_VLLM_CUDA_MEMORY_RESERVE_GIB must be >= 0"
    );

    Ok((reserve_gib * 1024.0 * 1024.0 * 1024.0) as u128)
}

#[cfg(feature = "cuda")]
fn guard_cuda_runtime_compatibility<B: BackendMemoryKind>() -> Result<()> {
    if !B::IS_CUDA {
        return Ok(());
    }
    if std::env::var_os("NANO_VLLM_SKIP_CUDA_VERSION_GUARD").is_some() {
        return Ok(());
    }

    let runtime_version = cudarc::runtime::result::version::get_runtime_version()
        .map_err(|err| anyhow::anyhow!("failed to query CUDA runtime version: {err:?}"))?;
    let driver_version = cudarc::runtime::result::version::get_driver_version()
        .map_err(|err| anyhow::anyhow!("failed to query CUDA driver version: {err:?}"))?;

    anyhow::ensure!(
        runtime_version <= driver_version,
        "CUDA version guard: runtime {} is newer than driver-supported CUDA {}. \
         This commonly causes CUDA_ERROR_UNSUPPORTED_PTX_VERSION when NVRTC compiles kernels. \
         Install/switch to a CUDA toolkit no newer than the driver supports, or upgrade the NVIDIA driver. \
         Set NANO_VLLM_SKIP_CUDA_VERSION_GUARD=1 to bypass this guard.",
        format_cuda_version(runtime_version),
        format_cuda_version(driver_version),
    );

    Ok(())
}

#[cfg(feature = "cuda")]
fn env_is_set(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

#[cfg(feature = "cuda")]
fn auto_tune_cuda_memory_plan<B: Backend + BackendMemoryKind>(
    engine_config: &mut EngineConfig,
    model_config: &ModelConfig,
) -> Result<()> {
    if !B::IS_CUDA || env_is_set("NANO_VLLM_DISABLE_CUDA_AUTOTUNE") {
        return Ok(());
    }

    let max_model_len_is_explicit = env_is_set("NANO_VLLM_MAX_MODEL_LEN");

    let (free, _total) = cudarc::runtime::result::get_mem_info()
        .map_err(|err| anyhow::anyhow!("failed to query CUDA memory: {err:?}"))?;
    let reserve = cuda_memory_reserve_bytes()?;
    let usable = (free as f64 * engine_config.gpu_memory_utilization) as u128;
    let memory_budget = usable.saturating_sub(reserve);
    if model_config.model_type.as_deref() == Some("qwen35moe") {
        let original_max_num_seqs = engine_config.max_num_seqs;
        let original_max_model_len = engine_config.max_model_len;
        let (weights, state_per_seq, kv_per_block) = qwen35_memory_components::<B>(engine_config)?;
        let required = |config: &EngineConfig| {
            weights
                + state_per_seq * config.max_num_seqs as u128
                + kv_per_block * planned_blocks(config) as u128
        };
        while engine_config.max_num_seqs > 1 && required(engine_config) > memory_budget {
            engine_config.max_num_seqs -= 1;
        }
        if required(engine_config) > memory_budget && !max_model_len_is_explicit {
            let fixed = weights + state_per_seq * engine_config.max_num_seqs as u128;
            let available_blocks = memory_budget
                .saturating_sub(fixed)
                .checked_div(kv_per_block)
                .unwrap_or(0) as usize;
            let blocks_per_seq = (available_blocks / engine_config.max_num_seqs).max(1);
            engine_config.max_model_len = engine_config
                .max_model_len
                .min(blocks_per_seq * engine_config.kvcache_block_size);
        }
        if engine_config.max_num_seqs != original_max_num_seqs
            || engine_config.max_model_len != original_max_model_len
        {
            eprintln!(
                "CUDA autotune: max_num_seqs {} -> {}, max_model_len {} -> {} for qwen35moe hybrid cache.",
                original_max_num_seqs,
                engine_config.max_num_seqs,
                original_max_model_len,
                engine_config.max_model_len,
            );
        }
        return Ok(());
    }
    let model_bytes = estimate_model_weight_bytes::<B>(model_config);
    let kv_budget = memory_budget.saturating_sub(model_bytes);
    let bytes_per_block = estimate_kv_cache_bytes_for_blocks::<B>(1, engine_config, model_config);
    if bytes_per_block == 0 || kv_budget == 0 {
        return Ok(());
    }

    let max_blocks_by_memory = (kv_budget / bytes_per_block).max(1) as usize;
    let original_max_num_seqs = engine_config.max_num_seqs;
    let original_max_model_len = engine_config.max_model_len;

    if planned_kv_blocks(engine_config) <= max_blocks_by_memory {
        return Ok(());
    }

    let blocks_per_seq = engine_config
        .max_model_len
        .div_ceil(engine_config.kvcache_block_size)
        .max(1);
    engine_config.max_num_seqs = (max_blocks_by_memory / blocks_per_seq)
        .max(1)
        .min(engine_config.max_num_seqs);

    if planned_kv_blocks(engine_config) > max_blocks_by_memory && !max_model_len_is_explicit {
        let blocks_per_seq = (max_blocks_by_memory / engine_config.max_num_seqs)
            .max(1)
            .min(
                engine_config
                    .max_model_len
                    .div_ceil(engine_config.kvcache_block_size),
            );
        engine_config.max_model_len = blocks_per_seq * engine_config.kvcache_block_size;
    }

    if planned_kv_blocks(engine_config) > max_blocks_by_memory {
        let blocks_per_seq = engine_config
            .max_model_len
            .div_ceil(engine_config.kvcache_block_size)
            .max(1);
        engine_config.max_num_seqs = (max_blocks_by_memory / blocks_per_seq).max(1);
    }

    if engine_config.max_num_seqs != original_max_num_seqs
        || engine_config.max_model_len != original_max_model_len
    {
        eprintln!(
            "CUDA autotune: max_num_seqs {} -> {}, max_model_len {} -> {} (usable {}, model {}, KV budget {}).",
            original_max_num_seqs,
            engine_config.max_num_seqs,
            original_max_model_len,
            engine_config.max_model_len,
            format_gib(memory_budget),
            format_gib(model_bytes),
            format_gib(kv_budget),
        );
    }

    Ok(())
}

#[cfg(feature = "cuda")]
fn log_engine_config<B: Backend + BackendMemoryKind>(
    engine_config: &EngineConfig,
    model_config: &ModelConfig,
) {
    if B::IS_CUDA {
        let (model_weights, required, expert_cache_slots) =
            if model_config.model_type.as_deref() == Some("qwen35moe") {
                let weights = qwen35_memory_components::<B>(engine_config)
                    .map(|components| components.0)
                    .unwrap_or(0);
                let required = qwen35_required_bytes::<B>(engine_config).unwrap_or(0);
                let slots = crate::gguf::GgufFile::open(&engine_config.model_path)
                    .and_then(|gguf| crate::model::qwen35moe::Qwen35MoeConfig::from_gguf(&gguf))
                    .and_then(|config| crate::model::qwen35moe::expert_cache_capacity(&config))
                    .unwrap_or(0);
                (weights, required, slots)
            } else {
                let weights = estimate_model_weight_bytes::<B>(model_config);
                (
                    weights,
                    weights + estimate_kv_cache_bytes::<B>(engine_config, model_config),
                    0,
                )
            };
        eprintln!(
            "Engine config: backend=cuda, max_num_seqs={}, max_model_len={}, max_num_batched_tokens={}, kv_block_size={}, kv_blocks={}, expert_cache_slots={}, estimated_model_weights={}, estimated_total_model_memory={}, gpu_memory_utilization={:.2}",
            engine_config.max_num_seqs,
            engine_config.max_model_len,
            engine_config.max_num_batched_tokens,
            engine_config.kvcache_block_size,
            planned_kv_blocks(engine_config),
            expert_cache_slots,
            format_gib(model_weights),
            format_gib(required),
            engine_config.gpu_memory_utilization,
        );
    }
}

#[cfg(feature = "cuda")]
fn guard_cuda_memory_plan<B: Backend + BackendMemoryKind>(
    engine_config: &EngineConfig,
    model_config: &ModelConfig,
) -> Result<()> {
    if !B::IS_CUDA {
        return Ok(());
    }
    if std::env::var_os("NANO_VLLM_SKIP_CUDA_MEMORY_GUARD").is_some() {
        return Ok(());
    }

    let (free, total) = cudarc::runtime::result::get_mem_info()
        .map_err(|err| anyhow::anyhow!("failed to query CUDA memory: {err:?}"))?;
    let is_qwen35 = model_config.model_type.as_deref() == Some("qwen35moe");
    let kv_bytes = if is_qwen35 {
        let (_, _, kv_per_block) = qwen35_memory_components::<B>(engine_config)?;
        kv_per_block * planned_blocks(engine_config) as u128
    } else {
        estimate_kv_cache_bytes::<B>(engine_config, model_config)
    };
    let model_bytes = if is_qwen35 {
        let (weights, state_per_seq, _) = qwen35_memory_components::<B>(engine_config)?;
        weights + state_per_seq * engine_config.max_num_seqs as u128
    } else {
        estimate_model_weight_bytes::<B>(model_config)
    };
    let required = model_bytes + kv_bytes;
    let reserve = cuda_memory_reserve_bytes()?;
    let usable = (free as f64 * engine_config.gpu_memory_utilization) as u128;
    let memory_budget = usable.saturating_sub(reserve);

    anyhow::ensure!(
        required <= memory_budget,
        "CUDA memory guard: estimated allocation {} exceeds usable free memory {} \
         (free {}, total {}, utilization {:.2}, reserve {}). KV cache estimate is {} for {} layers, {} blocks, block_size {}, max_num_seqs {}, max_model_len {}. \
         Reduce NANO_VLLM_MAX_NUM_SEQS/NANO_VLLM_MAX_MODEL_LEN or use a GPU with more memory. \
         Set NANO_VLLM_SKIP_CUDA_MEMORY_GUARD=1 to bypass this guard.",
        format_gib(required),
        format_gib(memory_budget),
        format_gib(free as u128),
        format_gib(total as u128),
        engine_config.gpu_memory_utilization,
        format_gib(reserve),
        format_gib(kv_bytes),
        model_config.num_hidden_layers,
        planned_kv_blocks(engine_config),
        engine_config.kvcache_block_size,
        engine_config.max_num_seqs,
        engine_config.max_model_len,
    );

    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::backend::CudaBackend;

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_qwen35moe_runner() {
        let path = std::path::PathBuf::from(
            std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set"),
        );
        let model_config = ModelConfig::from_dir(&path).unwrap();
        let mut engine_config = EngineConfig::new(path, &model_config).unwrap();
        let _runner =
            ModelRunner::<CudaBackend>::new(&mut engine_config, &model_config, Default::default())
                .unwrap();

        assert!(engine_config.num_kvcache_blocks > 0);
        assert!(!engine_config.enable_prefix_cache);
    }

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn runs_real_qwen35moe_prefill_and_decode() {
        let path = std::path::PathBuf::from(
            std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set"),
        );
        let model_config = ModelConfig::from_dir(&path).unwrap();
        let mut engine_config = EngineConfig::new(path, &model_config).unwrap();
        let mut runner =
            ModelRunner::<CudaBackend>::new(&mut engine_config, &model_config, Default::default())
                .unwrap();
        let sampling = crate::sampling_params::SamplingParams::new(1.0, 1, true, false);
        let mut sequence = Sequence::new(vec![0], &sampling, engine_config.kvcache_block_size);
        sequence.block_table.push(0);

        let tokens = runner.run(&[&sequence], true).unwrap();

        assert_eq!(tokens.len(), 1);
        assert!((tokens[0] as usize) < model_config.vocab_size);
        sequence.append_token(tokens[0]);

        let decoded = runner.run(&[&sequence], false).unwrap();

        assert_eq!(decoded.len(), 1);
        assert!((decoded[0] as usize) < model_config.vocab_size);
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::extra_unused_type_parameters)]
fn auto_tune_cuda_memory_plan<B: Backend + BackendMemoryKind>(
    _engine_config: &mut EngineConfig,
    _model_config: &ModelConfig,
) -> Result<()> {
    Ok(())
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::extra_unused_type_parameters)]
fn log_engine_config<B: Backend + BackendMemoryKind>(
    engine_config: &EngineConfig,
    _model_config: &ModelConfig,
) {
    eprintln!(
        "Engine config: max_num_seqs={}, max_model_len={}, max_num_batched_tokens={}, kv_block_size={}",
        engine_config.max_num_seqs,
        engine_config.max_model_len,
        engine_config.max_num_batched_tokens,
        engine_config.kvcache_block_size,
    );
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::extra_unused_type_parameters)]
fn guard_cuda_runtime_compatibility<B: BackendMemoryKind>() -> Result<()> {
    Ok(())
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::extra_unused_type_parameters)]
fn guard_cuda_memory_plan<B: Backend + BackendMemoryKind>(
    _engine_config: &EngineConfig,
    _model_config: &ModelConfig,
) -> Result<()> {
    Ok(())
}
