use anyhow::Result;
use burn::tensor::{backend::Backend, Int, Tensor, TensorData};

use crate::backend::BackendMemoryKind;
use crate::config::{EngineConfig, ModelConfig};
use crate::engine::kv_cache::KvCache;
use crate::engine::sequence::Sequence;
use crate::layers::sampler;
use crate::model::common::WeightRepo;
use crate::model::CausalLMModel;
use crate::utils::context::AttentionContext;
use crate::utils::profiler::{self, Scope};

pub struct ModelRunner<B: Backend<IntElem = i32> + BackendMemoryKind> {
    model: CausalLMModel<B>,
    kv_caches: Vec<KvCache<B>>,
    block_size: usize,
    device: B::Device,
}

impl<B: Backend<IntElem = i32> + BackendMemoryKind> ModelRunner<B> {
    pub(crate) fn new(
        engine_config: &mut EngineConfig,
        model_config: &ModelConfig,
        repo: &dyn WeightRepo,
        device: B::Device,
    ) -> Result<Self> {
        guard_cuda_runtime_compatibility::<B>()?;
        auto_tune_cuda_memory_plan::<B>(engine_config, model_config)?;
        guard_cuda_memory_plan::<B>(engine_config, model_config)?;
        log_engine_config::<B>(engine_config, model_config);

        let model_path = &engine_config.model_path;
        let model = CausalLMModel::<B>::from_config(model_config, model_path, repo, &device)?;

        let (kv_caches, num_blocks) =
            Self::allocate_kv_cache(engine_config, model_config, &model, &device)?;
        engine_config.num_kvcache_blocks = num_blocks;

        Ok(Self {
            model,
            kv_caches,
            block_size: engine_config.kvcache_block_size,
            device,
        })
    }

    fn allocate_kv_cache(
        engine_config: &EngineConfig,
        model_config: &ModelConfig,
        model: &CausalLMModel<B>,
        device: &B::Device,
    ) -> Result<(Vec<KvCache<B>>, usize)> {
        let num_layers = model.num_layers();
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

        Ok((kv_caches, num_blocks))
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

    fn prepare_prefill(
        &self,
        seqs: &[&Sequence],
    ) -> Result<(Tensor<B, 1, Int>, Tensor<B, 1, Int>, AttentionContext<B>)> {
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
            block_tables: None,
        };

        Ok((input_ids, positions, ctx))
    }

    fn prepare_decode(
        &self,
        seqs: &[&Sequence],
    ) -> Result<(Tensor<B, 1, Int>, Tensor<B, 1, Int>, AttentionContext<B>)> {
        let mut input_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut context_lens = Vec::new();
        let mut kv_slot_indices = Vec::with_capacity(seqs.len());
        let mut block_tables = Vec::with_capacity(seqs.len());
        let mut last_block_ids = Vec::with_capacity(seqs.len());
        let mut last_block_lens = Vec::with_capacity(seqs.len());

        for seq in seqs {
            input_ids.push(seq.last_token() as i32);
            positions.push((seq.len() - 1) as i32);
            context_lens.push(seq.len() as i32);
            block_tables.push(seq.block_table.clone());
            if seqs.len() != 1 {
                kv_slot_indices.push(self.int_tensor_1d(self.seq_kv_slots(seq, seq.len())));
            }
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
            kv_slot_indices: (seqs.len() != 1).then_some(kv_slot_indices),
            block_tables: Some(block_tables),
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
        let hidden_states =
            self.model
                .forward(&input_ids, &positions, &mut self.kv_caches, &ctx)?;
        profiler::sync_backend::<B>(&self.device)?;

        drop(_scope);
        let _scope = Scope::new("compute_logits");
        let logits = self.model.compute_logits(&hidden_states, &ctx)?;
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
        for &seq_id in seq_ids {
            for cache in &mut self.kv_caches {
                cache.clear_sequence(seq_id);
            }
        }
    }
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
        eprintln!(
            "Engine config: backend=cuda, max_num_seqs={}, max_model_len={}, max_num_batched_tokens={}, kv_block_size={}, kv_blocks={}, estimated_kv_cache={}, estimated_model_weights={}, gpu_memory_utilization={:.2}",
            engine_config.max_num_seqs,
            engine_config.max_model_len,
            engine_config.max_num_batched_tokens,
            engine_config.kvcache_block_size,
            planned_kv_blocks(engine_config),
            format_gib(estimate_kv_cache_bytes::<B>(engine_config, model_config)),
            format_gib(estimate_model_weight_bytes::<B>(model_config)),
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
    let kv_bytes = estimate_kv_cache_bytes::<B>(engine_config, model_config);
    let model_bytes = estimate_model_weight_bytes::<B>(model_config);
    let required = kv_bytes + model_bytes;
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

#[cfg(not(feature = "cuda"))]
fn auto_tune_cuda_memory_plan<B: Backend + BackendMemoryKind>(
    _engine_config: &mut EngineConfig,
    _model_config: &ModelConfig,
) -> Result<()> {
    Ok(())
}

#[cfg(not(feature = "cuda"))]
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
fn guard_cuda_runtime_compatibility<B: BackendMemoryKind>() -> Result<()> {
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn guard_cuda_memory_plan<B: Backend + BackendMemoryKind>(
    _engine_config: &EngineConfig,
    _model_config: &ModelConfig,
) -> Result<()> {
    Ok(())
}
