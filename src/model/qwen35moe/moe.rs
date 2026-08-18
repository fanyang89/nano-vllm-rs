use anyhow::{Result, ensure};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::{DType, Element, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::gguf::{GgmlType, GgufFile, GgufTensorBytes};
use crate::model::qwen35moe::{
    ExpertGateUpTensorNames, GgufLinear, MoeTensorNames, Qwen35MoeConfig, expert_cache_capacity,
    f32_data,
};
use crate::quant::cube::{PackedQuantizedExperts, PackedQuantizedWeight, QuantizedMatmulBackend};

#[derive(Clone)]
struct HostPackedExperts {
    data: GgufTensorBytes,
    kind: GgmlType,
    experts: usize,
    rows: usize,
    cols: usize,
    expert_bytes: usize,
}

impl HostPackedExperts {
    fn load(gguf: &GgufFile, name: &str, expected_shape: [usize; 3]) -> Result<Self> {
        let info = gguf.tensor_info(name)?;
        ensure!(
            info.shape == expected_shape,
            "GGUF expert tensor {name} shape mismatch: expected {expected_shape:?}, found {:?}",
            info.shape
        );
        ensure!(
            matches!(
                info.kind,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0
            ),
            "unsupported packed expert tensor type for {name}: {:?}",
            info.kind
        );
        let [experts, rows, cols] = expected_shape;
        ensure!(
            info.byte_len.is_multiple_of(experts),
            "GGUF expert tensor {name} byte size is not divisible by expert count"
        );
        Ok(Self {
            data: gguf.tensor_bytes(name)?,
            kind: info.kind,
            experts,
            rows,
            cols,
            expert_bytes: info.byte_len / experts,
        })
    }

    fn compact<B: QuantizedMatmulBackend>(
        &self,
        expert_ids: &[usize],
        device: &B::Device,
    ) -> Result<PackedQuantizedExperts<B>> {
        let mut data = Vec::with_capacity(expert_ids.len() * self.expert_bytes);
        for &expert in expert_ids {
            ensure!(expert < self.experts, "expert index out of range");
            let start = expert * self.expert_bytes;
            data.extend_from_slice(&self.data.as_slice()[start..start + self.expert_bytes]);
        }
        PackedQuantizedExperts::new(
            data,
            self.kind,
            expert_ids.len(),
            self.rows,
            self.cols,
            device,
        )
    }
}

enum HostExpertGateUp {
    Combined(HostPackedExperts),
    Split {
        gate: HostPackedExperts,
        up: HostPackedExperts,
    },
}

#[derive(Clone)]
enum DeviceExpertGateUp<B: QuantizedMatmulBackend> {
    Combined(PackedQuantizedExperts<B>),
    Split {
        gate: PackedQuantizedExperts<B>,
        up: PackedQuantizedExperts<B>,
    },
}

#[derive(Clone)]
struct DeviceExpertSet<B: QuantizedMatmulBackend> {
    global_ids: Vec<usize>,
    gate_up: DeviceExpertGateUp<B>,
    down: PackedQuantizedExperts<B>,
}

pub struct Moe<B: QuantizedMatmulBackend<IntElem = i32>> {
    router: GgufLinear<B>,
    host_gate_up: HostExpertGateUp,
    host_down: HostPackedExperts,
    resident: Option<DeviceExpertSet<B>>,
    last_used: Vec<u64>,
    clock: u64,
    cache_capacity: usize,
    shared_gate: GgufLinear<B>,
    shared_expert_gate: GgufLinear<B>,
    shared_expert_up: GgufLinear<B>,
    shared_expert_down: GgufLinear<B>,
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
}

impl<B: QuantizedMatmulBackend<IntElem = i32>> Moe<B> {
    pub fn load(
        gguf: &GgufFile,
        names: &MoeTensorNames,
        config: &Qwen35MoeConfig,
        device: &B::Device,
    ) -> Result<Self> {
        let expert_shape = [
            config.num_experts,
            config.expert_intermediate_size,
            config.hidden_size,
        ];
        let host_gate_up = match names.resolve_expert_gate_up(gguf)? {
            ExpertGateUpTensorNames::Combined { gate_up } => {
                HostExpertGateUp::Combined(HostPackedExperts::load(
                    gguf,
                    &gate_up,
                    [
                        config.num_experts,
                        2 * config.expert_intermediate_size,
                        config.hidden_size,
                    ],
                )?)
            }
            ExpertGateUpTensorNames::Split { gate, up } => HostExpertGateUp::Split {
                gate: HostPackedExperts::load(gguf, &gate, expert_shape)?,
                up: HostPackedExperts::load(gguf, &up, expert_shape)?,
            },
        };

        Ok(Self {
            router: load_linear(
                gguf,
                &names.router,
                [config.num_experts, config.hidden_size],
                device,
            )?,
            host_gate_up,
            host_down: HostPackedExperts::load(
                gguf,
                &names.expert_down,
                [
                    config.num_experts,
                    config.hidden_size,
                    config.expert_intermediate_size,
                ],
            )?,
            resident: None,
            last_used: vec![0; config.num_experts],
            clock: 0,
            cache_capacity: expert_cache_capacity(config)?,
            shared_gate: load_vector_linear(gguf, &names.shared_gate, config.hidden_size, device)?,
            shared_expert_gate: load_linear(
                gguf,
                &names.shared_expert_gate,
                [config.shared_expert_intermediate_size, config.hidden_size],
                device,
            )?,
            shared_expert_up: load_linear(
                gguf,
                &names.shared_expert_up,
                [config.shared_expert_intermediate_size, config.hidden_size],
                device,
            )?,
            shared_expert_down: load_linear(
                gguf,
                &names.shared_expert_down,
                [config.hidden_size, config.shared_expert_intermediate_size],
                device,
            )?,
            hidden_size: config.hidden_size,
            intermediate_size: config.expert_intermediate_size,
            num_experts: config.num_experts,
            top_k: config.num_experts_per_token,
        })
    }

    pub fn forward(&mut self, input: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        let [tokens, hidden_size] = input.dims();
        ensure!(hidden_size == self.hidden_size, "MoE input width mismatch");
        let router_logits = self
            .router
            .forward(input.clone())
            .cast(DType::F32)
            .into_data()
            .to_vec::<f32>()?;
        let (expert_indices, route_weights) =
            top_k_routes(&router_logits, tokens, self.num_experts, self.top_k);
        for &expert in &expert_indices {
            self.clock += 1;
            self.last_used[expert as usize] = self.clock;
        }
        let unique_experts = unique_ids(&expert_indices);
        let device = input.device();
        let native_dtype = <B::FloatElem as Element>::dtype();
        let mut routed_sum = Tensor::<B, 2>::zeros([tokens, self.hidden_size], &device);

        for chunk in unique_experts.chunks(self.cache_capacity) {
            let resident = self.ensure_resident(chunk, &device)?.clone();
            let mut token_indices = Vec::new();
            let mut local_experts = Vec::new();
            let mut weights = Vec::new();
            for (route, (&expert, &weight)) in expert_indices.iter().zip(&route_weights).enumerate()
            {
                let expert = expert as usize;
                if !chunk.contains(&expert) {
                    continue;
                }
                token_indices.push((route / self.top_k) as i32);
                local_experts.push(
                    resident
                        .global_ids
                        .iter()
                        .position(|&cached| cached == expert)
                        .expect("requested expert must be resident") as i32,
                );
                weights.push(weight);
            }

            let routes = token_indices.len();
            let token_indices =
                Tensor::<B, 1, Int>::from_data(TensorData::new(token_indices, [routes]), &device);
            let local_experts =
                Tensor::<B, 1, Int>::from_data(TensorData::new(local_experts, [routes]), &device);
            let routed_input = input.clone().select(0, token_indices.clone());
            let (gate, up) = match &resident.gate_up {
                DeviceExpertGateUp::Combined(gate_up) => {
                    let projected = gate_up.matmul(routed_input, local_experts.clone());
                    (
                        projected
                            .clone()
                            .slice([0..routes, 0..self.intermediate_size]),
                        projected.slice([
                            0..routes,
                            self.intermediate_size..2 * self.intermediate_size,
                        ]),
                    )
                }
                DeviceExpertGateUp::Split { gate, up } => (
                    gate.matmul(routed_input.clone(), local_experts.clone()),
                    up.matmul(routed_input, local_experts.clone()),
                ),
            };
            let routed = resident.down.matmul(silu(gate) * up, local_experts)
                * Tensor::<B, 2>::from_data(TensorData::new(weights, [routes, 1]), &device)
                    .cast(native_dtype);
            routed_sum = routed_sum.select_assign(0, token_indices, routed, IndexingUpdateOp::Add);
        }

        let shared = self.shared_expert_down.forward(
            silu(self.shared_expert_gate.forward(input.clone()))
                * self.shared_expert_up.forward(input.clone()),
        ) * sigmoid(self.shared_gate.forward(input));
        Ok(routed_sum + shared)
    }

    fn ensure_resident(
        &mut self,
        required: &[usize],
        device: &B::Device,
    ) -> Result<&DeviceExpertSet<B>> {
        if self.resident.as_ref().is_some_and(|set| {
            required
                .iter()
                .all(|expert| set.global_ids.contains(expert))
        }) {
            return Ok(self.resident.as_ref().unwrap());
        }

        let resident_ids = self
            .resident
            .as_ref()
            .map(|set| set.global_ids.as_slice())
            .unwrap_or_default();
        let global_ids =
            select_cache_ids(required, resident_ids, &self.last_used, self.cache_capacity);
        let gate_up = match &self.host_gate_up {
            HostExpertGateUp::Combined(source) => {
                DeviceExpertGateUp::Combined(source.compact(&global_ids, device)?)
            }
            HostExpertGateUp::Split { gate, up } => DeviceExpertGateUp::Split {
                gate: gate.compact(&global_ids, device)?,
                up: up.compact(&global_ids, device)?,
            },
        };
        let down = self.host_down.compact(&global_ids, device)?;
        self.resident = Some(DeviceExpertSet {
            global_ids,
            gate_up,
            down,
        });
        Ok(self.resident.as_ref().unwrap())
    }
}

fn unique_ids(expert_indices: &[i32]) -> Vec<usize> {
    let mut unique = Vec::new();
    for &expert in expert_indices {
        let expert = expert as usize;
        if !unique.contains(&expert) {
            unique.push(expert);
        }
    }
    unique
}

fn select_cache_ids(
    required: &[usize],
    resident: &[usize],
    last_used: &[u64],
    capacity: usize,
) -> Vec<usize> {
    let mut selected = Vec::with_capacity(capacity);
    for &expert in required {
        if !selected.contains(&expert) {
            selected.push(expert);
        }
    }
    let mut predicted = resident
        .iter()
        .copied()
        .filter(|expert| !selected.contains(expert))
        .collect::<Vec<_>>();
    predicted.sort_unstable_by_key(|expert| std::cmp::Reverse(last_used[*expert]));
    selected.extend(predicted.into_iter().take(capacity - selected.len()));
    selected
}

fn top_k_routes(
    logits: &[f32],
    tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(logits.len(), tokens * num_experts);
    let mut indices = Vec::with_capacity(tokens * top_k);
    let mut weights = Vec::with_capacity(tokens * top_k);
    for token_logits in logits.chunks_exact(num_experts) {
        let mut experts = (0..num_experts).collect::<Vec<_>>();
        experts
            .sort_unstable_by(|left, right| token_logits[*right].total_cmp(&token_logits[*left]));
        let max = experts[..top_k]
            .iter()
            .map(|expert| token_logits[*expert])
            .fold(f32::NEG_INFINITY, f32::max);
        let normalization = experts[..top_k]
            .iter()
            .map(|expert| (token_logits[*expert] - max).exp())
            .sum::<f32>();
        for expert in &experts[..top_k] {
            indices.push(*expert as i32);
            weights.push((token_logits[*expert] - max).exp() / normalization);
        }
    }
    (indices, weights)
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

fn load_vector_linear<B: QuantizedMatmulBackend>(
    gguf: &GgufFile,
    name: &str,
    length: usize,
    device: &B::Device,
) -> Result<GgufLinear<B>> {
    let info = gguf.tensor_info(name)?;
    ensure!(
        info.shape == [length],
        "GGUF vector tensor {name} shape mismatch: expected [{length}], found {:?}",
        info.shape
    );
    match info.kind {
        GgmlType::F32 => Ok(GgufLinear::Dense(
            Tensor::<B, 2>::from_data(
                TensorData::new(
                    f32_data(gguf.tensor_data(name)?, length, name)?,
                    [1, length],
                ),
                device,
            )
            .cast(<B::FloatElem as Element>::dtype()),
        )),
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 => {
            Ok(GgufLinear::Packed(PackedQuantizedWeight::new(
                gguf.tensor_data(name)?.to_vec(),
                info.kind,
                1,
                length,
                device,
            )?))
        }
        kind => anyhow::bail!("unsupported GGUF vector tensor type for {name}: {kind:?}"),
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;
    use crate::model::qwen35moe::{LayerTensorNames, Qwen35MoeConfig};

    #[test]
    fn selects_and_normalizes_top_k_routes() {
        let (indices, weights) = top_k_routes(&[1.0, 4.0, 2.0, 3.0], 1, 4, 2);

        assert_eq!(indices, [1, 3]);
        assert!((weights[0] - 0.731_058_6).abs() < 1e-6);
        assert!((weights[1] - 0.268_941_43).abs() < 1e-6);
    }

    #[test]
    fn retains_recent_experts_as_prefetch_predictions() {
        let selected = select_cache_ids(&[5, 2], &[1, 2, 3, 4], &[0, 3, 8, 7, 2, 9], 4);

        assert_eq!(selected, [5, 2, 3, 1]);
    }

    #[test]
    #[ignore = "requires NANO_VLLM_TEST_GGUF to point to a sparse qwen35moe GGUF"]
    fn loads_real_cpu_moe_and_runs_forward() {
        let path = std::env::var("NANO_VLLM_TEST_GGUF").expect("NANO_VLLM_TEST_GGUF is not set");
        let gguf = GgufFile::open(path).unwrap();
        let config = Qwen35MoeConfig::from_gguf(&gguf).unwrap();
        let names = LayerTensorNames::new(0, config.layer_kind(0));
        let device = Default::default();
        let mut moe = Moe::<CpuBackend>::load(&gguf, &names.moe, &config, &device).unwrap();
        let input = Tensor::<CpuBackend, 2>::zeros([1, config.hidden_size], &device);
        let output = moe.forward(input).unwrap();

        assert_eq!(output.dims(), [1, config.hidden_size]);
        let _ = output.into_data();
    }
}
