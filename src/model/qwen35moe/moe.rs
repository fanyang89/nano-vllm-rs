use anyhow::{Result, ensure};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::{Element, Tensor, TensorData, Transaction};

use crate::gguf::{GgmlType, GgufFile};
use crate::model::qwen35moe::host_moe::HostRoutedExpertExecutor;
use crate::model::qwen35moe::{GgufLinear, MoeTensorNames, Qwen35MoeConfig, f32_data};
use crate::quant::cube::{PackedQuantizedWeight, QuantizedMatmulBackend};
use crate::utils::profiler::Scope;

pub struct Moe<B: QuantizedMatmulBackend<IntElem = i32>> {
    router: GgufLinear<B>,
    routed_experts: HostRoutedExpertExecutor,
    shared_gate: GgufLinear<B>,
    shared_expert_gate: GgufLinear<B>,
    shared_expert_up: GgufLinear<B>,
    shared_expert_down: GgufLinear<B>,
    hidden_size: usize,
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
        Ok(Self {
            router: load_linear(
                gguf,
                &names.router,
                [config.num_experts, config.hidden_size],
                device,
            )?,
            routed_experts: HostRoutedExpertExecutor::load(gguf, names, config)?,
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
            num_experts: config.num_experts,
            top_k: config.num_experts_per_token,
        })
    }

    pub fn forward(&mut self, input: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        let [tokens, hidden_size] = input.dims();
        ensure!(hidden_size == self.hidden_size, "MoE input width mismatch");
        let router_logits = self.router.forward(input.clone());
        let data = {
            let _scope = Scope::new("moe_host_transfer");
            Transaction::<B>::default()
                .register(input.clone())
                .register(router_logits)
                .try_execute()?
        };
        let [input_data, router_data]: [TensorData; 2] =
            data.try_into().map_err(|data: Vec<TensorData>| {
                anyhow::anyhow!("expected 2 MoE tensors, got {}", data.len())
            })?;
        let host_input = input_data.convert::<f32>().into_vec::<f32>()?;
        let router_logits = router_data.convert::<f32>().into_vec::<f32>()?;
        let (expert_indices, route_weights) = {
            let _scope = Scope::new("moe_host_routing");
            top_k_routes(&router_logits, tokens, self.num_experts, self.top_k)
        };
        let device = input.device();
        let native_dtype = <B::FloatElem as Element>::dtype();
        let mut routed_output = vec![0.0; tokens * self.hidden_size];
        {
            let _scope = Scope::new("moe_host_experts");
            self.routed_experts.execute(
                &host_input,
                &expert_indices,
                &route_weights,
                &mut routed_output,
            )?;
        }
        let routed_sum = Tensor::<B, 2>::from_data(
            TensorData::new(routed_output, [tokens, self.hidden_size]),
            &device,
        )
        .cast(native_dtype);

        let shared = self.shared_expert_down.forward(
            silu(self.shared_expert_gate.forward(input.clone()))
                * self.shared_expert_up.forward(input.clone()),
        ) * sigmoid(self.shared_gate.forward(input));
        Ok(routed_sum + shared)
    }
}

fn top_k_routes(
    logits: &[f32],
    tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> (Vec<usize>, Vec<f32>) {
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
            indices.push(*expert);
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
