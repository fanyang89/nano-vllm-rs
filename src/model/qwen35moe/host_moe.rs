use std::env;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, ensure, Context, Result};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::gguf::{GgmlType, GgufFile, GgufTensorBytes};
use crate::model::qwen35moe::{ExpertGateUpTensorNames, MoeTensorNames, Qwen35MoeConfig};
use crate::quant::host::{
    dot_qk_q8_k_unchecked, quantize_q8_k_into, Q8_K_BLOCK_BYTES, Q8_K_BLOCK_VALUES,
};
use crate::quant::{Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES};

static HOST_MOE_POOL: OnceLock<std::result::Result<ThreadPool, String>> = OnceLock::new();

#[derive(Clone)]
struct PackedExperts {
    data: GgufTensorBytes,
    kind: GgmlType,
    experts: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl PackedExperts {
    fn load(gguf: &GgufFile, name: &str, expected_shape: [usize; 3]) -> Result<Self> {
        let info = gguf.tensor_info(name)?;
        ensure!(
            info.shape == expected_shape,
            "GGUF host expert tensor {name} shape mismatch: expected {expected_shape:?}, found {:?}",
            info.shape
        );
        let [experts, rows, cols] = expected_shape;
        let row_bytes = packed_row_bytes(info.kind, cols)
            .with_context(|| format!("invalid GGUF host expert tensor {name}"))?;
        let expected_bytes = experts
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(row_bytes))
            .ok_or_else(|| anyhow!("GGUF host expert tensor {name} byte size overflows"))?;
        ensure!(
            info.byte_len == expected_bytes,
            "GGUF host expert tensor {name} byte size mismatch: expected {expected_bytes}, found {}",
            info.byte_len
        );
        let kind = info.kind;
        Ok(Self {
            data: gguf.tensor_bytes(name)?,
            kind,
            experts,
            rows,
            cols,
            row_bytes,
        })
    }

    fn as_slice(&self) -> PackedExpertSlice<'_> {
        PackedExpertSlice {
            data: self.data.as_slice(),
            kind: self.kind,
            experts: self.experts,
            rows: self.rows,
            cols: self.cols,
            row_bytes: self.row_bytes,
        }
    }
}

enum ExpertGateUp {
    Combined(PackedExperts),
    Split {
        gate: PackedExperts,
        up: PackedExperts,
    },
}

/// Executes routed experts directly from mmap-backed GGUF packed tensors.
pub(crate) struct HostRoutedExpertExecutor {
    gate_up: ExpertGateUp,
    down: PackedExperts,
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
}

impl HostRoutedExpertExecutor {
    pub(crate) fn load(
        gguf: &GgufFile,
        names: &MoeTensorNames,
        config: &Qwen35MoeConfig,
    ) -> Result<Self> {
        host_moe_pool()?;
        let split_shape = [
            config.num_experts,
            config.expert_intermediate_size,
            config.hidden_size,
        ];
        let gate_up = match names.resolve_expert_gate_up(gguf)? {
            ExpertGateUpTensorNames::Combined { gate_up } => {
                ExpertGateUp::Combined(PackedExperts::load(
                    gguf,
                    &gate_up,
                    [
                        config.num_experts,
                        config
                            .expert_intermediate_size
                            .checked_mul(2)
                            .context("combined host expert row count overflows")?,
                        config.hidden_size,
                    ],
                )?)
            }
            ExpertGateUpTensorNames::Split { gate, up } => ExpertGateUp::Split {
                gate: PackedExperts::load(gguf, &gate, split_shape)?,
                up: PackedExperts::load(gguf, &up, split_shape)?,
            },
        };
        let down = PackedExperts::load(
            gguf,
            &names.expert_down,
            [
                config.num_experts,
                config.hidden_size,
                config.expert_intermediate_size,
            ],
        )?;

        Ok(Self {
            gate_up,
            down,
            hidden_size: config.hidden_size,
            intermediate_size: config.expert_intermediate_size,
            num_experts: config.num_experts,
            top_k: config.num_experts_per_token,
        })
    }

    /// Overwrites `output` with the weighted routed-expert result.
    pub(crate) fn execute(
        &self,
        input: &[f32],
        expert_ids: &[usize],
        route_weights: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let gate_up = match &self.gate_up {
            ExpertGateUp::Combined(gate_up) => GateUpSlice::Combined(gate_up.as_slice()),
            ExpertGateUp::Split { gate, up } => GateUpSlice::Split {
                gate: gate.as_slice(),
                up: up.as_slice(),
            },
        };
        execute_slices(
            gate_up,
            self.down.as_slice(),
            self.hidden_size,
            self.intermediate_size,
            self.num_experts,
            self.top_k,
            input,
            expert_ids,
            route_weights,
            output,
        )
    }
}

#[derive(Clone, Copy)]
struct PackedExpertSlice<'a> {
    data: &'a [u8],
    kind: GgmlType,
    experts: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl<'a> PackedExpertSlice<'a> {
    #[cfg(test)]
    fn new(data: &'a [u8], kind: GgmlType, shape: [usize; 3], name: &str) -> Result<Self> {
        let [experts, rows, cols] = shape;
        ensure!(experts > 0, "{name} must contain at least one expert");
        ensure!(rows > 0, "{name} must contain at least one row");
        let row_bytes = packed_row_bytes(kind, cols)?;
        let expected_bytes = experts
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(row_bytes))
            .ok_or_else(|| anyhow!("{name} byte size overflows"))?;
        ensure!(
            data.len() == expected_bytes,
            "{name} byte size mismatch: expected {expected_bytes}, found {}",
            data.len()
        );
        Ok(Self {
            data,
            kind,
            experts,
            rows,
            cols,
            row_bytes,
        })
    }

    fn row(&self, expert: usize, row: usize) -> &[u8] {
        debug_assert!(expert < self.experts && row < self.rows);
        let start = (expert * self.rows + row) * self.row_bytes;
        &self.data[start..start + self.row_bytes]
    }
}

#[derive(Clone, Copy)]
enum GateUpSlice<'a> {
    Combined(PackedExpertSlice<'a>),
    Split {
        gate: PackedExpertSlice<'a>,
        up: PackedExpertSlice<'a>,
    },
}

impl GateUpSlice<'_> {
    fn validate(&self, experts: usize, intermediate: usize, hidden: usize) -> Result<()> {
        let combined_rows = intermediate
            .checked_mul(2)
            .context("combined gate/up row count overflows")?;
        match self {
            Self::Combined(tensor) => {
                ensure!(
                    [tensor.experts, tensor.rows, tensor.cols] == [experts, combined_rows, hidden],
                    "combined gate/up packed shape mismatch"
                );
                Ok(())
            }
            Self::Split { gate, up } => {
                ensure!(
                    [gate.experts, gate.rows, gate.cols] == [experts, intermediate, hidden],
                    "gate packed shape mismatch"
                );
                ensure!(
                    [up.experts, up.rows, up.cols] == [experts, intermediate, hidden],
                    "up packed shape mismatch"
                );
                Ok(())
            }
        }
    }

    fn rows(
        &self,
        expert: usize,
        row: usize,
        intermediate: usize,
    ) -> (&[u8], GgmlType, &[u8], GgmlType) {
        match self {
            Self::Combined(tensor) => (
                tensor.row(expert, row),
                tensor.kind,
                tensor.row(expert, intermediate + row),
                tensor.kind,
            ),
            Self::Split { gate, up } => (
                gate.row(expert, row),
                gate.kind,
                up.row(expert, row),
                up.kind,
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Assignment {
    expert: usize,
    token: usize,
    weight: f32,
}

#[allow(clippy::too_many_arguments)]
fn execute_slices(
    gate_up: GateUpSlice<'_>,
    down: PackedExpertSlice<'_>,
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
    input: &[f32],
    expert_ids: &[usize],
    route_weights: &[f32],
    output: &mut [f32],
) -> Result<()> {
    ensure!(hidden_size > 0, "host MoE hidden size must be non-zero");
    ensure!(
        intermediate_size > 0,
        "host MoE intermediate size must be non-zero"
    );
    ensure!(num_experts > 0, "host MoE expert count must be non-zero");
    ensure!(top_k > 0, "host MoE top-k must be non-zero");
    ensure!(top_k <= num_experts, "host MoE top-k exceeds expert count");
    ensure!(
        input.len().is_multiple_of(hidden_size),
        "host MoE input width mismatch"
    );
    let tokens = input.len() / hidden_size;
    let output_len = tokens
        .checked_mul(hidden_size)
        .context("host MoE output size overflows")?;
    ensure!(output.len() == output_len, "host MoE output size mismatch");
    let route_count = tokens
        .checked_mul(top_k)
        .context("host MoE route count overflows")?;
    ensure!(
        expert_ids.len() == route_count,
        "host MoE expert ID count mismatch"
    );
    ensure!(
        route_weights.len() == route_count,
        "host MoE route weight count mismatch"
    );
    gate_up.validate(num_experts, intermediate_size, hidden_size)?;
    ensure!(
        [down.experts, down.rows, down.cols] == [num_experts, hidden_size, intermediate_size],
        "down packed shape mismatch"
    );

    let assignments = group_assignments(expert_ids, route_weights, tokens, top_k, num_experts)?;
    if tokens == 0 {
        return Ok(());
    }

    let input_q8_row_bytes = q8_row_bytes(hidden_size)?;
    let input_q8_bytes = tokens
        .checked_mul(input_q8_row_bytes)
        .context("host MoE quantized input size overflows")?;
    let mut quantized_input = vec![0; input_q8_bytes];
    let pool = host_moe_pool()?;
    pool.install(|| {
        input
            .par_chunks_exact(hidden_size)
            .zip(quantized_input.par_chunks_exact_mut(input_q8_row_bytes))
            .try_for_each(|(values, packed)| quantize_q8_k_into(values, packed))
    })?;

    let intermediate_q8_bytes = q8_row_bytes(intermediate_size)?;
    let blocks_per_intermediate = intermediate_size / Q8_K_BLOCK_VALUES;
    let mut quantized_intermediate = vec![0; assignments.len() * intermediate_q8_bytes];
    pool.install(|| {
        quantized_intermediate
            .par_chunks_exact_mut(Q8_K_BLOCK_BYTES)
            .enumerate()
            .try_for_each(|(block_index, packed)| {
                let assignment_index = block_index / blocks_per_intermediate;
                let row_start = block_index % blocks_per_intermediate * Q8_K_BLOCK_VALUES;
                let assignment = &assignments[assignment_index];
                let input = &quantized_input[assignment.token * input_q8_row_bytes
                    ..(assignment.token + 1) * input_q8_row_bytes];
                let mut values = [0.0f32; Q8_K_BLOCK_VALUES];
                for (row_offset, value) in values.iter_mut().enumerate() {
                    let row = row_start + row_offset;
                    let (gate, gate_kind, up, up_kind) =
                        gate_up.rows(assignment.expert, row, intermediate_size);
                    let gate = dot_qk_q8_k_unchecked(gate_kind, gate, input);
                    let up = dot_qk_q8_k_unchecked(up_kind, up, input);
                    *value = gate / (1.0 + (-gate).exp()) * up;
                }
                quantize_q8_k_into(&values, packed)
            })
    })?;

    output.fill(0.0);
    const ROUTE_CHUNK: usize = 256;
    for assignment_start in (0..assignments.len()).step_by(ROUTE_CHUNK) {
        let assignment_end = (assignment_start + ROUTE_CHUNK).min(assignments.len());
        let assignment_chunk = &assignments[assignment_start..assignment_end];
        let mut route_output = vec![0.0; assignment_chunk.len() * hidden_size];
        pool.install(|| {
            route_output
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, value)| {
                    let local_assignment = index / hidden_size;
                    let row = index % hidden_size;
                    let assignment_index = assignment_start + local_assignment;
                    let assignment = &assignments[assignment_index];
                    let input = &quantized_intermediate[assignment_index * intermediate_q8_bytes
                        ..(assignment_index + 1) * intermediate_q8_bytes];
                    *value =
                        dot_qk_q8_k_unchecked(down.kind, down.row(assignment.expert, row), input);
                });
        });
        for (assignment, routed) in assignment_chunk
            .iter()
            .zip(route_output.chunks_exact(hidden_size))
        {
            let token_output =
                &mut output[assignment.token * hidden_size..(assignment.token + 1) * hidden_size];
            for (output, routed) in token_output.iter_mut().zip(routed) {
                *output += assignment.weight * routed;
            }
        }
    }
    Ok(())
}

fn group_assignments(
    expert_ids: &[usize],
    route_weights: &[f32],
    tokens: usize,
    top_k: usize,
    num_experts: usize,
) -> Result<Vec<Assignment>> {
    let expected = tokens
        .checked_mul(top_k)
        .context("host MoE route count overflows")?;
    ensure!(
        expert_ids.len() == expected,
        "host MoE expert ID count mismatch"
    );
    ensure!(
        route_weights.len() == expected,
        "host MoE route weight count mismatch"
    );

    let mut assignments = Vec::with_capacity(expected);
    for token in 0..tokens {
        let start = token * top_k;
        let ids = &expert_ids[start..start + top_k];
        let weights = &route_weights[start..start + top_k];
        ensure!(
            ids.iter().all(|&expert| expert < num_experts),
            "host MoE expert ID out of range for token {token}"
        );
        ensure!(
            weights
                .iter()
                .all(|weight| weight.is_finite() && *weight >= 0.0),
            "host MoE route weights must be finite and non-negative"
        );
        let sum = weights.iter().sum::<f32>();
        ensure!(
            (sum - 1.0).abs() <= 1e-4,
            "host MoE route weights for token {token} are not normalized"
        );
        assignments.extend(
            ids.iter()
                .zip(weights)
                .map(|(&expert, &weight)| Assignment {
                    expert,
                    token,
                    weight,
                }),
        );
    }
    assignments.sort_unstable_by_key(|assignment| (assignment.expert, assignment.token));
    Ok(assignments)
}

fn packed_row_bytes(kind: GgmlType, cols: usize) -> Result<usize> {
    let block_bytes = match kind {
        GgmlType::Q4K => Q4_K_BLOCK_BYTES,
        GgmlType::Q5K => Q5_K_BLOCK_BYTES,
        GgmlType::Q6K => Q6_K_BLOCK_BYTES,
        _ => bail!("unsupported host expert tensor type {kind:?}; expected Q4_K, Q5_K, or Q6_K"),
    };
    ensure!(
        cols.is_multiple_of(Q8_K_BLOCK_VALUES),
        "packed host expert width must be divisible by {Q8_K_BLOCK_VALUES} for {kind:?}"
    );
    cols.checked_div(Q8_K_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .context("packed host expert row byte size overflows")
}

fn q8_row_bytes(cols: usize) -> Result<usize> {
    ensure!(
        cols.is_multiple_of(Q8_K_BLOCK_VALUES),
        "Q8_K host activation width must be divisible by {Q8_K_BLOCK_VALUES}"
    );
    cols.checked_div(Q8_K_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q8_K_BLOCK_BYTES))
        .context("Q8_K host activation row byte size overflows")
}

fn host_moe_pool() -> Result<&'static ThreadPool> {
    HOST_MOE_POOL
        .get_or_init(|| build_host_moe_pool().map_err(|error| format!("{error:#}")))
        .as_ref()
        .map_err(|error| anyhow!(error.clone()))
}

fn build_host_moe_pool() -> Result<ThreadPool> {
    let logical_cpus = std::thread::available_parallelism()
        .context("failed to determine available logical CPUs")?
        .get();
    let configured = match env::var("NANO_VLLM_CPU_THREADS") {
        Ok(value) => Some(value),
        Err(env::VarError::NotPresent) => None,
        Err(error) => bail!("invalid NANO_VLLM_CPU_THREADS: {error}"),
    };
    let threads = resolve_thread_count(configured.as_deref(), logical_cpus)?;
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|index| format!("nano-vllm-host-moe-{index}"))
        .build()
        .context("failed to build host MoE Rayon pool")
}

fn resolve_thread_count(configured: Option<&str>, logical_cpus: usize) -> Result<usize> {
    ensure!(logical_cpus > 0, "logical CPU count must be positive");
    let Some(configured) = configured else {
        return Ok((logical_cpus / 2).max(1));
    };
    let threads = configured.parse::<usize>().with_context(|| {
        format!("invalid NANO_VLLM_CPU_THREADS={configured:?}; expected a positive integer")
    })?;
    ensure!(
        threads > 0,
        "invalid NANO_VLLM_CPU_THREADS={configured:?}; expected a positive integer"
    );
    ensure!(
        threads <= logical_cpus,
        "NANO_VLLM_CPU_THREADS={threads} exceeds available logical CPUs ({logical_cpus})"
    );
    Ok(threads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::host::quantize_q8_k;
    use crate::quant::{dequantize, Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES};

    const EXPERTS: usize = 2;
    const HIDDEN: usize = 256;
    const INTERMEDIATE: usize = 256;

    #[test]
    fn groups_token_major_routes_by_expert() {
        let assignments =
            group_assignments(&[2, 0, 1, 2], &[0.75, 0.25, 0.4, 0.6], 2, 2, 3).unwrap();
        assert_eq!(
            assignments,
            [
                Assignment {
                    expert: 0,
                    token: 0,
                    weight: 0.25,
                },
                Assignment {
                    expert: 1,
                    token: 1,
                    weight: 0.4,
                },
                Assignment {
                    expert: 2,
                    token: 0,
                    weight: 0.75,
                },
                Assignment {
                    expert: 2,
                    token: 1,
                    weight: 0.6,
                },
            ]
        );
    }

    #[test]
    fn split_and_combined_paths_match_naive_dequantized_reference() {
        let gate = synthetic_packed(GgmlType::Q4K, EXPERTS, INTERMEDIATE, HIDDEN, 1);
        let up = synthetic_packed(GgmlType::Q4K, EXPERTS, INTERMEDIATE, HIDDEN, 2);
        let down = synthetic_packed(GgmlType::Q5K, EXPERTS, HIDDEN, INTERMEDIATE, 3);
        let combined = combine_gate_up(&gate, &up);
        let gate_desc = descriptor(&gate, GgmlType::Q4K, [EXPERTS, INTERMEDIATE, HIDDEN]);
        let up_desc = descriptor(&up, GgmlType::Q4K, [EXPERTS, INTERMEDIATE, HIDDEN]);
        let combined_desc = descriptor(
            &combined,
            GgmlType::Q4K,
            [EXPERTS, 2 * INTERMEDIATE, HIDDEN],
        );
        let down_desc = descriptor(&down, GgmlType::Q5K, [EXPERTS, HIDDEN, INTERMEDIATE]);
        let input = synthetic_input(2, HIDDEN);
        let expert_ids = [1, 0, 0, 1];
        let weights = [0.625, 0.375, 0.2, 0.8];
        let mut split_output = vec![0.0; input.len()];
        let mut combined_output = vec![0.0; input.len()];

        execute_slices(
            GateUpSlice::Split {
                gate: gate_desc,
                up: up_desc,
            },
            down_desc,
            HIDDEN,
            INTERMEDIATE,
            EXPERTS,
            2,
            &input,
            &expert_ids,
            &weights,
            &mut split_output,
        )
        .unwrap();
        execute_slices(
            GateUpSlice::Combined(combined_desc),
            down_desc,
            HIDDEN,
            INTERMEDIATE,
            EXPERTS,
            2,
            &input,
            &expert_ids,
            &weights,
            &mut combined_output,
        )
        .unwrap();
        let expected = naive_reference(&gate, &up, &down, &input, &expert_ids, &weights);

        assert_close(&split_output, &expected);
        assert_close(&combined_output, &expected);
    }

    #[test]
    fn rejects_malformed_shapes_routes_and_buffers() {
        let gate = synthetic_packed(GgmlType::Q4K, EXPERTS, INTERMEDIATE, HIDDEN, 11);
        let up = synthetic_packed(GgmlType::Q4K, EXPERTS, INTERMEDIATE, HIDDEN, 12);
        let down = synthetic_packed(GgmlType::Q5K, EXPERTS, HIDDEN, INTERMEDIATE, 13);
        assert!(
            PackedExpertSlice::new(&gate, GgmlType::Q4K, [EXPERTS, INTERMEDIATE, 255], "gate")
                .is_err()
        );
        assert!(PackedExpertSlice::new(
            &gate[..gate.len() - 1],
            GgmlType::Q4K,
            [EXPERTS, INTERMEDIATE, HIDDEN],
            "gate"
        )
        .is_err());
        assert!(PackedExpertSlice::new(
            &gate,
            GgmlType::Q8_0,
            [EXPERTS, INTERMEDIATE, HIDDEN],
            "gate"
        )
        .is_err());

        let gate_up = GateUpSlice::Split {
            gate: descriptor(&gate, GgmlType::Q4K, [EXPERTS, INTERMEDIATE, HIDDEN]),
            up: descriptor(&up, GgmlType::Q4K, [EXPERTS, INTERMEDIATE, HIDDEN]),
        };
        let down = descriptor(&down, GgmlType::Q5K, [EXPERTS, HIDDEN, INTERMEDIATE]);
        let input = synthetic_input(1, HIDDEN);
        let mut output = vec![0.0; HIDDEN];
        let run = |ids: &[usize], weights: &[f32], output: &mut [f32]| {
            execute_slices(
                gate_up,
                down,
                HIDDEN,
                INTERMEDIATE,
                EXPERTS,
                2,
                &input,
                ids,
                weights,
                output,
            )
        };
        assert!(run(&[0], &[1.0], &mut output).is_err());
        assert!(run(&[0, EXPERTS], &[0.5, 0.5], &mut output).is_err());
        assert!(run(&[0, 1], &[0.4, 0.4], &mut output).is_err());
        assert!(run(&[0, 1], &[f32::NAN, 1.0], &mut output).is_err());
        assert!(run(&[0, 1], &[0.5, 0.5], &mut output[..HIDDEN - 1]).is_err());
    }

    #[test]
    fn validates_dedicated_pool_thread_count() {
        assert_eq!(resolve_thread_count(None, 1).unwrap(), 1);
        assert_eq!(resolve_thread_count(None, 8).unwrap(), 4);
        assert_eq!(resolve_thread_count(Some("3"), 8).unwrap(), 3);
        assert!(resolve_thread_count(Some("0"), 8).is_err());
        assert!(resolve_thread_count(Some("nine"), 8).is_err());
        assert!(resolve_thread_count(Some("9"), 8).is_err());
    }

    fn descriptor<'a>(data: &'a [u8], kind: GgmlType, shape: [usize; 3]) -> PackedExpertSlice<'a> {
        PackedExpertSlice::new(data, kind, shape, "test tensor").unwrap()
    }

    fn synthetic_packed(
        kind: GgmlType,
        experts: usize,
        rows: usize,
        cols: usize,
        mut state: u32,
    ) -> Vec<u8> {
        let row_bytes = packed_row_bytes(kind, cols).unwrap();
        let mut data = (0..experts * rows * row_bytes)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect::<Vec<_>>();
        let block_bytes = match kind {
            GgmlType::Q4K => Q4_K_BLOCK_BYTES,
            GgmlType::Q5K => Q5_K_BLOCK_BYTES,
            _ => unreachable!(),
        };
        for (index, block) in data.chunks_exact_mut(block_bytes).enumerate() {
            block[..2].copy_from_slice(
                &half::f16::from_f32(0.0004 * (index % 5 + 1) as f32)
                    .to_bits()
                    .to_le_bytes(),
            );
            block[2..4].copy_from_slice(
                &half::f16::from_f32(0.0002 * (index % 3 + 1) as f32)
                    .to_bits()
                    .to_le_bytes(),
            );
        }
        data
    }

    fn combine_gate_up(gate: &[u8], up: &[u8]) -> Vec<u8> {
        let expert_bytes = INTERMEDIATE * Q4_K_BLOCK_BYTES;
        let mut combined = Vec::with_capacity(gate.len() + up.len());
        for expert in 0..EXPERTS {
            let range = expert * expert_bytes..(expert + 1) * expert_bytes;
            combined.extend_from_slice(&gate[range.clone()]);
            combined.extend_from_slice(&up[range]);
        }
        combined
    }

    fn synthetic_input(tokens: usize, width: usize) -> Vec<f32> {
        (0..tokens * width)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 25.0)
            .collect()
    }

    fn naive_reference(
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        input: &[f32],
        expert_ids: &[usize],
        weights: &[f32],
    ) -> Vec<f32> {
        let gate = dequantize(GgmlType::Q4K, gate, EXPERTS * INTERMEDIATE * HIDDEN).unwrap();
        let up = dequantize(GgmlType::Q4K, up, EXPERTS * INTERMEDIATE * HIDDEN).unwrap();
        let down = dequantize(GgmlType::Q5K, down, EXPERTS * HIDDEN * INTERMEDIATE).unwrap();
        let mut output = vec![0.0; input.len()];
        for (route, (&expert, &weight)) in expert_ids.iter().zip(weights).enumerate() {
            let token = route / 2;
            let input = q8_roundtrip(&input[token * HIDDEN..(token + 1) * HIDDEN]);
            let mut intermediate = vec![0.0; INTERMEDIATE];
            for (row, value) in intermediate.iter_mut().enumerate() {
                let offset = (expert * INTERMEDIATE + row) * HIDDEN;
                let gate_value = dot(&gate[offset..offset + HIDDEN], &input);
                let up_value = dot(&up[offset..offset + HIDDEN], &input);
                *value = gate_value / (1.0 + (-gate_value).exp()) * up_value;
            }
            let intermediate = q8_roundtrip(&intermediate);
            for row in 0..HIDDEN {
                let offset = (expert * HIDDEN + row) * INTERMEDIATE;
                output[token * HIDDEN + row] +=
                    weight * dot(&down[offset..offset + INTERMEDIATE], &intermediate);
            }
        }
        output
    }

    fn q8_roundtrip(values: &[f32]) -> Vec<f32> {
        let packed = quantize_q8_k(values).unwrap();
        let mut output = Vec::with_capacity(values.len());
        for block in packed.chunks_exact(Q8_K_BLOCK_BYTES) {
            let scale = f32::from_le_bytes(block[..4].try_into().unwrap());
            output.extend(
                block[4..4 + Q8_K_BLOCK_VALUES]
                    .iter()
                    .map(|&value| scale * value as i8 as f32),
            );
        }
        output
    }

    fn dot(left: &[f32], right: &[f32]) -> f32 {
        left.iter()
            .zip(right)
            .map(|(left, right)| left * right)
            .sum()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let tolerance = expected.abs().max(1.0) * 2e-4;
            assert!(
                (actual - expected).abs() <= tolerance,
                "index {index}: actual {actual}, expected {expected}, tolerance {tolerance}"
            );
        }
    }
}
