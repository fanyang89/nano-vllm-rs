use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use burn::tensor::Shape;
#[cfg(any(feature = "cpu", feature = "rocm"))]
use burn::tensor::TensorPrimitive;
use burn::tensor::{
    DType, Tensor as BurnTensor,
    backend::Backend,
    ops::{FloatTensor, IntTensor},
};
#[cfg(feature = "cuda")]
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
#[cfg(feature = "cuda")]
use cubecl::{CubeCount, CubeDim, cube, prelude::*};
use rand::RngExt;

#[cfg(feature = "cuda")]
const ARGMAX_CUBE_DIM: usize = 256;

pub trait SamplerBackend: Backend<IntElem = i32> {
    fn greedy_argmax(logits: FloatTensor<Self>, batch: usize, vocab: usize) -> IntTensor<Self>;
}

#[cfg(feature = "cuda")]
impl SamplerBackend for crate::backend::CudaBackend {
    fn greedy_argmax(logits: FloatTensor<Self>, batch: usize, vocab: usize) -> IntTensor<Self> {
        let logits = into_contiguous(logits);
        let output = CubeTensor::new_contiguous(
            logits.client.clone(),
            logits.device.clone(),
            Shape::new([batch]),
            logits.client.empty(batch * size_of::<i32>()),
            DType::I32,
        );
        greedy_argmax_kernel::launch::<half::bf16, cubecl::cuda::CudaRuntime>(
            &logits.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(ARGMAX_CUBE_DIM as u32),
            logits.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            vocab,
        );
        output
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn burn_greedy_argmax<B: Backend<IntElem = i32>>(logits: FloatTensor<B>) -> IntTensor<B> {
    BurnTensor::<B, 2>::from_primitive(TensorPrimitive::Float(logits))
        .cast(DType::F32)
        .argmax(1)
        .into_primitive()
}

#[cfg(feature = "cpu")]
impl SamplerBackend for crate::backend::CpuBackend {
    fn greedy_argmax(logits: FloatTensor<Self>, _batch: usize, _vocab: usize) -> IntTensor<Self> {
        burn_greedy_argmax::<Self>(logits)
    }
}

#[cfg(feature = "rocm")]
impl SamplerBackend for crate::backend::RocmBackend {
    fn greedy_argmax(logits: FloatTensor<Self>, _batch: usize, _vocab: usize) -> IntTensor<Self> {
        burn_greedy_argmax::<Self>(logits)
    }
}

#[cfg(feature = "cuda")]
#[cube(launch)]
fn greedy_argmax_kernel<F: Float>(
    logits: &Tensor<F>,
    output: &mut Tensor<i32>,
    #[comptime] vocab: usize,
) {
    let batch = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let mut best_value = f32::cast_from(logits[batch * vocab]);
    let mut best_index = 0usize;
    let mut index = lane;
    while index < vocab {
        let value = f32::cast_from(logits[batch * vocab + index]);
        if value > best_value {
            best_value = value;
            best_index = index;
        }
        index += ARGMAX_CUBE_DIM;
    }

    let mut values = SharedMemory::<f32>::new(ARGMAX_CUBE_DIM);
    let mut indices = SharedMemory::<usize>::new(ARGMAX_CUBE_DIM);
    values[lane] = best_value;
    indices[lane] = best_index;
    sync_cube();

    if lane == 0 {
        let mut value = values[0usize];
        let mut winner_index = indices[0usize];
        for candidate in 1..ARGMAX_CUBE_DIM {
            let candidate_value = values[candidate];
            let candidate_index = indices[candidate];
            if candidate_value > value || candidate_value == value && candidate_index < winner_index
            {
                value = candidate_value;
                winner_index = candidate_index;
            }
        }
        output[batch] = winner_index as i32;
    }
}

/// Temperature-based token sampling using the Gumbel-max trick.
pub fn sample<B: SamplerBackend>(
    logits: &BurnTensor<B, 2>,
    temperatures: Option<&BurnTensor<B, 1>>,
    do_sample: bool,
) -> Result<Vec<u32>> {
    let shape = logits.shape();
    let dims = shape.as_slice();
    ensure!(dims.len() == 2, "logits must be rank-2");
    let batch = dims[0];
    let vocab = dims[1];

    if !do_sample {
        let token_ids = BurnTensor::<B, 1, burn::tensor::Int>::from_primitive(B::greedy_argmax(
            logits.clone().into_primitive().tensor(),
            batch,
            vocab,
        ))
        .to_data();
        return match token_ids.dtype {
            DType::I32 => Ok(token_ids
                .to_vec::<i32>()
                .context("failed to read argmax token ids")?
                .into_iter()
                .map(|id| id as u32)
                .collect()),
            DType::I64 => Ok(token_ids
                .to_vec::<i64>()
                .context("failed to read argmax token ids")?
                .into_iter()
                .map(|id| id as u32)
                .collect()),
            dtype => anyhow::bail!("unsupported argmax dtype: {dtype:?}"),
        };
    }

    let logits = logits
        .clone()
        .cast(DType::F32)
        .to_data()
        .to_vec::<f32>()
        .context("failed to read logits tensor data")?;
    let temperatures = temperatures
        .context("sampling requires temperatures")?
        .clone()
        .cast(DType::F32)
        .to_data()
        .to_vec::<f32>()
        .context("failed to read temperature tensor data")?;
    ensure!(temperatures.len() == batch, "temperature batch mismatch");

    let mut out = Vec::with_capacity(batch);
    let mut rng = rand::rng();

    for b in 0..batch {
        let row = &logits[b * vocab..(b + 1) * vocab];
        let t = temperatures[b].max(1e-6);

        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for (i, &logit) in row.iter().enumerate() {
            let score = if do_sample {
                let u: f32 = rng.random::<f32>().clamp(1e-10, 1.0 - 1e-10);
                let gumbel = -(-u.ln()).ln();
                logit / t + gumbel
            } else {
                logit
            };
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }

        out.push(best_idx as u32);
    }

    Ok(out)
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;
    use burn::tensor::TensorData;
    #[test]
    fn test_greedy_mode() {
        let device = Default::default();
        let logits = BurnTensor::<CpuBackend, 2>::from_data(
            TensorData::new(vec![0.0f32, 1.0, 10.0, 2.0, 3.0, 3.0, 2.0, 3.0], [2, 4]),
            &device,
        );
        let temps = BurnTensor::<CpuBackend, 1>::from_data(
            TensorData::new(vec![1.0f32, 1.0], [2]),
            &device,
        );
        let tokens = sample(&logits, Some(&temps), false).unwrap();
        assert_eq!(tokens, vec![2, 0]);
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::backend::CudaBackend;
    use burn::tensor::TensorData;

    #[test]
    fn greedy_argmax_matches_first_maximum() {
        let device = Default::default();
        let vocab = 1025;
        let mut values = vec![-1.0f32; 2 * vocab];
        values[1000] = 10.0;
        values[vocab + 300] = 20.0;
        values[vocab + 900] = 20.0;
        let logits =
            BurnTensor::<CudaBackend, 2>::from_data(TensorData::new(values, [2, vocab]), &device);
        assert_eq!(sample(&logits, None, false).unwrap(), vec![1000, 300]);
    }
}
