use anyhow::{Result, ensure};
use burn::tensor::{
    Shape, Tensor as BurnTensor, TensorData, TensorPrimitive,
    ops::{FloatTensor, IntTensorOps},
};
use burn_cubecl::{
    BoolElement, CubeBackend, CubeRuntime, FloatElement, IntElement, kernel::into_contiguous,
    tensor::CubeTensor,
};
use cubecl::{CubeCount, CubeDim, cube, frontend::FloatBits, prelude::*};
use half::f16 as Half;

use super::{Q4_K_BLOCK_BYTES, Q4_K_BLOCK_VALUES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES};
use crate::gguf::GgmlType;

pub trait QuantizedMatmulBackend: burn::tensor::backend::Backend {
    type PackedWeight: Clone;

    fn packed_weight(data: Vec<u8>, device: &Self::Device) -> Self::PackedWeight;

    fn packed_matvec(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        input: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[derive(Clone)]
pub struct PackedQuantizedWeight<B: QuantizedMatmulBackend> {
    primitive: B::PackedWeight,
    kind: GgmlType,
    rows: usize,
    cols: usize,
}

impl<B: QuantizedMatmulBackend> PackedQuantizedWeight<B> {
    pub fn new(
        data: Vec<u8>,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let (block_values, block_bytes) = match kind {
            GgmlType::Q4K => (Q4_K_BLOCK_VALUES, Q4_K_BLOCK_BYTES),
            GgmlType::Q8_0 => (Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES),
            _ => anyhow::bail!("unsupported packed CubeCL matrix type: {kind:?}"),
        };
        ensure!(
            cols.is_multiple_of(block_values),
            "matrix width must be divisible by {block_values} for {kind:?}"
        );
        ensure!(
            data.len() == rows * cols / block_values * block_bytes,
            "quantized matrix byte size mismatch"
        );

        Ok(Self {
            primitive: B::packed_weight(data, device),
            kind,
            rows,
            cols,
        })
    }

    pub fn matvec(&self, input: BurnTensor<B, 1>) -> BurnTensor<B, 1> {
        assert_eq!(input.dims()[0], self.cols, "matvec input width mismatch");
        let output = B::packed_matvec(
            &self.primitive,
            self.kind,
            self.rows,
            self.cols,
            input.into_primitive().tensor(),
        );
        BurnTensor::from_primitive(TensorPrimitive::Float(output))
    }
}

impl<R: CubeRuntime, F: FloatElement, I: IntElement, BT: BoolElement> QuantizedMatmulBackend
    for CubeBackend<R, F, I, BT>
{
    type PackedWeight = CubeTensor<R>;

    fn packed_weight(data: Vec<u8>, device: &Self::Device) -> Self::PackedWeight {
        let len = data.len();
        Self::int_from_data(TensorData::new(data, [len]), device)
    }

    fn packed_matvec(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        input: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        input.assert_is_on_same_device(weight);
        let input = into_contiguous(input);
        let output_handle = input.client.empty(rows * size_of::<F>());
        let output = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([rows]),
            output_handle,
            F::dtype(),
        );
        let cube_dim = CubeDim::new_1d(64);
        let cube_count = CubeCount::Static(rows.div_ceil(cube_dim.x as usize) as u32, 1, 1);

        match kind {
            GgmlType::Q4K => q4_k_matvec_kernel::launch::<F, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                cols,
            ),
            GgmlType::Q8_0 => q8_0_matvec_kernel::launch::<F, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                cols,
            ),
            _ => unreachable!("packed matrix type was validated during construction"),
        }
        output
    }
}

#[cube(launch)]
fn q4_k_matvec_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] cols: usize,
) {
    let row = ABSOLUTE_POS as usize;
    if row >= output.shape(0) {
        terminate!();
    }

    let row_offset = row * cols / Q4_K_BLOCK_VALUES * Q4_K_BLOCK_BYTES;
    let mut sum = 0.0f32;
    for col in 0..cols {
        let block = col / Q4_K_BLOCK_VALUES;
        let within = col % Q4_K_BLOCK_VALUES;
        let group = within / 64;
        let high = within % 64 >= 32;
        let scale_index = if high { group * 2 + 1 } else { group * 2 };
        let block_offset = row_offset + block * Q4_K_BLOCK_BYTES;
        let scales_offset = block_offset + 4;

        let delta_bits =
            u16::cast_from(weight[block_offset]) | (u16::cast_from(weight[block_offset + 1]) << 8);
        let min_bits = u16::cast_from(weight[block_offset + 2])
            | (u16::cast_from(weight[block_offset + 3]) << 8);
        let delta = f32::cast_from(Half::from_bits(delta_bits));
        let delta_min = f32::cast_from(Half::from_bits(min_bits));

        let scale = if scale_index < 4 {
            weight[scales_offset + scale_index] & 0x3f
        } else {
            (weight[scales_offset + scale_index + 4] & 0x0f)
                | ((weight[scales_offset + scale_index - 4] >> 6) << 4)
        };
        let min = if scale_index < 4 {
            weight[scales_offset + scale_index + 4] & 0x3f
        } else {
            (weight[scales_offset + scale_index + 4] >> 4)
                | ((weight[scales_offset + scale_index] >> 6) << 4)
        };

        let packed = weight[block_offset + 16 + group * 32 + within % 32];
        let quant = if high { packed >> 4 } else { packed & 0x0f };
        let value =
            delta * f32::cast_from(scale) * f32::cast_from(quant) - delta_min * f32::cast_from(min);
        sum += value * f32::cast_from(input[col]);
    }
    output[row] = F::cast_from(sum);
}

#[cube(launch)]
fn q8_0_matvec_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] cols: usize,
) {
    let row = ABSOLUTE_POS as usize;
    if row >= output.shape(0) {
        terminate!();
    }

    let row_offset = row * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut sum = 0.0f32;
    for col in 0..cols {
        let block = col / Q8_0_BLOCK_VALUES;
        let within = col % Q8_0_BLOCK_VALUES;
        let block_offset = row_offset + block * Q8_0_BLOCK_BYTES;
        let delta_bits =
            u16::cast_from(weight[block_offset]) | (u16::cast_from(weight[block_offset + 1]) << 8);
        let delta = f32::cast_from(Half::from_bits(delta_bits));
        let quant = i8::reinterpret(weight[block_offset + 2 + within]);
        sum += delta * f32::cast_from(quant) * f32::cast_from(input[col]);
    }
    output[row] = F::cast_from(sum);
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::tensor::{TensorData, Tolerance};

    use super::*;
    use crate::backend::CpuBackend;

    #[test]
    fn cube_cpu_q8_0_matvec_matches_reference() {
        let mut block = Vec::with_capacity(Q8_0_BLOCK_BYTES);
        block.extend(half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block.extend((0..32).map(|value| (value as i8 - 16) as u8));
        let input = vec![1.0; 32];
        let expected = super::super::matvec(GgmlType::Q8_0, &block, 1, 32, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CpuBackend>::new(block, GgmlType::Q8_0, 1, 32, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(TensorData::new(input, [32]), &device))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1e-5));
    }

    #[test]
    fn cube_cpu_q4_k_matvec_matches_reference() {
        let mut block = vec![0; Q4_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_bits().to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(2);
        block[12..16].fill(0x21);
        for (index, value) in block[16..].iter_mut().enumerate() {
            let low = (index % 16) as u8;
            *value = low | ((15 - low) << 4);
        }
        let data = [block.clone(), block].concat();
        let input = (0..256)
            .map(|index| index as f32 / 256.0)
            .collect::<Vec<_>>();
        let expected = super::super::matvec(GgmlType::Q4K, &data, 2, 256, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CpuBackend>::new(data, GgmlType::Q4K, 2, 256, &device).unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input, [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [2]), Tolerance::absolute(1e-4));
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use burn::tensor::{TensorData, Tolerance};

    use super::*;
    use crate::backend::CudaBackend;

    #[test]
    fn cube_cuda_q4_k_matvec_matches_reference() {
        let mut block = vec![0; Q4_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_bits().to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(2);
        block[12..16].fill(0x21);
        for (index, value) in block[16..].iter_mut().enumerate() {
            let low = (index % 16) as u8;
            *value = low | ((15 - low) << 4);
        }
        let input = vec![1.0; 256];
        let expected = super::super::matvec(GgmlType::Q4K, &block, 1, 256, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CudaBackend>::new(block, GgmlType::Q4K, 1, 256, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input, [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1.0));
    }
}
