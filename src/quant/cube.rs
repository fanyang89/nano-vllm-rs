use anyhow::{ensure, Result};
use burn::tensor::{
    ops::{FloatTensor, IntTensor, IntTensorOps},
    Int, Shape, Tensor as BurnTensor, TensorData, TensorPrimitive,
};
use burn_cubecl::{
    kernel::into_contiguous, tensor::CubeTensor, BoolElement, CubeBackend, CubeRuntime,
    FloatElement, IntElement,
};
use cubecl::{cube, frontend::FloatBits, prelude::*, CubeCount, CubeDim};
use half::f16 as Half;

use super::{
    Q4_K_BLOCK_BYTES, Q4_K_BLOCK_VALUES, Q5_K_BLOCK_BYTES, Q5_K_BLOCK_VALUES, Q6_K_BLOCK_BYTES,
    Q6_K_BLOCK_VALUES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES,
};
use crate::gguf::GgmlType;

const Q8_0_BATCH_ROWS_PER_CUBE: usize = 4;
const Q8_0_BATCH_TOKENS_PER_CUBE: usize = 4;
const Q8_0_DECODE_WARPS_PER_CUBE: usize = 4;
const Q8_0_SHARED_COLS: usize = 128;
const Q8_0_SHARED_TOKENS_PER_CUBE: usize = 8;

pub trait QuantizedMatmulBackend: burn::tensor::backend::Backend {
    type PackedWeight: Clone;

    fn packed_weight(data: Vec<u8>, device: &Self::Device) -> Self::PackedWeight;

    fn packed_matmul(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        output_shape: Shape,
        input: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn packed_expert_matmul(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        experts: usize,
        rows: usize,
        cols: usize,
        expert_indices: IntTensor<Self>,
        input: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn packed_embedding(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        indices: IntTensor<Self>,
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
            GgmlType::Q5K => (Q5_K_BLOCK_VALUES, Q5_K_BLOCK_BYTES),
            GgmlType::Q8_0 => (Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES),
            GgmlType::Q6K => (Q6_K_BLOCK_VALUES, Q6_K_BLOCK_BYTES),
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
        let output = B::packed_matmul(
            &self.primitive,
            self.kind,
            self.rows,
            self.cols,
            Shape::new([self.rows]),
            input.into_primitive().tensor(),
        );
        BurnTensor::from_primitive(TensorPrimitive::Float(output))
    }

    pub fn matmul(&self, input: BurnTensor<B, 2>) -> BurnTensor<B, 2> {
        let [tokens, cols] = input.dims();
        assert_eq!(cols, self.cols, "matrix input width mismatch");
        let output = B::packed_matmul(
            &self.primitive,
            self.kind,
            self.rows,
            self.cols,
            Shape::new([tokens, self.rows]),
            input.into_primitive().tensor(),
        );
        BurnTensor::from_primitive(TensorPrimitive::Float(output))
    }

    pub fn embedding(&self, indices: BurnTensor<B, 1, Int>) -> BurnTensor<B, 2> {
        let output = B::packed_embedding(
            &self.primitive,
            self.kind,
            self.rows,
            self.cols,
            indices.into_primitive(),
        );
        BurnTensor::from_primitive(TensorPrimitive::Float(output))
    }
}

#[derive(Clone)]
pub struct PackedQuantizedExperts<B: QuantizedMatmulBackend> {
    primitive: B::PackedWeight,
    kind: GgmlType,
    experts: usize,
    rows: usize,
    cols: usize,
}

impl<B: QuantizedMatmulBackend> PackedQuantizedExperts<B> {
    pub fn new(
        data: Vec<u8>,
        kind: GgmlType,
        experts: usize,
        rows: usize,
        cols: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let matrix = PackedQuantizedWeight::<B>::new(data, kind, experts * rows, cols, device)?;
        Ok(Self {
            primitive: matrix.primitive,
            kind,
            experts,
            rows,
            cols,
        })
    }

    pub fn matmul(
        &self,
        input: BurnTensor<B, 2>,
        expert_indices: BurnTensor<B, 1, Int>,
    ) -> BurnTensor<B, 2> {
        let [routes, cols] = input.dims();
        assert_eq!(cols, self.cols, "expert input width mismatch");
        assert_eq!(
            expert_indices.dims()[0],
            routes,
            "expert index count mismatch"
        );
        let output = B::packed_expert_matmul(
            &self.primitive,
            self.kind,
            self.experts,
            self.rows,
            self.cols,
            expert_indices.into_primitive(),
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

    fn packed_matmul(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        output_shape: Shape,
        input: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        input.assert_is_on_same_device(weight);
        let input = into_contiguous(input);
        let output_elements = output_shape.num_elements();
        let output_handle = input.client.empty(output_elements * size_of::<F>());
        let output = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            output_shape,
            output_handle,
            F::dtype(),
        );
        let cube_dim = CubeDim::new_1d(64);
        let cube_count =
            CubeCount::Static(output_elements.div_ceil(cube_dim.x as usize) as u32, 1, 1);

        match kind {
            GgmlType::Q4K => q4_k_matvec_kernel::launch::<F, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            GgmlType::Q5K => q5_k_matvec_kernel::launch::<F, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            GgmlType::Q8_0 => {
                if R::name(&input.client) == "cpu" {
                    q8_0_matvec_kernel::launch::<F, R>(
                        &input.client,
                        cube_count,
                        cube_dim,
                        weight.clone().into_tensor_arg(),
                        input.clone().into_tensor_arg(),
                        output.clone().into_tensor_arg(),
                        rows,
                        cols,
                    )
                } else {
                    let tokens = output_elements / rows;
                    if tokens == 1 {
                        let cube_dim = CubeDim::new_1d(
                            (Q8_0_BLOCK_VALUES * Q8_0_DECODE_WARPS_PER_CUBE) as u32,
                        );
                        let cube_count = CubeCount::Static(
                            output_elements.div_ceil(Q8_0_DECODE_WARPS_PER_CUBE) as u32,
                            1,
                            1,
                        );
                        q8_0_matvec_plane_kernel::launch::<F, R>(
                            &input.client,
                            cube_count,
                            cube_dim,
                            weight.clone().into_tensor_arg(),
                            input.clone().into_tensor_arg(),
                            output.clone().into_tensor_arg(),
                            rows,
                            cols,
                        )
                    } else if tokens <= Q8_0_BATCH_TOKENS_PER_CUBE {
                        let cube_dim = CubeDim::new_2d(
                            Q8_0_BLOCK_VALUES as u32,
                            Q8_0_BATCH_ROWS_PER_CUBE as u32,
                        );
                        let cube_count = CubeCount::Static(
                            rows.div_ceil(Q8_0_BATCH_ROWS_PER_CUBE) as u32,
                            tokens.div_ceil(Q8_0_BATCH_TOKENS_PER_CUBE) as u32,
                            1,
                        );
                        q8_0_matmul_tiled_kernel::launch::<F, R>(
                            &input.client,
                            cube_count,
                            cube_dim,
                            weight.clone().into_tensor_arg(),
                            input.clone().into_tensor_arg(),
                            output.clone().into_tensor_arg(),
                            rows,
                            cols,
                            tokens,
                        )
                    } else {
                        let cube_dim = CubeDim::new_2d(
                            Q8_0_BLOCK_VALUES as u32,
                            Q8_0_SHARED_TOKENS_PER_CUBE as u32,
                        );
                        let cube_count = CubeCount::Static(
                            rows.div_ceil(Q8_0_BATCH_ROWS_PER_CUBE) as u32,
                            tokens.div_ceil(Q8_0_SHARED_TOKENS_PER_CUBE) as u32,
                            1,
                        );
                        q8_0_matmul_shared_kernel::launch::<F, R>(
                            &input.client,
                            cube_count,
                            cube_dim,
                            weight.clone().into_tensor_arg(),
                            input.clone().into_tensor_arg(),
                            output.clone().into_tensor_arg(),
                            rows,
                            cols,
                            tokens,
                        )
                    }
                }
            }
            GgmlType::Q6K => q6_k_matvec_kernel::launch::<F, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            _ => unreachable!("packed matrix type was validated during construction"),
        }
        output
    }

    fn packed_expert_matmul(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        experts: usize,
        rows: usize,
        cols: usize,
        expert_indices: IntTensor<Self>,
        input: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        input.assert_is_on_same_device(weight);
        input.assert_is_on_same_device(&expert_indices);
        let input = into_contiguous(input);
        let expert_indices = into_contiguous(expert_indices);
        let routes = input.meta.shape()[0];
        let output_elements = routes * rows;
        let output_handle = input.client.empty(output_elements * size_of::<F>());
        let output = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([routes, rows]),
            output_handle,
            F::dtype(),
        );
        let cube_dim = CubeDim::new_1d(64);
        let cube_count =
            CubeCount::Static(output_elements.div_ceil(cube_dim.x as usize) as u32, 1, 1);

        match kind {
            GgmlType::Q4K => q4_k_expert_matmul_kernel::launch::<F, I, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                expert_indices.into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                experts,
                rows,
                cols,
            ),
            GgmlType::Q5K => q5_k_expert_matmul_kernel::launch::<F, I, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                expert_indices.into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                experts,
                rows,
                cols,
            ),
            GgmlType::Q8_0 => q8_0_expert_matmul_kernel::launch::<F, I, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                expert_indices.into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                experts,
                rows,
                cols,
            ),
            GgmlType::Q6K => q6_k_expert_matmul_kernel::launch::<F, I, R>(
                &input.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                expert_indices.into_tensor_arg(),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                experts,
                rows,
                cols,
            ),
            _ => unreachable!("packed expert type was validated during construction"),
        }
        output
    }

    fn packed_embedding(
        weight: &Self::PackedWeight,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        weight.assert_is_on_same_device(&indices);
        let indices = into_contiguous(indices);
        let tokens = indices.meta.shape()[0];
        let output_elements = tokens * cols;
        let output_handle = indices.client.empty(output_elements * size_of::<F>());
        let output = CubeTensor::new_contiguous(
            indices.client.clone(),
            indices.device.clone(),
            Shape::new([tokens, cols]),
            output_handle,
            F::dtype(),
        );
        let cube_dim = CubeDim::new_1d(64);
        let cube_count =
            CubeCount::Static(output_elements.div_ceil(cube_dim.x as usize) as u32, 1, 1);

        match kind {
            GgmlType::Q4K => q4_k_embedding_kernel::launch::<F, I, R>(
                &indices.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                indices.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            GgmlType::Q5K => q5_k_embedding_kernel::launch::<F, I, R>(
                &indices.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                indices.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            GgmlType::Q6K => q6_k_embedding_kernel::launch::<F, I, R>(
                &indices.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                indices.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            GgmlType::Q8_0 => q8_0_embedding_kernel::launch::<F, I, R>(
                &indices.client,
                cube_count,
                cube_dim,
                weight.clone().into_tensor_arg(),
                indices.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                cols,
            ),
            _ => unreachable!("packed embedding type was validated during construction"),
        }
        output
    }
}

#[cube(launch)]
fn q4_k_matvec_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }

    let row = output_index % rows;
    let input_offset = output_index / rows * cols;
    let row_offset = row * cols / Q4_K_BLOCK_VALUES * Q4_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q4_k_dot(weight, input, row_offset, input_offset, cols));
}

#[cube]
fn q4_k_dot<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    row_offset: usize,
    input_offset: usize,
    #[comptime] cols: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for col in 0..cols {
        sum += q4_k_value(weight, row_offset, col) * f32::cast_from(input[input_offset + col]);
    }
    sum
}

#[cube]
fn q4_k_value(weight: &Tensor<u8>, row_offset: usize, col: usize) -> f32 {
    let block = col / Q4_K_BLOCK_VALUES;
    let within = col % Q4_K_BLOCK_VALUES;
    let group = within / 64;
    let high = within % 64 >= 32;
    let scale_index = if high { group * 2 + 1 } else { group * 2 };
    let block_offset = row_offset + block * Q4_K_BLOCK_BYTES;
    let scales_offset = block_offset + 4;
    let delta_bits =
        u16::cast_from(weight[block_offset]) | (u16::cast_from(weight[block_offset + 1]) << 8);
    let min_bits =
        u16::cast_from(weight[block_offset + 2]) | (u16::cast_from(weight[block_offset + 3]) << 8);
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
    delta * f32::cast_from(scale) * f32::cast_from(quant) - delta_min * f32::cast_from(min)
}

#[cube(launch)]
fn q5_k_matvec_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let row = output_index % rows;
    let input_offset = output_index / rows * cols;
    let row_offset = row * cols / Q5_K_BLOCK_VALUES * Q5_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q5_k_dot(weight, input, row_offset, input_offset, cols));
}

#[cube]
fn q5_k_dot<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    row_offset: usize,
    input_offset: usize,
    #[comptime] cols: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for col in 0..cols {
        sum += q5_k_value(weight, row_offset, col) * f32::cast_from(input[input_offset + col]);
    }
    sum
}

#[cube]
fn q5_k_value(weight: &Tensor<u8>, row_offset: usize, col: usize) -> f32 {
    let block = col / Q5_K_BLOCK_VALUES;
    let within = col % Q5_K_BLOCK_VALUES;
    let group = within / 64;
    let high_half = within % 64 >= 32;
    let scale_index = if high_half { group * 2 + 1 } else { group * 2 };
    let block_offset = row_offset + block * Q5_K_BLOCK_BYTES;
    let scales_offset = block_offset + 4;
    let delta_bits =
        u16::cast_from(weight[block_offset]) | (u16::cast_from(weight[block_offset + 1]) << 8);
    let min_bits =
        u16::cast_from(weight[block_offset + 2]) | (u16::cast_from(weight[block_offset + 3]) << 8);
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
    let packed = weight[block_offset + 48 + group * 32 + within % 32];
    let low = if high_half {
        packed >> 4
    } else {
        packed & 0x0f
    };
    let high_bits = weight[block_offset + 16 + within % 32];
    let high = ((high_bits >> u8::cast_from(scale_index)) & 1) << 4;
    let quant = low | high;
    delta * f32::cast_from(scale) * f32::cast_from(quant) - delta_min * f32::cast_from(min)
}

#[cube(launch)]
fn q8_0_matvec_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }

    let row = output_index % rows;
    let input_offset = output_index / rows * cols;
    let row_offset = row * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    output[output_index] = F::cast_from(q8_0_dot(weight, input, row_offset, input_offset, cols));
}

#[cube(launch)]
fn q8_0_matvec_plane_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let warp = UNIT_POS_X as usize / Q8_0_BLOCK_VALUES;
    let lane = UNIT_POS_X as usize % Q8_0_BLOCK_VALUES;
    let output_index = CUBE_POS_X as usize * Q8_0_DECODE_WARPS_PER_CUBE + warp;
    if output_index >= output.len() {
        terminate!();
    }

    let row = output_index % rows;
    let input_offset = output_index / rows * cols;
    let row_offset = row * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut sum = 0.0f32;
    let mut col = lane;
    while col < cols {
        sum += q8_0_value(weight, row_offset, col) * f32::cast_from(input[input_offset + col]);
        col += Q8_0_BLOCK_VALUES;
    }
    let sum = plane_sum(sum);
    if lane == 0 {
        output[output_index] = F::cast_from(sum);
    }
}

#[cube(launch)]
fn q8_0_matmul_tiled_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] tokens: usize,
) {
    let row = CUBE_POS_X as usize * Q8_0_BATCH_ROWS_PER_CUBE + UNIT_POS_Y as usize;
    if row >= rows {
        terminate!();
    }
    let token = CUBE_POS_Y as usize * Q8_0_BATCH_TOKENS_PER_CUBE;
    let row_offset = row * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut col = UNIT_POS_X as usize;
    while col < cols {
        let value = q8_0_value(weight, row_offset, col);
        sum0 += value * f32::cast_from(input[token * cols + col]);
        if token + 1 < tokens {
            sum1 += value * f32::cast_from(input[(token + 1) * cols + col]);
        }
        if token + 2 < tokens {
            sum2 += value * f32::cast_from(input[(token + 2) * cols + col]);
        }
        if token + 3 < tokens {
            sum3 += value * f32::cast_from(input[(token + 3) * cols + col]);
        }
        col += Q8_0_BLOCK_VALUES;
    }
    sum0 = plane_sum(sum0);
    sum1 = plane_sum(sum1);
    sum2 = plane_sum(sum2);
    sum3 = plane_sum(sum3);
    if UNIT_POS_X == 0 {
        output[token * rows + row] = F::cast_from(sum0);
        if token + 1 < tokens {
            output[(token + 1) * rows + row] = F::cast_from(sum1);
        }
        if token + 2 < tokens {
            output[(token + 2) * rows + row] = F::cast_from(sum2);
        }
        if token + 3 < tokens {
            output[(token + 3) * rows + row] = F::cast_from(sum3);
        }
    }
}

#[cube(launch)]
fn q8_0_matmul_shared_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] tokens: usize,
) {
    let row = CUBE_POS_X as usize * Q8_0_BATCH_ROWS_PER_CUBE;
    let token = CUBE_POS_Y as usize * Q8_0_SHARED_TOKENS_PER_CUBE + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let unit = UNIT_POS_Y as usize * Q8_0_BLOCK_VALUES + lane;
    let mut shared = SharedMemory::<f32>::new(Q8_0_BATCH_ROWS_PER_CUBE * Q8_0_SHARED_COLS);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    for col_tile in 0..cols.div_ceil(Q8_0_SHARED_COLS) {
        for load in 0..2 {
            let shared_index = unit + load * Q8_0_BLOCK_VALUES * Q8_0_SHARED_TOKENS_PER_CUBE;
            let row_offset = shared_index / Q8_0_SHARED_COLS;
            let col_offset = shared_index % Q8_0_SHARED_COLS;
            let weight_row = row + row_offset;
            let col = col_tile * Q8_0_SHARED_COLS + col_offset;
            shared[shared_index] = 0.0f32;
            if weight_row < rows && col < cols {
                let weight_offset = weight_row * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
                shared[shared_index] = q8_0_value(weight, weight_offset, col);
            }
        }
        sync_cube();

        if token < tokens {
            for col_group in 0..Q8_0_SHARED_COLS / Q8_0_BLOCK_VALUES {
                let col_offset = col_group * Q8_0_BLOCK_VALUES + lane;
                let col = col_tile * Q8_0_SHARED_COLS + col_offset;
                if col < cols {
                    let input_value = f32::cast_from(input[token * cols + col]);
                    sum0 += shared[col_offset] * input_value;
                    sum1 += shared[Q8_0_SHARED_COLS + col_offset] * input_value;
                    sum2 += shared[2 * Q8_0_SHARED_COLS + col_offset] * input_value;
                    sum3 += shared[3 * Q8_0_SHARED_COLS + col_offset] * input_value;
                }
            }
        }
        sync_cube();
    }

    sum0 = plane_sum(sum0);
    sum1 = plane_sum(sum1);
    sum2 = plane_sum(sum2);
    sum3 = plane_sum(sum3);
    if UNIT_POS_X == 0 && token < tokens {
        if row < rows {
            output[token * rows + row] = F::cast_from(sum0);
        }
        if row + 1 < rows {
            output[token * rows + row + 1] = F::cast_from(sum1);
        }
        if row + 2 < rows {
            output[token * rows + row + 2] = F::cast_from(sum2);
        }
        if row + 3 < rows {
            output[token * rows + row + 3] = F::cast_from(sum3);
        }
    }
}

#[cube]
fn q8_0_dot<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    row_offset: usize,
    input_offset: usize,
    #[comptime] cols: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for col in 0..cols {
        sum += q8_0_value(weight, row_offset, col) * f32::cast_from(input[input_offset + col]);
    }
    sum
}

#[cube]
fn q8_0_value(weight: &Tensor<u8>, row_offset: usize, col: usize) -> f32 {
    let block = col / Q8_0_BLOCK_VALUES;
    let within = col % Q8_0_BLOCK_VALUES;
    let block_offset = row_offset + block * Q8_0_BLOCK_BYTES;
    let delta_bits =
        u16::cast_from(weight[block_offset]) | (u16::cast_from(weight[block_offset + 1]) << 8);
    let delta = f32::cast_from(Half::from_bits(delta_bits));
    let quant = i8::reinterpret(weight[block_offset + 2 + within]);
    delta * f32::cast_from(quant)
}

#[cube(launch)]
fn q6_k_matvec_kernel<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let row = output_index % rows;
    let input_offset = output_index / rows * cols;
    let row_offset = row * cols / Q6_K_BLOCK_VALUES * Q6_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q6_k_dot(weight, input, row_offset, input_offset, cols));
}

#[cube]
fn q6_k_dot<F: Float>(
    weight: &Tensor<u8>,
    input: &Tensor<F>,
    row_offset: usize,
    input_offset: usize,
    #[comptime] cols: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for col in 0..cols {
        sum += q6_k_value(weight, row_offset, col) * f32::cast_from(input[input_offset + col]);
    }
    sum
}

#[cube]
fn q6_k_value(weight: &Tensor<u8>, row_offset: usize, col: usize) -> f32 {
    let block = col / Q6_K_BLOCK_VALUES;
    let within = col % Q6_K_BLOCK_VALUES;
    let half_block = within / 128;
    let quarter = within % 128 / 32;
    let index = within % 32;
    let block_offset = row_offset + block * Q6_K_BLOCK_BYTES;
    let ql_index = block_offset + half_block * 64 + index + (quarter % 2) * 32;
    let low = if quarter < 2 {
        weight[ql_index] & 0x0f
    } else {
        weight[ql_index] >> 4
    };
    let qh = weight[block_offset + 128 + half_block * 32 + index];
    let high = (qh >> u8::cast_from(quarter * 2)) & 0x03;
    let quant = i32::cast_from(low | (high << 4)) - 32;
    let scale =
        i8::reinterpret(weight[block_offset + 192 + half_block * 8 + quarter * 2 + index / 16]);
    let delta_bits = u16::cast_from(weight[block_offset + 208])
        | (u16::cast_from(weight[block_offset + 209]) << 8);
    let delta = f32::cast_from(Half::from_bits(delta_bits));
    delta * f32::cast_from(scale) * f32::cast_from(quant)
}

#[cube(launch)]
fn q4_k_embedding_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    indices: &Tensor<I>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let row = usize::cast_from(indices[output_index / cols]);
    if row >= rows {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row_offset = row * cols / Q4_K_BLOCK_VALUES * Q4_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q4_k_value(weight, row_offset, output_index % cols));
}

#[cube(launch)]
fn q5_k_embedding_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    indices: &Tensor<I>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let row = usize::cast_from(indices[output_index / cols]);
    if row >= rows {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row_offset = row * cols / Q5_K_BLOCK_VALUES * Q5_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q5_k_value(weight, row_offset, output_index % cols));
}

#[cube(launch)]
fn q6_k_embedding_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    indices: &Tensor<I>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let row = usize::cast_from(indices[output_index / cols]);
    if row >= rows {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row_offset = row * cols / Q6_K_BLOCK_VALUES * Q6_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q6_k_value(weight, row_offset, output_index % cols));
}

#[cube(launch)]
fn q8_0_embedding_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    indices: &Tensor<I>,
    output: &mut Tensor<F>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let row = usize::cast_from(indices[output_index / cols]);
    if row >= rows {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row_offset = row * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    output[output_index] = F::cast_from(q8_0_value(weight, row_offset, output_index % cols));
}

#[cube(launch)]
fn q4_k_expert_matmul_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    expert_indices: &Tensor<I>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] experts: usize,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let route = output_index / rows;
    let expert = usize::cast_from(expert_indices[route]);
    if expert >= experts {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row = output_index % rows;
    let row_offset = (expert * rows + row) * cols / Q4_K_BLOCK_VALUES * Q4_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q4_k_dot(weight, input, row_offset, route * cols, cols));
}

#[cube(launch)]
fn q5_k_expert_matmul_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    expert_indices: &Tensor<I>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] experts: usize,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let route = output_index / rows;
    let expert = usize::cast_from(expert_indices[route]);
    if expert >= experts {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row = output_index % rows;
    let row_offset = (expert * rows + row) * cols / Q5_K_BLOCK_VALUES * Q5_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q5_k_dot(weight, input, row_offset, route * cols, cols));
}

#[cube(launch)]
fn q8_0_expert_matmul_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    expert_indices: &Tensor<I>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] experts: usize,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let route = output_index / rows;
    let expert = usize::cast_from(expert_indices[route]);
    if expert >= experts {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row = output_index % rows;
    let row_offset = (expert * rows + row) * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES;
    output[output_index] = F::cast_from(q8_0_dot(weight, input, row_offset, route * cols, cols));
}

#[cube(launch)]
fn q6_k_expert_matmul_kernel<F: Float, I: cubecl::frontend::Int>(
    weight: &Tensor<u8>,
    expert_indices: &Tensor<I>,
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    #[comptime] experts: usize,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let route = output_index / rows;
    let expert = usize::cast_from(expert_indices[route]);
    if expert >= experts {
        output[output_index] = F::new(0.0_f32);
        terminate!();
    }
    let row = output_index % rows;
    let row_offset = (expert * rows + row) * cols / Q6_K_BLOCK_VALUES * Q6_K_BLOCK_BYTES;
    output[output_index] = F::cast_from(q6_k_dot(weight, input, row_offset, route * cols, cols));
}

#[cfg(test)]
fn q5_k_test_block() -> Vec<u8> {
    let mut block = vec![0; Q5_K_BLOCK_BYTES];
    block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    block[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_bits().to_le_bytes());
    block[4..8].fill(1);
    block[8..12].fill(2);
    block[12..16].fill(0x21);
    for (index, value) in block[16..48].iter_mut().enumerate() {
        *value = index as u8;
    }
    for (index, value) in block[48..].iter_mut().enumerate() {
        let low = (index % 16) as u8;
        *value = low | ((15 - low) << 4);
    }
    block
}

#[cfg(test)]
fn embedding_test_data(kind: GgmlType) -> (Vec<u8>, Vec<f32>, usize) {
    let (first, delta_offset, cols) = match kind {
        GgmlType::Q4K => {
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
            (block, 0, Q4_K_BLOCK_VALUES)
        }
        GgmlType::Q5K => (q5_k_test_block(), 0, Q5_K_BLOCK_VALUES),
        GgmlType::Q6K => {
            let mut block = vec![0; Q6_K_BLOCK_BYTES];
            block[192..208].fill(1);
            block[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
            (block, 208, Q6_K_BLOCK_VALUES)
        }
        GgmlType::Q8_0 => {
            let mut block = Vec::with_capacity(Q8_0_BLOCK_BYTES);
            block.extend(half::f16::from_f32(0.5).to_bits().to_le_bytes());
            block.extend((0..32).map(|value| (value as i8 - 16) as u8));
            (block, 0, Q8_0_BLOCK_VALUES)
        }
        _ => unreachable!(),
    };
    let mut second = first.clone();
    second[delta_offset..delta_offset + 2]
        .copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    let mut expected = super::dequantize(kind, &second, cols).unwrap();
    expected.extend(super::dequantize(kind, &first, cols).unwrap());
    ([first, second].concat(), expected, cols)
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
    fn cube_cpu_q8_0_batched_matmul_matches_reference() {
        let mut block = Vec::with_capacity(Q8_0_BLOCK_BYTES);
        block.extend(half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block.extend((0..32).map(|value| (value as i8 - 16) as u8));
        let mut input = vec![1.0; 32];
        input.extend(vec![2.0; 32]);
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CpuBackend>::new(block, GgmlType::Q8_0, 1, 32, &device)
                .unwrap();
        let actual = weight
            .matmul(BurnTensor::from_data(
                TensorData::new(input, [2, 32]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(
            &TensorData::new(vec![-8.0, -16.0], [2, 1]),
            Tolerance::absolute(1e-5),
        );
    }

    #[test]
    fn cube_cpu_q8_0_expert_matmul_dispatches_routes() {
        let mut first = Vec::with_capacity(Q8_0_BLOCK_BYTES);
        first.extend(half::f16::from_f32(0.5).to_bits().to_le_bytes());
        first.extend((0..32).map(|value| (value as i8 - 16) as u8));
        let mut second = Vec::with_capacity(Q8_0_BLOCK_BYTES);
        second.extend(half::f16::from_f32(1.0).to_bits().to_le_bytes());
        second.extend(vec![1u8; 32]);
        let data = [first, second].concat();
        let mut input = vec![1.0; 32];
        input.extend(vec![2.0; 32]);
        let device = Default::default();
        let experts =
            PackedQuantizedExperts::<CpuBackend>::new(data, GgmlType::Q8_0, 2, 1, 32, &device)
                .unwrap();
        let actual = experts
            .matmul(
                BurnTensor::from_data(TensorData::new(input, [2, 32]), &device),
                BurnTensor::from_data(TensorData::new(vec![1i32, 0], [2]), &device),
            )
            .into_data();

        actual.assert_approx_eq::<f32>(
            &TensorData::new(vec![32.0, -16.0], [2, 1]),
            Tolerance::absolute(1e-5),
        );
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
        let expected_expert = expected[0];
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CpuBackend>::new(data.clone(), GgmlType::Q4K, 2, 256, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input.clone(), [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [2]), Tolerance::absolute(1e-4));

        let experts =
            PackedQuantizedExperts::<CpuBackend>::new(data, GgmlType::Q4K, 2, 1, 256, &device)
                .unwrap();
        let actual = experts
            .matmul(
                BurnTensor::from_data(TensorData::new(input, [1, 256]), &device),
                BurnTensor::from_data(TensorData::new(vec![1i32], [1]), &device),
            )
            .into_data();
        actual.assert_approx_eq::<f32>(
            &TensorData::new(vec![expected_expert], [1, 1]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn cube_cpu_q5_k_matvec_matches_reference() {
        let block = q5_k_test_block();
        let input = vec![1.0; 256];
        let expected = super::super::matvec(GgmlType::Q5K, &block, 1, 256, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CpuBackend>::new(block, GgmlType::Q5K, 1, 256, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input, [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1e-4));
    }

    #[test]
    fn cube_cpu_q6_k_matvec_matches_reference() {
        let mut block = vec![0; Q6_K_BLOCK_BYTES];
        block[192..208].fill(1);
        block[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        let input = vec![1.0; 256];
        let expected = super::super::matvec(GgmlType::Q6K, &block, 1, 256, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CpuBackend>::new(block, GgmlType::Q6K, 1, 256, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input, [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1e-4));
    }

    #[test]
    fn cube_cpu_packed_embeddings_match_reference() {
        let device = Default::default();
        for kind in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let (data, expected, cols) = embedding_test_data(kind);
            let weight =
                PackedQuantizedWeight::<CpuBackend>::new(data, kind, 2, cols, &device).unwrap();
            let actual = weight
                .embedding(BurnTensor::from_data(
                    TensorData::new(vec![1i32, 0], [2]),
                    &device,
                ))
                .into_data();

            actual.assert_approx_eq::<f32>(
                &TensorData::new(expected, [2, cols]),
                Tolerance::absolute(1e-4),
            );
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use burn::tensor::{TensorData, Tolerance};

    use super::*;
    use crate::backend::CudaBackend;

    #[test]
    fn cube_cuda_q8_0_matmul_matches_reference() {
        assert_q8_0_matmul_matches_reference(9, 2);
    }

    #[test]
    fn cube_cuda_q8_0_matvec_matches_reference() {
        assert_q8_0_matmul_matches_reference(1, 6);
    }

    fn assert_q8_0_matmul_matches_reference(tokens: usize, rows: usize) {
        let cols = 64;
        let mut data = vec![0; rows * cols / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES];
        for (block_index, block) in data.chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
            let scale = half::f16::from_f32(0.125 * (block_index + 1) as f32);
            block[..2].copy_from_slice(&scale.to_bits().to_le_bytes());
            for (index, quant) in block[2..].iter_mut().enumerate() {
                *quant = (index as i8 - 16) as u8;
            }
        }
        let input: Vec<f32> = (0..tokens * cols)
            .map(|index| index as i32 % 13 - 6)
            .map(|value| value as f32 * 0.25)
            .collect();
        let expected = input
            .chunks_exact(cols)
            .flat_map(|row| super::super::matvec(GgmlType::Q8_0, &data, rows, cols, row).unwrap())
            .collect::<Vec<_>>();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CudaBackend>::new(data, GgmlType::Q8_0, rows, cols, &device)
                .unwrap();
        let actual = weight
            .matmul(BurnTensor::from_data(
                TensorData::new(input, [tokens, cols]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(
            &TensorData::new(expected, [tokens, rows]),
            Tolerance::absolute(1.0),
        );
    }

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
        let expected_value = expected[0];
        let device = Default::default();
        let weight = PackedQuantizedWeight::<CudaBackend>::new(
            block.clone(),
            GgmlType::Q4K,
            1,
            256,
            &device,
        )
        .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input.clone(), [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1.0));

        let experts =
            PackedQuantizedExperts::<CudaBackend>::new(block, GgmlType::Q4K, 1, 1, 256, &device)
                .unwrap();
        let actual = experts
            .matmul(
                BurnTensor::from_data(TensorData::new(input, [1, 256]), &device),
                BurnTensor::from_data(TensorData::new(vec![0i32], [1]), &device),
            )
            .into_data();
        actual.assert_approx_eq::<f32>(
            &TensorData::new(vec![expected_value], [1, 1]),
            Tolerance::absolute(1.0),
        );
    }

    #[test]
    fn cube_cuda_q5_k_matvec_matches_reference() {
        let block = q5_k_test_block();
        let input = vec![1.0; 256];
        let expected = super::super::matvec(GgmlType::Q5K, &block, 1, 256, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CudaBackend>::new(block, GgmlType::Q5K, 1, 256, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input, [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1.0));
    }

    #[test]
    fn cube_cuda_q6_k_matvec_matches_reference() {
        let mut block = vec![0; Q6_K_BLOCK_BYTES];
        block[192..208].fill(1);
        block[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        let input = vec![1.0; 256];
        let expected = super::super::matvec(GgmlType::Q6K, &block, 1, 256, &input).unwrap();
        let device = Default::default();
        let weight =
            PackedQuantizedWeight::<CudaBackend>::new(block, GgmlType::Q6K, 1, 256, &device)
                .unwrap();
        let actual = weight
            .matvec(BurnTensor::from_data(
                TensorData::new(input, [256]),
                &device,
            ))
            .into_data();

        actual.assert_approx_eq::<f32>(&TensorData::new(expected, [1]), Tolerance::absolute(1.0));
    }

    #[test]
    fn cube_cuda_packed_embeddings_match_reference() {
        let device = Default::default();
        for kind in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let (data, expected, cols) = embedding_test_data(kind);
            let weight =
                PackedQuantizedWeight::<CudaBackend>::new(data, kind, 2, cols, &device).unwrap();
            let actual = weight
                .embedding(BurnTensor::from_data(
                    TensorData::new(vec![1i32, 0], [2]),
                    &device,
                ))
                .into_data();

            actual.assert_approx_eq::<f32>(
                &TensorData::new(expected, [2, cols]),
                Tolerance::absolute(1.0),
            );
        }
    }
}
