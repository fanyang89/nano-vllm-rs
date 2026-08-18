use burn::tensor::{DType, Shape, Tensor as BurnTensor, TensorPrimitive, ops::FloatTensor};
use burn_cubecl::{
    BoolElement, CubeBackend, CubeRuntime, FloatElement, IntElement, kernel::into_contiguous,
    tensor::CubeTensor,
};
use cubecl::{CubeCount, CubeDim, cube, prelude::*};

pub trait GatedDeltaBackend: burn::tensor::backend::Backend {
    fn causal_conv_step(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        state: FloatTensor<Self>,
        channels: usize,
        kernel_size: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments)]
    fn recurrent_delta_step(
        query: FloatTensor<Self>,
        key: FloatTensor<Self>,
        value: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
        _num_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        epsilon: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

pub fn causal_conv_step<B: GatedDeltaBackend>(
    input: BurnTensor<B, 2>,
    weight: BurnTensor<B, 2>,
    state: BurnTensor<B, 3>,
) -> (BurnTensor<B, 2>, BurnTensor<B, 3>) {
    let [batch_size, channels] = input.dims();
    let [weight_channels, kernel_size] = weight.dims();
    assert!(kernel_size > 0, "causal conv kernel must be non-empty");
    assert_eq!(weight_channels, channels, "causal conv channel mismatch");
    assert_eq!(
        state.dims(),
        [batch_size, channels, kernel_size],
        "causal conv state shape mismatch"
    );

    let (output, state) = B::causal_conv_step(
        input.cast(DType::F32).into_primitive().tensor(),
        weight.cast(DType::F32).into_primitive().tensor(),
        state.cast(DType::F32).into_primitive().tensor(),
        channels,
        kernel_size,
    );
    (
        BurnTensor::from_primitive(TensorPrimitive::Float(output)),
        BurnTensor::from_primitive(TensorPrimitive::Float(state)),
    )
}

pub fn recurrent_delta_step<B: GatedDeltaBackend>(
    query: BurnTensor<B, 3>,
    key: BurnTensor<B, 3>,
    value: BurnTensor<B, 3>,
    decay: BurnTensor<B, 2>,
    beta: BurnTensor<B, 2>,
    state: BurnTensor<B, 4>,
    epsilon: f32,
) -> (BurnTensor<B, 3>, BurnTensor<B, 4>) {
    let [batch_size, num_heads, key_head_dim] = query.dims();
    assert!(num_heads > 0, "gated delta must have at least one head");
    assert!(key_head_dim > 0, "gated delta key head must be non-empty");
    assert_eq!(key.dims(), query.dims(), "gated delta key shape mismatch");
    let [value_batch, value_heads, value_head_dim] = value.dims();
    assert!(
        value_head_dim > 0,
        "gated delta value head must be non-empty"
    );
    assert_eq!(value_batch, batch_size, "gated delta value batch mismatch");
    assert_eq!(value_heads, num_heads, "gated delta value head mismatch");
    assert_eq!(
        decay.dims(),
        [batch_size, num_heads],
        "gated delta decay shape mismatch"
    );
    assert_eq!(
        beta.dims(),
        [batch_size, num_heads],
        "gated delta beta shape mismatch"
    );
    assert_eq!(
        state.dims(),
        [batch_size, num_heads, key_head_dim, value_head_dim],
        "gated delta state shape mismatch"
    );

    let (output, state) = B::recurrent_delta_step(
        query.cast(DType::F32).into_primitive().tensor(),
        key.cast(DType::F32).into_primitive().tensor(),
        value.cast(DType::F32).into_primitive().tensor(),
        decay.cast(DType::F32).into_primitive().tensor(),
        beta.cast(DType::F32).into_primitive().tensor(),
        state.cast(DType::F32).into_primitive().tensor(),
        num_heads,
        key_head_dim,
        value_head_dim,
        epsilon,
    );
    (
        BurnTensor::from_primitive(TensorPrimitive::Float(output)),
        BurnTensor::from_primitive(TensorPrimitive::Float(state)),
    )
}

impl<R: CubeRuntime, F: FloatElement, I: IntElement, BT: BoolElement> GatedDeltaBackend
    for CubeBackend<R, F, I, BT>
{
    fn causal_conv_step(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        state: FloatTensor<Self>,
        channels: usize,
        kernel_size: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        input.assert_is_on_same_device(&weight);
        input.assert_is_on_same_device(&state);
        let input = into_contiguous(input);
        let weight = into_contiguous(weight);
        let state = into_contiguous(state);
        assert_eq!(input.dtype, DType::F32);
        assert_eq!(weight.dtype, DType::F32);
        assert_eq!(state.dtype, DType::F32);

        let output_elements = input.meta.num_elements();
        let output = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([input.meta.shape()[0], channels]),
            input.client.empty(output_elements * size_of::<f32>()),
            DType::F32,
        );
        let cube_dim = CubeDim::new_1d(64);
        let cube_count =
            CubeCount::Static(output_elements.div_ceil(cube_dim.x as usize) as u32, 1, 1);
        causal_conv_step_kernel::launch::<R>(
            &input.client,
            cube_count,
            cube_dim,
            input.clone().into_tensor_arg(),
            weight.into_tensor_arg(),
            state.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            channels,
            kernel_size,
        );
        (output, state)
    }

    fn recurrent_delta_step(
        query: FloatTensor<Self>,
        key: FloatTensor<Self>,
        value: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
        _num_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        epsilon: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        query.assert_is_on_same_device(&key);
        query.assert_is_on_same_device(&value);
        query.assert_is_on_same_device(&decay);
        query.assert_is_on_same_device(&beta);
        query.assert_is_on_same_device(&state);
        let query = into_contiguous(query);
        let key = into_contiguous(key);
        let value = into_contiguous(value);
        let decay = into_contiguous(decay);
        let beta = into_contiguous(beta);
        let state = into_contiguous(state);
        for tensor in [&query, &key, &value, &decay, &beta, &state] {
            assert_eq!(tensor.dtype, DType::F32);
        }

        let output_elements = value.meta.num_elements();
        let output = CubeTensor::new_contiguous(
            query.client.clone(),
            query.device.clone(),
            value.meta.shape().clone(),
            query.client.empty(output_elements * size_of::<f32>()),
            DType::F32,
        );
        let cube_dim = CubeDim::new_1d(64);
        let cube_count =
            CubeCount::Static(output_elements.div_ceil(cube_dim.x as usize) as u32, 1, 1);
        recurrent_delta_step_kernel::launch::<R>(
            &query.client,
            cube_count,
            cube_dim,
            query.clone().into_tensor_arg(),
            key.into_tensor_arg(),
            value.into_tensor_arg(),
            decay.into_tensor_arg(),
            beta.into_tensor_arg(),
            state.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            key_head_dim,
            value_head_dim,
            epsilon,
        );
        (output, state)
    }
}

#[cube(launch)]
fn causal_conv_step_kernel(
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    state: &mut Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] channels: usize,
    #[comptime] kernel_size: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let channel = output_index % channels;
    let state_offset = output_index * kernel_size;
    let weight_offset = channel * kernel_size;
    let mut sum = 0.0f32;
    for index in 0..kernel_size - 1 {
        let value = state[state_offset + index + 1];
        state[state_offset + index] = value;
        sum += value * weight[weight_offset + index];
    }
    let value = input[output_index];
    state[state_offset + kernel_size - 1] = value;
    sum += value * weight[weight_offset + kernel_size - 1];
    output[output_index] = sum / (1.0 + (-sum).exp());
}

#[cube(launch)]
fn recurrent_delta_step_kernel(
    query: &Tensor<f32>,
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    decay: &Tensor<f32>,
    beta: &Tensor<f32>,
    state: &mut Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] key_head_dim: usize,
    #[comptime] value_head_dim: usize,
    epsilon: f32,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= output.len() {
        terminate!();
    }
    let value_index = output_index % value_head_dim;
    let batch_head = output_index / value_head_dim;
    let qk_offset = batch_head * key_head_dim;
    let state_offset = batch_head * key_head_dim * value_head_dim;

    let mut query_square_sum = 0.0f32;
    let mut key_square_sum = 0.0f32;
    for key_index in 0..key_head_dim {
        let query_value = query[qk_offset + key_index];
        let key_value = key[qk_offset + key_index];
        query_square_sum += query_value * query_value;
        key_square_sum += key_value * key_value;
    }
    let query_norm = 1.0 / query_square_sum.sqrt().max(epsilon);
    let key_norm = 1.0 / key_square_sum.sqrt().max(epsilon);
    let retention = decay[batch_head].exp();

    let mut remembered = 0.0f32;
    for key_index in 0..key_head_dim {
        let index = state_offset + key_index * value_head_dim + value_index;
        let retained = state[index] * retention;
        state[index] = retained;
        remembered += retained * key[qk_offset + key_index] * key_norm;
    }
    let delta = (value[output_index] - remembered) * beta[batch_head];
    let mut mixed = 0.0f32;
    for key_index in 0..key_head_dim {
        let index = state_offset + key_index * value_head_dim + value_index;
        let updated = state[index] + key[qk_offset + key_index] * key_norm * delta;
        state[index] = updated;
        mixed += updated * query[qk_offset + key_index] * query_norm;
    }
    output[output_index] = mixed / (key_head_dim as f32).sqrt();
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use burn::tensor::{TensorData, Tolerance};

    use super::*;
    use crate::backend::CpuBackend;

    #[test]
    fn cube_cpu_causal_conv_matches_reference() {
        let device = Default::default();
        let input =
            BurnTensor::<CpuBackend, 2>::from_data(TensorData::new(vec![2.0f32], [1, 1]), &device);
        let weight = BurnTensor::<CpuBackend, 2>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0], [1, 3]),
            &device,
        );
        let state = BurnTensor::<CpuBackend, 3>::zeros([1, 1, 3], &device);
        let (output, state) = causal_conv_step(input, weight.clone(), state);

        let mut reference = super::super::CausalConvState::new(1, 3);
        let expected = reference.step(&[2.0], &[1.0, 2.0, 3.0]).unwrap();
        output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, [1, 1]),
            Tolerance::absolute(1e-6),
        );
        state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(reference.values().to_vec(), [1, 1, 3]),
            Tolerance::absolute(1e-6),
        );
    }

    #[test]
    fn cube_cpu_recurrent_delta_matches_reference() {
        let device = Default::default();
        let query = BurnTensor::<CpuBackend, 3>::from_data(
            TensorData::new(vec![3.0f32, 4.0], [1, 1, 2]),
            &device,
        );
        let key = BurnTensor::<CpuBackend, 3>::from_data(
            TensorData::new(vec![0.0f32, 5.0], [1, 1, 2]),
            &device,
        );
        let value = BurnTensor::<CpuBackend, 3>::from_data(
            TensorData::new(vec![2.0f32, -1.0], [1, 1, 2]),
            &device,
        );
        let decay = BurnTensor::<CpuBackend, 2>::zeros([1, 1], &device);
        let beta =
            BurnTensor::<CpuBackend, 2>::from_data(TensorData::new(vec![0.5f32], [1, 1]), &device);
        let state = BurnTensor::<CpuBackend, 4>::zeros([1, 1, 2, 2], &device);
        let (output, state) = recurrent_delta_step(query, key, value, decay, beta, state, 1e-6);

        let mut reference = super::super::GatedDeltaState::new(1, 2, 2);
        let expected = reference
            .step(&[3.0, 4.0], &[0.0, 5.0], &[2.0, -1.0], &[0.0], &[0.5])
            .unwrap();
        output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, [1, 1, 2]),
            Tolerance::absolute(1e-5),
        );
        state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(reference.values().to_vec(), [1, 1, 2, 2]),
            Tolerance::absolute(1e-5),
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use burn::tensor::{TensorData, Tolerance};

    use super::*;
    use crate::backend::CudaBackend;

    #[test]
    fn cube_cuda_recurrent_delta_matches_reference() {
        let device = Default::default();
        let query = BurnTensor::<CudaBackend, 3>::from_data(
            TensorData::new(vec![3.0f32, 4.0], [1, 1, 2]),
            &device,
        );
        let key = BurnTensor::<CudaBackend, 3>::from_data(
            TensorData::new(vec![0.0f32, 5.0], [1, 1, 2]),
            &device,
        );
        let value = BurnTensor::<CudaBackend, 3>::from_data(
            TensorData::new(vec![2.0f32, -1.0], [1, 1, 2]),
            &device,
        );
        let decay = BurnTensor::<CudaBackend, 2>::zeros([1, 1], &device);
        let beta =
            BurnTensor::<CudaBackend, 2>::from_data(TensorData::new(vec![0.5f32], [1, 1]), &device);
        let state = BurnTensor::<CudaBackend, 4>::zeros([1, 1, 2, 2], &device);
        let (output, state) = recurrent_delta_step(query, key, value, decay, beta, state, 1e-6);

        let mut reference = super::super::GatedDeltaState::new(1, 2, 2);
        let expected = reference
            .step(&[3.0, 4.0], &[0.0, 5.0], &[2.0, -1.0], &[0.0], &[0.5])
            .unwrap();
        output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, [1, 1, 2]),
            Tolerance::absolute(1e-5),
        );
        state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(reference.values().to_vec(), [1, 1, 2, 2]),
            Tolerance::absolute(1e-5),
        );
    }
}
