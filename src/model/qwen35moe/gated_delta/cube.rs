use burn::tensor::{
    ops::{FloatTensor, IntTensor},
    DType, Int, Shape, Tensor as BurnTensor, TensorPrimitive,
};
use burn_cubecl::{
    kernel::into_contiguous, tensor::CubeTensor, BoolElement, CubeBackend, CubeRuntime,
    FloatElement,
};
use cubecl::{cube, prelude::*, CubeCount, CubeDim};

pub trait GatedDeltaBackend: burn::tensor::backend::Backend<IntElem = i32> {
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
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        epsilon: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    fn causal_conv_scan(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        state: FloatTensor<Self>,
        cumulative_lengths: IntTensor<Self>,
        channels: usize,
        kernel_size: usize,
        sequences: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments)]
    fn recurrent_delta_scan(
        query: FloatTensor<Self>,
        key: FloatTensor<Self>,
        value: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
        cumulative_lengths: IntTensor<Self>,
        num_key_heads: usize,
        num_value_heads: usize,
        head_dim: usize,
        sequences: usize,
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
    let [batch_size, num_key_heads, key_head_dim] = query.dims();
    assert!(
        num_key_heads > 0,
        "gated delta must have at least one key head"
    );
    assert!(key_head_dim > 0, "gated delta key head must be non-empty");
    assert_eq!(key.dims(), query.dims(), "gated delta key shape mismatch");
    let [value_batch, num_value_heads, value_head_dim] = value.dims();
    assert!(
        value_head_dim > 0,
        "gated delta value head must be non-empty"
    );
    assert_eq!(value_batch, batch_size, "gated delta value batch mismatch");
    assert!(
        num_value_heads.is_multiple_of(num_key_heads),
        "gated delta value heads must be divisible by key heads"
    );
    assert_eq!(
        decay.dims(),
        [batch_size, num_value_heads],
        "gated delta decay shape mismatch"
    );
    assert_eq!(
        beta.dims(),
        [batch_size, num_value_heads],
        "gated delta beta shape mismatch"
    );
    assert_eq!(
        state.dims(),
        [batch_size, num_value_heads, key_head_dim, value_head_dim],
        "gated delta state shape mismatch"
    );

    let (output, state) = B::recurrent_delta_step(
        query.cast(DType::F32).into_primitive().tensor(),
        key.cast(DType::F32).into_primitive().tensor(),
        value.cast(DType::F32).into_primitive().tensor(),
        decay.cast(DType::F32).into_primitive().tensor(),
        beta.cast(DType::F32).into_primitive().tensor(),
        state.cast(DType::F32).into_primitive().tensor(),
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
        epsilon,
    );
    (
        BurnTensor::from_primitive(TensorPrimitive::Float(output)),
        BurnTensor::from_primitive(TensorPrimitive::Float(state)),
    )
}

pub fn causal_conv_scan<B: GatedDeltaBackend>(
    input: BurnTensor<B, 2>,
    weight: BurnTensor<B, 2>,
    state: BurnTensor<B, 3>,
    cumulative_lengths: BurnTensor<B, 1, Int>,
) -> (BurnTensor<B, 2>, BurnTensor<B, 3>) {
    let [tokens, channels] = input.dims();
    let [weight_channels, kernel_size] = weight.dims();
    let sequences = cumulative_lengths.dims()[0] - 1;
    assert!(tokens > 0, "causal conv scan input must be non-empty");
    assert!(kernel_size > 0, "causal conv kernel must be non-empty");
    assert_eq!(weight_channels, channels, "causal conv channel mismatch");
    assert_eq!(
        state.dims(),
        [sequences, channels, kernel_size],
        "causal conv scan state shape mismatch"
    );

    let (output, state) = B::causal_conv_scan(
        input.cast(DType::F32).into_primitive().tensor(),
        weight.cast(DType::F32).into_primitive().tensor(),
        state.cast(DType::F32).into_primitive().tensor(),
        cumulative_lengths.into_primitive(),
        channels,
        kernel_size,
        sequences,
    );
    (
        BurnTensor::from_primitive(TensorPrimitive::Float(output)),
        BurnTensor::from_primitive(TensorPrimitive::Float(state)),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn recurrent_delta_scan<B: GatedDeltaBackend>(
    query: BurnTensor<B, 3>,
    key: BurnTensor<B, 3>,
    value: BurnTensor<B, 3>,
    decay: BurnTensor<B, 2>,
    beta: BurnTensor<B, 2>,
    state: BurnTensor<B, 4>,
    cumulative_lengths: BurnTensor<B, 1, Int>,
    epsilon: f32,
) -> (BurnTensor<B, 3>, BurnTensor<B, 4>) {
    let [tokens, num_key_heads, head_dim] = query.dims();
    let [value_tokens, num_value_heads, value_head_dim] = value.dims();
    let sequences = cumulative_lengths.dims()[0] - 1;
    assert_eq!(key.dims(), query.dims(), "gated delta key shape mismatch");
    assert_eq!(value_tokens, tokens, "gated delta value token mismatch");
    assert_eq!(
        value_head_dim, head_dim,
        "gated delta head dimension mismatch"
    );
    assert!(
        num_value_heads.is_multiple_of(num_key_heads),
        "gated delta value heads must be divisible by key heads"
    );
    assert_eq!(decay.dims(), [tokens, num_value_heads]);
    assert_eq!(beta.dims(), [tokens, num_value_heads]);
    assert_eq!(
        state.dims(),
        [sequences, num_value_heads, head_dim, head_dim],
        "gated delta scan state shape mismatch"
    );

    let (output, state) = B::recurrent_delta_scan(
        query.cast(DType::F32).into_primitive().tensor(),
        key.cast(DType::F32).into_primitive().tensor(),
        value.cast(DType::F32).into_primitive().tensor(),
        decay.cast(DType::F32).into_primitive().tensor(),
        beta.cast(DType::F32).into_primitive().tensor(),
        state.cast(DType::F32).into_primitive().tensor(),
        cumulative_lengths.into_primitive(),
        num_key_heads,
        num_value_heads,
        head_dim,
        sequences,
        epsilon,
    );
    (
        BurnTensor::from_primitive(TensorPrimitive::Float(output)),
        BurnTensor::from_primitive(TensorPrimitive::Float(state)),
    )
}

impl<R: CubeRuntime, F: FloatElement, BT: BoolElement> GatedDeltaBackend
    for CubeBackend<R, F, i32, BT>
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
        num_key_heads: usize,
        num_value_heads: usize,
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
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
            epsilon,
        );
        (output, state)
    }

    fn causal_conv_scan(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        state: FloatTensor<Self>,
        cumulative_lengths: IntTensor<Self>,
        channels: usize,
        kernel_size: usize,
        sequences: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        input.assert_is_on_same_device(&weight);
        input.assert_is_on_same_device(&state);
        let input = into_contiguous(input);
        let weight = into_contiguous(weight);
        let state = into_contiguous(state);
        let cumulative_lengths = into_contiguous(cumulative_lengths);
        let output = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            input.meta.shape().clone(),
            input
                .client
                .empty(input.meta.num_elements() * size_of::<f32>()),
            DType::F32,
        );
        let cube_dim = CubeDim::new_1d(128);
        let workers = sequences * channels;
        let cube_count = CubeCount::Static(workers.div_ceil(cube_dim.x as usize) as u32, 1, 1);
        causal_conv_scan_kernel::launch::<i32, R>(
            &input.client,
            cube_count,
            cube_dim,
            input.clone().into_tensor_arg(),
            weight.into_tensor_arg(),
            state.clone().into_tensor_arg(),
            cumulative_lengths.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            channels,
            kernel_size,
            sequences,
        );
        (output, state)
    }

    fn recurrent_delta_scan(
        query: FloatTensor<Self>,
        key: FloatTensor<Self>,
        value: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
        cumulative_lengths: IntTensor<Self>,
        num_key_heads: usize,
        num_value_heads: usize,
        head_dim: usize,
        sequences: usize,
        epsilon: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        for tensor in [&key, &value, &decay, &beta, &state] {
            query.assert_is_on_same_device(tensor);
        }
        let query = into_contiguous(query);
        let key = into_contiguous(key);
        let value = into_contiguous(value);
        let decay = into_contiguous(decay);
        let beta = into_contiguous(beta);
        let state = into_contiguous(state);
        let cumulative_lengths = into_contiguous(cumulative_lengths);
        let output = CubeTensor::new_contiguous(
            query.client.clone(),
            query.device.clone(),
            value.meta.shape().clone(),
            query
                .client
                .empty(value.meta.num_elements() * size_of::<f32>()),
            DType::F32,
        );
        let cube_dim = CubeDim::new_1d(128);
        let workers = sequences * num_value_heads * head_dim;
        let cube_count = CubeCount::Static(workers.div_ceil(cube_dim.x as usize) as u32, 1, 1);
        recurrent_delta_scan_kernel::launch::<i32, R>(
            &query.client,
            cube_count,
            cube_dim,
            query.clone().into_tensor_arg(),
            key.into_tensor_arg(),
            value.into_tensor_arg(),
            decay.into_tensor_arg(),
            beta.into_tensor_arg(),
            state.clone().into_tensor_arg(),
            cumulative_lengths.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            num_key_heads,
            num_value_heads,
            head_dim,
            sequences,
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
    #[comptime] num_key_heads: usize,
    #[comptime] num_value_heads: usize,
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
    let value_head = batch_head % num_value_heads;
    let batch = batch_head / num_value_heads;
    let key_head = value_head % num_key_heads;
    let qk_offset = (batch * num_key_heads + key_head) * key_head_dim;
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

#[cube(launch)]
fn causal_conv_scan_kernel<I: cubecl::frontend::Int>(
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    state: &mut Tensor<f32>,
    cumulative_lengths: &Tensor<I>,
    output: &mut Tensor<f32>,
    #[comptime] channels: usize,
    #[comptime] kernel_size: usize,
    #[comptime] sequences: usize,
) {
    let worker = ABSOLUTE_POS;
    if worker >= sequences * channels {
        terminate!();
    }
    let sequence = worker / channels;
    let channel = worker % channels;
    let start = usize::cast_from(cumulative_lengths[sequence]);
    let end = usize::cast_from(cumulative_lengths[sequence + 1]);
    let state_offset = worker * kernel_size;
    let weight_offset = channel * kernel_size;

    for token in start..end {
        let mut sum = 0.0f32;
        for index in 0..kernel_size - 1 {
            let state_value = state[state_offset + index + 1];
            state[state_offset + index] = state_value;
            sum += state_value * weight[weight_offset + index];
        }
        let value = input[token * channels + channel];
        state[state_offset + kernel_size - 1] = value;
        sum += value * weight[weight_offset + kernel_size - 1];
        output[token * channels + channel] = sum / (1.0 + (-sum).exp());
    }
}

#[cube(launch)]
fn recurrent_delta_scan_kernel<I: cubecl::frontend::Int>(
    query: &Tensor<f32>,
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    decay: &Tensor<f32>,
    beta: &Tensor<f32>,
    state: &mut Tensor<f32>,
    cumulative_lengths: &Tensor<I>,
    output: &mut Tensor<f32>,
    #[comptime] num_key_heads: usize,
    #[comptime] num_value_heads: usize,
    #[comptime] head_dim: usize,
    #[comptime] sequences: usize,
    epsilon: f32,
) {
    let worker = ABSOLUTE_POS;
    if worker >= sequences * num_value_heads * head_dim {
        terminate!();
    }
    let value_index = worker % head_dim;
    let sequence_head = worker / head_dim;
    let value_head = sequence_head % num_value_heads;
    let sequence = sequence_head / num_value_heads;
    let key_head = value_head % num_key_heads;
    let start = usize::cast_from(cumulative_lengths[sequence]);
    let end = usize::cast_from(cumulative_lengths[sequence + 1]);
    let state_offset = sequence_head * head_dim * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    for token in start..end {
        let qk_offset = (token * num_key_heads + key_head) * head_dim;
        let value_offset = (token * num_value_heads + value_head) * head_dim;
        let mut query_square_sum = 0.0f32;
        let mut key_square_sum = 0.0f32;
        for key_index in 0..head_dim {
            let query_value = query[qk_offset + key_index];
            let key_value = key[qk_offset + key_index];
            query_square_sum += query_value * query_value;
            key_square_sum += key_value * key_value;
        }
        let query_norm = 1.0 / query_square_sum.sqrt().max(epsilon);
        let key_norm = 1.0 / key_square_sum.sqrt().max(epsilon);
        let retention = decay[token * num_value_heads + value_head].exp();
        let mut remembered = 0.0f32;
        for key_index in 0..head_dim {
            let index = state_offset + key_index * head_dim + value_index;
            let retained = state[index] * retention;
            state[index] = retained;
            remembered += retained * key[qk_offset + key_index] * key_norm;
        }
        let delta = (value[value_offset + value_index] - remembered)
            * beta[token * num_value_heads + value_head];
        let mut mixed = 0.0f32;
        for key_index in 0..head_dim {
            let index = state_offset + key_index * head_dim + value_index;
            let updated = state[index] + key[qk_offset + key_index] * key_norm * delta;
            state[index] = updated;
            mixed += updated * query[qk_offset + key_index] * query_norm;
        }
        output[value_offset + value_index] = mixed * scale;
    }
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
            TensorData::new(vec![2.0f32, -1.0, 4.0, 3.0], [1, 2, 2]),
            &device,
        );
        let decay = BurnTensor::<CpuBackend, 2>::zeros([1, 2], &device);
        let beta = BurnTensor::<CpuBackend, 2>::from_data(
            TensorData::new(vec![0.5f32, 0.25], [1, 2]),
            &device,
        );
        let state = BurnTensor::<CpuBackend, 4>::zeros([1, 2, 2, 2], &device);
        let (output, state) = recurrent_delta_step(query, key, value, decay, beta, state, 1e-6);

        let mut reference = super::super::GatedDeltaState::new(2, 2, 2);
        let expected = reference
            .step(
                &[3.0, 4.0, 3.0, 4.0],
                &[0.0, 5.0, 0.0, 5.0],
                &[2.0, -1.0, 4.0, 3.0],
                &[0.0, 0.0],
                &[0.5, 0.25],
            )
            .unwrap();
        output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, [1, 2, 2]),
            Tolerance::absolute(1e-5),
        );
        state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(reference.values().to_vec(), [1, 2, 2, 2]),
            Tolerance::absolute(1e-5),
        );
    }

    #[test]
    fn cube_cpu_scans_multiple_sequences() {
        let device = Default::default();
        let cumulative = BurnTensor::<CpuBackend, 1, Int>::from_data(
            TensorData::new(vec![0i32, 2, 5], [3]),
            &device,
        );
        let conv_input = BurnTensor::<CpuBackend, 2>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0], [5, 1]),
            &device,
        );
        let conv_weight = BurnTensor::<CpuBackend, 2>::from_data(
            TensorData::new(vec![1.0f32, 2.0], [1, 2]),
            &device,
        );
        let (conv_output, conv_state) = causal_conv_scan(
            conv_input,
            conv_weight,
            BurnTensor::<CpuBackend, 3>::zeros([2, 1, 2], &device),
            cumulative.clone(),
        );
        let mut expected_conv = Vec::new();
        let mut expected_conv_state = Vec::new();
        for values in [&[1.0f32, 2.0][..], &[3.0f32, 4.0, 5.0][..]] {
            let mut state = super::super::CausalConvState::new(1, 2);
            for &value in values {
                expected_conv.extend(state.step(&[value], &[1.0, 2.0]).unwrap());
            }
            expected_conv_state.extend_from_slice(state.values());
        }
        conv_output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected_conv, [5, 1]),
            Tolerance::absolute(1e-6),
        );
        conv_state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected_conv_state, [2, 1, 2]),
            Tolerance::absolute(1e-6),
        );

        let query_values = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0];
        let key_values = vec![0.0f32, 1.0, 1.0, 0.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let value_values = vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 2.0, 2.0, -2.0, 1.0, 1.0];
        let query = BurnTensor::<CpuBackend, 3>::from_data(
            TensorData::new(query_values.clone(), [5, 1, 2]),
            &device,
        );
        let key = BurnTensor::<CpuBackend, 3>::from_data(
            TensorData::new(key_values.clone(), [5, 1, 2]),
            &device,
        );
        let value = BurnTensor::<CpuBackend, 3>::from_data(
            TensorData::new(value_values.clone(), [5, 1, 2]),
            &device,
        );
        let (output, state) = recurrent_delta_scan(
            query,
            key,
            value,
            BurnTensor::<CpuBackend, 2>::zeros([5, 1], &device),
            BurnTensor::<CpuBackend, 2>::ones([5, 1], &device),
            BurnTensor::<CpuBackend, 4>::zeros([2, 1, 2, 2], &device),
            cumulative,
            1e-6,
        );
        let mut expected = Vec::new();
        let mut expected_state = Vec::new();
        for (start, end) in [(0, 2), (2, 5)] {
            let mut state = super::super::GatedDeltaState::new(1, 2, 2);
            for token in start..end {
                expected.extend(
                    state
                        .step(
                            &query_values[token * 2..token * 2 + 2],
                            &key_values[token * 2..token * 2 + 2],
                            &value_values[token * 2..token * 2 + 2],
                            &[0.0],
                            &[1.0],
                        )
                        .unwrap(),
                );
            }
            expected_state.extend_from_slice(state.values());
        }
        output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, [5, 1, 2]),
            Tolerance::absolute(1e-5),
        );
        state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected_state, [2, 1, 2, 2]),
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
            TensorData::new(vec![2.0f32, -1.0, 4.0, 3.0], [1, 2, 2]),
            &device,
        );
        let decay = BurnTensor::<CudaBackend, 2>::zeros([1, 2], &device);
        let beta = BurnTensor::<CudaBackend, 2>::from_data(
            TensorData::new(vec![0.5f32, 0.25], [1, 2]),
            &device,
        );
        let state = BurnTensor::<CudaBackend, 4>::zeros([1, 2, 2, 2], &device);
        let (output, state) = recurrent_delta_step(query, key, value, decay, beta, state, 1e-6);

        let mut reference = super::super::GatedDeltaState::new(2, 2, 2);
        let expected = reference
            .step(
                &[3.0, 4.0, 3.0, 4.0],
                &[0.0, 5.0, 0.0, 5.0],
                &[2.0, -1.0, 4.0, 3.0],
                &[0.0, 0.0],
                &[0.5, 0.25],
            )
            .unwrap();
        output.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, [1, 2, 2]),
            Tolerance::absolute(1e-5),
        );
        state.into_data().assert_approx_eq::<f32>(
            &TensorData::new(reference.values().to_vec(), [1, 2, 2, 2]),
            Tolerance::absolute(1e-5),
        );
    }
}
