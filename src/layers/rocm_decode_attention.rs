use anyhow::{ensure, Result};
use burn::tensor::activation::softmax;
use burn::tensor::{backend::Backend, DType, Element, Tensor as BurnTensor};

use crate::backend::is_rocm_backend;

#[cfg(feature = "rocm")]
use crate::backend::RocmBackend;
#[cfg(feature = "rocm")]
use burn::tensor::TensorPrimitive;
#[cfg(feature = "rocm")]
use burn_cubecl::cubecl;
#[cfg(feature = "rocm")]
use burn_cubecl::cubecl::prelude::*;
#[cfg(feature = "rocm")]
use burn_cubecl::kernel::into_contiguous;
#[cfg(feature = "rocm")]
use burn_cubecl::tensor::CubeTensor;

pub fn single_decode_attention<B: Backend<IntElem = i32> + 'static>(
    q: &BurnTensor<B, 3>,
    k: &BurnTensor<B, 3>,
    v: &BurnTensor<B, 3>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Option<BurnTensor<B, 3>>> {
    if !is_rocm_backend::<B>() {
        return Ok(None);
    }
    ensure!(
        q.shape().as_slice() == [1, num_heads, head_dim],
        "invalid q shape"
    );
    ensure!(
        k.shape().as_slice()[1] == num_kv_heads,
        "invalid k kv heads"
    );
    ensure!(
        v.shape().as_slice() == k.shape().as_slice(),
        "k/v shape mismatch"
    );
    Ok(Some(single_decode_attention_fallback(
        q,
        k,
        v,
        num_heads,
        num_kv_heads,
        head_dim,
        scale,
    )))
}

pub fn single_decode_attention_blocks<B: Backend<IntElem = i32> + 'static>(
    q: &BurnTensor<B, 3>,
    k_blocks: &[BurnTensor<B, 3>],
    v_blocks: &[BurnTensor<B, 3>],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Option<BurnTensor<B, 3>>> {
    if !is_rocm_backend::<B>() {
        return Ok(None);
    }
    ensure!(k_blocks.len() == v_blocks.len(), "k/v block count mismatch");
    ensure!(
        !k_blocks.is_empty(),
        "decode attention requires non-empty kv"
    );

    let native_dtype = <B::FloatElem as Element>::dtype();
    let groups = num_heads / num_kv_heads;
    let qh = q.clone().reshape([num_kv_heads, groups, head_dim]);

    let mut score_parts = Vec::with_capacity(k_blocks.len());
    let mut block_lens = Vec::with_capacity(k_blocks.len());
    for (k_block, v_block) in k_blocks.iter().zip(v_blocks.iter()) {
        ensure!(
            k_block.shape().as_slice() == v_block.shape().as_slice(),
            "k/v block shape mismatch"
        );
        ensure!(
            k_block.shape().as_slice()[1] == num_kv_heads,
            "invalid block kv heads"
        );
        ensure!(
            k_block.shape().as_slice()[2] == head_dim,
            "invalid block head dim"
        );
        let block_len = k_block.shape().as_slice()[0];
        let kh = k_block.clone().swap_dims(0, 1).swap_dims(1, 2);
        score_parts.push(qh.clone().matmul(kh).mul_scalar(scale).cast(DType::F32));
        block_lens.push(block_len);
    }

    let attn = if score_parts.len() == 1 {
        softmax(score_parts.pop().expect("checked"), 2).cast(native_dtype)
    } else {
        softmax(BurnTensor::<B, 3>::cat(score_parts, 2), 2).cast(native_dtype)
    };

    let mut out: Option<BurnTensor<B, 3>> = None;
    let mut start = 0;
    for (&block_len, v_block) in block_lens.iter().zip(v_blocks.iter()) {
        let weights = attn
            .clone()
            .slice([0..num_kv_heads, 0..groups, start..start + block_len]);
        let vh = v_block.clone().swap_dims(0, 1);
        let part = weights.matmul(vh);
        out = Some(match out {
            Some(acc) => acc + part,
            None => part,
        });
        start += block_len;
    }

    Ok(Some(
        out.expect("checked").reshape([1, num_heads, head_dim]),
    ))
}

fn single_decode_attention_fallback<B: Backend<IntElem = i32>>(
    q: &BurnTensor<B, 3>,
    k: &BurnTensor<B, 3>,
    v: &BurnTensor<B, 3>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> BurnTensor<B, 3> {
    let groups = num_heads / num_kv_heads;
    let native_dtype = <B::FloatElem as Element>::dtype();
    let qh = q.clone().reshape([num_kv_heads, groups, head_dim]);
    let kh = k.clone().swap_dims(0, 1).swap_dims(1, 2);
    let vh = v.clone().swap_dims(0, 1);
    let attn = qh.matmul(kh).mul_scalar(scale).cast(DType::F32);
    let attn = softmax(attn, 2).cast(native_dtype);
    let out = attn.matmul(vh);
    out.reshape([1, num_heads, head_dim])
}

#[cfg(feature = "rocm")]
pub fn score_kernel_skeleton(
    q: &BurnTensor<RocmBackend, 3>,
    k_t: &BurnTensor<RocmBackend, 3>,
    scale: f32,
) -> Result<BurnTensor<RocmBackend, 3>> {
    let q_shape = q.shape().as_slice().to_vec();
    let k_shape = k_t.shape().as_slice().to_vec();
    ensure!(q_shape.len() == 3, "q must be rank-3");
    ensure!(k_shape.len() == 3, "k_t must be rank-3");
    ensure!(q_shape[0] == k_shape[0], "kv head mismatch");
    ensure!(q_shape[2] == k_shape[1], "head dim mismatch");

    let q = extract_float_primitive(q.clone().cast(DType::F32).into_primitive())?;
    let k_t = extract_float_primitive(k_t.clone().cast(DType::F32).into_primitive())?;
    let q = into_contiguous(q);
    let k_t = into_contiguous(k_t);

    let out_shape = [k_shape[0], q_shape[1], k_shape[2]];
    let out = BurnTensor::<RocmBackend, 3>::zeros(out_shape, &q.device).cast(DType::F32);
    let out = extract_float_primitive(out.into_primitive())?;

    let cube_dim = CubeDim::new(&q.client, out_shape.iter().product::<usize>());
    let cube_count = cubecl::calculate_cube_count_elemwise(
        &q.client,
        out_shape.iter().product::<usize>(),
        cube_dim,
    );

    score_skeleton_kernel::launch(
        &q.client,
        cube_count,
        cube_dim,
        out.required_address_type(),
        q.as_array_arg::<f32>(1),
        k_t.as_array_arg::<f32>(1),
        out.as_array_arg::<f32>(1),
        ScalarArg::new(q_shape[1]),
        ScalarArg::new(k_shape[2]),
        ScalarArg::new(q_shape[2]),
        ScalarArg::new(scale),
    )
    .map_err(|err| anyhow::anyhow!(err.to_string()))?;

    Ok(BurnTensor::<RocmBackend, 3>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

#[cfg(feature = "rocm")]
fn extract_float_primitive(
    primitive: TensorPrimitive<RocmBackend>,
) -> Result<CubeTensor<cubecl::hip::HipRuntime>> {
    match primitive {
        TensorPrimitive::Float(tensor) => Ok(tensor),
        _ => anyhow::bail!("expected float tensor primitive"),
    }
}

#[cfg(feature = "rocm")]
#[cube(launch, address_type = "dynamic")]
fn score_skeleton_kernel(
    q: &Array<f32>,
    k_t: &Array<f32>,
    out: &mut Array<f32>,
    groups: usize,
    ctx_len: usize,
    head_dim: usize,
    scale: f32,
) {
    if ABSOLUTE_POS >= out.len() {
        terminate!();
    }

    let ctx = ABSOLUTE_POS % ctx_len;
    let row = ABSOLUTE_POS / ctx_len;
    let group = row % groups;
    let kv_head = row / groups;
    let q_head = kv_head * groups + group;
    let mut sum = 0.0;

    for d in 0..head_dim {
        let q_idx = q_head * head_dim + d;
        let k_idx = (kv_head * head_dim + d) * ctx_len + ctx;
        sum += q[q_idx] * k_t[k_idx];
    }

    out[ABSOLUTE_POS] = sum * scale;
}
