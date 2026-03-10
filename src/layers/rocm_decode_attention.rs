use anyhow::{ensure, Result};
use burn::tensor::activation::softmax;
use burn::tensor::{backend::Backend, DType, Element, Tensor as BurnTensor};

use crate::backend::is_rocm_backend;

#[cfg(feature = "rocm")]
use crate::backend::RocmBackend;
#[cfg(feature = "rocm")]
use burn::tensor::TensorMetadata;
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
#[cfg(feature = "rocm")]
use std::any::Any;

#[cfg(feature = "rocm")]
fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name)
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON"))
        .ok()
}

#[cfg(feature = "rocm")]
fn rocm_decode_kernels_enabled() -> bool {
    env_flag("NANO_VLLM_ROCM_DECODE_KERNEL").unwrap_or(false)
}

#[cfg(feature = "rocm")]
fn rocm_decode_score_enabled() -> bool {
    env_flag("NANO_VLLM_ROCM_DECODE_SCORE_KERNEL").unwrap_or_else(rocm_decode_kernels_enabled)
}

#[cfg(feature = "rocm")]
fn rocm_decode_softmax_enabled() -> bool {
    env_flag("NANO_VLLM_ROCM_DECODE_SOFTMAX_KERNEL").unwrap_or_else(rocm_decode_kernels_enabled)
}

#[cfg(feature = "rocm")]
fn rocm_decode_value_enabled() -> bool {
    env_flag("NANO_VLLM_ROCM_DECODE_VALUE_KERNEL").unwrap_or_else(rocm_decode_kernels_enabled)
}

#[cfg(feature = "rocm")]
fn rocm_decode_block_merge_enabled() -> bool {
    env_flag("NANO_VLLM_ROCM_DECODE_BLOCK_MERGE").unwrap_or_else(rocm_decode_kernels_enabled)
}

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
    Ok(Some(single_decode_attention_impl(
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

    if let Some(out) = rocm_single_decode_attention_blocks_impl(
        q,
        k_blocks,
        v_blocks,
        num_heads,
        num_kv_heads,
        head_dim,
        scale,
    ) {
        return Ok(Some(out));
    }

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
        score_parts.push(
            rocm_decode_scores(&qh, &kh, scale)
                .unwrap_or_else(|| qh.clone().matmul(kh).mul_scalar(scale).cast(DType::F32)),
        );
        block_lens.push(block_len);
    }

    let attn = if score_parts.len() == 1 {
        score_parts.pop().expect("checked")
    } else {
        BurnTensor::<B, 3>::cat(score_parts, 2)
    };
    let attn = rocm_decode_softmax(&attn).unwrap_or_else(|| softmax(attn, 2));

    let mut out: Option<BurnTensor<B, 3>> = None;
    let mut start = 0;
    for (&block_len, v_block) in block_lens.iter().zip(v_blocks.iter()) {
        let weights = attn
            .clone()
            .slice([0..num_kv_heads, 0..groups, start..start + block_len]);
        let vh = v_block.clone().swap_dims(0, 1);
        let part = rocm_decode_values(&weights, &vh)
            .unwrap_or_else(|| weights.cast(native_dtype).matmul(vh));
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

fn rocm_single_decode_attention_blocks_impl<B: Backend<IntElem = i32> + 'static>(
    q: &BurnTensor<B, 3>,
    k_blocks: &[BurnTensor<B, 3>],
    v_blocks: &[BurnTensor<B, 3>],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Option<BurnTensor<B, 3>> {
    #[cfg(feature = "rocm")]
    {
        if !is_rocm_backend::<B>() || !rocm_decode_block_merge_enabled() {
            return None;
        }

        let k = if k_blocks.len() == 1 {
            k_blocks[0].clone()
        } else {
            BurnTensor::<B, 3>::cat(k_blocks.to_vec(), 0)
        };
        let v = if v_blocks.len() == 1 {
            v_blocks[0].clone()
        } else {
            BurnTensor::<B, 3>::cat(v_blocks.to_vec(), 0)
        };
        return Some(single_decode_attention_impl(
            q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        ));
    }

    #[cfg(not(feature = "rocm"))]
    {
        let _ = (
            q,
            k_blocks,
            v_blocks,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        );
        None
    }
}

fn single_decode_attention_impl<B: Backend<IntElem = i32> + 'static>(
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
    let attn = rocm_decode_scores(&qh, &kh, scale)
        .unwrap_or_else(|| qh.matmul(kh).mul_scalar(scale).cast(DType::F32));
    let attn = rocm_decode_softmax(&attn).unwrap_or_else(|| softmax(attn, 2));
    let out = rocm_decode_values(&attn, &vh).unwrap_or_else(|| attn.cast(native_dtype).matmul(vh));
    out.reshape([1, num_heads, head_dim])
}

fn rocm_decode_scores<B: Backend<IntElem = i32> + 'static>(
    q: &BurnTensor<B, 3>,
    k_t: &BurnTensor<B, 3>,
    scale: f32,
) -> Option<BurnTensor<B, 3>> {
    #[cfg(feature = "rocm")]
    {
        if !is_rocm_backend::<B>() || !rocm_decode_score_enabled() {
            return None;
        }

        let q = primitive_to_rocm(q.clone().cast(DType::F32).into_primitive()).ok()?;
        let k_t = primitive_to_rocm(k_t.clone().cast(DType::F32).into_primitive()).ok()?;
        let q = extract_float_primitive(q).ok()?;
        let k_t = extract_float_primitive(k_t).ok()?;
        let out = score_kernel_skeleton_from_primitives(q, k_t, scale).ok()?;
        let out = primitive_from_rocm::<B>(TensorPrimitive::Float(out)).ok()?;
        return Some(BurnTensor::<B, 3>::from_primitive(out));
    }

    #[cfg(not(feature = "rocm"))]
    {
        let _ = (q, k_t, scale);
        None
    }
}

fn rocm_decode_values<B: Backend<IntElem = i32> + 'static>(
    attn: &BurnTensor<B, 3>,
    v_h: &BurnTensor<B, 3>,
) -> Option<BurnTensor<B, 3>> {
    #[cfg(feature = "rocm")]
    {
        if !is_rocm_backend::<B>() || !rocm_decode_value_enabled() {
            return None;
        }

        let attn = primitive_to_rocm(attn.clone().cast(DType::F32).into_primitive()).ok()?;
        let v_h = primitive_to_rocm(v_h.clone().cast(DType::F32).into_primitive()).ok()?;
        let attn = extract_float_primitive(attn).ok()?;
        let v_h = extract_float_primitive(v_h).ok()?;
        let out = value_kernel_skeleton_from_primitives(attn, v_h).ok()?;
        let out = primitive_from_rocm::<B>(TensorPrimitive::Float(out)).ok()?;
        return Some(
            BurnTensor::<B, 3>::from_primitive(out).cast(<B::FloatElem as Element>::dtype()),
        );
    }

    #[cfg(not(feature = "rocm"))]
    {
        let _ = (attn, v_h);
        None
    }
}

fn rocm_decode_softmax<B: Backend<IntElem = i32> + 'static>(
    attn: &BurnTensor<B, 3>,
) -> Option<BurnTensor<B, 3>> {
    #[cfg(feature = "rocm")]
    {
        if !is_rocm_backend::<B>() || !rocm_decode_softmax_enabled() {
            return None;
        }

        let attn = primitive_to_rocm(attn.clone().cast(DType::F32).into_primitive()).ok()?;
        let attn = extract_float_primitive(attn).ok()?;
        let out = softmax_kernel_skeleton_from_primitives(attn).ok()?;
        let out = primitive_from_rocm::<B>(TensorPrimitive::Float(out)).ok()?;
        return Some(BurnTensor::<B, 3>::from_primitive(out));
    }

    #[cfg(not(feature = "rocm"))]
    {
        let _ = attn;
        None
    }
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
    let out = score_kernel_skeleton_from_primitives(q, k_t, scale)?;

    Ok(BurnTensor::<RocmBackend, 3>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

#[cfg(feature = "rocm")]
fn score_kernel_skeleton_from_primitives(
    q: CubeTensor<cubecl::hip::HipRuntime>,
    k_t: CubeTensor<cubecl::hip::HipRuntime>,
    scale: f32,
) -> Result<CubeTensor<cubecl::hip::HipRuntime>> {
    let q = into_contiguous(q);
    let k_t = into_contiguous(k_t);
    let q_shape = q.shape().as_slice().to_vec();
    let k_shape = k_t.shape().as_slice().to_vec();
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

    Ok(out)
}

#[cfg(feature = "rocm")]
fn value_kernel_skeleton_from_primitives(
    attn: CubeTensor<cubecl::hip::HipRuntime>,
    v_h: CubeTensor<cubecl::hip::HipRuntime>,
) -> Result<CubeTensor<cubecl::hip::HipRuntime>> {
    let attn = into_contiguous(attn);
    let v_h = into_contiguous(v_h);
    let attn_shape = attn.shape().as_slice().to_vec();
    let v_shape = v_h.shape().as_slice().to_vec();
    let out_shape = [attn_shape[0], attn_shape[1], v_shape[2]];
    let out = BurnTensor::<RocmBackend, 3>::zeros(out_shape, &attn.device).cast(DType::F32);
    let out = extract_float_primitive(out.into_primitive())?;

    let cube_dim = CubeDim::new(&attn.client, out_shape.iter().product::<usize>());
    let cube_count = cubecl::calculate_cube_count_elemwise(
        &attn.client,
        out_shape.iter().product::<usize>(),
        cube_dim,
    );

    value_skeleton_kernel::launch(
        &attn.client,
        cube_count,
        cube_dim,
        out.required_address_type(),
        attn.as_array_arg::<f32>(1),
        v_h.as_array_arg::<f32>(1),
        out.as_array_arg::<f32>(1),
        ScalarArg::new(attn_shape[1]),
        ScalarArg::new(attn_shape[2]),
        ScalarArg::new(v_shape[2]),
    )
    .map_err(|err| anyhow::anyhow!(err.to_string()))?;

    Ok(out)
}

#[cfg(feature = "rocm")]
fn softmax_kernel_skeleton_from_primitives(
    attn: CubeTensor<cubecl::hip::HipRuntime>,
) -> Result<CubeTensor<cubecl::hip::HipRuntime>> {
    let attn = into_contiguous(attn);
    let attn_shape = attn.shape().as_slice().to_vec();
    let out = BurnTensor::<RocmBackend, 3>::zeros(
        [attn_shape[0], attn_shape[1], attn_shape[2]],
        &attn.device,
    )
    .cast(DType::F32);
    let out = extract_float_primitive(out.into_primitive())?;

    let rows = attn_shape[0] * attn_shape[1];
    let cube_dim = CubeDim::new(&attn.client, rows);
    let cube_count = cubecl::calculate_cube_count_elemwise(&attn.client, rows, cube_dim);

    softmax_skeleton_kernel::launch(
        &attn.client,
        cube_count,
        cube_dim,
        out.required_address_type(),
        attn.as_array_arg::<f32>(1),
        out.as_array_arg::<f32>(1),
        ScalarArg::new(attn_shape[1]),
        ScalarArg::new(attn_shape[2]),
    )
    .map_err(|err| anyhow::anyhow!(err.to_string()))?;

    Ok(out)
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
fn primitive_to_rocm<B: Backend + 'static>(
    primitive: TensorPrimitive<B>,
) -> Result<TensorPrimitive<RocmBackend>> {
    let boxed: Box<dyn Any> = Box::new(primitive);
    boxed
        .downcast::<TensorPrimitive<RocmBackend>>()
        .map(|it| *it)
        .map_err(|_| anyhow::anyhow!("expected ROCm tensor primitive"))
}

#[cfg(feature = "rocm")]
fn primitive_from_rocm<B: Backend + 'static>(
    primitive: TensorPrimitive<RocmBackend>,
) -> Result<TensorPrimitive<B>> {
    let boxed: Box<dyn Any> = Box::new(primitive);
    boxed
        .downcast::<TensorPrimitive<B>>()
        .map(|it| *it)
        .map_err(|_| anyhow::anyhow!("failed to convert ROCm primitive back to backend tensor"))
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

#[cfg(feature = "rocm")]
#[cube(launch, address_type = "dynamic")]
fn value_skeleton_kernel(
    attn: &Array<f32>,
    v_h: &Array<f32>,
    out: &mut Array<f32>,
    groups: usize,
    ctx_len: usize,
    head_dim: usize,
) {
    if ABSOLUTE_POS >= out.len() {
        terminate!();
    }

    let d = ABSOLUTE_POS % head_dim;
    let row = ABSOLUTE_POS / head_dim;
    let group = row % groups;
    let kv_head = row / groups;
    let mut sum = 0.0;

    for ctx in 0..ctx_len {
        let attn_idx = (kv_head * groups + group) * ctx_len + ctx;
        let v_idx = (kv_head * ctx_len + ctx) * head_dim + d;
        sum += attn[attn_idx] * v_h[v_idx];
    }

    out[ABSOLUTE_POS] = sum;
}

#[cfg(feature = "rocm")]
#[cube(launch, address_type = "dynamic")]
fn softmax_skeleton_kernel(attn: &Array<f32>, out: &mut Array<f32>, groups: usize, ctx_len: usize) {
    let row = ABSOLUTE_POS;
    let rows = out.len() / ctx_len;
    if row >= rows {
        terminate!();
    }

    let _group = row % groups;
    let base = row * ctx_len;
    let mut max_val = attn[base];
    for ctx in 1..ctx_len {
        let val = attn[base + ctx];
        if val > max_val {
            max_val = val;
        }
    }

    let mut sum = 0.0;
    for ctx in 0..ctx_len {
        let ex = f32::exp(attn[base + ctx] - max_val);
        out[base + ctx] = ex;
        sum += ex;
    }

    for ctx in 0..ctx_len {
        out[base + ctx] /= sum;
    }
}
