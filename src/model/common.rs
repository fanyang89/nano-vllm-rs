use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use burn::tensor::activation::silu;
use burn::tensor::{DType, Element, Tensor, TensorData, backend::Backend};
use candle_core::Module;
use candle_core::quantized::{QMatMul, QTensor};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

pub(crate) struct TensorBuffer {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub(crate) trait WeightRepo: Send + Sync {
    fn tensor_data(&self, key: &str) -> Result<TensorBuffer>;

    fn quantized_tensor(&self, _key: &str) -> Result<Option<Arc<QTensor>>> {
        Ok(None)
    }
}

pub(crate) fn linear_2d<B: Backend>(x: &Tensor<B, 2>, w_out_in: &Tensor<B, 2>) -> Tensor<B, 2> {
    x.clone()
        .cast(DType::F32)
        .matmul(w_out_in.clone().cast(DType::F32).transpose())
        .cast(native_float_dtype::<B>())
}

pub(crate) enum LinearWeight<B: Backend> {
    Dense(Tensor<B, 2>),
    #[cfg(feature = "cpu")]
    CpuQuantized(CpuQuantizedLinear),
}

#[cfg(feature = "cpu")]
pub(crate) struct CpuQuantizedLinear {
    qmatmul: QMatMul,
    out_features: usize,
}

#[cfg(feature = "cpu")]
impl CpuQuantizedLinear {
    pub(crate) fn from_qtensor(qtensor: Arc<QTensor>) -> Result<Self> {
        let dims = qtensor.shape().dims().to_vec();
        ensure!(
            dims.len() == 2,
            "expected rank-2 quantized tensor, got {dims:?}"
        );
        Ok(Self {
            qmatmul: QMatMul::from_arc(qtensor)?,
            out_features: dims[0],
        })
    }
}

pub(crate) fn linear_2d_with_weight<B: Backend + 'static>(
    x: &Tensor<B, 2>,
    weight: &LinearWeight<B>,
) -> Result<Tensor<B, 2>> {
    match weight {
        LinearWeight::Dense(weight) => Ok(linear_2d(x, weight)),
        #[cfg(feature = "cpu")]
        LinearWeight::CpuQuantized(weight) => cpu_quantized_linear_2d::<B>(x, weight),
    }
}

pub(crate) fn linear_weight_from_repo<B: Backend + 'static>(
    repo: &dyn WeightRepo,
    key: &str,
    device: &B::Device,
) -> Result<LinearWeight<B>> {
    #[cfg(feature = "cpu")]
    if is_cpu_backend::<B>() {
        if let Some(qtensor) = repo.quantized_tensor(key)? {
            return Ok(LinearWeight::CpuQuantized(
                CpuQuantizedLinear::from_qtensor(qtensor)?,
            ));
        }
    }

    Ok(LinearWeight::Dense(tensor2_from_repo::<B>(
        repo, key, device,
    )?))
}

#[cfg(feature = "cpu")]
fn cpu_quantized_linear_2d<B: Backend + 'static>(
    x: &Tensor<B, 2>,
    weight: &CpuQuantizedLinear,
) -> Result<Tensor<B, 2>> {
    ensure!(
        is_cpu_backend::<B>(),
        "quantized GGUF linear path only supports the CPU backend"
    );

    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "expected rank-2 activations");
    let rows = dims[0];
    let cols = dims[1];

    let input = x
        .clone()
        .cast(DType::F32)
        .to_data()
        .to_vec::<f32>()
        .context("failed to read CPU activations for quantized matmul")?;
    let candle_x = candle_core::Tensor::from_vec(input, (rows, cols), &candle_core::Device::Cpu)
        .context("failed to convert activations into candle tensor")?;
    let output = weight
        .qmatmul
        .forward(&candle_x)
        .context("quantized GGUF matmul failed")?
        .to_dtype(candle_core::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
        .context("failed to read quantized matmul output")?;
    let device = x.device();
    tensor2_from_f32_data::<B>(output, [rows, weight.out_features], &device)
}

#[cfg(feature = "cpu")]
pub(crate) fn is_cpu_backend<B: Backend + 'static>() -> bool {
    std::any::TypeId::of::<B>() == std::any::TypeId::of::<crate::backend::CpuBackend>()
}

#[cfg(not(feature = "cpu"))]
pub(crate) fn is_cpu_backend<B: Backend + 'static>() -> bool {
    false
}

pub(crate) fn native_float_dtype<B: Backend>() -> DType {
    <B::FloatElem as Element>::dtype()
}

pub(crate) fn rms_norm_2d<B: Backend>(
    x: &Tensor<B, 2>,
    weight: &Tensor<B, 1>,
    eps: f64,
) -> Result<Tensor<B, 2>> {
    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "rms_norm_2d expects rank-2");
    let h = dims[1];
    ensure!(
        weight.shape().as_slice() == [h],
        "rms_norm_2d weight mismatch"
    );
    let dtype = native_float_dtype::<B>();
    let x_f32 = x.clone().cast(DType::F32);
    let weight_f32 = weight.clone().cast(DType::F32);
    let inv = x_f32
        .clone()
        .powf_scalar(2.0)
        .mean_dim(1)
        .add_scalar(eps as f32)
        .sqrt()
        .recip();
    let w = weight_f32.unsqueeze_dim::<2>(0);
    Ok((x_f32 * inv * w).cast(dtype))
}

pub(crate) fn rms_norm_3d<B: Backend>(
    x: &Tensor<B, 3>,
    weight: &Tensor<B, 1>,
    eps: f64,
) -> Result<Tensor<B, 3>> {
    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 3, "rms_norm_3d expects rank-3");
    let d = dims[2];
    ensure!(
        weight.shape().as_slice() == [d],
        "rms_norm_3d weight mismatch"
    );
    let dtype = native_float_dtype::<B>();
    let x_f32 = x.clone().cast(DType::F32);
    let weight_f32 = weight.clone().cast(DType::F32);
    let inv = x_f32
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(eps as f32)
        .sqrt()
        .recip();
    let w = weight_f32.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
    Ok((x_f32 * inv * w).cast(dtype))
}

pub(crate) fn silu_and_mul_2d<B: Backend>(x: &Tensor<B, 2>) -> Result<Tensor<B, 2>> {
    let dims = x.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "silu_and_mul expects rank-2");
    let n = dims[0];
    let d2 = dims[1];
    ensure!(d2 % 2 == 0, "silu_and_mul last dim must be even");
    let d = d2 / 2;
    let gate = x.clone().slice([0..n, 0..d]);
    let up = x.clone().slice([0..n, d..d2]);
    Ok(silu(gate) * up)
}

pub(crate) fn split_qkv<B: Backend>(
    qkv: &Tensor<B, 2>,
    q_size: usize,
    kv_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<(Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>)> {
    let dims = qkv.shape().as_slice().to_vec();
    ensure!(dims.len() == 2, "qkv must be rank-2");
    let n = dims[0];
    ensure!(dims[1] == q_size + kv_size + kv_size, "qkv width mismatch");

    Ok((
        qkv.clone()
            .slice([0..n, 0..q_size])
            .reshape([n, num_heads, head_dim]),
        qkv.clone()
            .slice([0..n, q_size..q_size + kv_size])
            .reshape([n, num_kv_heads, head_dim]),
        qkv.clone()
            .slice([0..n, q_size + kv_size..q_size + kv_size + kv_size])
            .reshape([n, num_kv_heads, head_dim]),
    ))
}

pub(crate) fn tensor1_from_repo<B: Backend>(
    repo: &dyn WeightRepo,
    key: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let buffer = repo.tensor_data(key)?;
    ensure!(
        buffer.shape.len() == 1,
        "expected rank-1 tensor for {key}, got {:?}",
        buffer.shape
    );
    Ok(Tensor::<B, 1>::from_data(
        TensorData::new(buffer.data, [buffer.shape[0]]),
        (device, <B::FloatElem as Element>::dtype()),
    ))
}

pub(crate) fn tensor2_from_repo<B: Backend>(
    repo: &dyn WeightRepo,
    key: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let buffer = repo.tensor_data(key)?;
    ensure!(
        buffer.shape.len() == 2,
        "expected rank-2 tensor for {key}, got {:?}",
        buffer.shape
    );
    tensor2_from_f32_data::<B>(buffer.data, [buffer.shape[0], buffer.shape[1]], device)
}

pub(crate) fn tensor2_transposed_from_repo<B: Backend>(
    repo: &dyn WeightRepo,
    key: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let buffer = repo.tensor_data(key)?;
    ensure!(
        buffer.shape.len() == 2,
        "expected rank-2 tensor for {key}, got {:?}",
        buffer.shape
    );
    let rows = buffer.shape[0];
    let cols = buffer.shape[1];
    let mut transposed = vec![0.0f32; buffer.data.len()];
    for row in 0..rows {
        let src = row * cols;
        for col in 0..cols {
            transposed[col * rows + row] = buffer.data[src + col];
        }
    }
    tensor2_from_f32_data::<B>(transposed, [cols, rows], device)
}

pub(crate) fn cat_tensor1_from_repo<B: Backend>(
    repo: &dyn WeightRepo,
    keys: &[String],
    shape: [usize; 1],
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let mut data = Vec::new();
    for key in keys {
        let buffer = repo.tensor_data(key)?;
        ensure!(
            buffer.shape.len() == 1,
            "expected rank-1 tensor for {key}, got {:?}",
            buffer.shape
        );
        data.extend(buffer.data);
    }
    Ok(Tensor::<B, 1>::from_data(
        TensorData::new(data, shape),
        (device, <B::FloatElem as Element>::dtype()),
    ))
}

pub(crate) fn cat_tensor2_from_repo<B: Backend>(
    repo: &dyn WeightRepo,
    keys: &[String],
    shape: [usize; 2],
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let mut data = Vec::new();
    for key in keys {
        let buffer = repo.tensor_data(key)?;
        ensure!(
            buffer.shape.len() == 2,
            "expected rank-2 tensor for {key}, got {:?}",
            buffer.shape
        );
        data.extend(buffer.data);
    }
    tensor2_from_f32_data::<B>(data, shape, device)
}

pub(crate) struct SafetensorRepo {
    files: Vec<SafeTensors<'static>>,
}

impl SafetensorRepo {
    pub(crate) fn from_model_dir(model_path: &std::path::Path) -> Result<Self> {
        let mut safetensors_files: Vec<_> = std::fs::read_dir(model_path)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        safetensors_files.sort();
        ensure!(
            !safetensors_files.is_empty(),
            "no .safetensors file found under {}",
            model_path.display()
        );

        let mut files = Vec::with_capacity(safetensors_files.len());
        for file in safetensors_files {
            let bytes = std::fs::read(&file)
                .with_context(|| format!("failed to read safetensors file {}", file.display()))?;
            let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            files.push(SafeTensors::deserialize(leaked).context("invalid safetensors")?);
        }
        Ok(Self { files })
    }

    pub(crate) fn tensor_view(&self, key: &str) -> Result<TensorView<'_>> {
        for file in &self.files {
            if let Ok(v) = file.tensor(key) {
                return Ok(v);
            }
        }
        Err(anyhow!("missing tensor key: {key}"))
    }
    pub(crate) fn tensor1<B: Backend>(
        &self,
        key: &str,
        device: &B::Device,
    ) -> Result<Tensor<B, 1>> {
        let view = self.tensor_view(key)?;
        tensor_from_view_1d::<B>(view, device)
    }

    pub(crate) fn tensor2<B: Backend>(
        &self,
        key: &str,
        device: &B::Device,
    ) -> Result<Tensor<B, 2>> {
        let view = self.tensor_view(key)?;
        tensor_from_view_2d::<B>(view, device)
    }

    pub(crate) fn tensor2_transposed<B: Backend>(
        &self,
        key: &str,
        device: &B::Device,
    ) -> Result<Tensor<B, 2>> {
        let view = self.tensor_view(key)?;
        tensor_from_view_2d_transposed::<B>(view, device)
    }

    pub(crate) fn cat_tensor1<B: Backend>(
        &self,
        keys: &[String],
        shape: [usize; 1],
        device: &B::Device,
    ) -> Result<Tensor<B, 1>> {
        let mut data = Vec::new();
        for key in keys {
            let view = self.tensor_view(key)?;
            data.extend(view_to_f32_vec(view)?);
        }
        Ok(Tensor::<B, 1>::from_data(
            TensorData::new(data, shape),
            (device, <B::FloatElem as Element>::dtype()),
        ))
    }

    pub(crate) fn cat_tensor2<B: Backend>(
        &self,
        keys: &[String],
        shape: [usize; 2],
        device: &B::Device,
    ) -> Result<Tensor<B, 2>> {
        let mut data = Vec::new();
        for key in keys {
            let view = self.tensor_view(key)?;
            data.extend(view_to_f32_vec(view)?);
        }
        tensor2_from_f32_data::<B>(data, shape, device)
    }
}

impl WeightRepo for SafetensorRepo {
    fn tensor_data(&self, key: &str) -> Result<TensorBuffer> {
        let view = self.tensor_view(key)?;
        Ok(TensorBuffer {
            shape: view.shape().to_vec(),
            data: view_to_f32_vec(view)?,
        })
    }
}

pub(crate) fn tensor_from_view_1d<B: Backend>(
    view: TensorView<'_>,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let shape = view.shape().to_vec();
    ensure!(
        shape.len() == 1,
        "expected rank-1 tensor, got shape {shape:?}"
    );
    let data = view_to_f32_vec(view)?;
    Ok(Tensor::<B, 1>::from_data(
        TensorData::new(data, [shape[0]]),
        (device, <B::FloatElem as Element>::dtype()),
    ))
}

pub(crate) fn tensor_from_view_2d<B: Backend>(
    view: TensorView<'_>,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let shape = view.shape().to_vec();
    ensure!(
        shape.len() == 2,
        "expected rank-2 tensor, got shape {shape:?}"
    );
    let data = view_to_f32_vec(view)?;
    tensor2_from_f32_data::<B>(data, [shape[0], shape[1]], device)
}

pub(crate) fn tensor_from_view_2d_transposed<B: Backend>(
    view: TensorView<'_>,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let shape = view.shape().to_vec();
    ensure!(
        shape.len() == 2,
        "expected rank-2 tensor, got shape {shape:?}"
    );
    let rows = shape[0];
    let cols = shape[1];
    let data = view_to_f32_vec(view)?;
    let mut transposed = vec![0.0f32; data.len()];
    for row in 0..rows {
        let src = row * cols;
        for col in 0..cols {
            transposed[col * rows + row] = data[src + col];
        }
    }
    tensor2_from_f32_data::<B>(transposed, [cols, rows], device)
}

pub(crate) fn tensor2_from_f32_data<B: Backend>(
    data: Vec<f32>,
    shape: [usize; 2],
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    Ok(Tensor::<B, 2>::from_data(
        TensorData::new(data, shape),
        (device, <B::FloatElem as Element>::dtype()),
    ))
}

pub(crate) fn view_to_f32_vec(view: TensorView<'_>) -> Result<Vec<f32>> {
    match view.dtype() {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(view.data().len() / 4);
            for chunk in view.data().chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for chunk in view.data().chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for chunk in view.data().chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => Err(anyhow!("unsupported dtype in safetensors: {other:?}")),
    }
}
