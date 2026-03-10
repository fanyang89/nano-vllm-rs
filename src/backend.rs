use burn::tensor::backend::Backend;
#[cfg(feature = "rocm")]
use std::any::TypeId;

#[cfg(feature = "cpu")]
pub type CpuBackend = burn_ndarray::NdArray<f32, i32, i8>;

#[cfg(feature = "cuda")]
pub type CudaBackend = burn_cuda::Cuda<half::bf16, i32>;

#[cfg(feature = "rocm")]
pub type RocmBackend = burn_rocm::Rocm<half::bf16, i32, u8>;

pub trait NanoBackend: Backend<IntElem = i32> {}

impl<B> NanoBackend for B where B: Backend<IntElem = i32> {}

pub trait BackendMemoryKind {
    const IS_CUDA: bool;
}

#[cfg(feature = "cpu")]
impl BackendMemoryKind for CpuBackend {
    const IS_CUDA: bool = false;
}

#[cfg(feature = "cuda")]
impl BackendMemoryKind for CudaBackend {
    const IS_CUDA: bool = true;
}

#[cfg(feature = "rocm")]
impl BackendMemoryKind for RocmBackend {
    const IS_CUDA: bool = false;
}

#[cfg(feature = "rocm")]
pub fn is_rocm_backend<B: Backend + 'static>() -> bool {
    TypeId::of::<B>() == TypeId::of::<RocmBackend>()
}

#[cfg(not(feature = "rocm"))]
pub fn is_rocm_backend<B: Backend + 'static>() -> bool {
    false
}
