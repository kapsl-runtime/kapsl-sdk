//! The cuBLAS matrix product the forward pass uses.

use crate::native::inner::BackendInner;
use cudarc::cublas::{CudaBlas, Gemm};
use cudarc::driver::CudaSlice;
use half::f16;
use kapsl_engine_api::EngineError;

impl BackendInner {
    // ── cuBLAS GEMM helper ────────────────────────────────────────────
    // C = weight^T · input  (cuBLAS column-major convention)
    //   weight [out_dim, in_dim] row-major  → treated as [in_dim, out_dim] column-major
    //   input  [in_dim, batch]  column-major (= [batch, in_dim] row-major)
    //   C      [out_dim, batch] column-major (= [batch, out_dim] row-major)

    pub(super) fn gemm(
        blas: &CudaBlas,
        out_dim: i32,
        batch: i32,
        in_dim: i32,
        weight: &CudaSlice<f16>,
        lda: i32,
        input: &CudaSlice<f16>,
        ldb: i32,
        out: &mut CudaSlice<f16>,
        ldc: i32,
        label: &str,
    ) -> Result<(), EngineError> {
        unsafe {
            blas.gemm(
                cudarc::cublas::GemmConfig {
                    transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                    transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                    m: out_dim,
                    n: batch,
                    k: in_dim,
                    alpha: f16::from_f32(1.0),
                    lda,
                    ldb,
                    beta: f16::from_f32(0.0),
                    ldc,
                },
                weight,
                input,
                out,
            )
            .map_err(|e| EngineError::backend(format!("{label} gemm: {e}")))
        }
    }
}
