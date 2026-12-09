//! Matrix products for the forward pass: cuBLAS for fp16 weights, the
//! fused dequantize-and-multiply kernel for quantized ones.

use crate::gguf_native::inner::{BackendInner, GpuWeight};
use cudarc::cublas::{CudaBlas, Gemm};
use cudarc::driver::{CudaSlice, CudaStream};
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_kernels::cuda_quant_kernels::{launch_q4_k_gemv, launch_q8_0_gemv, QuantGemvParams};
use std::sync::Arc;

impl BackendInner {
    // ── cuBLAS GEMM helper (fp16 weights) ────────────────────────────────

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

    // ── Dispatching GEMM — fp16 via cuBLAS, quantized via fused kernel ───

    pub(super) fn gemm_w(
        device: &Arc<CudaStream>,
        blas: &CudaBlas,
        out_dim: i32,
        batch: i32,
        in_dim: i32,
        weight: &GpuWeight,
        input: &CudaSlice<f16>,
        out: &mut CudaSlice<f16>,
        label: &str,
    ) -> Result<(), EngineError> {
        match weight {
            GpuWeight::F16(w) => Self::gemm(
                blas, out_dim, batch, in_dim, w, in_dim, input, in_dim, out, out_dim, label,
            ),
            GpuWeight::Q8_0(w) => launch_q8_0_gemv(
                device,
                &mut QuantGemvParams {
                    out,
                    w,
                    x: input,
                    m: out_dim as u32,
                    k: in_dim as u32,
                    b: batch as u32,
                },
            )
            .map_err(|e| EngineError::backend(format!("{label} q8_0: {e}"))),
            GpuWeight::Q4_K(w) => launch_q4_k_gemv(
                device,
                &mut QuantGemvParams {
                    out,
                    w,
                    x: input,
                    m: out_dim as u32,
                    k: in_dim as u32,
                    b: batch as u32,
                },
            )
            .map_err(|e| EngineError::backend(format!("{label} q4_k: {e}"))),
        }
    }
}
