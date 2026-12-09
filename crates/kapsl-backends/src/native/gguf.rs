//! GGUF-native backend: GGUF loading, llama.cpp tokenization, and custom kernels.
//!
//! Differs from `GgufBackend` (which delegates all compute to llama.cpp):
//! llama.cpp is used **only** for tokenization; the full transformer forward pass
//! runs through kapsl's own paged-attention CUDA kernels, exactly as `NativeBackend`
//! does for safetensors models.
//!
//! Input / output contract (matches `GgufBackend`):
//!   input  — `dtype = Uint8`, shape `[len]`, data = UTF-8 prompt bytes
//!   output — `dtype = Uint8`, shape `[len]`, data = UTF-8 generated text bytes

#[cfg(feature = "gguf-native")]
#[path = "gguf/mod.rs"]
mod inner;

#[cfg(feature = "gguf-native")]
pub use inner::GgufNativeBackend;
