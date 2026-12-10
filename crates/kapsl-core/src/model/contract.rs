//! The model contract: what a model package asks a backend to serve.
//!
//! A package declares a model format, a model type and a task. The engine
//! matches that contract against the `formats`, `model_types` and `tasks` of
//! the installed backend packs; nothing here names a backend. Older packages
//! declare only the legacy `framework`, which fills in the missing axes.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::loader::Manifest;

/// What a model is and what it is served for: the three axes a backend pack
/// is matched on.
///
/// Values are trimmed and lower case. They are not checked against a fixed
/// list: a pack may serve any format, model type or task it declares.
#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub struct ModelContract {
    /// Model file format, for example `gguf` or `onnx`.
    pub format: String,
    /// Model capability class, for example `causal-lm` or `embedding`.
    pub model_type: String,
    /// Serving operation, for example `generate` or `embed`.
    pub task: String,
}

impl ModelContract {
    /// The contract a manifest declares: its explicit `format`, `model_type`
    /// and `task`, with the legacy `framework` filling the missing axes.
    pub fn from_manifest(manifest: &Manifest) -> Self {
        Self {
            format: effective_format(manifest),
            model_type: effective_model_type(manifest),
            task: effective_task(manifest),
        }
    }

    /// Check that every axis is a contract value: a lower-case letter or
    /// digit, then lower-case letters, digits, `.`, `_` or `-`. These are
    /// the values a pack manifest can list.
    pub fn validate(&self) -> Result<(), String> {
        for (axis, value) in [
            ("format", &self.format),
            ("model_type", &self.model_type),
            ("task", &self.task),
        ] {
            if !is_contract_value(value) {
                return Err(format!(
                    "{axis} `{value}` is not a contract value: expected a lower-case letter or \
                     digit, then lower-case letters, digits, '.', '_' or '-'"
                ));
            }
        }
        Ok(())
    }
}

impl fmt::Display for ModelContract {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "format={} model_type={} task={}",
            self.format, self.model_type, self.task
        )
    }
}

/// `^[a-z0-9][a-z0-9._-]*$`, the pattern of the backend contract's
/// `formats`, `model_types` and `tasks`.
fn is_contract_value(value: &str) -> bool {
    let mut chars = value.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
}

fn norm(value: &Option<String>) -> Option<String> {
    value
        .as_deref()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
}

/// Effective model file format: the explicit `format`, else inferred from the
/// legacy `framework`.
pub fn effective_format(manifest: &Manifest) -> String {
    if let Some(f) = norm(&manifest.format) {
        return f;
    }
    let framework = manifest.framework.trim().to_ascii_lowercase();
    match framework.as_str() {
        "gguf" => "gguf",
        "native" | "safetensors" => "safetensors",
        "llm" | "onnx" => "onnx",
        // Preserve the unknown value so resolution/validation can fail closed.
        _ => framework.as_str(),
    }
    .to_string()
}

/// Effective model capability class: explicit `model_type`, else inferred from
/// the legacy `framework`.
pub fn effective_model_type(manifest: &Manifest) -> String {
    if let Some(t) = norm(&manifest.model_type) {
        return t;
    }
    match manifest.framework.trim().to_ascii_lowercase().as_str() {
        "gguf" | "llm" => "causal-lm",
        // onnx / safetensors / native / unknown: we don't model the architecture.
        _ => "opaque",
    }
    .to_string()
}

/// Effective serving operation: explicit `task`, else defaulted from the
/// effective model type.
pub fn effective_task(manifest: &Manifest) -> String {
    if let Some(t) = norm(&manifest.task) {
        return t;
    }
    match effective_model_type(manifest).as_str() {
        "causal-lm" => "generate",
        "embedding" => "embed",
        "seq-classifier" => "classify",
        "detector" => "detect",
        "asr" => "transcribe",
        "seq2seq" => "generate",
        _ => "forward",
    }
    .to_string()
}

#[cfg(test)]
#[path = "contract_tests.rs"]
mod contract_tests;
