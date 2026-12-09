//! Files beside the model: external tensor data and the stage files of
//! a pipeline model.

use crate::model_paths::find_model_asset;
use std::path::{Path, PathBuf};

pub(super) fn ensure_external_data_near_model(model_path: &Path, model_root: &Path) {
    let file_name = match model_path.file_name().and_then(|name| name.to_str()) {
        Some(name) => name,
        None => return,
    };
    let model_dir = match model_path.parent() {
        Some(dir) => dir,
        None => return,
    };

    let candidates = [format!("{file_name}_data"), format!("{file_name}.data")];

    for candidate in candidates {
        let expected = model_dir.join(&candidate);
        if expected.exists() {
            continue;
        }

        let src = find_model_asset(model_path, &candidate)
            .or_else(|| {
                let onnx_dir = model_root.join("onnx");
                let alt = onnx_dir.join(&candidate);
                alt.exists().then_some(alt)
            })
            .or_else(|| {
                let export_dir = model_root.join("onnx-export");
                let alt = export_dir.join(&candidate);
                alt.exists().then_some(alt)
            });

        let Some(src) = src else {
            continue;
        };

        if src == expected {
            continue;
        }

        if let Some(parent) = expected.parent() {
            if let Err(err) = std::fs::create_dir_all(parent) {
                log::warn!(
                    "Failed to create external data directory {}: {}",
                    parent.display(),
                    err
                );
                continue;
            }
        }

        let link_result = std::fs::hard_link(&src, &expected);
        if link_result.is_err() {
            if let Err(err) = std::fs::copy(&src, &expected) {
                log::warn!(
                    "Failed to place external data file {} (from {}): {}",
                    expected.display(),
                    src.display(),
                    err
                );
            } else {
                log::info!(
                    "Copied external data file {} from {}",
                    expected.display(),
                    src.display()
                );
            }
        } else {
            log::info!(
                "Linked external data file {} to {}",
                expected.display(),
                src.display()
            );
        }
    }
}

pub(super) fn has_dot_external_data(model_path: &Path) -> bool {
    let file_name = match model_path.file_name().and_then(|name| name.to_str()) {
        Some(name) => name,
        None => return false,
    };
    let model_dir = match model_path.parent() {
        Some(dir) => dir,
        None => return false,
    };
    model_dir.join(format!("{file_name}.data")).exists()
}

pub(super) fn resolve_stage_path(
    model_root: &Path,
    model_path: &Path,
    stage: &str,
) -> Option<PathBuf> {
    let candidate = PathBuf::from(stage);
    if candidate.is_absolute() {
        return candidate.exists().then_some(candidate);
    }

    let mut bases = Vec::new();
    if let Some(parent) = model_path.parent() {
        bases.push(parent.to_path_buf());
    }
    bases.push(model_root.to_path_buf());
    bases.push(model_root.join("onnx-export"));

    for base in bases {
        let path = base.join(stage);
        if path.exists() {
            return Some(path);
        }
    }

    None
}
