//! Model package manifests, extraction, caching, and raw-file loading.

use flate2::read::GzDecoder;
use fs2::available_space;
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use tar::Archive;
use tempfile::TempDir;
use thiserror::Error;

use crate::requirements::HardwareRequirements;
use kapsl_engine_api::{BinaryTensorPacket, NamedTensor};
use serde::{Deserialize, Serialize};

/// Schedule for a cron job: a fixed interval in seconds or a cron expression.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CronScheduleDef {
    /// Cron expression in `<sec> <min> <hour> <dom> <mon> <dow>` format.
    Expression(String),
    /// Fire every N seconds.
    Interval { interval_secs: u64 },
}

/// What to do when the scheduler queues are full at firing time.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CronOverflowPolicyDef {
    /// Skip this firing and increment `missed_count` (default).
    #[default]
    SkipIfBusy,
    /// Block until the queue has capacity.
    Block,
}

/// Scheduling priority for a cron job.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CronPriorityDef {
    /// Best-effort background priority (default).
    #[default]
    Throughput,
    /// Low-latency priority.
    LatencyCritical,
}

/// A cron job definition as declared in `metadata.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CronJobDef {
    /// Unique identifier for this job within the package.
    pub id: String,
    /// When to fire — interval in seconds or a cron expression.
    pub schedule: CronScheduleDef,
    /// The inference request sent each time the job fires.
    pub input: BinaryTensorPacket,
    /// Additional named inputs sent with each firing.
    #[serde(default)]
    pub additional_inputs: Vec<NamedTensor>,
    /// Scheduling priority (default: `throughput`).
    #[serde(default)]
    pub priority: CronPriorityDef,
    /// If `true`, route to CPU pool; otherwise GPU queues (default: `false`).
    #[serde(default)]
    pub force_cpu: bool,
    /// Behaviour when the scheduler is busy (default: `skip_if_busy`).
    #[serde(default)]
    pub overflow_policy: CronOverflowPolicyDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub project_name: String,
    /// Legacy combined backend selector. Kept for backward compatibility and
    /// still emitted by builds during the deprecation window. New packages also
    /// populate the orthogonal [`Manifest::format`] / [`Manifest::model_type`] /
    /// [`Manifest::task`] axes; readers prefer those when present and fall back
    /// to `framework`. See `ModelContract` for the contract a package declares.
    pub framework: String,
    pub version: String,
    pub created_at: String,
    pub model_file: String,

    /// Model file format / loader (`onnx`, `gguf`, `safetensors`). When absent,
    /// inferred from `framework`.
    #[serde(default)]
    pub format: Option<String>,
    /// Model capability class (`causal-lm`, `embedding`, `seq-classifier`,
    /// `seq2seq`, `opaque`). When absent, inferred from `framework`.
    #[serde(default)]
    pub model_type: Option<String>,
    /// Serving operation (`generate`, `embed`, `classify`, `rerank`, `forward`).
    /// When absent, inferred from `model_type`/`framework`.
    #[serde(default)]
    pub task: Option<String>,

    #[serde(default)]
    pub metadata: Option<yaml_serde::Value>,

    /// Hardware requirements for this model
    #[serde(default)]
    pub hardware_requirements: HardwareRequirements,

    /// Periodic inference jobs registered when this package is loaded.
    #[serde(default)]
    pub cron_jobs: Vec<CronJobDef>,
}

impl Manifest {
    /// The input front-end this package asks for, from
    /// `metadata.preprocess.kind` (`vision`, `audio`). `None` when the package
    /// declares no preprocessing, which means the model takes tensors directly.
    ///
    /// Only the kind is surfaced, not the rest of the block: the geometry and
    /// normalization belong to the server-side preprocessor, and a client that
    /// read them would be re-implementing it.
    pub fn preprocess_kind(&self) -> Option<String> {
        self.metadata
            .as_ref()?
            .get("preprocess")?
            .get("kind")?
            .as_str()
            .map(str::to_string)
    }
}

#[derive(Error, Debug)]
pub enum LoaderError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("YAML parsing error: {0}")]
    Yaml(#[from] yaml_serde::Error),
    #[error("JSON parsing error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Manifest not found in package")]
    ManifestMissing,
    #[error("package {package} references missing model file '{model_file}'")]
    ModelFileMissing {
        package: PathBuf,
        model_file: String,
    },
    #[error(
        "unsupported raw model format `{extension}` for {}; expected `.onnx`, `.gguf`, or `.safetensors`",
        path.display()
    )]
    UnsupportedRawModelFormat { path: PathBuf, extension: String },
    #[error(
        "insufficient disk space for model cache at {} (required_copy={}B available={}B reserved_free={}B cache_usage={}B cache_limit={})",
        cache_root.display(),
        required_copy_bytes,
        available_bytes,
        reserved_free_bytes,
        cache_usage_bytes,
        max_cache_bytes.map(|v| format!("{v}B")).unwrap_or_else(|| "none".to_string())
    )]
    InsufficientDiskSpace {
        cache_root: PathBuf,
        required_copy_bytes: u64,
        available_bytes: u64,
        reserved_free_bytes: u64,
        cache_usage_bytes: u64,
        max_cache_bytes: Option<u64>,
    },
}

pub struct PackageLoader {
    _temp_dir: Option<TempDir>,
    /// Where the package contents are. A fresh extraction directory that is
    /// removed with the loader, or, when `served_from_cache` is true, the model
    /// cache entry itself, which must be treated as read-only.
    pub extracted_path: PathBuf,
    pub manifest: Manifest,
    persisted_model_path: PathBuf,
    served_from_cache: bool,
}

impl PackageLoader {
    pub fn load(package_path: &Path) -> Result<Self, LoaderError> {
        // The key needs only the package file, so the cache is consulted before
        // a single byte is inflated. A multi-gigabyte package that is already
        // cached costs a few stats instead of a full gunzip and untar.
        let cache_root = resolve_model_cache_root(package_path);
        let cache_key = package_fingerprint(package_path);
        if let Some(key) = cache_key.as_deref() {
            if let Some(loader) = load_from_cache(package_path, &cache_root.join(key)) {
                return Ok(loader);
            }
        }

        let temp_dir = create_package_temp_dir(package_path)?;
        let extracted_path = temp_dir.path().to_path_buf();

        // Scoped so the archive's handle on the package is closed before
        // anything downstream touches the file — Windows refuses to delete an
        // open one, which is what discard_package_after_load would ask for.
        {
            let file = File::open(package_path)?;
            let tar = GzDecoder::new(file);
            let mut archive = Archive::new(tar);
            archive.unpack(&extracted_path)?;
        }

        log::info!("Extracted package to: {}", extracted_path.display());
        for entry in fs::read_dir(&extracted_path)? {
            let entry = entry?;
            let path = entry.path();
            let metadata = fs::metadata(&path)?;
            log::info!(
                "  - {} ({} bytes)",
                path.file_name().unwrap().to_string_lossy(),
                metadata.len()
            );
        }

        let manifest_path = extracted_path.join("metadata.json");
        if !manifest_path.exists() {
            return Err(LoaderError::ManifestMissing);
        }

        let manifest_file = File::open(manifest_path)?;
        let manifest: Manifest = match serde_json::from_reader(manifest_file) {
            Ok(m) => m,
            Err(e) => {
                return Err(LoaderError::Json(e));
            }
        };
        let model_relative_path = package_model_relative_path(&manifest.model_file)?;
        let model_path = extracted_path.join(&model_relative_path);
        if !model_path.exists() || !model_path.is_file() {
            return Err(LoaderError::ModelFileMissing {
                package: package_path.to_path_buf(),
                model_file: manifest.model_file.clone(),
            });
        }
        // A package rewritten while it was being unpacked no longer matches the
        // key taken before the unpack, so its entry is not recorded as complete.
        let entry_key = match cache_key {
            Some(key) if package_fingerprint(package_path).as_deref() == Some(key.as_str()) => {
                Some(key)
            }
            _ => None,
        };
        let persisted_model_path = persist_model_file(
            package_path,
            &model_relative_path,
            &extracted_path,
            &cache_root,
            entry_key.as_deref(),
        )?;

        // Only once the cache holds the model, and never before: the cached
        // copy is linked from the extracted temp directory rather than from the
        // archive, so this cannot take the bytes back out from under it.
        if discard_package_after_load() {
            match fs::remove_file(package_path) {
                Ok(()) => log::info!("Discarded package after load: {}", package_path.display()),
                Err(error) => log::warn!(
                    "Failed to discard package {}: {}",
                    package_path.display(),
                    error
                ),
            }
        }

        Ok(Self {
            _temp_dir: Some(temp_dir),
            extracted_path,
            manifest,
            persisted_model_path,
            served_from_cache: false,
        })
    }

    /// Creates a synthetic PackageLoader for a raw model file (e.g. `.gguf`, `.onnx`) that is
    /// not wrapped in a `.aimod` archive. The manifest is inferred from the file's extension.
    pub fn from_raw_file(model_path: &Path) -> Result<Self, LoaderError> {
        let ext = model_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let framework = match ext.as_str() {
            "gguf" => "gguf",
            "onnx" => "onnx",
            "safetensors" => "safetensors",
            _ => {
                return Err(LoaderError::UnsupportedRawModelFormat {
                    path: model_path.to_path_buf(),
                    extension: if ext.is_empty() {
                        "<none>".to_string()
                    } else {
                        format!(".{ext}")
                    },
                });
            }
        };

        let model_file_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
            .to_string();

        let manifest = Manifest {
            project_name: model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string(),
            framework: framework.to_string(),
            version: "1.0.0".to_string(),
            created_at: String::new(),
            model_file: model_file_name,
            format: None,
            model_type: None,
            task: None,
            metadata: None,
            hardware_requirements: HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        };

        let extracted_path = model_path.parent().unwrap_or(Path::new(".")).to_path_buf();

        // A dummy TempDir satisfies the struct contract without touching the actual model file.
        let temp_dir = tempfile::tempdir()?;

        Ok(Self {
            _temp_dir: Some(temp_dir),
            extracted_path,
            manifest,
            persisted_model_path: model_path.to_path_buf(),
            served_from_cache: false,
        })
    }

    /// Creates a synthetic PackageLoader for a directory that contains
    /// safetensors weight files (HuggingFace-style layout with `config.json`).
    ///
    /// Looks for `model.safetensors` or any `model-*-of-*.safetensors` shard.
    /// If none are found, falls back to `from_raw_file` on `metadata.json`
    /// inside the directory if present, or returns `ManifestMissing`.
    pub fn from_directory(dir: &Path) -> Result<Self, LoaderError> {
        if !dir.is_dir() {
            return Err(LoaderError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{} is not a directory", dir.display()),
            )));
        }

        // Prefer an explicit metadata.json if the user already wrote one.
        let metadata_path = dir.join("metadata.json");
        if metadata_path.exists() {
            // Reuse load() logic but for an already-extracted directory.
            let manifest_file = File::open(&metadata_path)?;
            let manifest: Manifest =
                serde_json::from_reader(manifest_file).map_err(LoaderError::Json)?;
            let temp_dir = tempfile::tempdir()?;
            let persisted = dir.join(&manifest.model_file);
            return Ok(Self {
                _temp_dir: Some(temp_dir),
                extracted_path: dir.to_path_buf(),
                manifest,
                persisted_model_path: persisted,
                served_from_cache: false,
            });
        }

        // Auto-detect safetensors shards.
        let has_safetensors = fs::read_dir(dir)?.any(|e| {
            e.ok()
                .and_then(|e| e.path().extension().map(|x| x == "safetensors"))
                .unwrap_or(false)
        });

        if has_safetensors {
            let project_name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
                .to_string();
            let manifest = Manifest {
                project_name,
                framework: "safetensors".to_string(),
                version: "1.0.0".to_string(),
                created_at: String::new(),
                // model_file is not used for directory-based loading but must
                // be non-empty for the struct to serialise cleanly.
                model_file: "model.safetensors".to_string(),
                format: None,
                model_type: None,
                task: None,
                metadata: None,
                hardware_requirements: HardwareRequirements::default(),
                cron_jobs: Vec::new(),
            };
            let temp_dir = tempfile::tempdir()?;
            return Ok(Self {
                _temp_dir: Some(temp_dir),
                extracted_path: dir.to_path_buf(),
                manifest,
                persisted_model_path: dir.to_path_buf(),
                served_from_cache: false,
            });
        }

        Err(LoaderError::ManifestMissing)
    }

    pub fn get_model_path(&self) -> PathBuf {
        self.persisted_model_path.clone()
    }

    /// True when the package was found in the model cache and nothing was
    /// extracted for this load.
    pub fn served_from_cache(&self) -> bool {
        self.served_from_cache
    }
}

#[derive(Debug, Clone, Copy)]
struct CachePolicy {
    max_cache_bytes: Option<u64>,
    reserved_free_bytes: u64,
}

impl CachePolicy {
    fn from_env() -> Self {
        Self {
            max_cache_bytes: read_bytes_env(
                &[
                    "KAPSL_MODEL_CACHE_MAX_BYTES",
                    "KAPSL_LITE_MODEL_CACHE_MAX_BYTES",
                ],
                &[
                    "KAPSL_MODEL_CACHE_MAX_MIB",
                    "KAPSL_LITE_MODEL_CACHE_MAX_MIB",
                ],
            ),
            reserved_free_bytes: read_bytes_env(
                &[
                    "KAPSL_MODEL_CACHE_RESERVED_FREE_BYTES",
                    "KAPSL_LITE_MODEL_CACHE_RESERVED_FREE_BYTES",
                ],
                &[
                    "KAPSL_MODEL_CACHE_RESERVED_FREE_MIB",
                    "KAPSL_LITE_MODEL_CACHE_RESERVED_FREE_MIB",
                ],
            )
            .unwrap_or(0),
        }
    }
}

#[derive(Debug, Clone)]
struct CacheEntry {
    path: PathBuf,
    bytes: u64,
    modified_ns: u128,
}

#[derive(Debug, Clone)]
struct ModelAsset {
    source_path: PathBuf,
    relative_path: PathBuf,
    source_size: u64,
}

fn package_model_relative_path(model_file: &str) -> Result<PathBuf, LoaderError> {
    let mut relative = PathBuf::new();
    for component in Path::new(model_file).components() {
        match component {
            Component::Normal(name) => relative.push(name),
            Component::CurDir => {}
            _ => {
                return Err(invalid_package_asset(
                    "model_file must stay inside the package",
                ))
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Err(invalid_package_asset("model_file must name a package file"));
    }
    Ok(relative)
}

fn invalid_package_asset(message: &str) -> LoaderError {
    LoaderError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    ))
}

/// Marks a cache entry as fully populated. It is written last, so an entry
/// without it is one a crashed or concurrent load is still filling.
const CACHE_COMPLETE_MARKER: &str = ".kapsl-complete";
const CACHE_LAYOUT: &[u8] = b"kapsl-package-layout-v2\0";

#[derive(Serialize, Deserialize)]
struct CacheCompletion {
    model_file: String,
    files: Vec<CachedFile>,
}

#[derive(Serialize, Deserialize)]
struct CachedFile {
    path: String,
    size: u64,
}

/// Identifies one version of one package file without reading its contents.
///
/// This is the key the loader files a package's cache entry under, so a caller
/// that needs to know whether a package changed since an earlier load (the
/// engine's wake path does) can compare two fingerprints instead of keeping its
/// own rule. Two fingerprints of one path are equal when the loader would find
/// the same cache entry.
///
/// Size and mtime alone are not enough: both survive a rewrite by anything that
/// preserves timestamps, and the old size-only comparison then served the
/// previous weights. So the key also takes the file's inode and change time
/// (userspace cannot set the latter) and the CRC32 and length that gzip stores
/// in the last eight bytes, which covers the whole uncompressed stream and
/// needs no platform support. The length field is the uncompressed size modulo
/// 2^32, so it wraps on a very large package; the CRC32 does not.
///
/// Only the first two and the last eight bytes of the file are read. The
/// trailer is what the writer stored: a body edited without updating it is not
/// seen here, only by a full unpack. Inode and change time exist on unix only,
/// and a change of either without a rewrite (`chmod`, `touch`, a rename) gives
/// a new fingerprint, which costs an unneeded extraction and never serves stale
/// data.
///
/// `None` when the file cannot be inspected.
pub fn package_fingerprint(package_path: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};

    let meta = fs::metadata(package_path).ok()?;
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        Some((meta.ino(), meta.ctime(), meta.ctime_nsec()))
    };
    #[cfg(not(unix))]
    let identity = None;

    let mut trailer = None;
    if meta.len() >= 18 {
        let mut file = File::open(package_path).ok()?;
        let mut magic = [0u8; 2];
        file.read_exact(&mut magic).ok()?;
        if magic == [0x1f, 0x8b] {
            let mut bytes = [0u8; 8];
            file.seek(SeekFrom::End(-8)).ok()?;
            file.read_exact(&mut bytes).ok()?;
            trailer = Some(bytes);
        }
    }
    Some(fingerprint_from_parts(
        package_path,
        meta.len(),
        modified_ns(&meta),
        identity,
        trailer,
    ))
}

/// The hash behind [`package_fingerprint`], split out so a test can vary one
/// signal while holding the others fixed. A change time cannot be forged on a
/// real file, so the trailer cannot be isolated any other way.
fn fingerprint_from_parts(
    package_path: &Path,
    len: u64,
    modified_ns: u128,
    identity: Option<(u64, i64, i64)>,
    trailer: Option<[u8; 8]>,
) -> String {
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    // The v2 prefix keeps entries from before completion markers existed, which
    // may be partial and were keyed without the fields below, out of use.
    hasher.update(CACHE_LAYOUT);
    hasher.update(package_path.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    hasher.update(len.to_le_bytes());
    hasher.update(modified_ns.to_le_bytes());
    if let Some((inode, ctime, ctime_nsec)) = identity {
        hasher.update(inode.to_le_bytes());
        hasher.update(ctime.to_le_bytes());
        hasher.update(ctime_nsec.to_le_bytes());
    }
    if let Some(trailer) = trailer {
        hasher.update(trailer);
    }
    hex::encode(&hasher.finalize()[..8])
}

/// Serves a package from a complete cache entry, or returns `None` so the
/// caller extracts. An entry that fails any check is a miss, never an error.
fn load_from_cache(package_path: &Path, cache_dir: &Path) -> Option<PackageLoader> {
    let marker = fs::read(cache_dir.join(CACHE_COMPLETE_MARKER)).ok()?;
    let completion: CacheCompletion = serde_json::from_slice(&marker).ok()?;
    for file in &completion.files {
        let meta = fs::metadata(cache_dir.join(&file.path)).ok()?;
        if !meta.is_file() || meta.len() != file.size {
            log::warn!(
                "Cached package entry {} no longer matches its record; extracting again",
                cache_dir.display()
            );
            return None;
        }
    }

    let manifest: Manifest =
        serde_json::from_reader(File::open(cache_dir.join("metadata.json")).ok()?).ok()?;
    if manifest.model_file != completion.model_file {
        return None;
    }
    let model_relative_path = package_model_relative_path(&manifest.model_file).ok()?;
    let model_path = cache_dir.join(&model_relative_path);
    if !model_path.is_file() {
        return None;
    }

    // Eviction goes by entry age, so a use has to count as one.
    if let Ok(entry) = File::open(cache_dir) {
        let _ = entry.set_modified(std::time::SystemTime::now());
    }
    log::info!(
        "Using cached package contents, skipping extraction: {}",
        cache_dir.display()
    );
    if discard_package_after_load() {
        match fs::remove_file(package_path) {
            Ok(()) => log::info!("Discarded package after load: {}", package_path.display()),
            Err(error) => log::warn!(
                "Failed to discard package {}: {}",
                package_path.display(),
                error
            ),
        }
    }

    Some(PackageLoader {
        _temp_dir: None,
        extracted_path: cache_dir.to_path_buf(),
        manifest,
        persisted_model_path: model_path,
        served_from_cache: true,
    })
}

fn persist_model_file(
    package_path: &Path,
    model_file: &Path,
    extracted_root: &Path,
    cache_root: &Path,
    entry_key: Option<&str>,
) -> Result<PathBuf, LoaderError> {
    // Without a usable key the entry still serves this load but is never
    // recorded as complete, so no later load can mistake it for a hit.
    let fallback_key;
    let key = match entry_key {
        Some(key) => key,
        None => {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            hasher.update(CACHE_LAYOUT);
            hasher.update(b"unkeyed\0");
            hasher.update(package_path.to_string_lossy().as_bytes());
            fallback_key = hex::encode(&hasher.finalize()[..8]);
            &fallback_key
        }
    };
    let cache_dir = cache_root.join(key);
    let cache_policy = CachePolicy::from_env();
    persist_model_assets(
        extracted_root,
        cache_root,
        &cache_dir,
        cache_policy,
        entry_key
            .is_some()
            .then(|| model_file.to_string_lossy().into_owned()),
    )?;
    Ok(cache_dir.join(model_file))
}

fn resolve_model_cache_root(package_path: &Path) -> PathBuf {
    for key in ["KAPSL_MODEL_CACHE_DIR", "KAPSL_LITE_MODEL_CACHE_DIR"] {
        if let Some(value) = std::env::var_os(key) {
            if !value.is_empty() {
                return PathBuf::from(value);
            }
        }
    }

    if let Some(parent) = package_path.parent() {
        return parent.join(".kapsl-model-cache");
    }

    std::env::temp_dir().join("kapsl-model-cache")
}

fn persist_model_assets(
    extracted_root: &Path,
    cache_root: &Path,
    cache_dir: &Path,
    cache_policy: CachePolicy,
    complete_for_model: Option<String>,
) -> Result<(), LoaderError> {
    fs::create_dir_all(cache_root)?;
    fs::create_dir_all(cache_dir)?;
    // Whatever record an earlier load left no longer describes this directory
    // once it starts changing.
    match fs::remove_file(cache_dir.join(CACHE_COMPLETE_MARKER)) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(LoaderError::Io(error)),
    }

    let assets = collect_model_assets(extracted_root)?;
    let required_copy_bytes = estimate_required_copy_bytes(&assets, cache_dir)?;

    enforce_cache_policy(
        cache_root,
        cache_dir,
        required_copy_bytes,
        cache_policy,
        |path| available_space(path),
    )?;

    for asset in &assets {
        link_or_copy_if_needed(
            &asset.source_path,
            asset.source_size,
            &cache_dir.join(&asset.relative_path),
        )?;
    }

    if let Some(model_file) = complete_for_model {
        let completion = CacheCompletion {
            model_file,
            files: assets
                .iter()
                .map(|asset| CachedFile {
                    path: asset.relative_path.to_string_lossy().into_owned(),
                    size: asset.source_size,
                })
                .collect(),
        };
        let staged = cache_dir.join(format!("{CACHE_COMPLETE_MARKER}.tmp"));
        fs::write(&staged, serde_json::to_vec(&completion)?)?;
        fs::rename(&staged, cache_dir.join(CACHE_COMPLETE_MARKER))?;
    }

    Ok(())
}

/// Adapters may use assets beside the model, above it, or in nested paths.
/// Preserve the package tree without knowing backend-specific filenames.
fn collect_model_assets(extracted_root: &Path) -> Result<Vec<ModelAsset>, LoaderError> {
    let mut assets = Vec::new();
    let mut directories = vec![extracted_root.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            let path = entry.path();
            if file_type.is_dir() {
                directories.push(path);
            } else if file_type.is_file() {
                assets.push(ModelAsset {
                    relative_path: path
                        .strip_prefix(extracted_root)
                        .expect("walked entry stays inside the extraction root")
                        .to_path_buf(),
                    source_path: path,
                    source_size: entry.metadata()?.len(),
                });
            } else {
                return Err(invalid_package_asset(
                    "package assets must be regular files or directories; symbolic links are unsupported",
                ));
            }
        }
    }
    assets.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    Ok(assets)
}

/// Upper bound on what admitting these assets to the cache will cost.
///
/// It assumes every asset is copied. Where the hard link in
/// `link_or_copy_if_needed` succeeds the real cost is nothing, so this can evict
/// more than it had to — an over-estimate that only ever frees space, which is
/// the harmless direction for a bound that guards against running out of it.
fn estimate_required_copy_bytes(
    assets: &[ModelAsset],
    cache_dir: &Path,
) -> Result<u64, LoaderError> {
    let mut required_bytes = 0u64;
    for asset in assets {
        let target_path = cache_dir.join(&asset.relative_path);
        if should_copy_file(asset.source_size, &target_path)? {
            required_bytes = required_bytes.saturating_add(asset.source_size);
        }
    }
    Ok(required_bytes)
}

fn should_copy_file(source_size: u64, target_path: &Path) -> Result<bool, LoaderError> {
    let metadata = match fs::metadata(target_path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(true),
        Err(error) => return Err(LoaderError::Io(error)),
    };

    if !metadata.is_file() {
        return Ok(true);
    }
    Ok(metadata.len() != source_size)
}

/// Places an extracted asset in the cache, preferring a hard link.
///
/// The source is the copy inside the package's temp directory, which is deleted
/// as soon as loading finishes, so the cache only needs the bytes to outlive it
/// — and a second link to the same inode does that without spending them twice.
/// It matters most where it is least visible: a container's writable layer is
/// often RAM, so a copy of a multi-gigabyte model is charged against the same
/// budget as the weights themselves.
///
/// Falling back to a copy is normal rather than exceptional. Hard links fail
/// across filesystems (`EXDEV`), which is exactly what a configured
/// `KAPSL_MODEL_CACHE_DIR` on another volume produces, and some filesystems
/// refuse them outright.
fn link_or_copy_if_needed(
    source_path: &Path,
    source_size: u64,
    target_path: &Path,
) -> Result<(), LoaderError> {
    if !should_copy_file(source_size, target_path)? {
        return Ok(());
    }
    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent)?;
    }
    // A stale entry of the wrong size is what got us here, and hard_link will
    // not overwrite.
    match fs::remove_file(target_path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(LoaderError::Io(error)),
    }

    if let Err(error) = fs::hard_link(source_path, target_path) {
        log::debug!(
            "Hard link {} -> {} failed ({}); copying instead",
            source_path.display(),
            target_path.display(),
            error
        );
        fs::copy(source_path, target_path)?;
    }
    Ok(())
}

/// Whether to delete the `.aimod` once its contents are safely in the cache.
///
/// Off by default: for anyone running `kapsl run --model ./my-model.aimod` the
/// package is their file, not a disposable artifact. It is opt-in for callers
/// that pulled the package solely to load it — a serverless runtime, say, whose
/// filesystem is RAM and which re-pulls on every cold start anyway. There the
/// package is pure overhead from the moment the cache is populated.
fn discard_package_after_load() -> bool {
    for key in [
        "KAPSL_DISCARD_PACKAGE_AFTER_LOAD",
        "KAPSL_LITE_DISCARD_PACKAGE_AFTER_LOAD",
    ] {
        let Ok(value) = std::env::var(key) else {
            continue;
        };
        return matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        );
    }
    false
}

fn enforce_cache_policy<F>(
    cache_root: &Path,
    protected_cache_dir: &Path,
    required_copy_bytes: u64,
    cache_policy: CachePolicy,
    mut query_available_space: F,
) -> Result<(), LoaderError>
where
    F: FnMut(&Path) -> std::io::Result<u64>,
{
    if cache_policy.max_cache_bytes.is_none() && cache_policy.reserved_free_bytes == 0 {
        return Ok(());
    }

    fs::create_dir_all(cache_root)?;
    let mut entries = load_cache_entries(cache_root, Some(protected_cache_dir))?;
    let mut cache_usage_bytes = directory_size_bytes(cache_root)?;

    loop {
        let available_bytes = query_available_space(cache_root)?;
        let required_available_bytes = cache_policy
            .reserved_free_bytes
            .saturating_add(required_copy_bytes);
        let free_ok = available_bytes >= required_available_bytes;
        let cap_ok = match cache_policy.max_cache_bytes {
            Some(max_bytes) => cache_usage_bytes.saturating_add(required_copy_bytes) <= max_bytes,
            None => true,
        };

        if free_ok && cap_ok {
            return Ok(());
        }

        let Some(entry) = entries.first().cloned() else {
            return Err(LoaderError::InsufficientDiskSpace {
                cache_root: cache_root.to_path_buf(),
                required_copy_bytes,
                available_bytes,
                reserved_free_bytes: cache_policy.reserved_free_bytes,
                cache_usage_bytes,
                max_cache_bytes: cache_policy.max_cache_bytes,
            });
        };
        entries.remove(0);
        remove_cache_entry(&entry.path)?;
        cache_usage_bytes = cache_usage_bytes.saturating_sub(entry.bytes);
    }
}

fn load_cache_entries(
    cache_root: &Path,
    protected_path: Option<&Path>,
) -> Result<Vec<CacheEntry>, LoaderError> {
    if !cache_root.exists() {
        return Ok(Vec::new());
    }

    let mut entries = Vec::new();
    for entry in fs::read_dir(cache_root)? {
        let entry = entry?;
        let path = entry.path();
        if protected_path.is_some_and(|protected| protected == path) {
            continue;
        }
        let metadata = entry.metadata()?;
        let bytes = if metadata.is_dir() {
            directory_size_bytes(&path)?
        } else if metadata.is_file() {
            metadata.len()
        } else {
            0
        };
        entries.push(CacheEntry {
            path,
            bytes,
            modified_ns: modified_ns(&metadata),
        });
    }

    entries.sort_by(|a, b| {
        a.modified_ns
            .cmp(&b.modified_ns)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(entries)
}

fn remove_cache_entry(path: &Path) -> Result<(), LoaderError> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(LoaderError::Io(error)),
    };

    if metadata.is_dir() {
        fs::remove_dir_all(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn directory_size_bytes(path: &Path) -> Result<u64, LoaderError> {
    let metadata = fs::metadata(path)?;
    if metadata.is_file() {
        return Ok(metadata.len());
    }
    if !metadata.is_dir() {
        return Ok(0);
    }

    let mut total = 0u64;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        total = total.saturating_add(directory_size_bytes(&entry.path())?);
    }
    Ok(total)
}

fn modified_ns(metadata: &fs::Metadata) -> u128 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

fn read_bytes_env(byte_keys: &[&str], mib_keys: &[&str]) -> Option<u64> {
    for key in byte_keys {
        if let Some(value) = optional_u64_env(key) {
            return Some(value);
        }
    }
    for key in mib_keys {
        if let Some(value_mib) = optional_u64_env(key) {
            return Some(value_mib.saturating_mul(1024 * 1024));
        }
    }
    None
}

fn optional_u64_env(key: &str) -> Option<u64> {
    let value = std::env::var(key).ok()?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn create_package_temp_dir(package_path: &Path) -> Result<TempDir, LoaderError> {
    let mut candidate_roots = Vec::new();

    if let Some(configured_root) = configured_package_temp_root() {
        candidate_roots.push(configured_root);
    }
    if let Some(parent_dir) = package_path.parent() {
        candidate_roots.push(parent_dir.join(".kapsl-package-tmp"));
    }

    for root in candidate_roots {
        if let Err(error) = fs::create_dir_all(&root) {
            log::warn!(
                "Failed to create package temp directory {}: {}",
                root.display(),
                error
            );
            continue;
        }
        match TempDir::new_in(&root) {
            Ok(temp_dir) => return Ok(temp_dir),
            Err(error) => log::warn!(
                "Failed to create package temp dir in {}: {}",
                root.display(),
                error
            ),
        }
    }

    Ok(TempDir::new()?)
}

fn configured_package_temp_root() -> Option<PathBuf> {
    for key in ["KAPSL_PACKAGE_TMP_DIR", "KAPSL_LITE_PACKAGE_TMP_DIR"] {
        let Some(value) = std::env::var_os(key) else {
            continue;
        };
        if value.is_empty() {
            continue;
        }
        return Some(PathBuf::from(value));
    }
    None
}

#[path = "loader_tests.rs"]
mod loader_tests;
