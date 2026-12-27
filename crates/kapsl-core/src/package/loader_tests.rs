//! Tests for package and raw-model loading.

#[cfg(test)]
mod tests {
    use super::super::{
        fingerprint_from_parts, package_fingerprint, LoaderError, Manifest, PackageLoader,
    };
    use crate::HardwareRequirements;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};
    use tar::Builder;
    use tempfile::TempDir;

    fn build_package(entries: Vec<(&str, Vec<u8>)>) -> (TempDir, PathBuf) {
        let temp_dir = tempfile::tempdir().expect("create temp dir");
        let tar_path = temp_dir.path().join("package.tar.gz");
        let tar_file = File::create(&tar_path).expect("create tar.gz");
        let encoder = GzEncoder::new(tar_file, Compression::default());
        let mut builder = Builder::new(encoder);

        for (path, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_path(path).expect("set path");
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append(&header, data.as_slice()).expect("append");
        }

        let encoder = builder.into_inner().expect("finish tar builder");
        encoder.finish().expect("finish gzip");

        (temp_dir, tar_path)
    }

    fn default_manifest(model_file: &str) -> Manifest {
        Manifest {
            project_name: "test-project".to_string(),
            framework: "onnx".to_string(),
            version: "1.0.0".to_string(),
            created_at: "2024-01-01T00:00:00Z".to_string(),
            model_file: model_file.to_string(),
            format: None,
            model_type: None,
            task: None,
            metadata: None,
            hardware_requirements: HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        }
    }

    fn env_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn clear_model_cache_env() {
        for key in [
            "KAPSL_MODEL_CACHE_DIR",
            "KAPSL_MODEL_CACHE_MAX_BYTES",
            "KAPSL_MODEL_CACHE_MAX_MIB",
            "KAPSL_MODEL_CACHE_RESERVED_FREE_BYTES",
            "KAPSL_MODEL_CACHE_RESERVED_FREE_MIB",
            "KAPSL_LITE_MODEL_CACHE_DIR",
            "KAPSL_LITE_MODEL_CACHE_MAX_BYTES",
            "KAPSL_LITE_MODEL_CACHE_MAX_MIB",
            "KAPSL_LITE_MODEL_CACHE_RESERVED_FREE_BYTES",
            "KAPSL_LITE_MODEL_CACHE_RESERVED_FREE_MIB",
            "KAPSL_DISCARD_PACKAGE_AFTER_LOAD",
            "KAPSL_LITE_DISCARD_PACKAGE_AFTER_LOAD",
        ] {
            std::env::remove_var(key);
        }
    }

    /// Builds a package at a caller-chosen path so a test can watch what
    /// happens to the file itself.
    fn build_package_at(package_path: &Path, model_bytes: Vec<u8>) {
        build_package_at_with(package_path, model_bytes, Compression::default());
    }

    fn build_package_at_with(package_path: &Path, model_bytes: Vec<u8>, level: Compression) {
        let manifest = default_manifest("model.onnx");
        let manifest_bytes = serde_json::to_vec(&manifest).expect("serialize manifest");
        let tar_file = File::create(package_path).expect("create tar.gz");
        let encoder = GzEncoder::new(tar_file, level);
        let mut builder = Builder::new(encoder);

        for (path, data) in [
            ("metadata.json", manifest_bytes),
            ("model.onnx", model_bytes),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_path(path).expect("set path");
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append(&header, data.as_slice()).expect("append");
        }

        let encoder = builder.into_inner().expect("finish tar builder");
        encoder.finish().expect("finish gzip");
    }

    #[test]
    fn test_load_success() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let manifest = default_manifest("model.onnx");
        let manifest_bytes = serde_json::to_vec(&manifest).expect("serialize manifest");
        let model_bytes = vec![1u8, 2u8, 3u8];

        let (_temp_dir, package_path) = build_package(vec![
            ("metadata.json", manifest_bytes),
            ("model.onnx", model_bytes),
        ]);

        let loader = PackageLoader::load(&package_path).expect("load package");
        assert_eq!(loader.manifest.project_name, "test-project");
        assert_eq!(loader.manifest.model_file, "model.onnx");

        let model_path = loader.get_model_path();
        assert!(Path::new(&model_path).exists());
    }

    #[test]
    fn raw_loader_rejects_formats_that_are_not_runtime_backends() {
        for name in ["model.pt", "model.pth", "saved_model.pb", "model.bin"] {
            let result = PackageLoader::from_raw_file(Path::new(name));
            assert!(
                matches!(result, Err(LoaderError::UnsupportedRawModelFormat { .. })),
                "{name} must fail before it can be treated as ONNX"
            );
        }
    }

    #[test]
    fn nested_model_keeps_complete_package_layout_after_loader_drop() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();
        let manifest = default_manifest("graphs/decoder/model.onnx");
        let files = [
            ("graphs/decoder/model.onnx", b"model".as_slice()),
            (
                "graphs/decoder/data/weights.bin",
                b"external weights".as_slice(),
            ),
            ("tokenizer.json", b"root tokenizer".as_slice()),
            ("config.json", b"root config".as_slice()),
            ("alternate/tokenizer.json", b"other tokenizer".as_slice()),
        ];
        let mut entries = vec![(
            "metadata.json",
            serde_json::to_vec(&manifest).expect("serialize manifest"),
        )];
        entries.extend(files.iter().map(|(path, bytes)| (*path, bytes.to_vec())));
        let (_package_dir, package_path) = build_package(entries);
        let loader = PackageLoader::load(&package_path).expect("load nested package");
        let model_path = loader.get_model_path();
        assert!(model_path.ends_with("graphs/decoder/model.onnx"));
        let root = model_path
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_owned();
        drop(loader);
        std::fs::remove_file(&package_path).expect("remove original archive");
        for (path, bytes) in files {
            assert_eq!(std::fs::read(root.join(path)).expect(path), bytes);
        }
        let reloaded = PackageLoader::from_directory(&root).expect("reload persisted package");
        assert_eq!(reloaded.get_model_path(), model_path);
    }

    #[test]
    fn cache_admission_counts_assets_outside_the_model_directory() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();
        let manifest = default_manifest("graphs/model.onnx");
        let (_package_dir, package_path) = build_package(vec![
            ("metadata.json", serde_json::to_vec(&manifest).unwrap()),
            ("graphs/model.onnx", vec![1; 16]),
            ("assets/vocabulary/data.bin", vec![2; 8192]),
        ]);
        std::env::set_var("KAPSL_MODEL_CACHE_MAX_BYTES", "4096");
        let result = PackageLoader::load(&package_path);
        clear_model_cache_env();
        assert!(
            matches!(result, Err(LoaderError::InsufficientDiskSpace { required_copy_bytes, .. }) if required_copy_bytes >= 8208)
        );
        assert!(
            package_path.exists(),
            "failed admission must retain the input archive"
        );
    }

    #[test]
    fn package_model_path_cannot_select_an_absolute_external_file() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();
        let external = tempfile::tempdir().unwrap();
        let model = external.path().join("outside.onnx");
        std::fs::write(&model, b"outside package").unwrap();
        let manifest = default_manifest(model.to_str().unwrap());
        let (_package_dir, package_path) = build_package(vec![
            ("metadata.json", serde_json::to_vec(&manifest).unwrap()),
            ("inside.onnx", b"inside package".to_vec()),
        ]);
        assert!(PackageLoader::load(&package_path).is_err());
        assert_eq!(std::fs::read(&model).unwrap(), b"outside package");
    }

    #[test]
    fn package_model_path_cannot_escape_to_the_extraction_parent() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();
        let manifest = default_manifest("../outside.onnx");
        let (_package_dir, package_path) = build_package(vec![
            ("metadata.json", serde_json::to_vec(&manifest).unwrap()),
            ("inside.onnx", b"inside package".to_vec()),
        ]);
        let temporary_root = package_path.parent().unwrap().join(".kapsl-package-tmp");
        std::fs::create_dir_all(&temporary_root).unwrap();
        let outside = temporary_root.join("outside.onnx");
        std::fs::write(&outside, b"outside package").unwrap();
        assert!(PackageLoader::load(&package_path).is_err());
        assert_eq!(std::fs::read(outside).unwrap(), b"outside package");
    }

    #[cfg(unix)]
    #[test]
    fn package_assets_do_not_follow_symbolic_links() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();
        let directory = tempfile::tempdir().unwrap();
        let package = directory.path().join("linked.aimod");
        let encoder = GzEncoder::new(File::create(&package).unwrap(), Compression::default());
        let mut archive = Builder::new(encoder);
        for (path, bytes) in [
            (
                "metadata.json",
                serde_json::to_vec(&default_manifest("model.onnx")).unwrap(),
            ),
            ("model.onnx", b"model".to_vec()),
            ("assets/vocab.txt", b"vocabulary".to_vec()),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            archive
                .append_data(&mut header, path, bytes.as_slice())
                .unwrap();
        }
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        archive
            .append_link(&mut header, "tokenizer.json", "assets/vocab.txt")
            .unwrap();
        archive.into_inner().unwrap().finish().unwrap();
        assert!(PackageLoader::load(&package).is_err());
    }

    #[test]
    fn raw_loader_classifies_only_supported_extensions() {
        for (name, framework) in [
            ("model.onnx", "onnx"),
            ("model.gguf", "gguf"),
            ("model.safetensors", "safetensors"),
        ] {
            let loader = PackageLoader::from_raw_file(Path::new(name)).expect("supported format");
            assert_eq!(loader.manifest.framework, framework);
        }
    }

    #[test]
    fn test_load_missing_manifest() {
        let (_temp_dir, package_path) = build_package(vec![("model.onnx", vec![0u8])]);

        let res = PackageLoader::load(&package_path);
        assert!(matches!(res, Err(LoaderError::ManifestMissing)));
    }

    #[test]
    fn test_load_invalid_manifest_json() {
        let (_temp_dir, package_path) =
            build_package(vec![("metadata.json", b"{not-json}".to_vec())]);

        let res = PackageLoader::load(&package_path);
        assert!(matches!(res, Err(LoaderError::Json(_))));
    }

    #[test]
    fn test_load_persists_model_into_cache_dir_override() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let cache_dir = tempfile::tempdir().expect("create cache dir");
        std::env::set_var("KAPSL_MODEL_CACHE_DIR", cache_dir.path());

        let manifest = default_manifest("model.onnx");
        let manifest_bytes = serde_json::to_vec(&manifest).expect("serialize manifest");
        let package_path = package_dir.path().join("with-sidecar.aimod");
        let tar_file = File::create(&package_path).expect("create tar.gz");
        let encoder = GzEncoder::new(tar_file, Compression::default());
        let mut builder = Builder::new(encoder);

        for (path, data) in [
            ("metadata.json", manifest_bytes),
            ("model.onnx", vec![7u8; 1024]),
            ("model.onnx_data", vec![9u8; 256]),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_path(path).expect("set path");
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append(&header, data.as_slice()).expect("append");
        }
        let encoder = builder.into_inner().expect("finish tar builder");
        encoder.finish().expect("finish gzip");

        let loader = PackageLoader::load(&package_path).expect("load package");
        let model_path = loader.get_model_path();
        assert!(
            model_path.starts_with(cache_dir.path()),
            "model path should be in cache dir override"
        );
        assert!(model_path.exists(), "cached model should exist");
        let sidecar = model_path
            .parent()
            .expect("cache dir exists")
            .join("model.onnx_data");
        assert!(sidecar.exists(), "sidecar asset should also be copied");

        clear_model_cache_env();
    }

    #[test]
    fn test_cache_evicts_old_entries_when_over_max_bytes() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let cache_dir = tempfile::tempdir().expect("create cache dir");
        std::env::set_var("KAPSL_MODEL_CACHE_DIR", cache_dir.path());
        std::env::set_var("KAPSL_MODEL_CACHE_MAX_BYTES", "2048");

        let create_pkg = |name: &str, byte: u8| -> (TempDir, PathBuf) {
            let temp_dir = tempfile::tempdir().expect("create temp dir");
            let package_path = temp_dir.path().join(format!("{name}.aimod"));
            let tar_file = File::create(&package_path).expect("create tar.gz");
            let encoder = GzEncoder::new(tar_file, Compression::default());
            let mut builder = Builder::new(encoder);
            let manifest = Manifest {
                project_name: name.to_string(),
                framework: "onnx".to_string(),
                version: "1.0.0".to_string(),
                created_at: "2024-01-01T00:00:00Z".to_string(),
                model_file: "model.onnx".to_string(),
                format: None,
                model_type: None,
                task: None,
                metadata: None,
                hardware_requirements: HardwareRequirements::default(),
                cron_jobs: Vec::new(),
            };
            let manifest_bytes = serde_json::to_vec(&manifest).expect("serialize manifest");
            for (path, data) in [
                ("metadata.json", manifest_bytes),
                ("model.onnx", vec![byte; 1024]),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_path(path).expect("set path");
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append(&header, data.as_slice()).expect("append");
            }
            let encoder = builder.into_inner().expect("finish tar builder");
            encoder.finish().expect("finish gzip");
            (temp_dir, package_path)
        };

        let (_pkg1_dir, pkg1) = create_pkg("p1", 1);
        let loader1 = PackageLoader::load(&pkg1).expect("load first package");
        let first_cached_path = loader1.get_model_path();
        assert!(first_cached_path.exists(), "first cache entry should exist");

        let (_pkg2_dir, pkg2) = create_pkg("p2", 2);
        let loader2 = PackageLoader::load(&pkg2).expect("load second package");
        let second_cached_path = loader2.get_model_path();
        assert!(
            second_cached_path.exists(),
            "second cache entry should exist"
        );

        assert!(
            !first_cached_path.exists(),
            "oldest cache entry should be evicted to satisfy max size"
        );

        clear_model_cache_env();
    }

    // Caching the model must not spend its bytes a second time. The container
    // case is the one that hurts: a writable layer is often RAM, so a copy of
    // the weights is charged against the same budget as the weights.
    #[cfg(unix)]
    #[test]
    fn test_cached_model_is_hard_linked_to_the_extracted_file() {
        use std::os::unix::fs::MetadataExt;

        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![3u8; 4096]);

        let loader = PackageLoader::load(&package_path).expect("load package");
        let cached = loader.get_model_path();
        let cached_meta = std::fs::metadata(&cached).expect("stat cached model");

        assert_eq!(
            cached_meta.nlink(),
            2,
            "cached model should share an inode with the extracted file, not duplicate it"
        );

        let extracted_meta =
            std::fs::metadata(loader.extracted_path.join("model.onnx")).expect("stat extracted");
        assert_eq!(
            (cached_meta.dev(), cached_meta.ino()),
            (extracted_meta.dev(), extracted_meta.ino()),
            "cached model should be the same inode as the extracted file"
        );
    }

    // The link is only sound if the bytes outlive the temp directory that
    // supplied them, which is deleted as soon as the loader is dropped.
    #[test]
    fn test_cached_model_outlives_the_extracted_package() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![5u8; 2048]);

        let loader = PackageLoader::load(&package_path).expect("load package");
        let cached = loader.get_model_path();
        let extracted = loader.extracted_path.clone();
        drop(loader);

        assert!(
            !extracted.exists(),
            "the package temp directory should be cleaned up on drop"
        );
        assert_eq!(
            std::fs::read(&cached).expect("read cached model"),
            vec![5u8; 2048],
            "cached model should still be readable once the extract is gone"
        );
    }

    // Deleting the caller's own file is never the default: for anyone running
    // `kapsl run --model ./my-model.aimod` the package is theirs to keep.
    #[test]
    fn test_package_is_kept_after_load_by_default() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![1u8; 512]);

        let _loader = PackageLoader::load(&package_path).expect("load package");

        assert!(package_path.exists(), "package should be left alone");
    }

    // A runtime that pulled the package solely to load it, onto a filesystem
    // that is RAM, can say so.
    #[test]
    fn test_package_is_discarded_after_load_when_enabled() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();
        std::env::set_var("KAPSL_DISCARD_PACKAGE_AFTER_LOAD", "1");

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![7u8; 1024]);

        let loader = PackageLoader::load(&package_path).expect("load package");
        let cached = loader.get_model_path();

        assert!(!package_path.exists(), "package should be discarded");
        assert_eq!(
            std::fs::read(&cached).expect("read cached model"),
            vec![7u8; 1024],
            "discarding the package must not disturb the cached model"
        );

        clear_model_cache_env();
    }

    #[test]
    fn test_load_errors_when_reserved_free_space_unavailable() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let cache_dir = tempfile::tempdir().expect("create cache dir");
        std::env::set_var("KAPSL_MODEL_CACHE_DIR", cache_dir.path());
        std::env::set_var(
            "KAPSL_MODEL_CACHE_RESERVED_FREE_BYTES",
            u64::MAX.to_string(),
        );

        let manifest = default_manifest("model.onnx");
        let manifest_bytes = serde_json::to_vec(&manifest).expect("serialize manifest");
        let (_temp_dir, package_path) = build_package(vec![
            ("metadata.json", manifest_bytes),
            ("model.onnx", vec![1u8; 128]),
        ]);

        let result = PackageLoader::load(&package_path);
        assert!(
            matches!(result, Err(LoaderError::InsufficientDiskSpace { .. })),
            "reserved free space guard should reject load when impossible"
        );

        clear_model_cache_env();
    }

    fn manifest_with_metadata(metadata: &str) -> Manifest {
        let mut manifest = default_manifest("model.onnx");
        manifest.metadata = Some(yaml_serde::from_str(metadata).expect("parse metadata"));
        manifest
    }

    #[test]
    fn preprocess_kind_reads_the_front_end_a_package_asks_for() {
        let vision = manifest_with_metadata("preprocess:\n  kind: vision\n  width: 224\n");
        assert_eq!(vision.preprocess_kind().as_deref(), Some("vision"));

        let audio = manifest_with_metadata("preprocess:\n  kind: audio\n  n_mels: 80\n");
        assert_eq!(audio.preprocess_kind().as_deref(), Some("audio"));
    }

    // A package with no preprocessing takes tensors directly, and one with a
    // malformed block must not be reported as having a front-end it lacks.
    #[test]
    fn preprocess_kind_is_absent_without_a_usable_block() {
        assert_eq!(default_manifest("model.onnx").preprocess_kind(), None);
        assert_eq!(
            manifest_with_metadata("labels: [cat, dog]\n").preprocess_kind(),
            None
        );
        assert_eq!(
            manifest_with_metadata("preprocess:\n  width: 224\n").preprocess_kind(),
            None
        );
    }

    // Extraction is the slow part of an add. A package whose contents are
    // already cached must not be unpacked again.
    #[test]
    fn test_second_load_of_the_same_package_skips_extraction() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![7u8; 4096]);

        let first = PackageLoader::load(&package_path).expect("first load");
        assert!(!first.served_from_cache(), "an empty cache cannot hit");
        let first_model = first.get_model_path();
        drop(first);

        let second = PackageLoader::load(&package_path).expect("second load");
        assert!(
            second.served_from_cache(),
            "second load should hit the cache"
        );
        assert_eq!(second.get_model_path(), first_model);
        assert_eq!(second.manifest.model_file, "model.onnx");
        assert_eq!(
            std::fs::read(second.get_model_path()).expect("read cached model"),
            vec![7u8; 4096]
        );

        let temp_root = package_dir.path().join(".kapsl-package-tmp");
        let leftovers = std::fs::read_dir(&temp_root)
            .map(|entries| entries.count())
            .unwrap_or(0);
        assert_eq!(
            leftovers, 0,
            "a hit must not leave or create extraction dirs"
        );

        // The cache entry outlives the loader that served from it.
        let model = second.get_model_path();
        drop(second);
        assert!(
            model.exists(),
            "dropping a cache-served loader must keep the entry"
        );
    }

    // The old key was path, size and mtime, and the old reuse check compared
    // file sizes only. A package rewritten with the same size and its mtime put
    // back is exactly what a reproducible build or a timestamp-preserving copy
    // produces, and it was served the previous weights.
    #[test]
    fn test_rewritten_package_with_same_size_and_mtime_does_not_hit_stale_cache() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at_with(&package_path, vec![0x11u8; 4096], Compression::none());
        let original = std::fs::metadata(&package_path).expect("stat package");
        let original_mtime = original.modified().expect("package mtime");

        drop(PackageLoader::load(&package_path).expect("first load"));

        build_package_at_with(&package_path, vec![0x22u8; 4096], Compression::none());
        let rewritten = std::fs::OpenOptions::new()
            .write(true)
            .open(&package_path)
            .expect("reopen package");
        rewritten
            .set_modified(original_mtime)
            .expect("restore package mtime");
        drop(rewritten);
        let after = std::fs::metadata(&package_path).expect("stat rewritten package");
        assert_eq!(
            after.len(),
            original.len(),
            "test needs a same-size package"
        );
        assert_eq!(after.modified().expect("mtime"), original_mtime);

        let loader = PackageLoader::load(&package_path).expect("load rewritten package");
        let served = std::fs::read(loader.get_model_path()).expect("read model");
        assert!(
            served == vec![0x22u8; 4096],
            "a changed package must never be served from the old package's cache entry (first byte {:#04x})",
            served[0]
        );
        assert!(!loader.served_from_cache());
    }

    // The engine decides whether a wake may reuse unpacked files by comparing
    // fingerprints, so the fingerprint has to be the name the loader files the
    // entry under and not a second rule that could drift from it.
    #[test]
    fn test_package_fingerprint_names_the_cache_entry_the_loader_uses() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let cache_dir = tempfile::tempdir().expect("create cache dir");
        std::env::set_var("KAPSL_MODEL_CACHE_DIR", cache_dir.path());
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![5u8; 2048]);

        let fingerprint = package_fingerprint(&package_path).expect("fingerprint");
        let loader = PackageLoader::load(&package_path).expect("load package");
        let entry = loader.get_model_path();
        let entry_name = entry
            .parent()
            .and_then(|dir| dir.file_name())
            .and_then(|name| name.to_str())
            .expect("cache entry name");
        assert_eq!(entry_name, fingerprint);
        assert_eq!(
            package_fingerprint(&package_path).as_deref(),
            Some(fingerprint.as_str()),
            "loading must not change the fingerprint of an untouched package"
        );

        clear_model_cache_env();
    }

    #[test]
    fn test_package_fingerprint_changes_for_a_same_size_rewrite_with_mtime_restored() {
        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at_with(&package_path, vec![0x11u8; 4096], Compression::none());
        let original = std::fs::metadata(&package_path).expect("stat package");
        let before = package_fingerprint(&package_path).expect("fingerprint");

        build_package_at_with(&package_path, vec![0x22u8; 4096], Compression::none());
        let rewritten = std::fs::OpenOptions::new()
            .write(true)
            .open(&package_path)
            .expect("reopen package");
        rewritten
            .set_modified(original.modified().expect("mtime"))
            .expect("restore package mtime");
        drop(rewritten);
        let after = std::fs::metadata(&package_path).expect("stat rewritten package");
        assert_eq!(
            after.len(),
            original.len(),
            "test needs a same-size package"
        );
        assert_eq!(
            after.modified().expect("mtime"),
            original.modified().expect("mtime")
        );

        assert_ne!(package_fingerprint(&package_path), Some(before));
    }

    // A change time cannot be forged on a real file, so the trailer is isolated
    // on the hash itself: every other signal is held fixed.
    #[test]
    fn test_fingerprint_differs_when_only_the_gzip_trailer_differs() {
        let path = Path::new("/models/model.aimod");
        let identity = Some((42u64, 1_700_000_000i64, 123i64));
        let key = |trailer| fingerprint_from_parts(path, 4096, 77, identity, trailer);

        let first = key(Some([1, 2, 3, 4, 5, 6, 7, 8]));
        assert_eq!(first, key(Some([1, 2, 3, 4, 5, 6, 7, 8])));
        assert_ne!(first, key(Some([1, 2, 3, 4, 9, 9, 9, 9])));
        assert_ne!(
            first,
            key(None),
            "a package that gains or loses a readable trailer is a different package"
        );
    }

    #[test]
    fn test_fingerprint_differs_for_each_signal_on_its_own() {
        let path = Path::new("/models/model.aimod");
        let identity = Some((42u64, 1_700_000_000i64, 123i64));
        let trailer = Some([1u8; 8]);
        let base = fingerprint_from_parts(path, 4096, 77, identity, trailer);

        assert_ne!(
            base,
            fingerprint_from_parts(path, 4097, 77, identity, trailer)
        );
        assert_ne!(
            base,
            fingerprint_from_parts(path, 4096, 78, identity, trailer)
        );
        assert_ne!(
            base,
            fingerprint_from_parts(path, 4096, 77, Some((43, 1_700_000_000, 123)), trailer)
        );
        assert_ne!(
            base,
            fingerprint_from_parts(path, 4096, 77, Some((42, 1_700_000_001, 123)), trailer)
        );
        assert_ne!(
            base,
            fingerprint_from_parts(path, 4096, 77, Some((42, 1_700_000_000, 124)), trailer)
        );
        assert_ne!(
            base,
            fingerprint_from_parts(Path::new("/other/model.aimod"), 4096, 77, identity, trailer)
        );
    }

    // Short files and files that are not gzip have no trailer to read. They
    // still get a fingerprint from the other signals, and a file that cannot be
    // inspected at all has none.
    #[test]
    fn test_package_fingerprint_handles_short_and_non_gzip_files() {
        let package_dir = tempfile::tempdir().expect("create package dir");

        let short = package_dir.path().join("short.aimod");
        std::fs::write(&short, [0x1f, 0x8b, 0x08]).expect("write short file");
        assert!(package_fingerprint(&short).is_some());

        let plain = package_dir.path().join("plain.aimod");
        std::fs::write(&plain, vec![b'x'; 64]).expect("write plain file");
        assert!(package_fingerprint(&plain).is_some());

        assert_eq!(
            package_fingerprint(&package_dir.path().join("absent")),
            None
        );
    }

    // A crashed load leaves some files and no completion record. Matching file
    // sizes alone must not make that a hit.
    #[test]
    fn test_cache_entry_without_completion_record_is_not_a_hit() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![9u8; 2048]);

        let first = PackageLoader::load(&package_path).expect("first load");
        let entry = first
            .get_model_path()
            .parent()
            .expect("entry dir")
            .to_path_buf();
        drop(first);
        std::fs::remove_file(entry.join(super::super::CACHE_COMPLETE_MARKER))
            .expect("remove completion record");

        let second = PackageLoader::load(&package_path).expect("second load");
        assert!(!second.served_from_cache(), "an unrecorded entry is a miss");
        drop(second);

        let third = PackageLoader::load(&package_path).expect("third load");
        assert!(
            third.served_from_cache(),
            "the miss should have completed the entry for the next load"
        );
    }

    // An entry whose files no longer match what was recorded is a miss that
    // heals itself rather than an error or a bad model.
    #[test]
    fn test_cache_entry_with_changed_file_is_repaired_not_served() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![4u8; 2048]);

        let first = PackageLoader::load(&package_path).expect("first load");
        let cached_model = first.get_model_path();
        drop(first);
        std::fs::write(&cached_model, b"short").expect("damage cached model");

        let second = PackageLoader::load(&package_path).expect("second load");
        assert!(!second.served_from_cache());
        assert_eq!(
            std::fs::read(second.get_model_path()).expect("read repaired model"),
            vec![4u8; 2048]
        );
    }

    #[test]
    fn test_cache_hit_still_discards_the_package_when_enabled() {
        let _guard = env_lock().lock().expect("acquire env lock");
        clear_model_cache_env();

        let package_dir = tempfile::tempdir().expect("create package dir");
        let package_path = package_dir.path().join("model.aimod");
        build_package_at(&package_path, vec![6u8; 1024]);
        drop(PackageLoader::load(&package_path).expect("first load"));
        assert!(package_path.exists(), "kept by default");

        std::env::set_var("KAPSL_DISCARD_PACKAGE_AFTER_LOAD", "1");
        let second = PackageLoader::load(&package_path).expect("second load");
        clear_model_cache_env();

        assert!(second.served_from_cache());
        assert!(!package_path.exists(), "a hit honours discard-after-load");
        assert!(second.get_model_path().exists());
    }
}
