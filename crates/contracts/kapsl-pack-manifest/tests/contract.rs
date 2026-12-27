//! The contract's example manifests are accepted, and each case that breaks
//! one rule is refused with that rule's message. The cases mirror
//! kapsl-integrations `contract/tests/test_pack_manifest.py`, so the type and
//! the JSON Schema accept and refuse the same documents.

use kapsl_pack_manifest::{BackendIndex, ExecutionMode, Installer, PackManifest};
use serde_json::{json, Value};

fn example(name: &str) -> Value {
    let text = match name {
        "native-pack.json" => include_str!("fixtures/native-pack.json"),
        "managed-pack.json" => include_str!("fixtures/managed-pack.json"),
        "container-pack.json" => include_str!("fixtures/container-pack.json"),
        "index.json" => include_str!("fixtures/index.json"),
        other => panic!("no fixture {other}"),
    };
    serde_json::from_str(text).expect("fixture is JSON")
}

fn check_pack(value: Value) -> Vec<String> {
    match PackManifest::from_value(value) {
        Ok(_) => Vec::new(),
        Err(error) => error.messages(),
    }
}

fn check_index(value: Value) -> Vec<String> {
    match BackendIndex::from_value(value) {
        Ok(_) => Vec::new(),
        Err(error) => error.messages(),
    }
}

#[track_caller]
fn assert_rejected(base: &str, change: impl FnOnce(&mut Value), expected: &str) {
    let mut pack = example(base);
    change(&mut pack);
    let errors = check_pack(pack);
    assert!(
        errors.iter().any(|message| message.contains(expected)),
        "expected an error containing {expected:?}, got {errors:?}"
    );
}

#[track_caller]
fn assert_index_rejected(change: impl FnOnce(&mut Value), expected: &[&str]) {
    let mut index = example("index.json");
    change(&mut index);
    let errors = check_index(index);
    assert!(
        errors
            .iter()
            .any(|message| expected.iter().all(|part| message.contains(part))),
        "expected an error containing all of {expected:?}, got {errors:?}"
    );
}

/// Split a JSON pointer into its parent and its last key, unescaped.
fn split(pointer: &str) -> (&str, String) {
    let (parent, key) = pointer.rsplit_once('/').expect("pointer has a parent");
    (parent, key.replace("~1", "/").replace("~0", "~"))
}

fn set(value: &mut Value, pointer: &str, new: Value) {
    let (parent, key) = split(pointer);
    value
        .pointer_mut(parent)
        .and_then(Value::as_object_mut)
        .unwrap_or_else(|| panic!("no object at {parent}"))
        .insert(key, new);
}

fn remove(value: &mut Value, pointer: &str) {
    let (parent, key) = split(pointer);
    value
        .pointer_mut(parent)
        .and_then(Value::as_object_mut)
        .unwrap_or_else(|| panic!("no object at {parent}"))
        .remove(&key)
        .unwrap_or_else(|| panic!("nothing at {pointer}"));
}

// Examples pass.

#[test]
fn native_example() {
    assert_eq!(
        check_pack(example("native-pack.json")),
        Vec::<String>::new()
    );
}

#[test]
fn managed_example() {
    assert_eq!(
        check_pack(example("managed-pack.json")),
        Vec::<String>::new()
    );
}

#[test]
fn container_example() {
    assert_eq!(
        check_pack(example("container-pack.json")),
        Vec::<String>::new()
    );
}

#[test]
fn index_example() {
    assert_eq!(check_index(example("index.json")), Vec::<String>::new());
}

#[test]
fn examples_serialize_back_to_the_same_json() {
    for name in [
        "native-pack.json",
        "managed-pack.json",
        "container-pack.json",
    ] {
        let original = example(name);
        let manifest = PackManifest::from_value(original.clone()).unwrap();
        assert_eq!(serde_json::to_value(&manifest).unwrap(), original, "{name}");
    }
    let original = example("index.json");
    let index = BackendIndex::from_value(original.clone()).unwrap();
    assert_eq!(serde_json::to_value(&index).unwrap(), original);
}

#[test]
fn from_json_reads_bytes_and_refuses_trailing_data() {
    let bytes = include_bytes!("fixtures/managed-pack.json");
    let manifest = PackManifest::from_json(bytes).unwrap();
    assert_eq!(manifest.execution_mode, ExecutionMode::Managed);
    assert!(matches!(manifest.installer(), Installer::Bootstrap { .. }));
    let mut trailing = bytes.to_vec();
    trailing.extend_from_slice(b" {}");
    assert!(PackManifest::from_json(&trailing).is_err());
}

#[test]
fn names_list_the_backend_then_its_aliases() {
    let manifest = PackManifest::from_value(example("native-pack.json")).unwrap();
    assert_eq!(
        manifest.names().collect::<Vec<_>>(),
        ["example-native", "example_native"]
    );
}

// A pack breaking one rule is refused.

#[test]
fn external_execution_mode_is_gone() {
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/execution_mode", json!("external")),
        "execution_mode",
    );
}

#[test]
fn transport_matches_execution_mode() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/adapter_abi", json!("kapsl-managed-v1")),
        "adapter_abi",
    );
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/adapter_abi", json!("kapsl-backend-v1")),
        "adapter_abi",
    );
}

#[test]
fn managed_pack_has_no_device_allocator() {
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/capabilities/governed_device_allocator", json!(true)),
        "governed_device_allocator",
    );
}

#[test]
fn native_pack_has_no_openai_wire() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/capabilities/openai_wire", json!(true)),
        "openai_wire",
    );
}

#[test]
fn only_a_managed_pack_has_elastic_memory() {
    let mut pack = example("managed-pack.json");
    let manifest = PackManifest::from_value(pack.clone()).unwrap();
    assert!(!manifest.capabilities.elastic_memory);
    set(&mut pack, "/capabilities/elastic_memory", json!(true));
    let manifest = PackManifest::from_value(pack.clone()).unwrap();
    assert!(manifest.capabilities.elastic_memory);
    assert_eq!(serde_json::to_value(&manifest).unwrap(), pack);
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/capabilities/elastic_memory", json!(true)),
        "elastic_memory",
    );
}

#[test]
fn streaming_requires_cancellation() {
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/capabilities/cancellation", json!(false)),
        "cancellation",
    );
}

#[test]
fn memory_reporting_is_required() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/capabilities/memory_reporting", json!(false)),
        "memory_reporting",
    );
}

#[test]
fn every_pack_declares_what_it_serves() {
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/formats", json!([])),
        "formats",
    );
    assert_rejected("managed-pack.json", |p| remove(p, "/tasks"), "tasks");
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/formats", json!(["GGUF"])),
        "formats[0]",
    );
}

#[test]
fn unknown_fields_are_refused() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/auto_rank", json!(3)),
        "auto_rank",
    );
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/capabilities/fast", json!(true)),
        "fast",
    );
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/installer/path", json!("bin/x")),
        "path",
    );
}

#[test]
fn backend_id_is_lower_case() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/backend", json!("Example")),
        "backend",
    );
}

#[test]
fn paths_stay_inside_the_pack() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/entrypoint", json!("../lib/x.so")),
        "entrypoint",
    );
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/entrypoint", json!("/usr/lib/x.so")),
        "entrypoint",
    );
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/entrypoint", json!("C:/lib/x.dll")),
        "entrypoint",
    );
}

#[test]
fn native_pack_refuses_cpu_fallback() {
    assert_rejected(
        "native-pack.json",
        |p| {
            set(
                p,
                "/accelerator_requirements/implicit_cpu_fallback",
                json!(true),
            )
        },
        "implicit_cpu_fallback",
    );
}

#[test]
fn accelerator_kind_matches_profile() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/accelerator_requirements/kind", json!("tensorrt")),
        "accelerator_requirements.kind",
    );
}

#[test]
fn native_accelerator_pack_is_governed() {
    assert_rejected(
        "native-pack.json",
        |p| {
            set(p, "/capabilities/governed_device_allocator", json!(false));
            set(p, "/memory_behavior/synchronize_before_free", json!(false));
        },
        "governed device allocator",
    );
}

#[test]
fn native_accelerator_pack_may_own_its_device_memory() {
    let mut pack = example("native-pack.json");
    set(
        &mut pack,
        "/capabilities/governed_device_allocator",
        json!(false),
    );
    set(
        &mut pack,
        "/memory_behavior/synchronize_before_free",
        json!(false),
    );
    set(
        &mut pack,
        "/memory_behavior/device_allocation",
        json!("backend"),
    );
    assert_eq!(check_pack(pack), Vec::<String>::new());
}

#[test]
fn governed_pack_does_not_own_its_device_memory() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/memory_behavior/device_allocation", json!("backend")),
        "does not allocate its device memory itself",
    );
}

#[test]
fn entrypoint_and_licenses_are_signed() {
    assert_rejected(
        "native-pack.json",
        |p| remove(p, "/files/lib~1libexample_native.so"),
        "entrypoint",
    );
    assert_rejected(
        "native-pack.json",
        |p| remove(p, "/files/LICENSE"),
        "license LICENSE",
    );
}

#[test]
fn blake3_lists_the_same_files() {
    assert_rejected(
        "native-pack.json",
        |p| remove(p, "/files_blake3/LICENSE"),
        "files_blake3",
    );
}

#[test]
fn alias_is_not_the_id() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/aliases", json!(["example-native"])),
        "aliases",
    );
}

#[test]
fn limits_are_positive() {
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/limits/replicas", json!(0)),
        "limits.replicas",
    );
}

#[test]
fn a_pack_may_say_how_many_runs_it_has_at_once() {
    let runs = json!({"setting": "tuning.max-sessions", "default_maximum": 4});
    let mut pack = example("native-pack.json");
    set(&mut pack, "/concurrent_runs", runs);
    set(&mut pack, "/memory/per_run", json!(true));
    let read = PackManifest::from_value(pack.clone()).unwrap();
    let declared = read.concurrent_runs.as_ref().unwrap();
    assert_eq!(declared.setting.as_deref(), Some("tuning.max-sessions"));
    assert_eq!(declared.default_maximum.get(), 4);
    assert!(read.memory.per_run);
    assert_eq!(serde_json::to_value(&read).unwrap(), pack);

    // No setting changes the number.
    set(&mut pack, "/concurrent_runs", json!({"default_maximum": 1}));
    assert_eq!(check_pack(pack), Vec::<String>::new());
}

#[test]
fn concurrent_runs_are_well_formed() {
    let with = |runs: Value| move |pack: &mut Value| set(pack, "/concurrent_runs", runs);
    assert_rejected(
        "native-pack.json",
        with(json!({"default_maximum": 0})),
        "concurrent_runs.default_maximum",
    );
    assert_rejected(
        "native-pack.json",
        with(json!({"setting": "sessions"})),
        "default_maximum",
    );
    for setting in ["", ".sessions", "tuning.", "tuning..sessions", "a b"] {
        assert_rejected(
            "native-pack.json",
            with(json!({"setting": setting, "default_maximum": 4})),
            "concurrent_runs.setting",
        );
    }
    assert_rejected(
        "native-pack.json",
        |pack| {
            set(pack, "/concurrent_runs", json!({"default_maximum": 4}));
            set(pack, "/capabilities/concurrent_inference", json!(false));
        },
        "only a pack with concurrent_inference",
    );
    assert_rejected(
        "native-pack.json",
        |pack| set(pack, "/memory/per_run", json!(true)),
        "memory for each run requires concurrent_runs",
    );
}

#[test]
fn settings_schema_is_an_object() {
    assert_rejected(
        "managed-pack.json",
        |p| set(p, "/settings_schema", json!(5)),
        "settings_schema",
    );
}

// An index breaking one rule is refused.

#[test]
fn entry_needs_its_signature() {
    assert_index_rejected(|index| remove(index, "/packs/0/signature"), &["signature"]);
}

#[test]
fn entry_refuses_unknown_fields() {
    assert_index_rejected(
        |index| set(index, "/packs/1/mirror", json!("x")),
        &["mirror"],
    );
}

#[test]
fn alias_cannot_name_another_backend() {
    assert_index_rejected(
        |index| set(index, "/packs/1/aliases", json!(["example_native"])),
        &["already names backend"],
    );
}

#[test]
fn duplicate_identity() {
    assert_index_rejected(
        |index| {
            let first = index["packs"][0].clone();
            index["packs"].as_array_mut().unwrap().push(first);
        },
        &["appear twice"],
    );
}

#[test]
fn pack_rules_apply_to_entries() {
    assert_index_rejected(
        |index| remove(index, "/packs/0/files/LICENSE"),
        &["packs[0]", "license"],
    );
}

#[test]
fn entry_errors_name_the_entry_and_field() {
    assert_index_rejected(
        |index| set(index, "/packs/1/limits", json!({"replicas": 0})),
        &["packs[1]", "limits.replicas"],
    );
}

// Rules the Python cases do not single out.

#[test]
fn bootstrap_installer_is_signed() {
    assert_rejected(
        "managed-pack.json",
        |p| remove(p, "/files/bin~1bootstrap.sh"),
        "installer.path bin/bootstrap.sh needs a checksum in files",
    );
}

#[test]
fn scoped_allocator_needs_a_scope_and_the_governed_allocator() {
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/capabilities/scoped_device_allocator", json!(true)),
        "requires memory_behavior.allocation_scope",
    );
    assert_rejected(
        "native-pack.json",
        |p| {
            set(p, "/capabilities/scoped_device_allocator", json!(true));
            set(p, "/capabilities/governed_device_allocator", json!(false));
        },
        "a scoped device allocator requires the governed device allocator",
    );
}

#[test]
fn index_fields_have_their_formats() {
    assert_index_rejected(
        |index| set(index, "/generated_at", json!("2026-12-10 00:00:00")),
        &["generated_at"],
    );
    assert_index_rejected(
        |index| set(index, "/packs/0/sha256", json!("abc")),
        &["packs[0].sha256"],
    );
    assert_index_rejected(
        |index| set(index, "/packs/0/download_bytes", json!(0)),
        &["packs[0].download_bytes"],
    );
}

// A managed pack whose entrypoint runs in an image pinned by digest (0.3.4).

const DIGEST: &str = "sha256:4444444444444444444444444444444444444444444444444444444444444444";

fn container_with(change: impl FnOnce(&mut Value)) -> Vec<String> {
    let mut pack = example("container-pack.json");
    change(&mut pack);
    check_pack(pack)
}

#[test]
fn container_is_read_into_its_type() {
    let manifest = PackManifest::from_value(example("container-pack.json")).unwrap();
    let container = manifest.container.expect("the example has a container");
    assert!(container.image.ends_with(DIGEST));
    assert_eq!(container.image_bytes, 17_179_869_184);
    assert_eq!(container.shm_bytes, Some(8_589_934_592));
    let managed = PackManifest::from_value(example("managed-pack.json")).unwrap();
    assert!(managed.container.is_none());
}

#[test]
fn image_references_that_pin_a_digest() {
    for image in [
        format!("example-server@{DIGEST}"),
        format!("docker.io/library/example-server@{DIGEST}"),
        format!("localhost:5000/kapsl/example_server@{DIGEST}"),
        format!("ghcr.io/kapsl-runtime/example.server-cu130@{DIGEST}"),
        format!("example__server/a--b@{DIGEST}"),
    ] {
        let errors = container_with(|p| set(p, "/container/image", json!(image)));
        assert_eq!(errors, Vec::<String>::new(), "{image}");
    }
}

#[test]
fn image_is_never_chosen_by_tag() {
    for image in [
        "registry.example.com/backends/example-server:latest".to_string(),
        format!("registry.example.com/backends/example-server:1.0@{DIGEST}"),
        format!(
            "registry.example.com/backends/example-server@sha256:{}",
            "A".repeat(64)
        ),
        format!(
            "registry.example.com/backends/example-server@sha256:{}",
            "4".repeat(63)
        ),
        format!("Registry.example.com/Backends/example-server@{DIGEST}"),
        format!("localhost:5000@{DIGEST}"),
        format!("example___server@{DIGEST}"),
        format!("example-server@{DIGEST}@{DIGEST}"),
        format!("/example-server@{DIGEST}"),
        format!("{}/example@{DIGEST}", "a".repeat(512)),
    ] {
        let errors = container_with(|p| set(p, "/container/image", json!(image)));
        assert!(
            errors
                .iter()
                .any(|message| message.contains("container.image")),
            "{image}: {errors:?}"
        );
    }
}

#[test]
fn only_managed_packs_run_in_a_container() {
    let container = example("container-pack.json")["container"].clone();
    assert_rejected(
        "native-pack.json",
        |p| set(p, "/container", container),
        "only a managed pack runs in a container",
    );
}

#[test]
fn container_packs_run_on_linux_only() {
    for platform in ["macos-aarch64", "windows-x86_64"] {
        let errors = container_with(|p| set(p, "/platform", json!(platform)));
        assert!(
            errors.iter().any(|message| message.contains("Linux only")),
            "{platform}: {errors:?}"
        );
    }
}

#[test]
fn container_pack_has_no_bootstrap_installer() {
    let errors = container_with(|p| {
        set(
            p,
            "/installer",
            json!({"kind": "bootstrap", "path": "bin/bootstrap.sh"}),
        );
        set(p, "/files/bin~1bootstrap.sh", json!("2".repeat(64)));
    });
    assert!(
        errors
            .iter()
            .any(|message| message.contains("no bootstrap installer")),
        "{errors:?}"
    );
}

#[test]
fn container_pack_has_no_kv_participation_yet() {
    for errors in [
        container_with(|p| set(p, "/capabilities/kv_participation", json!(true))),
        container_with(|p| set(p, "/kv_mode", json!("shared_pool"))),
    ] {
        assert!(
            errors.iter().any(|message| message.contains("KV memory")),
            "{errors:?}"
        );
    }
    assert_eq!(
        container_with(|p| set(p, "/kv_mode", json!("native"))),
        Vec::<String>::new()
    );
}

#[test]
fn container_fields() {
    let errors = container_with(|p| remove(p, "/container/image_bytes"));
    assert!(
        errors.iter().any(|m| m.contains("image_bytes")),
        "{errors:?}"
    );
    let errors = container_with(|p| set(p, "/container/shm_bytes", json!(0)));
    assert!(
        errors.iter().any(|m| m.contains("container.shm_bytes")),
        "{errors:?}"
    );
    let errors = container_with(|p| set(p, "/container/image_bytes", json!(0)));
    assert!(
        errors.iter().any(|m| m.contains("container.image_bytes")),
        "{errors:?}"
    );
    let errors = container_with(|p| set(p, "/container/network", json!("host")));
    assert!(errors.iter().any(|m| m.contains("network")), "{errors:?}");
    assert_eq!(
        container_with(|p| remove(p, "/container/shm_bytes")),
        Vec::<String>::new()
    );
}

#[test]
fn container_entrypoint_is_still_a_signed_file_of_the_pack() {
    let errors = container_with(|p| remove(p, "/files/bin~1kapsl-example-adapter"));
    assert!(
        errors.iter().any(|m| m.contains("entrypoint")),
        "{errors:?}"
    );
    let errors = container_with(|p| set(p, "/entrypoint", json!("/opt/adapter")));
    assert!(
        errors.iter().any(|m| m.contains("entrypoint")),
        "{errors:?}"
    );
}
