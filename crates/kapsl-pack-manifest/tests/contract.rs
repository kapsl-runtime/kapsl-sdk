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
fn index_example() {
    assert_eq!(check_index(example("index.json")), Vec::<String>::new());
}

#[test]
fn examples_serialize_back_to_the_same_json() {
    for name in ["native-pack.json", "managed-pack.json"] {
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
