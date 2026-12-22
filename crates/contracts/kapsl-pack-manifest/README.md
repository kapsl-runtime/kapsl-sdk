# kapsl-pack-manifest

Rust types for the Kapsl backend pack manifest and the signed backend index,
contract v1.

A **pack manifest** says what one backend pack is: its identity, where it
runs, the transport it speaks (`kapsl-backend-v1` for a native library,
`kapsl-managed-v1` for a managed process), what it serves and how it uses
memory. The **signed index** a Kapsl release publishes lists one entry per
pack: the manifest plus the archive's location, size, SHA-256 and signature.

The source of truth is the backend contract in
[kapsl-integrations](https://github.com/kapsl-runtime/kapsl-integrations):
`contract/CONTRACT.md` and the JSON Schemas in `contract/schema`. This crate
accepts and refuses the same documents as those schemas and the contract's
checker, with one exception listed below, so the engine, the conformance kit
and pack producers share one definition.

```rust
use kapsl_pack_manifest::{BackendIndex, ExecutionMode, ManifestError, PackManifest};

fn read(manifest_bytes: &[u8], verified_index_bytes: &[u8]) -> Result<(), ManifestError> {
    let manifest = PackManifest::from_json(manifest_bytes)?;
    if manifest.execution_mode == ExecutionMode::Native {
        println!("{} loads {}", manifest.backend, manifest.entrypoint);
    }

    // Verify the index signature first, then parse it.
    let index = BackendIndex::from_json(verified_index_bytes)?;
    for entry in &index.packs {
        println!("{} {} from {}", entry.manifest.backend, entry.manifest.profile, entry.artifact);
    }
    Ok(())
}
```

- `from_json` and `from_value` parse and validate. A parse error names the
  field (``capabilities: missing field `cancellation` ``); a validation error
  lists every broken rule with its location.
- Unknown fields are refused everywhere.
- `validate` checks what the types cannot: id and value patterns, unique
  lists, relative paths, digests, the native and managed transport rules, and
  the cross-field rules (entrypoint and licenses checksummed, `files_blake3`
  matching `files`, a native accelerator pack using the governed allocator
  or declaring `memory_behavior.device_allocation: "backend"`,
  and so on). For an index it also refuses duplicate packs and an id or alias
  that names two backends.
- Not checked here: that `settings_schema` is itself a valid JSON Schema. It
  must be a JSON object; the contract's Python checker validates it against
  the meta-schema.

`tests/fixtures` holds copies of the contract's example manifests, and
`tests/contract.rs` repeats the contract checker's accept and refuse cases.
When the contract changes, update both.
