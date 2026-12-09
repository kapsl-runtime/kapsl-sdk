#!/usr/bin/env bash
# On macOS, GGUF links Metal only through kapsl-llm's `gguf-metal` feature,
# which is on by default. Builds without it, such as the CPU llama.cpp pack,
# must not link Metal at all.
set -euo pipefail

if [ "$(uname -s)" != Darwin ]; then
  echo "The GGUF Metal opt-in check runs on macOS only." >&2
  exit 1
fi

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

# The kapsl-llm library test binary built with the given feature arguments.
test_binary() {
  cargo test -p kapsl-llm --lib --no-run --locked --message-format=json "$@" \
    | jq -r 'select(.reason == "compiler-artifact" and .target.name == "kapsl_llm"
        and .profile.test == true and .executable != null) | .executable' \
    | tail -n 1
}

links_metal() {
  otool -L "$1" | grep -q '/Metal\.framework/'
}

default_binary="$(test_binary)"
cpu_binary="$(test_binary --no-default-features --features gguf)"
if [ -z "$default_binary" ] || [ -z "$cpu_binary" ]; then
  echo "Could not find the kapsl-llm test binaries." >&2
  exit 1
fi
if ! links_metal "$default_binary"; then
  echo "kapsl-llm with default features must link Metal on macOS: $default_binary" >&2
  exit 1
fi
if links_metal "$cpu_binary"; then
  echo "kapsl-llm with only the gguf feature must not link Metal: $cpu_binary" >&2
  otool -L "$cpu_binary" >&2
  exit 1
fi
echo "GGUF links Metal on macOS only with gguf-metal."
