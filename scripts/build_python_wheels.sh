#!/bin/bash
# Build and repair a native Axon wheel for the selected Python toolchain.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

python_config="${1:-python312}"
if (($#)); then
	shift
fi
target=//axon/python:wheel
options=(--config="$python_config" "$@")

bazel build "${options[@]}" "$target"
wheel=$(bazel cquery "${options[@]}" --output=files "$target" | awk '/\.whl$/')
if [[ ! -f "$wheel" ]]; then
	echo "Expected one wheel from $target, got: $wheel" >&2
	exit 1
fi

bazel_bin=$(bazel info "${options[@]}" bazel-bin)
library_dirs=$(find "$bazel_bin/_solib_x86_64" -type d | paste -sd:)
axon_bin="$bazel_bin/axon/python/axon"
export LD_LIBRARY_PATH="$axon_bin/libs:$axon_bin/ucx_modules:$library_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
repair_dir=$(mktemp -d)
trap 'rm -rf "$repair_dir"' EXIT
python -m auditwheel repair --plat manylinux_2_39_x86_64 --wheel-dir "$repair_dir" "$wheel"
mkdir -p dist
mv "$repair_dir"/*.whl dist/
