#!/bin/bash
# scripts/build_python_wheels.sh
#
# Builds the axon Python wheel and processes it with auditwheel
# to create a manylinux-compatible wheel that uses host CUDA and RDMA libraries.
#
# Usage:
#   ./scripts/build_python_wheels.sh [bazel_python_config] [bazel_config]
# Example:
#   ./scripts/build_python_wheels.sh python312 --config=cpu --config=release --strip=always

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

# 1. Resolve Python version and other configs passed to Bazel
PY_CONFIG="${1:-python312}"
if (($#)); then
	shift
fi
TARGET=//axon/python:wheel
BAZEL_FLAGS=(--config="$PY_CONFIG" "$@")

# 2. Build the wheel via Bazel
echo "=== Building Wheel via Bazel ==="
echo "Using Bazel config: ${BAZEL_FLAGS[*]}"
bazel build "${BAZEL_FLAGS[@]}" "$TARGET"

# Locate the built wheel.
wheel_files=$(bazel cquery "${BAZEL_FLAGS[@]}" --output=files "$TARGET" | awk '/\.whl$/')
mapfile -t wheels <<<"$wheel_files"

if [[ ${#wheels[@]} -ne 1 || ! -f ${wheels[0]} ]]; then
	echo "ERROR: Expected one wheel from $TARGET, got: $wheel_files" >&2
	exit 1
fi
WHEEL_FILE=${wheels[0]}
echo "Found bazel wheel: ${WHEEL_FILE}"

# 3. Check for auditwheel
if ! command -v auditwheel &>/dev/null; then
	echo "WARNING: auditwheel not found. Attempting to install via pip..."
	python -m pip install auditwheel patchelf
fi

# 4. Repair the wheel with auditwheel
echo "=== Repairing Wheel via Auditwheel ==="
mkdir -p dist

# Exclude host libraries throughout the dependency tree, including dependencies
# of the UCX transport plugins loaded at runtime.
EXCLUDES=()
for pattern in \
	'libcuda.so*' 'libcud*.so*' 'libcublas*.so*' 'libcupti*.so*' 'libcurand*.so*' \
	'libcufft*.so*' 'libcusolver*.so*' 'libcusparse*.so*' 'libnv*.so*' \
	'libib*.so*' 'librdma*.so*' 'libmlx*.so*' 'libnl-*.so*' \
	'libhfi*.so*' 'libbnxt*.so*' 'libcxgb*.so*' 'libhns*.so*' 'libi40*.so*' \
	'libmthca*.so*' 'libocrdma*.so*' 'libqedr*.so*' 'librspreload*.so*' \
	'librxe*.so*' 'libsiw*.so*' 'libvmw_pvrdma*.so*'; do
	EXCLUDES+=(--exclude "$pattern")
done

# Add the Bazel libraries auditwheel still needs to resolve.
BAZEL_BIN=$(bazel info "${BAZEL_FLAGS[@]}" bazel-bin)
AXON_BIN="$BAZEL_BIN/axon/python/axon"
shopt -s nullglob
solib_dirs=("$BAZEL_BIN"/_solib_*/)
library_dirs="$AXON_BIN/libs:$AXON_BIN/ucx_modules"
if ((${#solib_dirs[@]})); then
	library_dirs+=":$(find "${solib_dirs[@]}" -type d | paste -sd:)"
fi
export LD_LIBRARY_PATH="$library_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Run auditwheel repair
python -m auditwheel repair --strip --plat manylinux_2_39_x86_64 "${WHEEL_FILE}" "${EXCLUDES[@]}" --wheel-dir dist/

echo "=== Packaging Complete ==="
echo "Repaired wheels available in dist/:"
ls -lh dist/
