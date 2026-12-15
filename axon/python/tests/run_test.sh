#!/bin/bash
# Test runner script for Python tests

set -e

# Resolve the requested test path before changing to the project root.
if [ -n "${1:-}" ]; then
	TEST_PATH="$(realpath "$1")"
else
	TEST_PATH="axon/python/tests"
fi

# Change to project root so paths and bazel commands work from anywhere
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

# Query the extension built for the interpreter that will run pytest.
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PYTHON_CONFIG="--config=python${PYTHON_VERSION/./}"
RUNTIME_SO=$(bazel cquery "$PYTHON_CONFIG" "//axon/python:axon/_axon.so" --output=files)

if [ -z "$RUNTIME_SO" ] || [ ! -f "$RUNTIME_SO" ]; then
	echo "ERROR: Could not find _axon.so for Python $PYTHON_VERSION." >&2
	echo "Please ensure the extension is built via: bazel build $PYTHON_CONFIG //axon/python:axon_python" >&2
	exit 1
fi

# Pass the library paths to the test process via environment variables
# This avoids the need for polluting the source tree with symlinks
if [ -n "$RUNTIME_SO" ]; then
	export AXON_EXTENSION_PATH=$(readlink -f "$RUNTIME_SO")
	RUNTIME_DIR=$(dirname "$RUNTIME_SO")
	if [ -d "$RUNTIME_DIR/libs" ]; then
		export AXON_LIBS_PATH=$(readlink -f "$RUNTIME_DIR/libs")
		export LD_LIBRARY_PATH="$AXON_LIBS_PATH:$LD_LIBRARY_PATH"
	fi
	if [ -d "$RUNTIME_DIR/ucx_modules" ]; then
		export AXON_UCX_MODULES_PATH=$(readlink -f "$RUNTIME_DIR/ucx_modules")
	fi
fi

# Find CUDA redist libraries from Bazel external directory and add to LD_LIBRARY_PATH
# This is needed because the extension may depend on specific CUDA versions downloaded by Bazel
OUTPUT_BASE=$(bazel info output_base 2>/dev/null)
if [ -n "$OUTPUT_BASE" ] && [ -d "$OUTPUT_BASE/external" ]; then
	# Look for lib directories in cuda-related external repos
	CUDA_REDIST_LIBS=$(find "$OUTPUT_BASE/external" -maxdepth 3 -name "lib" -path "*cuda*/lib" 2>/dev/null)
	for LIB_DIR in $CUDA_REDIST_LIBS; do
		if [ -d "$LIB_DIR" ]; then
			export LD_LIBRARY_PATH="$LIB_DIR:$LD_LIBRARY_PATH"
		fi
	done
fi

# Set default UCX network device to loopback for local tests if not specified
if [ -z "$UCX_NET_DEVICES" ]; then
	export UCX_NET_DEVICES=lo
fi

# Set PYTHONPATH
export PYTHONPATH="$(pwd)/axon/python:$(pwd)/axon/python/tests:$PYTHONPATH"

# Check if pytest is available
if ! python3 -c "import pytest" 2>/dev/null; then
	echo "Error: pytest not found. Please ensure it's installed."
	exit 1
fi

# Run pytest
echo "Using PYTHONPATH: $PYTHONPATH"
python3 -m pytest "$TEST_PATH" -v
