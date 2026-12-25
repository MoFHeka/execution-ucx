#!/bin/bash
# This script formats all source files in the workspace.
# It should be run from the workspace root, e.g., via `bazel run //:format`.
# Pass --check-only to check formatting without modifying files.
set -euo pipefail

clang_format_args=(-i)
buildifier_mode=fix
shfmt_flag=-w
black_args=(--target-version=py311)
action=Formatting
completion_message="Formatting complete."

if [[ "${1:-}" == "--check-only" ]]; then
	clang_format_args=(--dry-run --Werror)
	buildifier_mode=check
	shfmt_flag=-d
	black_args+=(--check)
	action="Checking formatting for"
	completion_message="Formatting check passed."
fi

if [ -n "${BUILD_WORKSPACE_DIRECTORY:-}" ]; then
	cd "${BUILD_WORKSPACE_DIRECTORY}"
else
	# If run manually, ensure we are at the workspace root
	SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
	cd "$SCRIPT_DIR/.."
fi

echo "$action source files in $PWD..."

# Exclude bazel-* directories to avoid formatting generated files.
find . -type d \( -name "bazel-*" -o -path "./tmp/*" \) -prune -o -type f \( \
	-name "*.h" \
	-o -name "*.cpp" \
	-o -name "*.hpp" \
	-o -name "*.cu" \
	-o -name "*.cuh" \
	\) -exec clang-format-16 -style=file "${clang_format_args[@]}" {} +

find . -type f \( \
	-name "*.bazel" \
	-o -name "*.bzl" \
	-o -name "BUILD" \
	-o -name "WORKSPACE" \
	\) -exec buildifier "-mode=$buildifier_mode" {} +

# Format Shell scripts using shfmt
find . -type d \( -name "bazel-*" -o -path "./tmp/*" \) -prune -o -type f \( \
	-name "*.sh" \
	\) -exec shfmt "$shfmt_flag" {} +

# Format Python files using Black with Google style (line length 100)
find . -type d \( -name "bazel-*" -o -path "./tmp/*" \) -prune -o -type f \( \
	-name "*.py" \
	\) -exec black "${black_args[@]}" {} +

echo "$completion_message"
