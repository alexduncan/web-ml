#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPECTED_VERSION="$(tr -d '[:space:]' < "${ROOT_DIR}/scripts/zig.version")"

if ! command -v zig >/dev/null 2>&1; then
	printf 'Zig %s is required. Install the pinned version from scripts/zig.version.\n' "${EXPECTED_VERSION}" >&2
	exit 1
fi

ACTUAL_VERSION="$(zig version)"
if [[ "${ACTUAL_VERSION}" != "${EXPECTED_VERSION}" ]]; then
	printf 'Expected Zig %s, found %s.\n' "${EXPECTED_VERSION}" "${ACTUAL_VERSION}" >&2
	exit 1
fi

OUTPUT_DIR="${ROOT_DIR}/src/models/linear/wasm"
PACKAGE_WASM_DIR="${ROOT_DIR}/dist/wasm"
ZIG_CACHE_ROOT="${TMPDIR:-/tmp}/web-ml-zig-cache-${EXPECTED_VERSION}"
mkdir -p "${OUTPUT_DIR}" "${PACKAGE_WASM_DIR}" "${ZIG_CACHE_ROOT}/local" "${ZIG_CACHE_ROOT}/global"

zig build-exe "${ROOT_DIR}/src/models/linear/linear_regression.zig" \
	-target wasm32-freestanding \
	-fno-entry \
	-O ReleaseFast \
	-fstrip \
	--export=abi_version \
	--export=linear_ols_statistics \
	--export=linear_ols_solve \
	--export=linear_qr_partial \
	--export=linear_qr_solve \
	--export=linear_optimizer_update \
	--export=linear_gradient \
	--export=linear_predict \
	"-femit-bin=${OUTPUT_DIR}/linear-regression.v2.wasm" \
	--cache-dir "${ZIG_CACHE_ROOT}/local" \
	--global-cache-dir "${ZIG_CACHE_ROOT}/global"

zig build-exe "${ROOT_DIR}/src/models/linear/logistic_regression.zig" \
	-target wasm32-freestanding \
	-fno-entry \
	-O ReleaseFast \
	-fstrip \
	--export=abi_version \
	--export=logistic_gradient \
	--export=logistic_update \
	--export=logistic_predict \
	"-femit-bin=${OUTPUT_DIR}/logistic-regression.v1.wasm" \
	--cache-dir "${ZIG_CACHE_ROOT}/local" \
	--global-cache-dir "${ZIG_CACHE_ROOT}/global"

cp "${OUTPUT_DIR}/linear-regression.v2.wasm" "${PACKAGE_WASM_DIR}/linear-regression.v2.wasm"
cp "${OUTPUT_DIR}/logistic-regression.v1.wasm" "${PACKAGE_WASM_DIR}/logistic-regression.v1.wasm"
printf 'Built LinearRegression WASM v2 and LogisticRegression WASM v1 with Zig %s.\n' "${EXPECTED_VERSION}"
