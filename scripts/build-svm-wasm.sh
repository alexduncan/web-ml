#!/usr/bin/env bash
set -euo pipefail

expected_version="$(tr -d '[:space:]' < scripts/emsdk.version)"
source scripts/activate-emsdk.sh
activate_pinned_emsdk "$expected_version"

mkdir -p src/models/support-vector-machines/wasm
em++ \
	src/models/support-vector-machines/vendor/libsvm/svm.cpp \
	src/models/support-vector-machines/libsvm-bridge.cpp \
	-O3 \
	-std=c++11 \
	-sMODULARIZE=1 \
	-sEXPORT_ES6=1 \
	-sEXPORT_NAME=createLibSvmModule \
	-sENVIRONMENT=web,worker \
	-sFILESYSTEM=0 \
	-sALLOW_MEMORY_GROWTH=1 \
	-sALLOW_TABLE_GROWTH=1 \
	-sEXPORTED_RUNTIME_METHODS='["addFunction","removeFunction"]' \
	-sMAXIMUM_MEMORY=2147483648 \
	-sEXPORTED_FUNCTIONS='["_malloc","_free","_webml_svm_version","_webml_svm_bridge_abi_version","_webml_svm_was_cancelled","_webml_svm_test_configure","_webml_svm_test_termination","_webml_svm_test_live_models","_webml_svm_test_heap_bytes","_webml_svm_last_error","_webml_svm_is_classifier","_webml_svm_get_int","_webml_svm_copy_values","_webml_svm_copy_support_vectors","_webml_svm_fit","_webml_svm_predict","_webml_svm_import","_webml_svm_destroy"]' \
	-o src/models/support-vector-machines/wasm/libsvm.js
