#!/usr/bin/env bash

# Source this helper from a build script so emsdk's PATH and runtime variables
# apply to the compiler invocation in that same process.
#
# Emscripten's cache: emcc writes to its cache on every compile (cache.lock,
# sanity.txt and, on first use, the system libraries). Unless EM_CACHE is
# already set, activate_pinned_emsdk points it at this checkout's git-ignored
# .cache/emscripten, so builds never write into the SDK installation, which a
# sandboxed session may not be allowed to write. A worktree's first build
# therefore rebuilds the system libraries it needs.

WEB_ML_EMSDK_HELPER_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Prints the Emscripten cache directory used when EM_CACHE is unset.
web_ml_default_em_cache() {
	printf '%s/.cache/emscripten\n' "$(dirname -- "$WEB_ML_EMSDK_HELPER_DIR")"
}

# Prints the path named by the first write-denial error in $1. Returns 1 when
# $1 has no "Operation not permitted", "Permission denied" or "Read-only file
# system" line; prints nothing when such a line names no path.
web_ml_emcc_denied_path() {
	local pattern='Operation not permitted|Permission denied|Read-only file system'
	local line denied_path
	line="$(printf '%s\n' "$1" | grep -E "$pattern" | sed -n '1p')" || line=""
	if [ -z "$line" ]; then
		return 1
	fi
	# Python: PermissionError: [Errno 1] Operation not permitted: '/path'
	denied_path="$(printf '%s\n' "$line" | sed -nE "s/.*($pattern)[^'\"]*['\"]([^'\"]+)['\"].*/\\2/p")"
	if [ -z "$denied_path" ]; then
		# GNU tools: mkdir: cannot create directory '/path': Permission denied
		denied_path="$(printf '%s\n' "$line" | sed -nE "s/.*['\"]([^'\"]+)['\"]: ($pattern).*/\\1/p")"
	fi
	if [ -z "$denied_path" ]; then
		# BSD tools and shells: bash: /path: Permission denied
		denied_path="$(printf '%s\n' "$line" | sed -nE "s/^(.*: )?(\\/[^:]*): ($pattern).*/\\2/p")"
	fi
	printf '%s\n' "$denied_path"
}

# Runs `emcc --version` from PATH and records the result in WEB_ML_EMCC_PATH
# (empty when there is no emcc), WEB_ML_EMCC_STATUS, WEB_ML_EMCC_OUTPUT (stdout
# and stderr) and WEB_ML_EMCC_VERSION_LINE (empty when emcc failed). The probe
# skips emcc's sanity check: that check writes the cache, and when it sees a
# different emcc version it erases the cache, which a probe of another emcc on
# PATH would otherwise do to the pinned SDK's cache.
_web_ml_probe_emcc() {
	WEB_ML_EMCC_PATH="$(command -v emcc 2>/dev/null)" || WEB_ML_EMCC_PATH=""
	WEB_ML_EMCC_STATUS=""
	WEB_ML_EMCC_OUTPUT=""
	WEB_ML_EMCC_VERSION_LINE=""
	if [ -z "$WEB_ML_EMCC_PATH" ]; then
		return 0
	fi
	if WEB_ML_EMCC_OUTPUT="$(EMCC_SKIP_SANITY_CHECK=1 emcc --version 2>&1)"; then
		WEB_ML_EMCC_STATUS=0
	else
		WEB_ML_EMCC_STATUS=$?
	fi
	if [ "$WEB_ML_EMCC_STATUS" = 0 ]; then
		# The version line starts with "emcc"; warnings on stderr may precede it.
		WEB_ML_EMCC_VERSION_LINE="$(printf '%s\n' "$WEB_ML_EMCC_OUTPUT" | sed -n '/^emcc /{p;q;}')"
		if [ -z "$WEB_ML_EMCC_VERSION_LINE" ]; then
			WEB_ML_EMCC_VERSION_LINE="$(printf '%s\n' "$WEB_ML_EMCC_OUTPUT" | sed -n '/./{p;q;}')"
		fi
	fi
}

# Prints the failure report for WEB_ML_EMSDK_FAILURE to stderr.
_web_ml_report_emsdk_failure() {
	local expected_version="$1" sdk_root="$2" denied
	case "$WEB_ML_EMSDK_FAILURE" in
		missing)
			if [ "$WEB_ML_EMSDK_SOURCED" = 1 ]; then
				printf 'Expected Emscripten %s; sourced %s but found no emcc on PATH.\n' \
					"$expected_version" "$sdk_root/emsdk_env.sh" >&2
			else
				printf 'Expected Emscripten %s; found no SDK at %s and no emcc on PATH.\n' \
					"$expected_version" "$sdk_root" >&2
			fi
			;;
		wrong-version)
			printf 'Expected Emscripten %s; found %s at %s.\n' \
				"$expected_version" "$WEB_ML_EMCC_VERSION_LINE" "$WEB_ML_EMCC_PATH" >&2
			if [ "$WEB_ML_EMSDK_SOURCED" = 0 ]; then
				printf 'There is no SDK at %s.\n' "$sdk_root" >&2
			fi
			;;
		failed)
			if [ "$WEB_ML_EMCC_STATUS" = 0 ]; then
				printf 'Expected Emscripten %s; emcc at %s printed no version. Its output:\n' \
					"$expected_version" "$WEB_ML_EMCC_PATH" >&2
			else
				printf 'Expected Emscripten %s; emcc at %s failed to run (exit %s). Its output:\n' \
					"$expected_version" "$WEB_ML_EMCC_PATH" "$WEB_ML_EMCC_STATUS" >&2
			fi
			printf '%s\n' "${WEB_ML_EMCC_OUTPUT:-(none)}" | sed 's/^/    /' >&2
			;;
		cache)
			printf 'Cannot create the Emscripten cache directory %s:\n' "$EM_CACHE" >&2
			printf '%s\n' "$WEB_ML_EMCC_OUTPUT" | sed 's/^/    /' >&2
			;;
	esac
	if denied="$(web_ml_emcc_denied_path "$WEB_ML_EMCC_OUTPUT")"; then
		printf 'This is probably a sandbox write denial on %s, not a missing or wrong SDK.\n' \
			"${denied:-the path in the error above}" >&2
		printf 'emcc needs write access there. Its cache is EM_CACHE=%s.\n' "$EM_CACHE" >&2
		return 0
	fi
	if [ "$WEB_ML_EMSDK_FAILURE" = cache ]; then
		printf 'Set EM_CACHE to a writable directory.\n' >&2
		return 0
	fi
	printf 'Install and activate the pinned SDK, or set EMSDK to its directory. See CONTRIBUTING.md.\n' >&2
}

# Makes Emscripten <expected_version> the emcc on PATH, sourcing
# ${EMSDK:-$HOME/emsdk}/emsdk_env.sh when the current one differs, and sets
# EM_CACHE as described above. Returns 1 with a report on stderr when it cannot;
# WEB_ML_EMSDK_FAILURE then says why: missing (no emcc), wrong-version, failed
# (emcc did not run) or cache (EM_CACHE could not be created). The emcc that
# PATH provided before activation is recorded in WEB_ML_PATH_EMCC_PATH,
# WEB_ML_PATH_EMCC_STATUS and WEB_ML_PATH_EMCC_VERSION_LINE, and
# WEB_ML_EMSDK_SOURCED is 1 when emsdk_env.sh was sourced.
activate_pinned_emsdk() {
	local expected_version="$1"
	local sdk_root="${EMSDK:-${HOME}/emsdk}"
	local em_cache mkdir_error

	WEB_ML_EMSDK_FAILURE=""
	WEB_ML_EMSDK_SOURCED=0
	WEB_ML_PATH_EMCC_PATH=""
	WEB_ML_PATH_EMCC_STATUS=""
	WEB_ML_PATH_EMCC_VERSION_LINE=""

	if [ -n "${EM_CACHE:-}" ]; then
		em_cache="$EM_CACHE"
	else
		em_cache="$(web_ml_default_em_cache)"
		if ! mkdir_error="$(mkdir -p -- "$em_cache" 2>&1)"; then
			export EM_CACHE="$em_cache"
			WEB_ML_EMSDK_FAILURE=cache
			WEB_ML_EMCC_OUTPUT="$mkdir_error"
			_web_ml_report_emsdk_failure "$expected_version" "$sdk_root"
			return 1
		fi
	fi
	export EM_CACHE="$em_cache"

	_web_ml_probe_emcc
	WEB_ML_PATH_EMCC_PATH="$WEB_ML_EMCC_PATH"
	WEB_ML_PATH_EMCC_STATUS="$WEB_ML_EMCC_STATUS"
	WEB_ML_PATH_EMCC_VERSION_LINE="$WEB_ML_EMCC_VERSION_LINE"
	if [[ -n "$WEB_ML_EMCC_VERSION_LINE" && "$WEB_ML_EMCC_VERSION_LINE" == *"$expected_version"* ]]; then
		return 0
	fi

	if [[ -f "$sdk_root/emsdk_env.sh" ]]; then
		# shellcheck disable=SC1090
		source "$sdk_root/emsdk_env.sh"
		WEB_ML_EMSDK_SOURCED=1
		# emsdk_env.sh unsets EM_CACHE; keep the cache chosen above.
		export EM_CACHE="$em_cache"
		_web_ml_probe_emcc
		if [[ -n "$WEB_ML_EMCC_VERSION_LINE" && "$WEB_ML_EMCC_VERSION_LINE" == *"$expected_version"* ]]; then
			return 0
		fi
	fi

	if [ -z "$WEB_ML_EMCC_PATH" ]; then
		WEB_ML_EMSDK_FAILURE=missing
	elif [ -z "$WEB_ML_EMCC_VERSION_LINE" ]; then
		WEB_ML_EMSDK_FAILURE=failed
	else
		WEB_ML_EMSDK_FAILURE=wrong-version
	fi
	_web_ml_report_emsdk_failure "$expected_version" "$sdk_root"
	return 1
}
