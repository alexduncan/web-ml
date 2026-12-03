#!/usr/bin/env bash
#
# Read-only check of the local test toolchain, the scikit-learn Python
# environment, Chromium and the Git tree. It never installs, downloads or
# configures anything: each failure is followed by the commands that fix it.
# See specification/internals/testing/test-environment.md.
#
# Usage: bash scripts/check-test-environment.sh [--strict] [--help]

set -u -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
	printf 'Usage: bash scripts/check-test-environment.sh [--strict] [--help]\n'
	printf '\n'
	printf 'Read-only check of the web-ml test toolchain. Prints one result line per\n'
	printf 'item and the commands that fix each failure. It installs nothing.\n'
	printf '\n'
	printf '  --strict    optional items (Python, Chromium, clean Git tree) count as required\n'
	printf '  --help, -h  print this help and exit 0\n'
	printf '\n'
	printf 'Exit status: 0 when no required item failed, 1 when one failed (or, with\n'
	printf -- '--strict, when any item failed), 2 for an invalid argument.\n'
}

STRICT=0
for arg in "$@"; do
	case "$arg" in
		--strict) STRICT=1 ;;
		--help | -h)
			usage
			exit 0
			;;
		*)
			printf 'Unknown option: %s\n' "$arg" >&2
			usage >&2
			exit 2
			;;
	esac
done

# Disable the writes that probes would otherwise cause by default: Python
# bytecode and Emscripten's sanity cache. See "Trusted probes" in the
# specification. Both variables end with this process.
export PYTHONDONTWRITEBYTECODE=1 EMCC_SKIP_SANITY_CHECK=1

cd "$ROOT_DIR" || exit 1

PASS_COUNT=0
FAIL_COUNT=0
WARN_COUNT=0
SKIP_COUNT=0
REQUIRED_FAILED=0
CLT_FAILED=0
IS_MAC=0
BUN_OK=0
OS_NAME="$(uname -s)"

report() {
	local status="$1" id="$2" message="$3"
	case "$status" in
		PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
		FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
		WARN) WARN_COUNT=$((WARN_COUNT + 1)) ;;
		SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
	esac
	printf '  %-4s  %-12s  %s\n' "$status" "$id" "$message"
}

fix() {
	printf '        fix: %s\n' "$1"
}

note() {
	printf '        note: %s\n' "$1"
}

# A failed required item.
required_fail() {
	REQUIRED_FAILED=1
	report FAIL "$1" "$2"
}

# A failed optional item: WARN, or FAIL under --strict.
optional_fail() {
	if [ "$STRICT" = 1 ]; then
		report FAIL "$1" "$2"
	else
		report WARN "$1" "$2"
	fi
}

skip_clt() {
	report SKIP "$1" "needs the Xcode Command Line Tools"
}

# Prints the version from the first line of `emcc --version`.
emcc_version_of() {
	printf '%s\n' "$1" | sed -E 's/^[^)]*\) *([^ ]+).*$/\1/'
}

check_xcode_clt() {
	if [ "$OS_NAME" != "Darwin" ]; then
		report SKIP xcode-clt "not macOS"
		return
	fi
	IS_MAC=1
	local dir rc
	dir="$(xcode-select -p 2>/dev/null)"
	rc=$?
	if [ "$rc" -ne 0 ] || [ ! -d "$dir" ]; then
		CLT_FAILED=1
		required_fail xcode-clt "Xcode Command Line Tools not installed"
		fix "xcode-select --install"
		return
	fi
	if [ ! -x "$dir/usr/bin/git" ]; then
		CLT_FAILED=1
		required_fail xcode-clt "Xcode Command Line Tools at $dir are incomplete (no usr/bin/git)"
		fix "xcode-select --install"
		note "If it reports that the tools are already installed, reinstall them from https://developer.apple.com/download/all/."
		return
	fi
	report PASS xcode-clt "Xcode Command Line Tools at $dir"
}

check_bun() {
	local path version
	path="$(command -v bun 2>/dev/null)" || path=""
	if [ -n "$path" ]; then
		version="$(bun --version 2>/dev/null)" || version=""
		if [ -n "$version" ]; then
			BUN_OK=1
			report PASS bun "Bun $version at $path"
			return
		fi
	fi
	required_fail bun "Bun not found"
	fix "curl -fsSL https://bun.com/install | bash"
	note "Open a new terminal afterwards."
}

check_zig() {
	local want path actual local_dir os cpu archive
	want="$(tr -d '[:space:]' < "$ROOT_DIR/scripts/zig.version")"
	path="$(command -v zig 2>/dev/null)" || path=""
	actual=""
	if [ -n "$path" ]; then
		actual="$(zig version 2>/dev/null)" || actual=""
	fi
	if [ -n "$path" ] && [ "$actual" = "$want" ]; then
		report PASS zig "Zig $want at $path"
		return
	fi
	if [ -n "$path" ]; then
		required_fail zig "Expected Zig $want; found $actual at $path"
	else
		required_fail zig "Expected Zig $want; zig is not on PATH"
	fi
	local_dir="$HOME/.local/opt/zig-$want"
	if [ -x "$local_dir/zig" ] && [ "$("$local_dir/zig" version 2>/dev/null)" = "$want" ]; then
		fix "export PATH=\"\$HOME/.local/opt/zig-$want:\$PATH\""
		note "Add that line to your shell startup file to keep it."
		return
	fi
	case "$(uname -s)" in
		Darwin) os="macos" ;;
		Linux) os="linux" ;;
		*) os="" ;;
	esac
	case "$(uname -m)" in
		arm64 | aarch64) cpu="aarch64" ;;
		x86_64) cpu="x86_64" ;;
		*) cpu="" ;;
	esac
	if [ -z "$os" ] || [ -z "$cpu" ]; then
		note "See CONTRIBUTING.md#install-the-pinned-zig-compiler"
		return
	fi
	archive="zig-$cpu-$os-$want.tar.xz"
	fix "( cd \"\$(mktemp -d)\" && curl -fLO \"https://ziglang.org/download/$want/$archive\" && tar -xJf \"$archive\" && mkdir -p \"\$HOME/.local/opt\" && mv \"${archive%.tar.xz}\" \"\$HOME/.local/opt/zig-$want\" )"
	fix "export PATH=\"\$HOME/.local/opt/zig-$want:\$PATH\""
	note "Add that line to your shell startup file to keep it."
}

check_emsdk() {
	if [ "$CLT_FAILED" = 1 ]; then
		skip_clt emsdk
		note "Run this check again after installing them."
		return
	fi
	local want sdk_root out status path_emcc path_status path_line path_ver
	local active_path active_status active_line active_ver denied line total
	want="$(tr -d '[:space:]' < "$ROOT_DIR/scripts/emsdk.version")"
	sdk_root="${EMSDK:-$HOME/emsdk}"

	# Activation runs in a subshell so PATH changes never reach later checks.
	# Helper and emsdk_env.sh output is discarded; the subshell prints what
	# activate_pinned_emsdk recorded as KEY=value lines. EM_CACHE is set to the
	# directory builds use, so activation does not create it, and the helper's
	# emcc probes skip the sanity check, so nothing is written there.
	out="$( (
		source "$ROOT_DIR/scripts/activate-emsdk.sh"
		if [ -z "${EM_CACHE:-}" ]; then
			EM_CACHE="$(web_ml_default_em_cache)"
			export EM_CACHE
		fi
		if activate_pinned_emsdk "$want" >/dev/null 2>&1; then
			printf 'STATUS=ok\n'
		else
			printf 'STATUS=%s\n' "${WEB_ML_EMSDK_FAILURE:-failed}"
		fi
		printf 'PATH_EMCC=%s\n' "$WEB_ML_PATH_EMCC_PATH"
		printf 'PATH_STATUS=%s\n' "$WEB_ML_PATH_EMCC_STATUS"
		printf 'PATH_LINE=%s\n' "$WEB_ML_PATH_EMCC_VERSION_LINE"
		printf 'ACTIVE_EMCC=%s\n' "$WEB_ML_EMCC_PATH"
		printf 'ACTIVE_STATUS=%s\n' "$WEB_ML_EMCC_STATUS"
		printf 'ACTIVE_LINE=%s\n' "$WEB_ML_EMCC_VERSION_LINE"
		if denied="$(web_ml_emcc_denied_path "$WEB_ML_EMCC_OUTPUT")"; then
			printf 'DENIED=yes\nDENIED_PATH=%s\n' "$denied"
		fi
		printf '%s\n' "$WEB_ML_EMCC_OUTPUT" | sed 's/^/OUTPUT=/'
	) 2>/dev/null )"
	emsdk_field() {
		printf '%s\n' "$out" | grep "^$1=" | head -n 1 | sed "s/^$1=//"
	}
	status="$(emsdk_field STATUS)"
	path_emcc="$(emsdk_field PATH_EMCC)"
	path_status="$(emsdk_field PATH_STATUS)"
	path_line="$(emsdk_field PATH_LINE)"
	active_path="$(emsdk_field ACTIVE_EMCC)"
	active_status="$(emsdk_field ACTIVE_STATUS)"
	active_line="$(emsdk_field ACTIVE_LINE)"
	path_ver=""
	if [ -n "$path_line" ]; then
		path_ver="$(emcc_version_of "$path_line")"
	fi

	if [ "$status" = ok ]; then
		case "$path_line" in
			*"$want"*)
				report PASS emsdk "Emscripten $want at $active_path"
				;;
			*)
				report PASS emsdk "Emscripten $want from $sdk_root"
				if [ -n "$path_emcc" ] && [ -z "$path_line" ]; then
					note "emcc on PATH at $path_emcc failed to run (exit $path_status); builds switch to $sdk_root automatically."
				elif [ -n "$path_emcc" ]; then
					note "emcc on PATH is ${path_ver:-unknown} at $path_emcc; builds switch to $sdk_root automatically."
				else
					note "no emcc on PATH; builds switch to $sdk_root automatically."
				fi
				note "To use the pinned SDK in this terminal: source \"$sdk_root/emsdk_env.sh\""
				;;
		esac
		return
	fi

	case "$status" in
		missing)
			if [ -f "$sdk_root/emsdk_env.sh" ]; then
				required_fail emsdk "Expected Emscripten $want; found no emcc on PATH after sourcing $sdk_root/emsdk_env.sh"
			else
				required_fail emsdk "Expected Emscripten $want; found no emcc on PATH"
			fi
			;;
		wrong-version)
			active_ver="$(emcc_version_of "$active_line")"
			required_fail emsdk "Expected Emscripten $want; found ${active_ver:-$active_line}"
			note "emcc at $active_path reports: $active_line"
			;;
		*)
			# emcc exists but did not run: report its exit status and output.
			if [ "$active_status" = 0 ]; then
				required_fail emsdk "Expected Emscripten $want; emcc at $active_path printed no version"
			else
				required_fail emsdk "Expected Emscripten $want; emcc at $active_path failed to run (exit $active_status)"
			fi
			total="$(printf '%s\n' "$out" | grep -c '^OUTPUT=.')"
			if [ "$total" -gt 10 ]; then
				note "emcc output (last 10 of $total lines):"
			else
				note "emcc output:"
			fi
			printf '%s\n' "$out" | grep '^OUTPUT=.' | sed 's/^OUTPUT=//' | awk '{ lines[NR] = $0 } END { for (i = (NR > 10 ? NR - 9 : 1); i <= NR; i++) print lines[i] }' |
				while IFS= read -r line; do
					note "  $line"
				done
			if [ "$(emsdk_field DENIED)" = yes ]; then
				denied="$(emsdk_field DENIED_PATH)"
				note "This is probably a sandbox write denial on ${denied:-the path in the output above}, not a missing or wrong SDK; emcc needs write access there."
				return
			fi
			;;
	esac
	local root_text
	if [ -n "${EMSDK:-}" ]; then
		root_text="$EMSDK"
	else
		root_text='$HOME/emsdk'
	fi
	if [ ! -e "$sdk_root/emsdk" ]; then
		fix "git clone https://github.com/emscripten-core/emsdk.git \"$root_text\""
	fi
	fix "\"$root_text/emsdk\" install $want"
	fix "\"$root_text/emsdk\" activate $want"
	fix "source \"$root_text/emsdk_env.sh\""
}

check_node_modules() {
	local lock="$ROOT_DIR/bun.lock" version_line lock_version result total bad shown line
	if [ ! -f "$lock" ]; then
		required_fail node-modules "bun.lock not found"
		fix "git restore bun.lock"
		return
	fi
	version_line="$(grep -E '^  "lockfileVersion": *[0-9]+' "$lock" | head -n 1)"
	lock_version="$(printf '%s\n' "$version_line" | sed -E 's/^.*"lockfileVersion": *([0-9]+).*$/\1/')"
	if [ "$lock_version" != "1" ]; then
		report SKIP node-modules "unsupported bun.lock layout (lockfileVersion ${lock_version:-unknown})"
		note "Run bun install --frozen-lockfile to be sure dependencies are current."
		return
	fi
	if [ ! -d "$ROOT_DIR/node_modules" ]; then
		required_fail node-modules "node_modules not found"
		fix "bun install --frozen-lockfile"
		return
	fi

	# Stage 1 (awk): one tab-separated record per packages entry:
	#   original line, key, package id, install directory.
	# Stage 2 (sed): reduce the original line to its metadata object.
	# Stage 3 (awk): skip platform-constrained entries, compare installed versions.
	result="$(awk '
		BEGIN { in_packages = 0 }
		in_packages == 0 && $0 == "  \"packages\": {" { in_packages = 1; next }
		in_packages == 1 && ($0 == "  }" || $0 == "  },") { exit }
		in_packages == 1 && $0 ~ /^    "[^"]*": \["[^"]*"/ {
			key = $0; sub(/^    "/, "", key); sub(/".*$/, "", key)
			id = $0; sub(/^    "[^"]*": \["/, "", id); sub(/".*$/, "", id)
			n = split(key, seg, "/")
			dir = "node_modules"; i = 1
			while (i <= n) {
				part = seg[i]
				if (substr(part, 1, 1) == "@" && i < n) { i++; part = part "/" seg[i] }
				dir = dir (dir == "node_modules" ? "/" : "/node_modules/") part
				i++
			}
			printf "%s\t%s\t%s\t%s\n", $0, key, id, dir
		}
	' "$lock" \
		| sed -E \
			-e 's/^    "[^"]*": \["[^"]*",( "[^"]*",)? //' \
			-e 's/"bin": \{[^{}]*\}//g' \
			-e 's/"[A-Za-z]*DependenciesMeta": \{([^{}]*\{[^{}]*\})*[^{}]*\}//g' \
			-e 's/"[A-Za-z]*[Dd]ependencies": \{[^{}]*\}//g' \
		| awk -F '\t' '
			{
				meta = $1; key = $2; id = $3; dir = $4
				if (index(meta, "\"os\":") > 0 || index(meta, "\"cpu\":") > 0) next
				total++
				v = id; sub(/^.*@/, "", v)
				file = dir "/package.json"
				found = ""; have = 0
				while ((getline ln < file) > 0) {
					have = 1
					if (ln ~ /"version"[ \t]*:/) {
						found = ln
						sub(/^.*"version"[ \t]*:[ \t]*"/, "", found); sub(/".*$/, "", found)
						break
					}
				}
				close(file)
				if (have == 0) { print "BAD\t" key " " v " (missing)"; next }
				if (v ~ /[:\/]/) next
				if (found != v) print "BAD\t" key " " v " (found " found ")"
			}
			END { print "TOTAL\t" total + 0 }
		')"
	total="$(printf '%s\n' "$result" | grep '^TOTAL' | head -n 1 | sed 's/^TOTAL.//')"
	if [ -z "$total" ] || [ "$total" = "0" ]; then
		report SKIP node-modules "unsupported bun.lock layout (lockfileVersion $lock_version)"
		note "Run bun install --frozen-lockfile to be sure dependencies are current."
		return
	fi
	bad="$(printf '%s\n' "$result" | grep -c '^BAD' || true)"
	if [ "$bad" = "0" ]; then
		report PASS node-modules "$total locked packages installed"
		return
	fi
	shown=""
	while IFS= read -r line; do
		if [ -z "$shown" ]; then
			shown="$line"
		else
			shown="$shown, $line"
		fi
	done <<EOF
$(printf '%s\n' "$result" | grep '^BAD' | head -n 5 | sed 's/^BAD.//')
EOF
	if [ "$bad" -gt 5 ]; then
		shown="$shown, …"
	fi
	required_fail node-modules "$bad of $total locked packages missing or at another version: $shown"
	fix "bun install --frozen-lockfile"
}

# Prints "<python version>|<scikit-learn version>" for a Python executable.
# Either part is empty when its probe fails.
probe_python() {
	local py="$1" ver skl
	ver="$("$py" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null | head -n 1)" || ver=""
	skl=""
	case "$ver" in
		3.12.*) skl="$("$py" -c 'import sklearn; print(sklearn.__version__)' 2>/dev/null | head -n 1)" || skl="" ;;
	esac
	printf '%s|%s\n' "$ver" "$skl"
}

print_creation_fixes() {
	if command -v uv >/dev/null 2>&1; then
		fix 'uv venv --python 3.12 "$HOME/.venvs/web-ml-sklearn"'
		fix 'uv pip install --python "$HOME/.venvs/web-ml-sklearn/bin/python" -r scripts/sklearn-reference/requirements.txt'
	else
		if command -v python3.12 >/dev/null 2>&1; then
			:
		elif [ "$IS_MAC" = 1 ] && command -v brew >/dev/null 2>&1; then
			fix 'brew install python@3.12'
		else
			note "Install Python 3.12 with your system's package manager."
		fi
		fix 'python3.12 -m venv "$HOME/.venvs/web-ml-sklearn"'
		fix '"$HOME/.venvs/web-ml-sklearn/bin/python" -m pip install -r scripts/sklearn-reference/requirements.txt'
	fi
	fix 'export WEB_ML_SKLEARN_PYTHON="$HOME/.venvs/web-ml-sklearn/bin/python"'
}

# Prints the fix lines for a failed Python item.
# $1: python executable (empty when unusable)  $2: 1 when it is Python 3.12 without the pinned scikit-learn
# $3: 1 when WEB_ML_SKLEARN_PYTHON is set      $4: pinned scikit-learn version
print_python_fixes() {
	local py="$1" is312="$2" var_set="$3" pinned="$4" venv_py probe
	venv_py="$HOME/.venvs/web-ml-sklearn/bin/python"
	if [ "$var_set" != 1 ] && [ -x "$venv_py" ]; then
		probe="$(probe_python "$venv_py")"
		case "$probe" in
			3.12.*"|$pinned")
				fix 'export WEB_ML_SKLEARN_PYTHON="$HOME/.venvs/web-ml-sklearn/bin/python"'
				return
				;;
		esac
	fi
	if [ "$is312" = 1 ] && [ "$var_set" = 1 ]; then
		if PIP_DISABLE_PIP_VERSION_CHECK=1 "$py" -m pip --version >/dev/null 2>&1; then
			fix "\"$py\" -m pip install -r scripts/sklearn-reference/requirements.txt"
			return
		fi
		if command -v uv >/dev/null 2>&1; then
			fix "uv pip install --python \"$py\" -r scripts/sklearn-reference/requirements.txt"
			return
		fi
	fi
	print_creation_fixes
}

check_python() {
	if [ "$CLT_FAILED" = 1 ]; then
		skip_clt python
		return
	fi
	local pinned py label var_set resolved probe ver skl
	pinned="$(grep -E '^scikit-learn==' "$ROOT_DIR/scripts/sklearn-reference/requirements.txt" | head -n 1 | sed -E 's/^scikit-learn==//; s/[[:space:]].*$//')"
	var_set=0
	if [ "${WEB_ML_SKLEARN_PYTHON+x}" = x ]; then
		var_set=1
		py="$WEB_ML_SKLEARN_PYTHON"
		label="WEB_ML_SKLEARN_PYTHON"
		case "$py" in
			'' | *[[:space:]]*)
				optional_fail python "WEB_ML_SKLEARN_PYTHON must be the path to a Python executable, not a command"
				print_python_fixes "" 0 1 "$pinned"
				return
				;;
		esac
		case "$py" in
			/*) ;;
			*/*) py="$ROOT_DIR/$py" ;;
		esac
	else
		py="python3"
		label="python3"
	fi
	resolved="$(command -v "$py" 2>/dev/null)" || resolved=""
	if [ -z "$resolved" ]; then
		optional_fail python "$py not found"
		print_python_fixes "" 0 "$var_set" "$pinned"
		return
	fi
	probe="$(probe_python "$py")"
	ver="${probe%%|*}"
	skl="${probe#*|}"
	case "$ver" in
		3.12.*) ;;
		'')
			optional_fail python "$label at $resolved did not report a Python version; Layers A, B and D need Python 3.12"
			print_python_fixes "$py" 0 "$var_set" "$pinned"
			return
			;;
		*)
			optional_fail python "$label is Python $ver at $resolved; Layers A, B and D need Python 3.12"
			print_python_fixes "$py" 0 "$var_set" "$pinned"
			return
			;;
	esac
	if [ -z "$skl" ]; then
		optional_fail python "$label has no scikit-learn"
		print_python_fixes "$py" 1 "$var_set" "$pinned"
		return
	fi
	if [ "$skl" != "$pinned" ]; then
		optional_fail python "$label has scikit-learn $skl; expected $pinned"
		print_python_fixes "$py" 1 "$var_set" "$pinned"
		return
	fi
	report PASS python "Python $ver with scikit-learn $skl at $resolved"
	if [ "$var_set" != 1 ]; then
		note "WEB_ML_SKLEARN_PYTHON is unset; the runners use python3."
	fi
}

check_chromium() {
	local path pw_version out rc
	if [ -n "${WEB_ML_CHROMIUM_PATH+x}" ]; then
		if [ -f "$WEB_ML_CHROMIUM_PATH" ] && [ -x "$WEB_ML_CHROMIUM_PATH" ]; then
			report PASS chromium "Chromium at $WEB_ML_CHROMIUM_PATH (WEB_ML_CHROMIUM_PATH)"
		else
			optional_fail chromium "WEB_ML_CHROMIUM_PATH is set but $WEB_ML_CHROMIUM_PATH is not an executable file"
			fix "unset WEB_ML_CHROMIUM_PATH"
			note "or set it to a Chromium executable"
		fi
		return
	fi
	if [ "$BUN_OK" != 1 ] || [ ! -f "$ROOT_DIR/node_modules/playwright-core/package.json" ]; then
		report SKIP chromium "needs Bun and playwright-core (see node-modules)"
		return
	fi
	pw_version="$(grep '"version"' "$ROOT_DIR/node_modules/playwright-core/package.json" | head -n 1 | sed -E 's/^.*"version"[[:space:]]*:[[:space:]]*"([^"]*)".*$/\1/')"
	out="$(BUN_RUNTIME_TRANSPILER_CACHE_PATH=0 bun --no-install -e 'import { chromium } from "playwright-core"; console.log(chromium.executablePath());' 2>/dev/null)"
	rc=$?
	if [ "$rc" -ne 0 ]; then
		optional_fail chromium "could not ask playwright-core for its Chromium path"
		fix "bunx playwright-core install chromium"
		note "or set WEB_ML_CHROMIUM_PATH to an existing Chromium"
		return
	fi
	path="$(printf '%s\n' "$out" | head -n 1)"
	if [ -n "$path" ] && [ -f "$path" ] && [ -x "$path" ]; then
		report PASS chromium "Chromium for playwright-core $pw_version at $path"
	else
		optional_fail chromium "Chromium for playwright-core $pw_version not installed"
		fix "bunx playwright-core install chromium"
		note "or set WEB_ML_CHROMIUM_PATH to an existing Chromium"
	fi
}

check_git_clean() {
	if [ "$CLT_FAILED" = 1 ]; then
		skip_clt git-clean
		return
	fi
	local status count line
	if ! command -v git >/dev/null 2>&1; then
		optional_fail git-clean "git not found; evaluation manifests will record dirty: unknown"
		return
	fi
	if ! git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
		optional_fail git-clean "not a Git checkout; evaluation manifests will record dirty: unknown"
		return
	fi
	status="$(git --no-optional-locks -C "$ROOT_DIR" status --porcelain 2>/dev/null)"
	if [ -z "$status" ]; then
		report PASS git-clean "working tree clean"
		return
	fi
	count="$(printf '%s\n' "$status" | awk 'END { print NR }')"
	optional_fail git-clean "$count uncommitted or untracked paths; evaluation manifests will record dirty: true"
	while IFS= read -r line; do
		note "$line"
	done <<EOF
$(printf '%s\n' "$status" | head -n 5)
EOF
	if [ "$count" -gt 5 ]; then
		note "…"
	fi
	fix "git status"
	note "Commit, or move the listed paths out of the checkout, before an evaluation run."
}

printf 'web-ml test environment check\n'
printf 'Repository: %s\n' "$ROOT_DIR"
printf 'Run fix commands from the repository root.\n'
printf '\n'
printf 'Required for unit tests (bun run test)\n'
check_xcode_clt
check_bun
check_zig
check_emsdk
check_node_modules
printf '\n'
printf 'Optional: scikit-learn reference (Layers A, B and D)\n'
check_python
printf '\n'
printf 'Optional: Chromium (Layer D)\n'
check_chromium
printf '\n'
printf 'Optional: evaluation evidence\n'
check_git_clean
printf '\n'

if [ "$STRICT" = 1 ]; then
	if [ "$FAIL_COUNT" -eq 0 ]; then
		verdict="All items: OK."
	else
		verdict="All items: FAILED."
	fi
elif [ "$REQUIRED_FAILED" = 0 ]; then
	verdict="Required items: OK."
else
	verdict="Required items: FAILED."
fi
printf 'Summary: %s passed, %s failed, %s warnings, %s skipped. %s\n' \
	"$PASS_COUNT" "$FAIL_COUNT" "$WARN_COUNT" "$SKIP_COUNT" "$verdict"

if [ "$REQUIRED_FAILED" = 1 ] || { [ "$STRICT" = 1 ] && [ "$FAIL_COUNT" -gt 0 ]; }; then
	exit 1
fi
exit 0
