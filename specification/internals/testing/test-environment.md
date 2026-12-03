# Test Environment Check

`scripts/check-test-environment.sh` is a read-only check of the local toolchain that the unit tests and the evaluation layers need. Run it with `bash scripts/check-test-environment.sh`, which works before Bun is installed, or `bun run check:test-environment`. It prints one result line per item and, for each failure, the exact commands that fix it. It is development tooling: nothing under `src/` or the packed `dist/` depends on it.

## Contract

- **Read-only.** The script never installs, downloads or configures anything. It runs no package manager install (`bun install`, `bun add`, `bunx`, `pip`, `uv`, `brew`, `apt-get`), no `curl`, no `git clone`, no `sudo`, no `xcode-select --install`, no `emsdk install` or `emsdk activate`. It writes nothing to the checkout or to shell startup files and exports nothing into the caller's shell, because it is executed and not sourced. Fix commands are printed for the contributor to run.
- **Same pins as the build.** Zig's version is read from `scripts/zig.version` as `scripts/build-zig-wasm.sh` reads it, and Emscripten's from `scripts/emsdk.version` as `scripts/build-svm-wasm.sh` reads it. The `emsdk` item calls `activate_pinned_emsdk` from `scripts/activate-emsdk.sh` in a subshell, so it accepts exactly what `bun run build:svm-wasm` accepts and no `PATH` change leaks into later items. Before activation the subshell sets `EM_CACHE`, when unset, to the directory builds use (`.cache/emscripten` in the checkout) without creating it, so activation creates nothing. The scikit-learn version comes from `scripts/sklearn-reference/requirements.txt`.
- **Same resolution as the runners.** Python is `WEB_ML_SKLEARN_PYTHON` when set (a relative value is resolved against the repository root), else `python3`. Chromium is `WEB_ML_CHROMIUM_PATH` when set, else `chromium.executablePath()` from the installed `playwright-core`, asked with `bun --no-install -e`.
- **Runs from any directory.** The script finds the repository root from its own path and runs every probe from there.
- **Bash 3.2.** It works with macOS's `/bin/bash`. Besides the probed tools it calls only `uname`, `awk`, `sed`, `grep`, `tr`, `head` and `dirname`.

## Trusted probes

The read-only guarantee covers the script's own actions and the arguments it chooses for each probe (`--version`, `version`, `-c` with a print, `-m pip --version`, `rev-parse`, `status --porcelain` with `--no-optional-locks`, and `emsdk construct_env` inside `emsdk_env.sh`). The probed tools are trusted not to write for those invocations. Three writes happen by default, and the script disables them; it sets one precaution and allows one exception.

- `PYTHONDONTWRITEBYTECODE=1` is exported immediately after argument parsing. Importing a module would otherwise write `__pycache__` files, including into the `site-packages` of the recommended environment and, for Apple's `/usr/bin/python3`, under `$HOME/Library/Caches/com.apple.python`. Every Python the check starts inherits it, including the emsdk launcher run by `emsdk_env.sh`.
- `EMCC_SKIP_SANITY_CHECK=1` is exported at the same point. Without it, `emcc --version` runs Emscripten's sanity check, which writes `cache/sanity.txt` and `cache.lock` and may erase the Emscripten cache. Emscripten reads it as a plain environment variable, so Python's `-E` flag does not affect it.
- The Chromium probe runs with `BUN_RUNTIME_TRANSPILER_CACHE_PATH=0`, so `bun -e` does not write Bun's transpiler cache under `$HOME`.
- Precaution: `-m pip --version` runs with `PIP_DISABLE_PIP_VERSION_CHECK=1`. pip exits while parsing options, before its self-update check, so this writes nothing today.
- **Allowed exception: the `emcc` bytecode exception.** The `emcc` launcher starts Python as `exec "$PYTHON" -E "$0.py"`. The `-E` flag makes Python ignore every `PYTHON*` variable, so `PYTHONDONTWRITEBYTECODE` cannot stop that Python from writing compiled files for the modules it imports. They land inside the Emscripten installation that provides `emcc`, and inside the installation of the Python `emcc` starts (`PYTHON`, else `EMSDK_PYTHON`, else the `python3` on `PATH`, else the `python` on `PATH`), for its standard-library modules. The check must reuse `activate_pinned_emsdk`, which runs `emcc --version` itself, and any normal `emcc` use writes the same caches, so the exception is accepted. No other file than compiled Python files is written, and nothing is written in the checkout or in shell startup files.

## Invocation and exit status

```text
bash scripts/check-test-environment.sh [--strict] [--help]
bun run check:test-environment [--strict]
```

`--help` prints usage and exits 0. `--strict` makes failed optional items count as failures. Any other argument prints `Unknown option: <arg>` and the usage to stderr and exits 2 before any check runs.

| Code | Meaning                                                                                           |
| ---- | ------------------------------------------------------------------------------------------------- |
| 0    | Every required item passed or was skipped as not applicable. Optional items may have warned.      |
| 1    | At least one required item failed, or `--strict` was given and at least one optional item failed. |
| 2    | Invalid argument.                                                                                 |

`SKIP` never causes exit 1 by itself.

## Output

Fixed-width plain text, with no colour or JSON. After a three-line header, four groups appear in a fixed order even when every item passes: required items, then optional Python, Chromium and evaluation-evidence groups. Each item is `  STATUS  id  message`, with the status one of `PASS`, `FAIL`, `WARN` or `SKIP` and the id padded to 12 characters. Indented `fix:` lines are complete shell commands, runnable as printed from the repository root, in order. Paths under the home directory are printed as `"$HOME/…"`. Indented `note:` lines carry context that is not a command. The final line counts each status and ends with `Required items: OK.` or `Required items: FAILED.`, or, with `--strict`, `All items: OK.` or `All items: FAILED.`

## Items

| Id          | Class                | Passes when                                                                                                                                       |
| ----------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `xcode-clt` | Required, macOS only | `xcode-select -p` prints an existing directory with an executable `usr/bin/git`. `SKIP` "not macOS" elsewhere.                                    |
| `bun`       | Required             | `bun --version` runs.                                                                                                                             |
| `zig`       | Required             | `zig version` equals `scripts/zig.version`. Fixes use an existing `$HOME/.local/opt/zig-<v>` or the archive steps from `CONTRIBUTING.md`.         |
| `emsdk`     | Required             | `activate_pinned_emsdk` succeeds for `scripts/emsdk.version`. A `PASS` through the SDK notes the older `emcc` on `PATH` and the `source` command. |

An `emsdk` `FAIL` reports what activation recorded: no `emcc` on `PATH`; another version (with a note naming that `emcc` and its version line); or an `emcc` that failed to run, with its exit status and the last ten lines of its output as notes. When that output contains `Operation not permitted`, `Permission denied` or `Read-only file system`, a note names the denied path as a probable sandbox write denial and no install fixes are printed, because the SDK is installed.
| `node-modules` | Required | Every `bun.lock` v1 `packages` entry is installed at its locked version under its nested `node_modules` path. Entries with `os` or `cpu` metadata are skipped. |
| `python` | Optional (Layers A, B and D) | Python 3.12 with the pinned scikit-learn. Fixes target `$HOME/.venvs/web-ml-sklearn`, outside the checkout, and never `pip install` into an unset `python3`. |
| `chromium` | Optional (Layer D) | An executable at `WEB_ML_CHROMIUM_PATH`, or at the path `playwright-core` reports. `SKIP` without Bun or `playwright-core`. |
| `git-clean` | Optional (evidence) | `git status --porcelain` is empty, the state evaluation manifests record as `dirty`. |

Required means needed by `bun run test`. An environment inside the checkout would make `git-clean` fail, which is why the documented Python environment lives under `$HOME/.venvs`.

### macOS installer-prompt shims

On macOS, `/usr/bin/python3` and `/usr/bin/git` are shims that open the Command Line Tools installer when the tools are absent, and `emcc` and the emsdk launcher fall back to `python3`. So when `xcode-clt` fails (not installed, or no executable `usr/bin/git` under the selected directory), the `emsdk`, `python` and `git-clean` items report `SKIP` "needs the Xcode Command Line Tools" before any of them runs `emcc`, sources an emsdk file, or looks up or runs Python or `git`. The `xcode-clt` failure already makes the run exit 1, so the skip hides nothing; the `emsdk` item notes that the check should be run again afterwards. `uv`, `python3.12` and `brew` are only ever looked up with `command -v`.

## Non-goals

The check does not install or configure anything (an opt-in `--install` mode is deferred and would need its own plan), does not check that `dist/` or the generated WASM modules are built, does not check Python packages other than scikit-learn or a minimum Bun version, does not support native Windows, and offers no machine-readable output.

## Keeping it current

The check observes contracts owned elsewhere: the setup in [CONTRIBUTING](../../../CONTRIBUTING.md), `scripts/activate-emsdk.sh`, the build scripts' version pins and the evaluation runners' Python and Chromium resolution. It must change when they change. `scripts/check-test-environment.test.ts` runs the real script against a fixture checkout with stub executables, as listed in [Unit Tests](unit-tests.md#development-environment-check).
