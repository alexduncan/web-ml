# Running the tests

This guide explains each kind of test in `web-ml` and how to run all of them from a terminal on macOS. Each test's exact requirements are in the specifications linked below. For the contribution workflow, see [CONTRIBUTING.md](CONTRIBUTING.md).

Automated checks run on Linux (`ubuntu-latest`) in GitHub Actions: [`ci.yml`](.github/workflows/ci.yml) for formatting, type check, build and tests on every push to `main` and pull request, [`sklearn-differential.yml`](.github/workflows/sklearn-differential.yml) for the scikit-learn comparison, and [`release.yml`](.github/workflows/release.yml) for tag-triggered releases. This guide covers the interactive macOS setup for running the same checks locally.

## Test overview

| Test                                   | Command                                 | What it checks                                                                                                                                                                                        | Needs                  |
| -------------------------------------- | --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Unit and integration tests             | `bun run test`                          | Each part of the library does what its specification says, including training models in real Web Workers and running the WebAssembly modules.                                                         | Core                   |
| Type check                             | `bun run typecheck`                     | The TypeScript compiler confirms that the library and evaluation scripts use their types consistently, without running any code.                                                                      | Bun                    |
| Model catalogue validation             | `bun run validate:model-specifications` | The machine-readable model descriptions shipped with the package match their schema.                                                                                                                  | Bun                    |
| Build verification                     | `bun run build`                         | The package builds, and its worker bundles, type declarations, package exports and WebAssembly exports are all present.                                                                               | Core                   |
| Numerical comparison (Layer A)         | `bun run benchmark:sklearn`             | Each web-ml model and its scikit-learn counterpart, trained on the same small fixed datasets, give outputs that agree within set tolerances.                                                          | Core, Python           |
| Predictive quality (Layer B)           | `bun run evaluation:quality`            | How accurately web-ml and scikit-learn predict data they were not trained on, when both use identical training and test splits.                                                                       | Core, Python           |
| Robustness (Layer C)                   | `bun run evaluation:robustness`         | The models are given extreme and invalid inputs, and training is cancelled and restarted. Each case must be handled the documented way.                                                               | Core                   |
| Execution cost (Layer D)               | `bun run evaluation:browser`            | Training and prediction time, and sampled memory, in headless Chromium, alongside scikit-learn running natively in Python. These are different runtimes, so the timings are not a like-for-like race. | Core, Python, Chromium |
| Evaluation report                      | `bun run evaluation:report`             | Not a test. It combines the saved Layer A–D results into tables, charts and a checksummed bundle, without training anything.                                                                          | Bun                    |
| Linear WASM micro-benchmark (optional) | `bun run benchmark:linear-wasm`         | Times the Linear Regression WebAssembly kernels against the TypeScript reference on synthetic data.                                                                                                   | Core                   |

**Core** means Bun, Zig and Emscripten (see [Toolchain, repository and build](#toolchain-repository-and-build)). **Python** means the [Python 3.12 environment](#python-312-and-scikit-learn-191). **Chromium** is covered in the [Chromium setup](#chromium).

The specifications behind each test:

- [Unit tests](specification/internals/testing/unit-tests.md) for the unit and integration suite.
- [Differential testing](specification/internals/testing/differential-testing.md) for Layer A.
- [Model evaluation](specification/internals/testing/model-evaluation.md) for all four layers, the report and how to interpret the results.
- [Evaluation inventory](specification/internals/testing/model-evaluation-inventory.md) for which models each layer covers.

## Set up macOS

These steps work on Apple Silicon and Intel Macs. The first four rows of the overview table need only the [toolchain, repository and build setup](#toolchain-repository-and-build).

| Tool                     | Version                                                                 | Used for                                   |
| ------------------------ | ----------------------------------------------------------------------- | ------------------------------------------ |
| Xcode Command Line Tools | Any                                                                     | Compilers and Git                          |
| Homebrew                 | Any                                                                     | Small utilities and, optionally, Python    |
| Bun                      | Current stable (not pinned)                                             | Dependencies, scripts and tests            |
| Zig                      | Exactly the version in [`scripts/zig.version`](scripts/zig.version)     | Linear and Logistic Regression WebAssembly |
| Emscripten SDK           | Exactly the version in [`scripts/emsdk.version`](scripts/emsdk.version) | LIBSVM (SVC and SVR) WebAssembly           |
| Python and scikit-learn  | Python 3.12 and scikit-learn 1.9.1                                      | Reference results for Layers A, B and D    |
| Chromium                 | The build expected by `playwright-core` 1.65.1                          | Layer D browser timings                    |

### Toolchain, repository and build

Follow [Local development setup](CONTRIBUTING.md#local-development-setup) in CONTRIBUTING.md through “Build the library”. On macOS:

- Run `xcode-select --install`. Install Homebrew using the instructions at [brew.sh](https://brew.sh), then run `brew install git xz`.
- In the CONTRIBUTING.md Zig block, use this `ZIG_ARCHIVE` assignment to select the archive for your Mac. Read `ZIG_VERSION` from the repository root before changing directories:

  ```bash
  ZIG_VERSION="$(cat scripts/zig.version)"
  ZIG_ARCHIVE="zig-$(uname -m | sed 's/arm64/aarch64/')-macos-${ZIG_VERSION}.tar.xz"
  ```

- If Homebrew's `zig` matches the version in [`scripts/zig.version`](scripts/zig.version), keep it and run `brew pin zig`.
- Homebrew's `emscripten` supplies a different `emcc`. Run `source "$HOME/emsdk/emsdk_env.sh"` to select the pinned SDK in your terminal.
- Each worktree has its own `.cache/emscripten`. The first LIBSVM build is slower because it compiles the Emscripten system libraries for that cache.
- Run `bun install --frozen-lockfile` after every pull.

### Python 3.12 and scikit-learn 1.9.1

Layers A, B and D compare web-ml with scikit-learn. The runners use the Python executable named by `WEB_ML_SKLEARN_PYTHON`, falling back to `python3` if it is not set. macOS's own `python3` is usually the wrong version, so create a dedicated environment.

Create it **outside the repository**. The evaluation records whether the source tree was modified (`git status --porcelain`), and an environment folder inside the checkout would mark every run as modified.

**Option A: uv** (installs Python 3.12 for you if needed)

```bash
uv venv --python 3.12 "$HOME/.venvs/web-ml-sklearn"
uv pip install --python "$HOME/.venvs/web-ml-sklearn/bin/python" -r scripts/sklearn-reference/requirements.txt
```

**Option B: Homebrew Python**

```bash
brew install python@3.12
python3.12 -m venv "$HOME/.venvs/web-ml-sklearn"
"$HOME/.venvs/web-ml-sklearn/bin/python" -m pip install -r scripts/sklearn-reference/requirements.txt
```

With either option, point the runners at the environment and check it. The variable must be the path to a Python executable, not a command such as `uv run python`:

```bash
export WEB_ML_SKLEARN_PYTHON="$HOME/.venvs/web-ml-sklearn/bin/python"
"$WEB_ML_SKLEARN_PYTHON" -c "import sys, sklearn; print(sys.version.split()[0], sklearn.__version__)"
```

This must print a 3.12 version and `1.9.1`.

### Chromium

Run this from the repository root after [installing the project dependencies](#toolchain-repository-and-build), so that it uses the project's pinned `playwright-core` and downloads the matching Chromium:

```bash
bunx playwright-core install chromium
```

This downloads only the browser. The `playwright-core` package itself comes from `bun install` in [Toolchain, repository and build](#toolchain-repository-and-build). To use a Chromium you already have, pass `--chromium-path` or set `WEB_ML_CHROMIUM_PATH` instead.

### In every new terminal

The Emscripten and Python settings last only for the current terminal. Before running tests in a new one:

```bash
cd web-ml
source "$HOME/emsdk/emsdk_env.sh"
export WEB_ML_SKLEARN_PYTHON="$HOME/.venvs/web-ml-sklearn/bin/python"
```

You can add the last two lines to `~/.zshrc` to make them permanent. `bash scripts/check-test-environment.sh` confirms the terminal is ready.

## Run the tests

### Prepare

Check the whole setup (the toolchain, Python and Chromium setup above, and a clean tree) without installing or configuring anything. Each failure line is followed by the commands that fix it:

```bash
bash scripts/check-test-environment.sh --strict
```

Start from a clean tree so that the evaluation records an unmodified source revision:

```bash
git status
```

Create a folder for logs. `reports/model-evaluation/` is ignored by Git, so nothing written there changes the tree:

```bash
mkdir -p reports/model-evaluation/logs
```

Make a pipeline fail when its first command fails, so piping into `tee` cannot hide a failure (zsh; in bash use `set -o pipefail`):

```bash
setopt pipefail
```

Record the environment you are testing in:

```bash
{ sw_vers; uname -m; git rev-parse HEAD; git status --porcelain; bun --version; zig version; emcc --version | head -1; "$WEB_ML_SKLEARN_PYTHON" -c "import sys, sklearn; print(sys.version.split()[0], 'scikit-learn', sklearn.__version__)"; } > reports/model-evaluation/logs/environment.txt 2>&1
```

`requirements.txt` pins only scikit-learn, so also record the NumPy and SciPy versions it installed. With uv:

```bash
uv pip freeze --python "$WEB_ML_SKLEARN_PYTHON" > reports/model-evaluation/logs/python-packages.txt
```

Without uv:

```bash
"$WEB_ML_SKLEARN_PYTHON" -m pip freeze > reports/model-evaluation/logs/python-packages.txt
```

### Unit tests and static checks

`bun run test` rebuilds the WebAssembly modules, then runs the suite:

```bash
bun run test 2>&1 | tee reports/model-evaluation/logs/unit-tests.txt
bun run typecheck 2>&1 | tee reports/model-evaluation/logs/typecheck.txt
bun run validate:model-specifications 2>&1 | tee reports/model-evaluation/logs/model-specifications.txt
```

For a machine-readable JUnit XML copy of the suite results:

```bash
bun test --reporter=junit --reporter-outfile=reports/model-evaluation/logs/unit-tests.xml
```

### Layer A: numerical comparison

The default run covers the expanded cases for every model and saves them where the report can read them. `--legacy` runs the original 15 cases. It cannot be combined with `--output`, so it produces only a log:

```bash
bun run benchmark:sklearn -- --output reports/model-evaluation/numerical 2>&1 | tee reports/model-evaluation/logs/differential.txt
bun run benchmark:sklearn -- --legacy 2>&1 | tee reports/model-evaluation/logs/differential-legacy.txt
```

### Layers B, C and D

Each runner has two profiles:

| Profile        | Seeds      | Time budget per runner | Time limit per case |
| -------------- | ---------- | ---------------------- | ------------------- |
| `fast`         | 17         | 5 minutes              | 30 seconds          |
| `dissertation` | 17, 29, 43 | 1 hour                 | 2 minutes           |

Run `fast` first to check your setup, then `dissertation` for complete evidence. When a runner reaches its time budget, it stops starting new cases, records the remaining ones as `budget-exceeded`, and exits with code 1. To allow a longer run, add `--max-runtime-ms` (for example `--max-runtime-ms 14400000` for four hours).

```bash
bun run evaluation:quality -- --profile dissertation --output reports/model-evaluation/quality 2>&1 | tee reports/model-evaluation/logs/quality.txt
bun run evaluation:robustness -- --profile dissertation --output reports/model-evaluation/robustness 2>&1 | tee reports/model-evaluation/logs/robustness.txt
bun run evaluation:browser -- --profile dissertation --output reports/model-evaluation/browser 2>&1 | tee reports/model-evaluation/logs/browser.txt
```

For the browser benchmark, plug in your Mac and close other demanding applications, because machine load affects the timings. Add `--native-only` to measure only the Python side without Chromium.

**These runners print nothing until they finish.** A quiet terminal is normal. To check that a quality run is still making progress, count its saved predictions from a second terminal; the number rises as cases finish:

```bash
ls reports/model-evaluation/quality/predictions | wc -l
```

For any runner, Activity Monitor should show `bun`, Python or Chromium processes starting and stopping.

### Combined report

```bash
bun run evaluation:report -- --input reports/model-evaluation/numerical --input reports/model-evaluation/quality --input reports/model-evaluation/robustness --input reports/model-evaluation/browser --output reports/model-evaluation/report
```

The report validates every input and writes a SHA-256 manifest of its own files. It never trains a model.

### Exit codes

| Code | Meaning                                                                          |
| ---- | -------------------------------------------------------------------------------- |
| 0    | Success. Runs whose only problems are warnings or unsupported cases also exit 0. |
| 1    | At least one case failed or errored, or the time budget ran out.                 |
| 2    | An option was invalid or does not apply to that runner.                          |

Cases that never ran are kept in the results with a reason. Treat a non-zero exit as part of the evidence rather than re-running until it passes.

## Where the results are

Everything is written under `reports/model-evaluation/`, which Git ignores:

| Folder        | Contents                                         |
| ------------- | ------------------------------------------------ |
| `logs/`       | Terminal output, environment and package lists   |
| `numerical/`  | Layer A results                                  |
| `quality/`    | Layer B results                                  |
| `robustness/` | Layer C results                                  |
| `browser/`    | Layer D results                                  |
| `report/`     | The combined report, tables, charts and manifest |

Read results alongside the limitations in the [model evaluation protocol](specification/internals/testing/model-evaluation.md#reproduction). Synthetic data, fixed options and different random streams mean that agreement on these cases does not prove agreement everywhere.

## Troubleshooting

- **Not sure what is missing:** run `bash scripts/check-test-environment.sh`.
- **`Cannot find package 'playwright-core'`** (or any other package): your `node_modules` predates a dependency. Run `bun install --frozen-lockfile`. Installing Chromium with `bunx` does not install the package.
- **The Zig build says it expected a different version:** compare `zig version` with [`scripts/zig.version`](scripts/zig.version), and make sure that version's directory comes first on your `PATH`.
- **`emcc` reports the wrong version:** run `source "$HOME/emsdk/emsdk_env.sh"` in the same terminal, then check `command -v emcc`.
- **The build says emcc failed to run:** read the emcc output it prints. When it names a sandbox write denial, the session running the build cannot write the path shown; the SDK is installed. Check that `EM_CACHE` is unset or points to a writable directory.
- **A WebAssembly test cannot find its module:** run `bun run build`, or use `bun run test`, which builds the modules first.
- **Python errors such as `No module named 'sklearn'` or a version mismatch:** `WEB_ML_SKLEARN_PYTHON` is probably not set in this terminal. Follow [In every new terminal](#in-every-new-terminal).
- **`Chromium unavailable`:** follow the [Chromium setup](#chromium), or pass `--chromium-path`.
- **A runner seems stuck:** see the progress check under [Layers B, C and D](#layers-b-c-and-d).

## Windows and Linux

This guide covers macOS only. If you would like step-by-step instructions for Windows or Linux, please open an issue on the project's GitHub repository asking for them. Meanwhile, [CONTRIBUTING.md](CONTRIBUTING.md#local-development-setup) covers installing the toolchains on Linux, and on Windows you can follow the Linux steps inside WSL2.
