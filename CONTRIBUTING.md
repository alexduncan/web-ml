# Contributing to web-ml

Thank you for considering a contribution to `web-ml`. **Bug fixes are particularly welcome and highly valued**, especially fixes to numerical correctness, edge cases, browser compatibility, and confusing errors. You do not need to invent an algorithm or redesign the architecture to make a useful contribution. A small, well-tested correction can help every application using the library.

We also welcome regression tests, performance improvements, clearer types and documentation, implementations of existing specifications, and new capabilities that fit the project's vision. Focused contributions are easier to review and land; please open an issue or discussion first when a change proposes a new behavior or conflicts with an existing specification.

## Code of Conduct

Participation in this project is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). By contributing you agree to uphold it.

## Security

Do not report vulnerabilities in public issues. Follow [SECURITY.md](SECURITY.md) and use GitHub Private Vulnerability Reporting.

## AI-Assisted Contributions

You may use AI assistants, but you are the author of what you submit. You must:

- Understand every line of the change and be able to explain and defend it in review.
- Review the output yourself and run the relevant tests and checks locally; do not submit unverified generated code, tests, or documentation.
- Disclose meaningful AI assistance in the pull request description (the pull request template has a checkbox for it).

Maintainers may close contributions that show no human understanding or review.

## Developer Certificate of Origin

Contributions are accepted under the [Apache-2.0 licence](LICENSE.md) and the [Developer Certificate of Origin](https://developercertificate.org/). Certify it by signing off each commit:

```bash
git commit -s
```

This adds a `Signed-off-by: Your Name <you@example.com>` trailer using your Git `user.name` and `user.email`.

## Reporting a bug

Please include enough detail for someone else to reproduce the problem:

- The steps and input data needed to trigger it.
- What you expected and what actually happened, including the full error and relevant stack trace.
- The browser and version, operating system, and whether the app runs on HTTPS or localhost.
- For training or deployment problems, relevant worker, Web Locks, IndexedDB, CSP, or cross-origin-isolation details.
- A minimal runnable example or small reproduction project when possible.

Remove private data, credentials, and customer information before sharing logs or examples. If you have only a partial reproduction, report what you have; a complete example is helpful but is not a prerequisite for filing a bug.

## How the repository fits together

`web-ml` is a browser library. The page-side training client transfers batches, forwards events and cancellation, and hydrates the completed result. A shared training orchestrator validates and assembles data and schedules compute workers. Compute workers run fitting tasks; fitted models are returned as portable state and expose synchronous prediction after hydration. Training has no synchronous or main-thread fallback.

The numerical implementation is intentionally behind an internal backend boundary. Models that have not migrated use the TypeScript reference backend built with `numpy-ts`; LinearRegression and LogisticRegression have model-specific Zig/WebAssembly kernels; SVC and SVR use the vendored LIBSVM solver compiled with Emscripten. These are implementation boundaries, not permission to change the public contract. See the [architecture specification](specification/ARCHITECTURE.md), [worker-training specification](specification/internals/worker-training.md), [numerical computing specification](specification/internals/numerical-computing-core.md), and [SVM specification](specification/internals/svm.md) for the detailed requirements.

### Repository and source layout

Use the existing subsystem directories as the default home for new files. Model
implementations and their unit tests belong with the corresponding model family;
shared training orchestration belongs in `src/training/`, and shared input or
array utilities belong in `src/core/`. Keep compute-worker entrypoints thin and
put fitting logic with the model or shared task kernel it implements. Put reusable
fixtures shared by multiple test files in `test/`; keep model-specific tests
colocated with their implementation.

| Directory                              | Purpose and placement guidance                                                                                                                                                                                        |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/models/clustering/`               | Clustering estimators and their focused tests, currently K-Means.                                                                                                                                                     |
| `src/models/dimensionality-reduction/` | Dimensionality-reduction transformers and compositions, currently PCA and the PCA pipeline.                                                                                                                           |
| `src/models/linear/`                   | Linear and polynomial regressors, logistic regression, their numerical helpers, and model-specific Zig/WASM source or generated module locations.                                                                     |
| `src/models/bayesian/`                 | Bayesian classifier implementations and shared family types.                                                                                                                                                          |
| `src/models/distance-based/`           | Distance-based neighbor estimators and shared family types.                                                                                                                                                           |
| `src/models/neural-networks/`          | Neural-network estimators and family-level shared code.                                                                                                                                                               |
| `src/models/support-vector-machines/`  | SVC/SVR implementations, their adapter and bridge, and the vendored LIBSVM source. Read `src/models/support-vector-machines/README.md` and the SVM specification before changing this integration.                    |
| `src/models/trees/`                    | Tree-based estimators and shared family types.                                                                                                                                                                        |
| `src/core/`                            | Generic internal input validation and array utilities used across model families. Do not put a model-specific helper here.                                                                                            |
| `src/metrics/`                         | Shared metrics exposed by the library; keep metric behavior independent of any one estimator.                                                                                                                         |
| `src/inspection/`                      | Model-agnostic inspection of fitted models on the calling thread: `featureContributions` and `permutationImportance`. Keep it free of any one model's internals beyond the documented inspection hooks.               |
| `src/training/`                        | Public training client, orchestration, worker protocols and entrypoints, compute task dispatch, hydration, caches, and cross-validation/tuning. This is shared training infrastructure, not a model-family directory. |
| `src/types.ts`                         | Shared public structural types; backend-specific types remain internal.                                                                                                                                               |
| `test/`                                | Reusable fixtures shared across implementation areas. Keep one-family tests beside that family's source instead.                                                                                                      |
| `scripts/`                             | Build and validation tooling, including WebAssembly build scripts.                                                                                                                                                    |
| `specification/`                       | Canonical requirements: `public-api/` (published consumer contract and model catalogue), `internals/` (workers, backends, WASM/SVM build, tests), and `plans/`. Update the affected specification with each change.   |
| `user-guide/`                          | User-facing guides for supported library behavior.                                                                                                                                                                    |
| `demo/`                                | Browser demo application and its demo-only code.                                                                                                                                                                      |

The implemented model-family directories use the exact Family IDs listed in
[`specification/public-api/models.md`](specification/public-api/models.md). Put a new implemented
family under `src/models/<Family ID>/`; do not create source directories for
future proposals until they are implemented. When a source directory is added,
renamed, or moved, update this map and any affected build or architecture
documentation in the same change.

## Local development setup

The complete development build uses Bash scripts and two pinned native toolchains. macOS and Linux are the documented development environments. The repository does not contain a Windows CI workflow or a native PowerShell build path; on Windows, use a Linux environment such as WSL2 and follow the Linux instructions. Keep Bun, Zig, Emscripten, and the repository checkout in that same environment.

### Prerequisites

Install or make available:

- Git.
- Bash, `curl`, `tar`, and support for extracting `.tar.xz` archives (`xz`).
- Bun for dependency management, scripts, bundling, and tests. `package.json` does not pin a Bun runtime version; use a current stable Bun that supports the checked-in `bun.lock`.
- Zig at the exact version in [`scripts/zig.version`](scripts/zig.version). It is needed to build the model-specific numerical WebAssembly modules.
- The Emscripten SDK (`emsdk`) at the exact version in [`scripts/emsdk.version`](scripts/emsdk.version). It compiles the vendored LIBSVM solver to WebAssembly.
- Python 3 for the Emscripten SDK on Linux. On macOS, install the Xcode Command Line Tools; the Emscripten setup notes also list CMake among the platform prerequisites.

For Debian or Ubuntu, the common shell and archive tools can be installed with:

```bash
sudo apt-get update
sudo apt-get install git curl unzip xz-utils python3
```

Bun's Linux installer needs `unzip`. Use your distribution's package names on other Linux systems. On macOS, `xcode-select --install` installs the command-line tools; install CMake with your usual package manager if it is not already present (for example, `brew install cmake` when Homebrew is installed).

Install Bun on macOS or Linux with the [official installer](https://bun.sh/docs/installation):

```bash
curl -fsSL https://bun.com/install | bash
```

Open a new terminal if needed, then verify the tools:

```bash
git --version
bun --version
bash --version
```

The repository pins Zig and Emscripten, but does not pin Bun. The lockfile is `bun.lock`; use Bun for repository dependency management and commands rather than npm, yarn, or pnpm.

### Check the native toolchain versions

Before running the full test suite, check which compiler executables this shell will use:

```bash
command -v emcc
emcc --version
command -v zig
zig version
```

The versions must match [`scripts/emsdk.version`](scripts/emsdk.version) and [`scripts/zig.version`](scripts/zig.version). A Homebrew Emscripten installation can be useful for other projects, but Homebrew may provide a different release than this repository requires. The SVM build automatically selects the pinned SDK from `$EMSDK` or `$HOME/emsdk` if the active `emcc` does not match. If your emsdk checkout lives elsewhere, set `EMSDK` to its directory.

```bash
source "$HOME/emsdk/emsdk_env.sh"
```

Then rerun `command -v emcc` and `emcc --version` to confirm the current shell uses the pinned SDK. This manual activation is optional for `bun run build:svm-wasm`, which selects the pinned SDK automatically when needed.

### Clone the repository and install dependencies

Use the repository URL provided by its hosting page (there is no remote URL encoded in this checkout):

```bash
git clone <repository-url> web-ml
cd web-ml
bun install --frozen-lockfile
```

`bun install --frozen-lockfile` installs the versions in `bun.lock` and fails rather than silently changing the lockfile if the manifest and lockfile disagree. Keep dependency changes intentional and commit the corresponding lockfile update.

### Install the pinned Zig compiler

The Zig build script reads [`scripts/zig.version`](scripts/zig.version) and requires `zig version` to match. Zig compiles the LinearRegression and LogisticRegression WebAssembly kernels. Use the matching archive from the [official Zig downloads](https://ziglang.org/download/); do not substitute whichever Zig version happens to be installed by a system package manager.

Choose the archive for your OS and CPU:

| Platform            | `ZIG_ARCHIVE` value                  |
| ------------------- | ------------------------------------ |
| macOS Apple Silicon | `zig-aarch64-macos-<version>.tar.xz` |
| macOS Intel         | `zig-x86_64-macos-<version>.tar.xz`  |
| Linux ARM64         | `zig-aarch64-linux-<version>.tar.xz` |
| Linux x86-64        | `zig-x86_64-linux-<version>.tar.xz`  |

From the repository root, run the following commands on Apple Silicon. On another platform, use the matching archive pattern from the table with `${ZIG_VERSION}` in place of `<version>`.

```bash
ZIG_VERSION="$(cat scripts/zig.version)"
cd /tmp
ZIG_ARCHIVE="zig-aarch64-macos-${ZIG_VERSION}.tar.xz"
curl -fLO "https://ziglang.org/download/${ZIG_VERSION}/${ZIG_ARCHIVE}"
tar -xJf "${ZIG_ARCHIVE}"
mkdir -p "$HOME/.local/opt"
ZIG_DIR="${ZIG_ARCHIVE%.tar.xz}"
mv "${ZIG_DIR}" "$HOME/.local/opt/zig-${ZIG_VERSION}"
export PATH="$HOME/.local/opt/zig-${ZIG_VERSION}:$PATH"
zig version
```

The final command must print the version in [`scripts/zig.version`](scripts/zig.version). To make Zig available in new terminals, add `$HOME/.local/opt/zig-<version>` to `PATH` in your shell startup file, with `<version>` from the version file. For example, run the following from the repository root for zsh:

```bash
ZIG_VERSION="$(cat scripts/zig.version)"
echo "export PATH=\"\$HOME/.local/opt/zig-${ZIG_VERSION}:\$PATH\"" >> ~/.zshrc
```

From the repository root, build and check the Zig modules:

```bash
bun run build:zig-wasm
```

The generated files are `src/models/linear/wasm/linear-regression.v2.wasm` and `src/models/linear/wasm/logistic-regression.v1.wasm`. The script also copies them into `dist/wasm/` for packaging. These are build outputs, not Zig source; do not commit them.

### Install and activate the pinned Emscripten SDK

Emscripten is required to compile the vendored LIBSVM 3.37 C++ sources and the narrow web-ml bridge. The build script reads [`scripts/emsdk.version`](scripts/emsdk.version) and rejects an `emcc` version that does not match. Follow the [official emsdk installation guide](https://emscripten.org/docs/getting_started/downloads.html), installing the version pinned by this repository rather than `latest`.

From the repository root on macOS or Linux, clone emsdk once, install and activate the pinned toolchain, then load its environment into the current shell:

```bash
EMSDK_VERSION="$(cat scripts/emsdk.version)"
git clone https://github.com/emscripten-core/emsdk.git "$HOME/emsdk"
"$HOME/emsdk/emsdk" install "${EMSDK_VERSION}"
"$HOME/emsdk/emsdk" activate "${EMSDK_VERSION}"
source "$HOME/emsdk/emsdk_env.sh"
command -v emcc
emcc --version
```

Confirm the output identifies the version in [`scripts/emsdk.version`](scripts/emsdk.version). Build scripts automatically source the SDK when the current `emcc` differs. To use it manually in each new terminal session, run:

```bash
source "$HOME/emsdk/emsdk_env.sh"
```

You may add that line to your shell startup file if you want the environment loaded automatically. Otherwise activation must be repeated in each terminal that builds the SVM module. From the repository root, run:

```bash
bun run build:svm-wasm
```

This generates `src/models/support-vector-machines/wasm/libsvm.js` and `src/models/support-vector-machines/wasm/libsvm.wasm`. The package build copies these artifacts and the upstream license into `dist/wasm/`. The generated glue and binary are build outputs; do not commit them. Keep the vendored LIBSVM source and its license under `src/models/support-vector-machines/vendor/libsvm/` intact. See [`src/models/support-vector-machines/README.md`](src/models/support-vector-machines/README.md) and the [SVM specification](specification/internals/svm.md) before changing that integration.

### Check your environment

Before building, check the whole setup in one pass:

```bash
bash scripts/check-test-environment.sh
# or, once Bun is installed:
bun run check:test-environment
```

Items needed by `bun run test` (Command Line Tools on macOS, Bun, Zig, the Emscripten SDK and installed dependencies) are required. The scikit-learn Python environment, Chromium and a clean Git tree are optional; `--strict` counts them too. The exit status is 0 when no required item failed, 1 when one failed (or, with `--strict`, any item failed) and 2 for an invalid argument. The script never installs, configures or edits anything; its only side effect is the compiled Python files `emcc` may write when asked for its version. Each failure line is followed by the commands that fix it. See [Test environment check](specification/internals/testing/test-environment.md).

### Build the library

With dependencies installed and both pinned compilers available, run the complete package build:

```bash
bun run build
```

This runs `build:svm-wasm`, `build:zig-wasm`, `build:js`, and `build:types` in order. It produces the package JavaScript and declaration entrypoints, the SharedWorker and dedicated orchestrator bundles, the nested-worker probe, grouped compute-worker bundles, and the WebAssembly modules under `dist/`. The build scripts verify worker bundle contents, that each artifact bundles one `numpy-ts` copy and that the built package's predictions match source, public declarations, package exports, and the expected WASM exports.

The main generated package files include `dist/index.js` and `dist/index.d.ts`; `dist/training-orchestrator.js` and `dist/training-orchestrator-dedicated.js`; `dist/training-worker-probe.js`; grouped `dist/training-worker-*.js` entrypoints; and `dist/wasm/` containing the model-specific modules plus `libsvm.js`, `libsvm.wasm`, and `LIBSVM-COPYRIGHT`.

`dist/` is generated and ignored. TypeDoc output under `docs/` is also generated and ignored. The generated modules under `src/models/linear/wasm/` and `src/models/support-vector-machines/wasm/` are ignored build outputs too; do not stage them. Source files such as `.ts`, `.zig`, the SVM bridge, vendored LIBSVM sources, and its license are not generated outputs.

Useful build and verification commands from [`package.json`](package.json):

| Command                  | Purpose                                                                                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `bun run build`          | Full WASM, browser bundle, and declaration/package build.                                                                                              |
| `bun run build:zig-wasm` | Build only the Zig numerical modules.                                                                                                                  |
| `bun run build:svm-wasm` | Build only the LIBSVM WebAssembly module.                                                                                                              |
| `bun run build:js`       | Build browser JavaScript, verify grouped worker bundles and a single bundled `numpy-ts` copy; expects the SVM artifacts from its preceding build step. |
| `bun run build:types`    | Emit declarations and verify the public package and model WASM exports.                                                                                |
| `bun run typecheck`      | Type-check the source without emitting output.                                                                                                         |
| `bun run docs`           | Generate TypeDoc under `docs/`.                                                                                                                        |
| `bun run format`         | Format tracked files for a maintainer baseline.                                                                                                        |
| `bun run format:check`   | Check formatting of tracked files for a maintainer baseline or CI.                                                                                     |

There is currently no `lint` script in `package.json`. Do not assume an unconfigured lint command is available.

### Run tests

The full repository test command builds both WASM toolchains before starting Bun's test runner:

```bash
bun run test
```

The test suite uses the configured preload in [`bunfig.toml`](bunfig.toml). On a fresh checkout, running the raw runner directly does not compile the WASM inputs first. To run `bun test` explicitly, first build both sets of modules:

```bash
bun run build:svm-wasm
bun run build:zig-wasm
bun test
```

SVM, linear-WASM, and logistic-WASM tests need their generated modules. Prefer `bun run test` for a clean, repeatable full-suite run. The test harness uses Bun bridges around the production orchestrator protocol and real compute workers; preserve that integration path when extending worker-backed behavior. See [Unit Tests](specification/internals/testing/unit-tests.md) for its scope and known gaps. The optional scikit-learn differential benchmark is documented in [Differential Testing](specification/internals/testing/differential-testing.md) and is not part of the normal test command. [TESTING.md](TESTING.md) gives an overview of every test and evaluation command, with step-by-step macOS instructions for installing their prerequisites and running them.

The tracked `.githooks/pre-commit` formats staged files with Prettier, dprint and Zig. `bun run git:land` checks formatting on changed files before landing. The `plans:*` and `git:*` scripts are maintainer workflow tools; as an external contributor you do not need them. Fork the repository, create a branch, make your change, run `bun run typecheck`, `bun run build`, `bun test`, and `bunx prettier --check .`, and open a pull request.

`bun run format` writes and `bun run format:check` only checks; there is no `lint` package script. If you change public API documentation, `bun run docs` can regenerate the TypeDoc reference; generated output is not committed.

### Troubleshooting toolchain builds

- **Not sure what is missing:** run `bash scripts/check-test-environment.sh`.
- **`zig: command not found` or the wrong version is reported:** check `command -v zig`, `zig version`, and your `PATH`. Put the directory for the version in [`scripts/zig.version`](scripts/zig.version) before any other Zig installation, then open a new shell or reload its configuration.
- **The Zig script says it expected a different version:** compare `zig version` with [`scripts/zig.version`](scripts/zig.version); the build intentionally rejects a mismatch.
- **`emcc` is missing or reports another version (including a Homebrew version):** source the pinned SDK's `emsdk_env.sh` in the same terminal, then check `command -v emcc` and `emcc --version`. The build script checks against `scripts/emsdk.version`; installing Emscripten alone does not select the version required by this repository.
- **The build says `emcc` failed to run:** the SDK is found but `emcc` exited with an error, printed below the message. A line naming a sandbox write denial means the process may not write the path shown. Emscripten's cache is `.cache/emscripten` in the checkout unless `EM_CACHE` is set.
- **`tar` cannot extract Zig:** install the platform's `xz` support and retry the official archive extraction.
- **A WASM test cannot find its module:** run `bun run build:svm-wasm` and `bun run build:zig-wasm`, or use `bun run test` to build before the suite.
- **`Cannot find package '<name>'`:** `node_modules` predates a dependency; run `bun install --frozen-lockfile`.
- **A package or lockfile error occurs:** use the repository's Bun commands and `bun.lock`; investigate manifest/lockfile drift instead of deleting the lockfile or switching package managers.

## Releasing a package tarball

A release is a versioned tarball built from a committed tree. The contract is in [Package distribution](specification/public-api/package-distribution.md).

1. **Choose the version.** Before `1.0.0`, versions are `0.MINOR.PATCH`. Increase MINOR for any new public capability or breaking change and PATCH for fixes, documentation or packaging-only changes. Use `-rc.N` only for candidates shared before a final. Build metadata (`+...`) is rejected.
2. **Bump and commit.** Set `"version"` in `package.json` and commit it. The command refuses a dirty working tree. Maintainers can replace steps 2 and 3 of this manual route with `bun run release <version> [--dry-run] [--push]` on a clean `main`: it needs `package.json` `"repository"` and non-empty `CHANGELOG.md` `## [Unreleased]` notes, bumps the version, promotes the changelog, runs `bun run format:check` and `bun run verify`, commits, tags `v<version>`, packs the tarball and, with `--push`, pushes `main` and the tag. Pushing a `v*` tag publishes the GitHub Release through `.github/workflows/release.yml`. Run it with `--dry-run` first.
3. **Pack with the pinned toolchains** (see [Local development setup](#local-development-setup)):

   ```bash
   bun run pack:release
   ```

   The command deletes `dist/`, runs `bun run build`, packs with `bun pm pack`, extracts the tarball and checks its contents, export resolution from a standalone consumer directory, relative worker and WASM URLs, and a licence notice for every bundled third-party package. It then writes `releases/web-ml-<version>.tgz` and `releases/web-ml-<version>.tgz.sha256`. On any failure it writes nothing. It also refuses when either output file already exists; bump the version to produce a new tarball.

4. **Keep the files out of git.** `releases/` is ignored; distribute the tarball and its `.sha256` file together.
5. **Check the install from a consumer project.** Verify the checksum, run `bun add ./web-ml-<version>.tgz`, then `bun install --frozen-lockfile --ignore-scripts`.

If a newly bundled third-party package fails the notices check, add its licence text to `THIRD-PARTY-NOTICES.md` under a `## <package>` heading.

## Specification-Driven Development

`web-ml` is a specification-driven project. The authoritative description of intended behavior and implementation lives in [`specification/`](specification/), not in an isolated implementation detail or an old design note. Start with these documents:

1. [Project Vision and Architectural Principles](specification/VISION.md) — purpose, scope, long-term direction, and durable principles.
2. [System Architecture](specification/ARCHITECTURE.md) — component boundaries and system-wide invariants.
3. [Specification Index](specification/README.md) — the complete index and change-area guide for detailed specifications.

Use the index to locate requirements for a particular model, algorithm, API, numerical backend, worker subsystem, test area, or limitation. Follow links within the relevant specifications when they point to related requirements. Read [`AGENTS.md`](AGENTS.md) for the repository's canonical coding-agent workflow and engineering rules.

Specifications are **living documents, not historical design notes**. For a behavior-affecting contribution, update the corresponding specifications in the same pull request. A new feature needs a sufficiently detailed specification of its behavior, edge cases, numerical considerations, and acceptance criteria. A bug fix should bring the implementation into alignment with its specification; if the bug exposes an omission or ambiguity, clarify the specification as part of the fix. Update related specifications when shared assumptions, interfaces, dependencies, or architecture change. Do not edit unrelated specifications just to demonstrate compliance.

If a proposal conflicts with the vision or an existing requirement, explain the conflict and raise the proposed change for discussion. Do not silently implement a contradictory behavior. When the specification is unclear, use code and tests as evidence of current behavior, report the uncertainty, and seek a decision before making a design choice that would establish new intended behavior.

A good development sequence is:

1. Understand the vision and read the relevant specifications.
2. Identify intended behavior, architectural constraints, edge cases, and any conflicts.
3. Review the implementation and tests that currently cover the behavior.
4. Implement the change within the documented boundaries.
5. Add or update automated tests, including regression coverage for bugs.
6. Update affected specifications in the same change.
7. Update the root README or user guides when user-visible behavior changes.
8. Run the applicable checks and verify the implementation and documents agree.

## Engineering and testing expectations

Keep detailed requirements in the specifications; this section highlights the standards that commonly affect contributions:

- Write strict, type-safe TypeScript for browsers. Do not introduce Node.js runtime dependencies, a Python backend, or public dependency on `numpy-ts`, `NDArrayCore`, or native WebAssembly types. Follow the [Numerical Computing Core](specification/internals/numerical-computing-core.md) for tensor and backend boundaries.
- Keep model fitting asynchronous and worker-only through `createTrainingClient().train(...)`. Prediction and model inspection remain synchronous. Do not put algorithm logic in worker entrypoints or use a main-thread training fallback. Follow [Worker-Backed Training](specification/internals/worker-training.md).
- Preserve numerical objectives, supported-option behavior, output shapes, deterministic reductions, and portable model state. A faster kernel must also be correct across the worker, hydration, and inference paths.
- Preserve existing TSDoc blocks and mathematical equations when touching code. Keep API docs, parameter descriptions, and examples in sync with actual signatures and behavior.
- Colocate unit tests with the source they cover, except for shared fixtures. Add regression tests for bug fixes, seed randomized tests, compare floating-point results with tolerances, and cover relevant invalid-input, boundary, and numerical edge cases.
- Keep the TypeScript and WebAssembly providers behind their documented backend contracts. Changes to worker messages, artifact packaging, or model hydration often affect more than one subsystem; use the index to find the required specifications and tests.

A locally passing test run is necessary but does not replace required CI checks. Keep tests meaningful: do not disable, skip, weaken, or remove legitimate coverage to make a contribution pass.

## Pull Request Requirements

**All tests must pass before a pull request is submitted and before it can be merged.** This applies to bug fixes, refactoring, features, and documentation changes; run the complete repository test suite and all validation checks applicable to the change. Do not submit a known failing test run. If a failure appears unrelated, investigate and explain it rather than silently ignoring it. All required CI checks must also pass before merge.

Before submitting, contributors must:

1. Run the complete test suite with `bun run test`.
2. Run `bun run typecheck` and the full `bun run build`.
3. Build relevant WASM modules when changing their source, worker integration, or package boundary; the full build includes both toolchains.
4. Add regression tests for bug fixes and add or update tests for changed functionality.
5. Update affected living specifications and user-facing docs where appropriate.
6. Review the staged diff and the formatting changes made by the tracked pre-commit hook.
7. Confirm that the change introduces no new failures, generated artifacts are not staged, and required CI checks pass before merge.

Do not disable, skip, weaken, or remove legitimate tests merely to make a pull request pass. If a required validation cannot be run locally, resolve the setup problem or explain it and obtain agreement before submitting; a passing subset is not a substitute for the full suite.

Keep pull requests focused and reviewable. Include a brief summary of the change and its reason, the specifications that govern it and were updated, the tests added or modified, and the validation commands you ran.

Copy this checklist into the pull request description:

```markdown
- [ ] Change and rationale are summarized.
- [ ] Governing specifications were read and affected specifications updated.
- [ ] Regression tests and other relevant tests were added or updated.
- [ ] `bun run test` passes.
- [ ] `bun run typecheck` passes.
- [ ] `bun run build` passes.
- [ ] Formatting and documentation links were checked.
- [ ] No generated artifacts or unrelated changes are included.
- [ ] Required CI checks pass (before merge).
```

## Where documentation belongs

- [`README.md`](README.md) introduces the implemented library to users and provides installation, runtime requirements, examples, and public limitations.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) explains local setup, development workflow, and human contribution and pull request requirements.
- [`TESTING.md`](TESTING.md) describes every test and evaluation command in plain English and gives step-by-step macOS instructions for setting up and running them.
- [`AGENTS.md`](AGENTS.md) gives coding agents repository-wide operating instructions.
- [`specification/VISION.md`](specification/VISION.md) defines project purpose and governing principles.
- [`specification/README.md`](specification/README.md) helps contributors discover the specifications; it is an index, not an independent requirements source.
- The other documents in [`specification/`](specification/README.md) define authoritative technical and behavioral requirements.

Keep detailed implementation requirements in their specifications and link to them rather than duplicating them here. Public examples and claims belong in the root README and must describe supported behavior.
