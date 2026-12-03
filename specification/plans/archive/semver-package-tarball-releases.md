# Verified semver package tarball releases

**Status:** archived | **Updated:** 2026-11-21T18:40:32Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-11-21T15:56:55Z
**Verified by:** Claude Code (claude-opus-5-5) | **Verified:** 2026-11-21T16:34:48Z | **Verification:** approved
**Verified hash:** sha256:0aa76cfdc5bc0b9fddf2889126c5436987772dc0a4063539fb132736746ae965
**Implementation verified by:** Claude Code (claude-opus-5-5) | **Implementation verified:** 2026-11-21T18:40:32Z

## Goal

**Current behaviour:** `package.json` (version `0.1.0`) already declares a `"files"` allowlist (`dist`, `specification/public-api`, `user-guide/models/`, `user-guide/model-specifications.md`, `README.md`, `LICENSE.md`) and an `"exports"` map covering `.`, `./model-specifications`, `./model-specifications/schema`, `./model-specifications/*`, the nine `./training-worker/*` modules, both orchestrators, the probe and both model WASM files. `bun run build` verifies the built `dist/` (`scripts/verify-public-package.ts`, `scripts/verify-worker-bundles.ts`) but nothing packs the package or inspects a packed tarball. There is no release command, no versioning convention and no release documentation. `bun run build` never empties `dist/`, so a long-lived checkout packs output from removed modules. `numpy-ts` (MIT) is bundled into every `dist/*.js` module and `idb` (ISC) into both orchestrators, yet the only third-party notice shipped is `dist/wasm/LIBSVM-COPYRIGHT`. The packed README links to `user-guide/` pages that `"files"` omits.

**Target behaviour:** a maintainer runs `bun run pack:release` on a committed checkout. The command deletes and rebuilds `dist/`, packs the package with `bun pm pack`, extracts the tarball and verifies its contents. It checks the allowlist and forbidden content, required runtime files, every `exports` target, relative worker and WASM URLs, a licence notice for every bundled third-party package, and resolution of every export from a standalone consumer directory with no sibling checkout. It then writes `releases/web-ml-<version>.tgz` and `releases/web-ml-<version>.tgz.sha256`, or fails with a diagnostic and writes nothing. Versions follow a documented pre-1.0 `0.MINOR.PATCH` convention without build metadata, and the first packed release is `0.2.0`.

**Why:** consumers and CI need an immutable, versioned package artefact instead of a live `file:../web-ml` directory, which couples their builds to whatever the library checkout holds. Distinct versions per snapshot keep package-manager caches correct, and the verified layout is the one a future registry publication would use. Source: [request](../../requests/2026-11-21-semver-package-tarball-releases.md).

## Scope

**In scope**

- `THIRD-PARTY-NOTICES.md` with the licence of every third-party package bundled into `dist/`, and `"files"` widened to the whole consumer `user-guide/` plus the notices file.
- A pure, unit-tested packed-content checker and a `pack:release` command that builds, packs, verifies, checksums and writes the release into `releases/`.
- `package.json` `"version"` set to `0.2.0`.
- A public-API document describing package contents, layout, versioning and tarball naming; maintainer release steps in `CONTRIBUTING.md`; tarball installation in `README.md`; `bun run pack:release` added to `AGENTS.md` Verification Commands.

**Out of scope**

- Publishing to npm or another registry, git tags, signing, a CHANGELOG and CI release workflows.
- Byte-identical tarballs across runs. Reproducibility here means the same commit and pinned toolchains produce the same packed file list and file contents.
- Restructuring declarations (for example bundling `dist/src/**/*.d.ts` into one file), or removing non-`@internal` internal module declarations. These are generated declarations that `dist/index.d.ts` imports, not sources.
- Rewriting links in packed Markdown that point at repository-only paths (`src/`, `specification/internals/`, `CONTRIBUTING.md`).
- Any change to library runtime code under `src/` or to `index.ts`.

**Must not touch:** `src/`, `index.ts`, `specification/internals/`, `specification/plans/archive/` — packaging must not alter library behaviour or archived plans.

**Constraints and invariants**

- Library runtime code stays browser-first. Node or Bun APIs (`Bun.spawn`, `node:fs`, `node:os`, `node:path`, `node:crypto`) are allowed only in `scripts/`.
- The relative layout of `dist/` is unchanged. `dist/index.js`, both orchestrators, the probe and the nine compute workers stay side by side, and `wasm/` stays beside them.
- Every existing `exports` key and target is unchanged. `bun run build` and its existing verifiers keep passing.
- `pack:release` never writes into `releases/` unless every check passed, never overwrites an existing release file, and always removes its temporary directory.
- Data and tooling only: WCAG 2.2 AA and visual guidance do not apply.

## Required reading

- `specification/requests/2026-11-21-semver-package-tarball-releases.md` — the capability and suggested acceptance.
- `package.json` — `files`, `exports`, `main`/`module`/`types`, `build`, `build:js`, `build:types`.
- `scripts/verify-public-package.ts` lines 1–60 and 270–304, and `scripts/model-specifications-package.ts` lines 11–81 — the existing package checks, which this plan reuses and must keep passing.
- `specification/public-api/current-limitations.md` § Browser and deployment constraints — the relative-asset deployment rule.
- `specification/public-api/model-specifications/README.md` § Documentation paths and package contents.

## Codebase context

Facts verified by `codebase-scout`, so downstream agents need not re-sweep the tree.

- **Relevant specifications:**
    - `specification/public-api/current-limitations.md` L423–438 states that deployment must keep worker and WASM artefacts at their relative URLs.
    - `specification/public-api/model-specifications/README.md` L38–49 lists the package targets the model documents link to.
    - No spec, guide or doc describes versioning, packing or releases. `README.md` L25–46 covers registry installation only.
- **Package manifest:** `package.json` L8–30 `exports`; L32–39 `files`; L41–45 `build`, `build:js` and `build:types`. Every `exports` target exists in a built `dist/` or `specification/public-api/model-specifications/`, and none falls outside `files`. There is no `.npmignore`. `.gitignore` L6 ignores `dist` and L11 ignores `*.tgz`; it does not ignore `releases/`.
- **Build output:**
    - `scripts/build-browser.ts` L1–25 bundles `index.ts` and the twelve `src/training/training-*.ts` entry points to `dist/[name].js` (browser target, ESM, no externals).
    - `tsconfig.build.json` emits declarations for every non-test module under `dist/src/` (`stripInternal`, `rootDir "."`). The current build has 108 `.d.ts` files under `dist/src/`.
    - `build:js` copies `libsvm.js`, `libsvm.wasm` and the LIBSVM `COPYRIGHT` (as `LIBSVM-COPYRIGHT`) into `dist/wasm/`. `scripts/build-zig-wasm.sh` L53–54 copies the two model WASM files.
    - The build never empties `dist/`. Its only deletion is `build:js`'s `rm -f dist/training-worker.js dist/src/training/training-worker.d.ts`. A long-lived checkout therefore accumulates stale output. The main checkout's `dist/` held 120 `dist/src/**/*.d.ts` files rather than 108, including declarations for removed modules (`dist/src/tree/`, `linear_model/`, `svm/`, `naive_bayes/`), plus an obsolete `dist/wasm/linear-regression.v1.wasm`. The `dist` entry in `"files"` covers all of it.
- **Runtime asset URLs:** the bundles keep `new URL(<path>, import.meta.url)`, partly as literals and partly as templates.
    - String literals: `"./wasm/logistic-regression.v1.wasm"`, `"./wasm/libsvm.js"` and `"./training-worker-probe.js"` in `dist/index.js`, both orchestrators and the logistic and SVM workers.
    - Templates: `./wasm/${LINEAR_REGRESSION_WASM_ARTIFACT}` and `./training-worker-${profile}.js`.
    - Ternaries that pick a `.ts` path when running from source and a `.js` path when bundled, for example `./training-orchestrator.{ts|js}`.
    - `dist/wasm/libsvm.js` locates `libsvm.wasm` through Emscripten `locateFile` relative to itself (`src/models/support-vector-machines/libsvm-wasm.ts` L535–538).
    - Every templated target is also an `exports` target. `scripts/verify-worker-bundles.ts` L127–138 checks that the worker artefacts exist but not the URL targets.
- **Existing package checks:**
    - `scripts/verify-public-package.ts` reads `package.json` and calls `assertModelSpecificationsPackage` (`scripts/model-specifications-package.ts` L21–81).
    - It also checks `requiredDeclarations` and forbidden internal names in `dist/**/*.d.ts`, compiles `dist/index.d.ts` strictly, imports `../dist/index.js` (L270, a relative file import) and checks ten function exports, compiles the guide examples, rejects `numpy-ts` imports, and checks WASM exports.
    - In `model-specifications-package.ts`, L11–15 lists `requiredFilePatterns` and L48–52 checks them by literal membership (`manifest.files.includes(pattern)`), so a single `user-guide/` entry would fail. The documentation-target check at L66–78 is a coverage test.
    - Tests are in `scripts/verify-public-package.test.ts`: L392–404 cover the allow-list and the missing `user-guide/models/` error, L406–440 cover export and sibling-prefix cases. None packs the package.
- **Third-party code:** the `// node_modules/<package>/` origin comments across a fresh `dist/*.js` name exactly two packages:
    - `numpy-ts` (devDependency `^1.7.0`, licence MIT, `node_modules/numpy-ts/LICENSE` "Copyright (c) 2025 Nicolas Dupont", no NOTICE file) appears 819 times, in `dist/index.js` and the worker bundles.
    - `idb` (devDependency `^8.0.4`, licence ISC, `node_modules/idb/LICENSE` "Copyright (c) 2016, Jake Archibald") appears twice, in `dist/training-orchestrator.js` and `dist/training-orchestrator-dedicated.js` (`// node_modules/idb/build/index.js`).
    - LIBSVM is BSD-3-Clause (`src/models/support-vector-machines/vendor/libsvm/COPYRIGHT`). Root `LICENSE.md` is Apache-2.0.
- **Tooling:** Bun 1.4.3 (CI pins `bun-version: '1.4.3'` in `.github/workflows/sklearn-differential.yml` L22; `package.json` has no `packageManager`). `bun pm pack` supports `--dry-run`, `--destination`, `--filename`, `--ignore-scripts` and `--quiet`. `CLAUDE.md` is a symlink to `AGENTS.md`.
- **Tests and commands:** `bun test scripts/verify-public-package.test.ts`, `bun run typecheck`, `bun run build`.
- **Web guidance:** None.
- **Visual reference:** None.
- **Domain skills:** None. No `.zig`, `*-wasm.ts` or WASM build script changes.
- **Packing behaviour (checked during plan review):** Bun 1.4.3 `bun pm pack` names unscoped packages `<name>-<version>.tgz` (also `<name>-0.2.0-rc.1.tgz` for a pre-release) and puts every file under `package/`. It honours `"files"`, always adds `package.json`, `README.md` and `LICENSE.md`, and drops `.DS_Store`. On a clean build, the forbidden rules flag nothing and the 108 `dist/src/**/*.d.ts` files pass. The literal URL scan finds `./wasm/logistic-regression.v1.wasm`, `./wasm/libsvm.js`, `./training-worker-probe.js` and `libsvm.wasm` (inside `dist/wasm/libsvm.js`), and all resolve. Packed `dist/*.js` contains no `.ts` URL literals; the source-run `.ts` paths are ternary values. `Bun.resolveSync` from a consumer directory resolves all 34 export subpaths, including 16 `./model-specifications/*` expansions, and Bun imports the resolved `dist/index.js` (76 function exports).
- **Assumptions requiring verification:** None. T2 still pins the tarball name against a real pack.

## Technical decisions

| Decision | Chosen approach and rationale | Rejected alternative / trade-off |
| --- | --- | --- |
| Version convention (maintainer decision) | Before `1.0.0`, versions are `0.MINOR.PATCH`. Increase MINOR for any new public capability or breaking change and PATCH for fixes, documentation or packaging-only changes. Use `-rc.N` pre-releases only for candidates shared before a final. Build metadata (`+…`) is rejected because SemVer precedence ignores it. | Patch-only increments, or `-dev.N` snapshot pre-releases. Both were offered to the maintainer and not chosen. |
| First packed version (maintainer decision) | `0.2.0`. The public API has grown since `0.1.0`, which was never packed, and a new number keeps caches from confusing the tarball with earlier `file:../web-ml` installs. | `0.1.0` unchanged (the same number for different content) or `0.1.1` (understates the API growth). |
| Integrity output (maintainer decision) | `releases/web-ml-<version>.tgz.sha256` in `sha256sum` format: `<64 lowercase hex>␠␠web-ml-<version>.tgz\n`. | A per-file manifest (more to keep stable) or none. |
| Freshness | `pack:release` deletes `<root>/dist` recursively, then runs `bun run build`. Every packed `dist/` file therefore comes from the committed source, and output from removed modules cannot ship. Packing a release needs the pinned Zig and Emscripten toolchains, as any build does. | Rebuilding over the existing `dist/`, which keeps stale files. Listing the expected build outputs, which duplicates the build and drifts. Checking timestamps or a build stamp, which is fragile. |
| Commit binding | The command refuses a dirty working tree (`git status --porcelain` not empty), checked before the build and again after it, so each tarball corresponds to a commit and a build that rewrites tracked files fails. `dist/` and `releases/` are ignored and do not count. | An override flag, which would allow tarballs that match no commit. |
| Immutability | The command refuses when `releases/<tarball>` or its `.sha256` already exists. Bumping the version is the only way to produce a new tarball. | Overwriting, which would let two artefacts share one version. |
| Content verification | Extract the real tarball with `tar -xzf` into a temporary directory, then check the extracted files. The `--dry-run` listing is not a stable format. | Trusting `"files"` alone, which cannot catch missing build output or stray matches. |
| Allowed content | A packed path must be covered by a `"files"` entry (exact file, or directory prefix with a trailing `/` added) or be one npm always includes: `package.json`, `README.md`, `LICENSE.md`. It must also match no forbidden rule (see Interfaces). `dist/src/**/*.d.ts` is allowed. | Relying on ignore files. |
| Relative URLs | Every `exports` target must exist, which covers the templated worker and linear-WASM URLs. In addition, every string-literal `new URL('<path>', import.meta.url)` in a packed `dist/**/*.js` file whose path ends in `.js` or `.wasm` must resolve to a packed file relative to that module. Paths ending in `.ts` would be ignored, but packed bundles contain none today. | A literal-only scan, which misses templated targets. |
| Standalone install check | Copy the extracted package to `<tmp>/consumer/node_modules/web-ml` beside a minimal consumer `package.json`. Resolve every export subpath with `Bun.resolveSync` from the consumer directory, then import the resolved `web-ml` entry and check named function exports. This needs no network and no sibling checkout. `bun add <tarball>` is documented as a consumer step. | Running `bun add` in the command, which may reach the network for the `typescript` peer. |
| Notices | A checked-in root `THIRD-PARTY-NOTICES.md` has one `## <package>` section per bundled third-party package, holding its full licence text, plus a `## LIBSVM` section. The pack check finds the bundled packages itself, from the `// node_modules/<package>/` origin comments in the packed `dist/**/*.js`. Each one needs an installed licence file, a section, and that licence text in the notices file after whitespace normalisation. The packed `dist/wasm/LIBSVM-COPYRIGHT` text must also appear. A newly bundled package, or a changed licence after an upgrade, therefore fails the pack. | Generating notices during the build, which makes the output harder to review. |
| Packaged docs | Replace `user-guide/models/` and `user-guide/model-specifications.md` with one `user-guide/` entry (212 KB of consumer docs), so the packed README's guide links resolve. `model-specifications-package.ts` L48–52 switches from literal membership to the coverage rule it already uses at L66–78. | Keeping the two narrow entries, which leaves the README links broken. |
| Output location | `releases/` at the repository root, added to `.gitignore`. | The repository root, which would mix release files with sources. |

### Interfaces and behaviour

`scripts/package-release.ts` is pure apart from file reads in `checkPackedPackage` and `sha256File`:

```ts
export interface ReleaseVersion { readonly major: number; readonly minor: number; readonly patch: number; readonly prerelease: readonly string[] }
export function parseReleaseVersion(version: string): ReleaseVersion;
export function releaseTarballName(name: string, version: string): string; // `${name}-${version}.tgz`
export interface PackedPackageInput {
	readonly root: string;                 // extracted package directory (the tarball's `package/`)
	readonly files: readonly string[];     // every packed file, POSIX paths relative to root
	readonly expectedVersion: string;
	readonly requiredFiles: readonly string[];
	readonly nodeModulesDir: string;      // installed dependencies, used to read bundled packages' licence files
}
export function checkPackedPackage(input: PackedPackageInput): string[]; // problems; empty means pass
export function findBundledPackages(root: string, files: readonly string[]): string[]; // sorted, unique
export function readPackageLicence(nodeModulesDir: string, name: string): string | null;
export const WEB_ML_REQUIRED_FILES: readonly string[];
export function sha256File(path: string): Promise<string>;              // lowercase hex
export function formatChecksumLine(hex: string, fileName: string): string; // `${hex}  ${fileName}\n`
```

- `parseReleaseVersion` accepts SemVer 2.0.0 `MAJOR.MINOR.PATCH` with an optional `-prerelease`: numeric identifiers without leading zeros and non-empty identifiers. Otherwise it throws `Error('Invalid release version "<v>": <reason>')`. Build metadata gives the reason `build metadata is not allowed`.
- `releaseTarballName` throws on a scoped or slash-containing name.
- `findBundledPackages` scans every packed `dist/**/*.js` file for lines that start with `// node_modules/`. For each, it takes the package that follows the last `node_modules/` in the path: either `@scope/name` or `name`. It returns the sorted unique names.
- `readPackageLicence` returns the text of the first file in `<nodeModulesDir>/<name>/` whose name matches, case-insensitively, one of `LICENSE`, `LICENSE.md`, `LICENSE.txt`, `LICENCE`, `LICENCE.md`, `LICENCE.txt` or `COPYING`. It returns `null` if none exists.
- `checkPackedPackage` reads the packed `package.json` from `root` and reports one problem string for each of these:
    1. The packed version differs from `expectedVersion`.
    2. A packed file is not covered by `"files"` and is not one of the always-included files.
    3. A packed file matches a forbidden rule:
        - root prefixes `src/`, `scripts/`, `test/`, `tests/`, `specification/internals/`, `specification/plans/`, `specification/requests/`, `docs/`, `scratch/`, `tmp/`, `.claude/` and `.github/`;
        - any `node_modules` path segment;
        - extensions `.zig`, `.c`, `.cc`, `.cpp`, `.h`, `.map`, `.tgz` and `.tsbuildinfo`;
        - `.ts` files other than `.d.ts`;
        - basenames containing `.test.`, `.DS_Store` and `.env*`.
    4. A required file is missing: `requiredFiles`, the `main`, `module` and `types` targets, and every `exports` target. `./model-specifications/*` expands to one target per model `id` listed in the packed `specification/public-api/model-specifications/index.json`, and every `documentation` path in each packed model JSON is required too.
    5. A string-literal `.js` or `.wasm` URL in a packed `dist/**/*.js` file does not resolve to a packed file.
    6. For a package from `findBundledPackages`:
        - `readPackageLicence` returns `null` (problem: `no licence file found for bundled package <name>`);
        - the packed `THIRD-PARTY-NOTICES.md` has no `## <name>` heading;
        - the notices file lacks that licence text after whitespace normalisation.
    7. The packed `THIRD-PARTY-NOTICES.md` lacks the text of the packed `dist/wasm/LIBSVM-COPYRIGHT` after whitespace normalisation.
- `WEB_ML_REQUIRED_FILES` contains `LICENSE.md`, `README.md`, `THIRD-PARTY-NOTICES.md`, `dist/index.js`, `dist/index.d.ts`, `dist/wasm/libsvm.js`, `dist/wasm/libsvm.wasm`, `dist/wasm/LIBSVM-COPYRIGHT` and `user-guide/model-specifications.md`.

`scripts/pack-release.ts` exports `packRelease(options)` and runs it when executed directly as `bun run pack:release` (`"pack:release": "bun run scripts/pack-release.ts"`):

```ts
export interface PackReleaseOptions {
	readonly root: string;                 // repository root; the CLI passes the directory above scripts/
	readonly outDir?: string;              // default: `${root}/releases`
	readonly buildCommand?: readonly string[] | null; // default ['bun','run','build']; null skips the build (tests only)
	readonly requiredFiles?: readonly string[];       // default WEB_ML_REQUIRED_FILES
	readonly nodeModulesDir?: string;      // default: `${root}/node_modules`
	readonly expectedFunctionExports?: readonly string[]; // default: createTrainingClient, holdoutValidate, crossValidate, bayesianCorrelatedTTest, permutationImportance
}
export function packRelease(options: PackReleaseOptions): Promise<{ readonly tarball: string; readonly checksum: string; readonly sha256: string }>;
```

`packRelease` runs these steps in order. It stops at the first step that fails and throws one `Error` listing every problem found by that step. The CLI prints the error to stderr and exits 1, or on success prints `Packed <tarball>` and `SHA-256 <hex>`.

1. Read and validate the root `package.json` version and name.
2. Require a clean working tree: `git status --porcelain`, run with the working directory set to `root`, prints nothing.
3. Refuse if either output file exists.
4. If a build command is given:
    - remove `<root>/dist` recursively, refusing unless the resolved path is exactly `<root>/dist`;
    - run the build command;
    - require the working tree to be clean again (otherwise: `the build modified tracked files`).

    With `buildCommand: null` (tests only), `dist/` is neither removed nor rebuilt.
5. Run `bun pm pack --destination <tmp> --ignore-scripts --quiet` and require the produced file name to equal `releaseTarballName`.
6. Extract the tarball with `tar -xzf`.
7. Run `checkPackedPackage`.
8. Run the standalone resolution and import check from the consumer directory.
9. Create `outDir`, move the tarball there, and write the `.sha256` file.

The temporary directory is removed whether the run succeeds or fails.

## Specification changes

- [x] `specification/public-api/package-distribution.md` (new) §Package contents, §Exports and relative layout, §Licences and notices, §Versioning, §Release tarballs — states the packed allowlist and forbidden content; that a release rebuilds `dist/` from empty; that every export resolves and worker, orchestrator, probe and WASM files keep their relative URLs; the bundled-licence notices; the `0.MINOR.PATCH` convention without build metadata; and the tarball and checksum names, the commit-binding rule and the meaning of reproducibility. New document.
- [x] `specification/README.md` §Public API — adds the package distribution entry.
- [x] `specification/public-api/current-limitations.md` § Browser and deployment constraints — links the relative-layout rule to the package distribution document.
- [x] `specification/public-api/model-specifications/README.md` § Documentation paths and package contents — states that the package includes the whole `user-guide/` directory.

## Implementation tasks

### T1 — Third-party notices and packaged documentation

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `THIRD-PARTY-NOTICES.md`, `package.json`, `scripts/model-specifications-package.ts`, `scripts/verify-public-package.test.ts`
- **Must not touch:** `src/`, `index.ts`, `scripts/build-browser.ts`, `tsconfig.build.json` — the build output must not change
- **Implementation:**
    - Create `THIRD-PARTY-NOTICES.md` with one section per third-party package bundled into `dist/`, each giving the package name and the full verbatim text of its installed licence file. Find the packages from the `// node_modules/<package>/` origin comments in a freshly built `dist/*.js`; today they are `numpy-ts` (MIT) and `idb` (ISC). Each section starts with the heading `## <package>`.
    - Add a `## LIBSVM` section with the verbatim text of `src/models/support-vector-machines/vendor/libsvm/COPYRIGHT`, noting that the same text ships as `dist/wasm/LIBSVM-COPYRIGHT`.
    - In `package.json` `"files"`, replace `user-guide/models/` and `user-guide/model-specifications.md` with `user-guide/`, and add `THIRD-PARTY-NOTICES.md`. Change nothing else in the manifest except the version, which T4 sets.
    - Change `scripts/model-specifications-package.ts` L48–52 so each required pattern passes when a `"files"` entry covers it, using the rule L66–78 already applies (equal, or prefix with a trailing `/` added). Keep the error message.
- **Acceptance criteria:**
    - [x] The set of package names in `// node_modules/<package>/` comments across a fresh `dist/*.js` equals the set of `## <package>` sections in `THIRD-PARTY-NOTICES.md` (today `## numpy-ts` and `## idb`), apart from `## LIBSVM`. Each section contains its installed licence text verbatim.
    - [x] `assertModelSpecificationsPackage` passes for the real manifest with the single `user-guide/` entry. It still fails with the existing message when nothing covers `user-guide/models/`, for example when only `user-guide-old/` is listed. A new test covers both cases, and the existing tests at L392–440 pass, adjusted only where they assumed literal entries.
    - [x] `bun run build` passes with no change to the files under `dist/`.
- **Verification:** `bun test scripts/verify-public-package.test.ts`, `bun run typecheck`, `bun run build`
- **Progress:** [x] Completed (2026-11-21T18:28:37Z)

### T2 — Packed-content checker

- **Depends on:** None
- **Risk:** needs care — the rules decide what may ship
- **Likely files:** `scripts/package-release.ts`, `scripts/package-release.test.ts`
- **Must not touch:** `src/`, `index.ts`, `package.json`
- **Implementation:** implement the `scripts/package-release.ts` interface exactly as specified under Interfaces and behaviour. Tests build small fixture packages in a temporary directory, with a hand-written `package.json`, `files`, `exports` and a minimal `dist/` and model-specification catalogue, and remove them afterwards. One test runs the real `bun pm pack --destination <tmp> --ignore-scripts --quiet` on a fixture to pin the produced file name.
- **Acceptance criteria:**
    - [x] `parseReleaseVersion` accepts `0.2.0`, `1.0.0` and `1.0.0-rc.1`, and rejects `0.2`, `v0.2.0`, `01.2.3`, `0.2.0-`, `0.2.0-01` and `0.2.0+build.1` (the last with the reason `build metadata is not allowed`).
    - [x] `releaseTarballName('fixture-pkg', '0.2.0')` equals the file name a real `bun pm pack` produces for that fixture. A scoped name throws.
    - [x] A valid fixture gives no problems, including when it packs `dist/src/a.d.ts`.
    - [x] Each of these gives at least one problem naming the offending path or target:
        - a packed `src/a.ts`, `specification/internals/x.md`, `kernel.zig`, `dist/index.js.map`, `x.test.js` or a non-`.d.ts` `.ts` file under `dist/`;
        - a file not covered by `"files"`;
        - a missing required file;
        - a missing `exports` target, including one expanded from `./model-specifications/*`;
        - a missing model `documentation` target;
        - a packed version different from `expectedVersion`;
        - `new URL("./wasm/missing.wasm", import.meta.url)` in a packed `dist/*.js`;
        - a packed `dist/*.js` with a `// node_modules/left-pad/index.js` comment and no `## left-pad` section;
        - a bundled package whose fixture `node_modules` directory has no licence file;
        - a notices file lacking an installed licence text;
        - a notices file lacking the packed `dist/wasm/LIBSVM-COPYRIGHT` text.
    - [x] `findBundledPackages` returns sorted unique names for comments naming `numpy-ts` repeatedly, `@scope/pkg` and `a/node_modules/b` (giving `b`). `readPackageLicence` finds `LICENSE`, `licence.md` and `COPYING`, and returns `null` when none exists.
    - [x] A `new URL('../training/training-orchestrator.ts', import.meta.url)` literal in a fixture does not cause a problem.
    - [x] `formatChecksumLine` returns exactly `<hex>  <name>\n`. `sha256File` matches `node:crypto` for a fixture file.
- **Verification:** `bun test scripts/package-release.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T18:30:08Z)

### T3 — `pack:release` command

- **Depends on:** T1, T2
- **Risk:** needs care — writes release artefacts and runs the build
- **Likely files:** `scripts/pack-release.ts`, `scripts/pack-release.test.ts`, `package.json`, `.gitignore`
- **Must not touch:** `src/`, `index.ts`, `scripts/build-browser.ts`, `tsconfig.build.json`
- **Implementation:**
    - Implement `packRelease` and the CLI exactly as specified under Interfaces and behaviour.
    - Add `"pack:release": "bun run scripts/pack-release.ts"` to `package.json` `scripts`, and `releases/` to `.gitignore`.
    - The CLI calls `packRelease({ root })`, with `root` resolved as the parent of the `scripts/` directory (`import.meta.dir`).
    - Tests use temporary fixture repositories with `git init`. Each fixture sets `user.name` and `user.email` in its local git config before committing, so tests do not depend on a global identity. Each uses `buildCommand: null` or a fake build command (a `bun -e` script that writes the fixture's `dist/` files) and passes explicit `requiredFiles`, `nodeModulesDir` and `expectedFunctionExports` that fit the fixture.
- **Acceptance criteria:**
    - [x] A valid committed fixture produces `<outDir>/<name>-<version>.tgz` and `.tgz.sha256`. The checksum file matches `sha256File` of the tarball and `formatChecksumLine`. The consumer-directory resolution check succeeded for every fixture export subpath, and no temporary directory remains.
    - [x] Each of these fails with a clear message and leaves `outDir` without the release files: an uncommitted change; existing output; an invalid version (`0.2.0+build.1`); a failing build command; a fixture missing a required file; an export subpath that does not resolve from the consumer directory.
    - [x] A clean committed fixture whose ignored `dist/` also holds `dist/stale.js`, packed with a fake build command that writes only the fresh files, produces a tarball without `dist/stale.js`.
    - [x] A build command that modifies a tracked file fails with `the build modified tracked files` and writes no release files.
    - [x] Running the command twice for the same version fails the second time with the "already exists; increment the version" message, and the first files stay unchanged.
- **Verification:** `bun test scripts/pack-release.test.ts`, `bun test scripts/package-release.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T18:31:30Z)

### T4 — Version `0.2.0`, documentation and the first release

- **Depends on:** T1, T3
- **Risk:** routine
- **Likely files:** `package.json`, `AGENTS.md`, `README.md`, `CONTRIBUTING.md`, `specification/public-api/package-distribution.md`, `specification/README.md`, `specification/public-api/current-limitations.md`, `specification/public-api/model-specifications/README.md`
- **Must not touch:** `src/`, `index.ts`, `CLAUDE.md` — it is a symlink to `AGENTS.md`
- **Implementation:**
    - Set `"version": "0.2.0"`.
    - Add `bun run pack:release` to the `AGENTS.md` Verification Commands, with a one-line description: build, pack, verify and write `releases/web-ml-<version>.tgz` plus `.sha256`, on a clean tree only.
    - Write `specification/public-api/package-distribution.md` and make the other Specification changes.
    - In `README.md` § Installation, add installing from a release tarball (`bun add ./web-ml-<version>.tgz`) and checking its `.sha256`.
    - In `CONTRIBUTING.md`, add "Releasing a package tarball": the version convention; bumping `package.json`; committing; running `bun run pack:release` with the pinned toolchains; what it produces and refuses; that `releases/` is not committed; and the consumer install check (`bun add <tarball>`, then `bun install --frozen-lockfile --ignore-scripts`).
    - Commit, then run `bun run pack:release` on the clean tree.
- **Acceptance criteria:**
    - [x] `bun run pack:release` succeeds on the committed tree and writes `releases/web-ml-0.2.0.tgz` and `releases/web-ml-0.2.0.tgz.sha256`. All packed-content, notice, export-resolution and import checks pass against the real build. Every packed `dist/src/<path>.d.ts` has a matching non-test `src/<path>.ts`, and the packed `dist/wasm/` holds exactly `linear-regression.v2.wasm`, `logistic-regression.v1.wasm`, `libsvm.js`, `libsvm.wasm` and `LIBSVM-COPYRIGHT`.
    - [x] A second `bun run pack:release` refuses with the "already exists" message.
    - [x] The new and changed documents state the decisions in Technical decisions without contradiction, and `bun run plans:check` passes.
- **Verification:** `bun run build`, `bun run pack:release`, `bun test`, `bun run typecheck`, `bun run plans:check`
- **Progress:** [x] Completed (2026-11-21T18:34:24Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] Relevant verification commands from `AGENTS.md` pass with no new failures.
- [x] Type-check, lint, formatting, and build checks pass.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable.
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:**
    - The maintainer answered the request's three open questions during planning: `0.MINOR.PATCH` increments, a first release at `0.2.0`, and a tarball SHA-256 file (see Technical decisions).
    - Packed Markdown under `specification/public-api/` and `README.md` still links to repository-only paths (`src/`, `specification/internals/`, `CONTRIBUTING.md`). Those links work on the repository host but not inside an extracted tarball. Left out of scope.
    - `dist/src/**/*.d.ts` exposes the declaration shapes of non-`@internal` internal modules, because `dist/index.d.ts` imports them. That is existing behaviour, and slimming it is out of scope.
    - Bun is not pinned in `package.json`; CI uses 1.4.3. A different Bun might name or lay out tarballs differently, and the T2 and T3 name checks would fail loudly.
    - The command uses the system `tar` (available on macOS, Linux and Windows 10+). Packing on other hosts is unsupported.
    - Packing needs the pinned Zig and Emscripten toolchains because the command rebuilds. Consumers do not.
    - `pack:release` deletes `dist/` before building, so a failed build leaves no `dist/` until the next successful `bun run build`.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| ---------- | ---- | ------------- | ----------------------------- |
| —          | —    | —             | Not started                   |
| 2026-11-21T18:28:37Z | T1 | Claude Code (claude-sonnet-5-5) | bun test scripts/verify-public-package.test.ts 14 pass 0 fail; bun run typecheck pass; bun run build pass, dist file-hash identical before/after; notices sections numpy-ts, idb, LIBSVM match bundled origin comments; paths: THIRD-PARTY-NOTICES.md, package.json, scripts/model-specifications-package.ts, scripts/verify-public-package.test.ts |
| 2026-11-21T18:30:08Z | T2 | Claude Code (claude-sonnet-5-5) | bun test scripts/package-release.test.ts 23 pass 0 fail; bun run typecheck pass; paths: scripts/package-release.ts, scripts/package-release.test.ts |
| 2026-11-21T18:31:30Z | T3 | Claude Code (claude-sonnet-5-5) | bun test scripts/pack-release.test.ts 10 pass 0 fail; bun test scripts/package-release.test.ts 23 pass 0 fail; bun run typecheck pass; paths: scripts/pack-release.ts, scripts/pack-release.test.ts, package.json, .gitignore |
| 2026-11-21T18:34:24Z | T4 | Claude Code (claude-sonnet-5-5) | bun run pack:release wrote releases/web-ml-0.2.0.tgz + .sha256 (sha256 checks OK; dist/wasm has exactly 5 expected files; every dist/src d.ts has src ts); second pack:release refused with already exists; bun test 975 pass 6 skip 0 fail; bun run typecheck pass; plans:check pass; docs: AGENTS.md CONTRIBUTING.md README.md package.json specification/README.md package-distribution.md current-limitations.md model-specifications/README.md |
| 2026-11-21T18:34:34Z | Implement | Claude Code (claude-sonnet-5-5) | Marked implemented |
| 2026-11-21T18:40:32Z | Review | Claude Code (claude-opus-5-5) | Closed: Independent closure audit: plans:review check fingerprint matches; plans:task --check-complete COMPLETE; plans:check PASS; plans:close check PASS. Fresh packRelease (dist deleted and rebuilt, bun run build verifiers pass) produced web-ml-0.2.0.tgz sha256 82fc9163...76b0, identical to the recorded release; 190 packed files, dist/wasm exactly 5 expected files, 113 dist/src d.ts all with matching src ts, no forbidden or test files, no leftover temp dir, tree clean. bun run pack:release refuses with already exists. bun test 975 pass 6 skip 0 fail; bun run typecheck pass; focused packaging tests 47 pass. Notices: bundled packages idb and numpy-ts licence texts verbatim; LIBSVM section matches after whitespace normalisation. No must-not-touch paths changed; exports unchanged. Non-blocking: LIBSVM section reflowed by Prettier (whitespace only); checkNotices skips the section check when a licence file is missing (pack still fails); copyFile into releases is not exclusive. |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| -------------- | ------------- | -------- | -------- |
| 2026-11-21T16:19:41Z | Claude Code (claude-opus-5-5) | changes-requested | MAJOR: Freshness decision is false: bun run build never cleans dist/ (only rm -f of two files in build:js), and the main checkout dist/ holds 20+ declarations for removed modules (e.g. dist/src/tree/*.d.ts, dist/src/linear_model/*.d.ts) plus dist/wasm/linear-regression.v1.wasm, all covered by the dist files entry so pack:release would ship them and checkPackedPackage would pass; packRelease must remove dist/ before building or the checker must reject dist files the build does not produce. MAJOR: notices are incomplete and unenforced: idb (ISC, Jake Archibald) is bundled into both orchestrators (// node_modules/idb/build/index.js), contradicting Codebase context and T1 (today that is numpy-ts), and the pack check only verifies configured noticeSources, so a newly bundled package ships with no notice; derive required notices from packed dist origin comments and fail when one lacks a section. MINOR: PackReleaseOptions.root is required yet documented as defaulting; T3 git fixture commits need an explicit user.name/user.email; state whether the clean-tree check is repeated after the build. |
| 2026-11-21T16:34:48Z | Claude Code (claude-opus-5-5) | approved | Reviewed goal, decisions, interfaces and T1-T4; scout-verified package.json files/exports/scripts, model-specifications-package.ts coverage rule (L73-75 handles user-guide/), build outputs ignored (no tracked writes), dist URL literals, numpy-ts/idb origin comments and LICENSE files, user-guide/public-api free of forbidden files; both prior MAJORs and MINORs resolved; no blockers. SUGGESTIONS: walk conditional exports objects in rule 4 and add a fixture for one; step-8 negative fixture needs an existing but unresolvable target (e.g. no ./ prefix); toolchain-linked runtime code in libsvm.wasm/libsvm.js is outside origin-comment notice detection |

## Change log

| When (UTC)           | Change        | Reason                       |
| -------------------- | ------------- | ---------------------------- |
| 2026-11-21T15:56:55Z | Initial draft | [Semver package tarball request](../../requests/2026-11-21-semver-package-tarball-releases.md); maintainer decided the versioning convention, the first version `0.2.0` and the SHA-256 output. |
| 2026-11-21T16:30:24Z | Revision after first review | Resolved 2 MAJOR and 3 MINOR findings. (1) `pack:release` deletes `dist/` before building and re-checks the clean tree afterwards, so stale output cannot ship. (2) Required notices now come from the packed bundles' origin comments; `idb` (ISC) joins `numpy-ts`; `findBundledPackages` and `readPackageLicence` were added and `noticeSources` removed. (3) `root` is required and the CLI resolves it. (4) Git fixtures set a local identity. (5) Added stale-file, tracked-file and notice tests, and recorded the reviewer's packing checks in Codebase context. |
