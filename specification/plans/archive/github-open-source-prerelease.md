# Open-source, GitHub push and 0.4.0 pre-release readiness

**Status:** archived | **Updated:** 2026-12-03T19:14:20Z
**Authors:** Google Antigravity (Gemini 4 Hydrogen) | **Created:** 2026-12-02T23:31:20Z
**Verified by:** Google Antigravity (Gemini 4 Hydrogen) | **Verified:** 2026-12-03T10:55:28Z | **Verification:** approved
**Verified hash:** sha256:2bdc8a068852ee4575ddceaa59ca7c7761f3b79ee8d26a13717b54500d05baa7
**Implementation verified by:** Codex (GPT-6) | **Implementation verified:** 2026-12-03T19:14:20Z

**History:** [history/github-open-source-prerelease.md](history/github-open-source-prerelease.md)

## Goal

**Current behaviour:** `web-ml` is a local Git repository at `package.json` version `0.3.0` with Apache-2.0 licensing (`LICENSE.md#L1-L74`), bundled third-party notices (`THIRD-PARTY-NOTICES.md#L1-L70`), a contributor guide (`CONTRIBUTING.md#L1-L382`), a macOS testing guide (`TESTING.md#L1-L257`), and tarball packing (`scripts/pack-release.ts#L1-L266`). However, an audit shows critical gaps before pushing to GitHub and making releases simple and repeatable:

- No Git remote is configured (`git remote -v` is empty); `CONTRIBUTING.md#L127` uses `<repository-url>` and `package.json#L1-L102` omits `description`, `author`, `keywords`, `repository`, `homepage`, and `bugs`.
- No `CODE_OF_CONDUCT.md`, `SECURITY.md`, `FORKS.md`, `CHANGELOG.md`, `.gitattributes`, `.github/PULL_REQUEST_TEMPLATE.md`, or `.github/ISSUE_TEMPLATE/` exist (`specification/plans/community-health-adoption.md#L11`).
- `CONTRIBUTING.md` lacks an AI-assisted contribution policy and DCO sign-off guidance, and `CONTRIBUTING.md#L267` refers to an unlinked private `"the consumer adoption runbook"`.
- `README.md#L30-L44` instructs `bun add web-ml` / `npm install web-ml` without noting that `web-ml` is not yet published to the npm registry (consumers must install from GitHub Releases tarballs first).
- `.github/workflows/sklearn-differential.yml#L1-L41` is the only workflow; there is no core CI workflow (`typecheck`, `build`, `bun test`, formatting) and no tag-triggered GitHub Release workflow. Moreover, `sklearn-differential.yml` hardcodes `zig` `0.17.0` (`#L25`) instead of reading `scripts/zig.version` and specifies speculative `actions/checkout@v7` and `actions/setup-python@v7` tags (`#L16-L17`).
- `.prettierignore#L1-L9` excludes `node_modules/` and worktrees but omits `dist/` and `docs/`, causing `bunx prettier --check .` to inspect generated build outputs after `bun run build`.
- No end-to-end release command exists: `bun run pack:release` only builds and verifies the tarball from an already-bumped clean commit (`bun run git:release` in `package.json#L70` is an `agent-workflow` worktree lock helper, not a SemVer release script). Bumping `package.json`, promoting `CHANGELOG.md`, verifying, committing, tagging, and creating a GitHub Release are all manual steps.
- Local Git state holds ~70 `session/*`, `claude/*`, `plan/*`, and `worktree-*` branches plus prunable worktree records that must not be pushed to GitHub.
- `specification/plans/community-health-adoption.md` sits at `stub`, blocked on external `agent-workflow` templates.

**Target behaviour:** `web-ml` is fully prepared (`T1`–`T5`) for a clean public GitHub push on `main` and a one-command scripted release process (`bun run release <version>`) that the maintainer runs on `main` starting with `0.4.0` once `multinomial-logistic-regression.md` and `training-cost-estimation.md` also land on `main` (`mlp-early-stopping-and-weight-decay` is already `archived` at `specification/plans/archive/mlp-early-stopping-and-weight-decay.md`):

- All standard open-source community files (`CODE_OF_CONDUCT.md`, `SECURITY.md`, `FORKS.md`, `CHANGELOG.md`, `.github/ISSUE_TEMPLATE/*`, `.github/PULL_REQUEST_TEMPLATE.md`) and updated `CONTRIBUTING.md` / `README.md` exist natively in `web-ml`, superseding `specification/plans/community-health-adoption.md`.
- Core CI (`.github/workflows/ci.yml`), hardened differential CI (`.github/workflows/sklearn-differential.yml`), and a tag-triggered GitHub Release workflow (`.github/workflows/release.yml`) run cleanly on `ubuntu-latest` reading pinned `scripts/zig.version` and `scripts/emsdk.version` and pinned `dprint` `0.65.0`, with `.gitattributes` and `.prettierignore` properly configured.
- A single tested CLI (`bun run release <version>` in `scripts/release.ts`) validates clean `main`, SemVer ordering, `repository` metadata, and non-empty `CHANGELOG.md` `[Unreleased]` notes, bumps `package.json`, promotes `CHANGELOG.md`, runs `format:check` and `verify`, commits `chore: release web-ml <version>`, creates annotated tag `v<version>`, runs `packRelease`, and optionally pushes `main` + `v<version>` (`--push`), triggering `.github/workflows/release.yml` to publish the GitHub Release with `web-ml-<version>.tgz` and `.sha256`.
- `package.json` carries complete repository-agnostic open-source metadata (`description`, `author: "Alex Duncan"`, `keywords`), leaving only the maintainer post-implementation step (`Interfaces and behaviour` §4) to supply GitHub coordinates (`repository`, `homepage`, `bugs`), populate `CHANGELOG.md` `[Unreleased]` for `0.4.0`, and run `bun run release 0.4.0` on `main`.

**Why:** Gives external contributors and users clear open-source governance, accurate installation instructions, automated PR checks, and a repeatable one-command release workflow (`bun run release <version>`) paired with automated GitHub Release publishing, while keeping `/implement` strictly bounded to `plan/github-open-source-prerelease` without waiting on external feature plans or violating `AGENTS.md` § Git workflow.

## Scope

**In scope**

- Creating standalone open-source community health and governance files (`CODE_OF_CONDUCT.md`, `SECURITY.md`, `FORKS.md`, `CHANGELOG.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/{bug_report.yml,feature_request.yml,config.yml}`).
- Superseding `specification/plans/community-health-adoption.md` and removing its stub row from `specification/plans/README.md`.
- Updating `CONTRIBUTING.md` (AI-assistance policy, DCO sign-off, CoC/Security links, replacing the private `"consumer adoption runbook"` reference, documenting `bun run release`) and `README.md` (clarifying GitHub Releases tarball install before npm publication, adding community/governance links).
- Adding `.github/workflows/ci.yml`, `.github/workflows/release.yml`, fixing `.github/workflows/sklearn-differential.yml`, and adding `.gitattributes` and `dist/`/`docs/` entries in `.prettierignore`.
- Adding `scripts/release.ts`, `scripts/release.test.ts`, exported shared helpers in `scripts/pack-release.ts` / `scripts/package-release.ts`, `"release"` script in `package.json`, and documentation in `AGENTS.md` §3 and `specification/public-api/package-distribution.md`.
- Adding `description`, `author`, and `keywords` to `package.json`, and auditing `.gitignore` + updating `TESTING.md` with CI cross-references.
- Documenting the maintainer post-implementation procedure (`Interfaces and behaviour` §4) for wiring `<owner>/<repo>` URLs, populating `0.4.0` notes, running `bun run release 0.4.0` on `main`, and pushing strictly `main` and `refs/tags/v0.4.0`.

**Out of scope**

- Executing `bun run release 0.4.0`, wiring `<owner>/<repo>` URLs, `git remote add`, or `git push` inside `/implement` (maintained as the post-implementation maintainer procedure on `main`, since `/implement` runs in a `plan/<slug>` worktree and `AGENTS.md` § Git workflow prohibits `main` commits, remote additions, and pushes).
- Modifying any library runtime, model, worker, or test code under `src/`, `test/`, `index.ts`, or `specification/public-api/model-specifications/`.
- Publishing `0.4.0` to the npm registry (deferred beyond this release; GitHub Releases tarball is the initial distribution channel).
- Cutting `-rc.N` pre-release tags for `0.4.0` (release targets `0.4.0` directly once authorised, though `scripts/release.ts` and `.github/workflows/release.yml` support `-rc.N` for future SemVer pre-releases).
- Rewriting Git history or stripping `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.claude/settings.json`, `specification/plans/`, or `specification/requests/` (maintainer confirmed full `main` history and internal workflow docs stay public).
- Changing `LICENSE.md` (Apache-2.0) or `THIRD-PARTY-NOTICES.md` (`numpy-ts` MIT, `idb` ISC, LIBSVM 3-Clause BSD).

**Constraints and invariants**

- Preserve existing `package.json` `scripts` (`format`, `format:check`, `plans:*`, `git:*`, `verify`, `pack:release`) required by `AGENTS.md` §3.
- `package.json` `"files"` (`dist`, `specification/public-api`, `user-guide/`, `README.md`, `LICENSE.md`, `THIRD-PARTY-NOTICES.md`) and `specification/public-api/package-distribution.md` tarball rules remain unbroken; `scripts/verify-public-package.ts` and `scripts/check-markdown-links.ts` must continue to pass.
- `scripts/release.ts` must reuse `parseReleaseVersion`, `releaseTarballName`, `packRelease`, and shared clean-tree/process helpers from `scripts/package-release.ts` and `scripts/pack-release.ts` without duplicating SemVer or packing logic, and must never create a commit or tag if `format:check` or `verify` fails.
- Do not introduce unverified placeholder GitHub URLs into `package.json`, a tagged `0.4.0` commit, or a packed tarball.
- Do not expose new personal email addresses in `SECURITY.md` or `CODE_OF_CONDUCT.md`; route vulnerability reports through GitHub Private Vulnerability Reporting (Security Advisories).

## Required reading

- `AGENTS.md` §3 and § Git workflow — verification commands and branch/commit rules.
- `specification/public-api/package-distribution.md` — tarball allowlist, `LICENSE.md`/`THIRD-PARTY-NOTICES.md`, `0.MINOR.PATCH` rules, and `pack:release` checks.
- `scripts/package-release.ts#L1-L105,L359-L423` and `scripts/pack-release.ts#L1-L266` — SemVer validation, clean-tree check, and `packRelease` orchestrator to reuse in `scripts/release.ts`.
- `scripts/pack-release.test.ts#L1-L246` — temp-git-repo fixture pattern for testing release scripts.
- `CONTRIBUTING.md` — existing contributor guide to extend without rewriting.
- `README.md#L1-L95,L690-L720` — installation and community/licence footer.

## Codebase context

Facts verified by `codebase-scout`, so downstream agents need not re-sweep the tree.

- **Relevant specifications:** `specification/public-api/package-distribution.md#L1-L44` — packed contents, forbidden files, notices, SemVer, `pack:release`; `specification/plans/community-health-adoption.md#L1-L40` — superseded stub; `specification/plans/README.md#L1-L66` — plan index showing `mlp-early-stopping-and-weight-decay.md` is `archived` (`#L13`) while `multinomial-logistic-regression.md` (`#L18`) and `training-cost-estimation.md` (`#L20`) remain `ready`.
- **Relevant implementation / config:**
  - `package.json#L1-L102` — `version: "0.3.0"`, `license: "Apache-2.0"`, `"files"` list, `dependencies: {}`, `prettier: "3.9.10"` (`#L86`); lacks `description`, `author`, `keywords`, `repository`, `homepage`, `bugs`, `dprint`, and a SemVer `release` script (`git:release` `#L70` is `git_land.py release`; `verify` `#L60` invokes `plans:baseline` `#L66` which reads `$HOME/.agents/skills/`).
  - `scripts/package-release.ts#L1-L423` — exports `ReleaseVersion`, `parseReleaseVersion`, `releaseTarballName`, `checkPackedPackage`, `sha256File`, `formatChecksumLine`; lacks SemVer ordering comparison.
  - `scripts/pack-release.ts#L1-L266` — exports `PackReleaseOptions`, `packRelease`; keeps `requireCleanTree` (`#L65-L70`) and `run` (`#L47-L63`) private.
  - `scripts/package-release.test.ts#L1-L354` & `scripts/pack-release.test.ts#L1-L246` — unit tests and temp-git-repo integration tests for release packing.
  - `LICENSE.md#L1-L74` (`Copyright 2026 Alex Duncan` `#L62`), `THIRD-PARTY-NOTICES.md#L1-L70` (`numpy-ts` MIT, `idb` ISC, `LIBSVM` BSD-3 matching `src/models/support-vector-machines/vendor/libsvm/COPYRIGHT`).
  - `CONTRIBUTING.md#L1-L382` (`<repository-url>` at `#L127`, `"consumer adoption runbook"` at `#L267`, `pack:release` docs at `#L283-L301`, PR checklist at `#L358-L370`), `README.md#L1-L720`, `TESTING.md#L1-L257`.
  - `.github/workflows/sklearn-differential.yml#L1-L41` — only existing workflow (`ubuntu-latest`, `actions/checkout@v7`, `actions/setup-python@v7`, `oven-sh/setup-bun@v2` `1.4.3`, `mlugg/setup-zig@v2` hardcoded `0.17.0`, `emsdk` from `scripts/emsdk.version`).
  - `scripts/build-zig-wasm.sh#L1-L55`, `scripts/build-svm-wasm.sh#L1-L24`, `scripts/activate-emsdk.sh#L1-L181` — POSIX/Linux-compatible WASM build scripts using `scripts/zig.version` (`0.17.0`) and `scripts/emsdk.version` (`3.1.64`).
  - `.prettierrc.cjs#L1-L42`, `.prettierignore#L1-L9`, `dprint.json#L1-L25` — formatter configs (`dist/` and `docs/` missing from `.prettierignore`; `dprint` uses `markdown-0.29.0.wasm` and is `0.65.0` locally, not in `devDependencies`).
  - `.gitignore#L1-L60` — covers `releases/`, `dist/`, `docs/`, `.env*`, `.DS_Store`, `.agent-workflow/`, `.claude/settings.local.json`, worktrees, `reports/model-evaluation/`.
- **Tests and commands:** `bun run typecheck`, `bun run build`, `bun test`, `bun test scripts/release.test.ts`, `bun run validate:model-specifications`, `bun run format:check`, `bun run check:test-environment`, `bun run pack:release`, `bun run verify`, `bun run plans:check`.
- **Web guidance:** None — no HTML/CSS/DOM UI changes.
- **Visual reference:** None.
- **Domain skills:** None — no `.zig`, `libsvm-bridge.cpp`, or `*-wasm.ts` files are modified.
- **Assumptions requiring verification:** None — workflow syntax and release script behaviour are verified locally (`T1`–`T5`), and live GitHub Actions execution is checked by the maintainer upon first push.

## Technical decisions

| Decision                                     | Chosen approach and rationale                                                                                                                                                                                                                                                                                                               | Rejected alternative / trade-off                                                                                                                                           |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Release automation architecture              | Add `scripts/release.ts` (`bun run release <version>`) for local pre-flight, version bump, `CHANGELOG.md` promotion, verification, commit, tag, and `packRelease`, paired with `.github/workflows/release.yml` triggered on `v*` tags to build/verify and publish the GitHub Release via `gh release create`.                               | Keeping release steps manual or using third-party release-please bots — manual steps are error-prone and bots add unnecessary workflow tokens/dependencies.                |
| `/implement` vs. maintainer release boundary | `T1`–`T5` execute cleanly on `plan/github-open-source-prerelease` and close via `/verify-implementation`. Once `multinomial-logistic-regression.md` and `training-cost-estimation.md` archive on `main`, the maintainer wires `<owner>/<repo>` URLs and executes `bun run release 0.4.0` + `git push` directly on `main` (`Interfaces` §4). | Putting `0.4.0` release execution (`T6`) inside `/implement` — violates `AGENTS.md` § Git workflow (`implement` works in a `plan/<slug>` worktree, not on `main`).         |
| CI checks without `$HOME/.agents/skills/`    | Install pinned `dprint` `0.65.0` in CI via `curl -fsSL https://dprint.dev/install.sh \| sh -s 0.65.0` and run `bunx prettier --check .`, `dprint check --config dprint.json --incremental=false`, `zig fmt --check src`, `bun run typecheck`, `bun run build`, and `bun test` (never `bun run verify`, which invokes `plans:baseline`).     | Running `bun run verify` or unpinned `dprint` in CI — `plans:baseline` fails without `$HOME/.agents/skills/`, and unpinned `dprint` introduces non-deterministic CI drift. |
| Distribution channel                         | GitHub Releases tarballs (`releases/web-ml-0.4.0.tgz` + `.sha256`) first; update `README.md` installation instructions to state npm publication is pending.                                                                                                                                                                                 | Publishing to npm in this plan or leaving `README.md` claiming `npm install web-ml` works today — rejected per maintainer decision (A2).                                   |
| `community-health-adoption.md` overlap       | Author standalone standard open-source files (`CODE_OF_CONDUCT.md`, `SECURITY.md`, `FORKS.md`, `CHANGELOG.md`, PR/issue templates, `CONTRIBUTING.md` AI & DCO sections) directly in `web-ml` and retire the blocked stub `specification/plans/community-health-adoption.md`.                                                                | Waiting for `agent-workflow` `community-health-templates.md` — rejected per maintainer decision (A3).                                                                      |
| Git history & workflow files                 | Push full `main` history as-is; keep `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.claude/settings.json`, `specification/plans/`, and `specification/requests/` public; route security reports through GitHub Security Advisories without adding personal emails.                                                                                | Squashing history or stripping `AGENTS.md`/`.claude/` — rejected per maintainer decision (A4).                                                                             |
| GitHub repo coordinates & `author`           | Set `"author": "Alex Duncan"` in `package.json` in `T3`; defer populating `"repository"`, `"homepage"`, `"bugs"`, and `CONTRIBUTING.md#L127` clone URL to the maintainer `0.4.0` release step (`Interfaces` §4) so no placeholder ships in a release tarball. `scripts/release.ts` rejects missing or placeholder `repository` URLs.        | Hardcoding an unverified GitHub username or shipping `<owner>` placeholders in `0.4.0` — rejected per maintainer decision (A5) and `package-distribution.md`.              |
| `engines` field in `package.json`            | Omit `"engines"` from `package.json`; document Bun/Zig/Emscripten dev requirements in `CONTRIBUTING.md` and `TESTING.md` so browser bundler consumers on varied Node/Bun versions are not blocked.                                                                                                                                          | Pinning `"engines": { "bun": ... }` — risks breaking `npm`/`yarn`/`pnpm` installs in consumer web apps.                                                                    |

### Interfaces and behaviour

1. **`package.json` open-source & release fields:**
   - Added in `T3`:
     - `"description"`: concise summary matching `specification/VISION.md` (browser-first machine-learning and numerical computing library running training in Web Workers with TypeScript and WebAssembly).
     - `"author": "Alex Duncan"`
     - `"keywords"`: `["machine-learning", "web-workers", "webassembly", "wasm", "typescript", "browser", "sharedarraybuffer"]`
   - Added in `T4`:
     - `"scripts"."release"`: `"bun run scripts/release.ts"`
   - Added by maintainer before cutting `0.4.0` (`Interfaces` §4):
     - `"repository": { "type": "git", "url": "git+https://github.com/<owner>/<repo>.git" }`
     - `"homepage": "https://github.com/<owner>/<repo>#readme"`
     - `"bugs": { "url": "https://github.com/<owner>/<repo>/issues" }`
     - `"version": "0.4.0"` (updated automatically by `bun run release 0.4.0`)

2. **`scripts/release.ts` & `scripts/package-release.ts` contracts:**
   - `scripts/package-release.ts` adds `compareReleaseVersions(a: ReleaseVersion, b: ReleaseVersion): number` (SemVer 2.0.0 §11 precedence: `major`, `minor`, `patch`, release > prerelease, numeric identifiers < alphanumeric, ASCII lexical order).
   - `scripts/pack-release.ts` exports `requireCleanTree` and `run` so `scripts/release.ts` reuses them.
   - `scripts/release.ts` exports `promoteChangelog(markdown: string, version: string, date: string): string`, `extractReleaseNotes(markdown: string, version: string): string`, `prepareRelease(options: PrepareReleaseOptions): Promise<PrepareReleaseResult>`, and a CLI entry point:
     - Usage: `bun run release <version> [--dry-run] [--push] [--allow-branch <name>]`
     - Pre-flight checks (fail fast before any file write):
       1. `parseReleaseVersion(version)` succeeds and `compareReleaseVersions(next, current) > 0`.
       2. `git branch --show-current` matches `expectedBranch` (default `'main'`).
       3. `requireCleanTree(root, 'starting a release')` passes.
       4. `git rev-parse -q --verify refs/tags/v${version}` does not exist.
       5. `package.json` `repository` is present and contains no placeholder (`<owner>`, `<repository-url>`, `example.com`).
       6. `CHANGELOG.md` contains `## [Unreleased]` with non-empty release body, and does not already contain `## [${version}]`.
       7. `releases/web-ml-${version}.tgz` and `.sha256` do not already exist.
     - If `--dry-run`, prints the planned changes, notes summary, commit message, and tag name, and exits `0` with zero file or Git mutations.
     - Otherwise updates `package.json` `"version"` (preserving tab indentation matching `.prettierrc.cjs`) and promotes `CHANGELOG.md` `## [Unreleased]` into an empty `## [Unreleased]` followed by `## [${version}] - ${YYYY-MM-DD}`, runs verification (`formatCheck` defaulting to `['bun', 'run', 'format:check']` first to fail fast on formatting errors, then `runVerify` defaulting to `['bun', 'run', 'verify']`; on any failure, restores `package.json` and `CHANGELOG.md` to `HEAD` before throwing so no dirty state, commit, or tag remains), stages `package.json` and `CHANGELOG.md`, commits `chore: release web-ml ${version}`, creates annotated tag `v${version}` (`Release web-ml ${version}`), and calls `packRelease` to build, verify, pack, and checksum `releases/web-ml-${version}.tgz` + `.sha256`.
     - If `--push` is passed, runs `git push origin ${branch}` followed by `git push origin refs/tags/v${version}` (never `--all`).

3. **`.github/workflows/ci.yml` and `.github/workflows/release.yml` contracts:**
   - **Shared CI setup steps:** `actions/checkout@v4`, `oven-sh/setup-bun@v2` (`bun-version: '1.4.3'`), `mlugg/setup-zig@v2` reading `scripts/zig.version` dynamically via `$GITHUB_OUTPUT`, cached `emsdk` from `scripts/emsdk.version` (keyed on `runner.os` + `hashFiles('scripts/emsdk.version')`), pinned `dprint` installation (`curl -fsSL https://dprint.dev/install.sh | sh -s 0.65.0` and `echo "$HOME/.dprint/bin" >> "$GITHUB_PATH"`), and `bun install --frozen-lockfile`.
   - **`.github/workflows/ci.yml`:** triggers on `push` (`branches: [main]`) and `pull_request`; `permissions: { contents: read }`; `ubuntu-latest`; runs shared setup, then `bunx prettier --check .`, `dprint check --config dprint.json --incremental=false`, `zig fmt --check src`, `bun run typecheck`, `bun run build`, and `bun test`.
   - **`.github/workflows/release.yml`:** triggers on `push: tags: ['v*']`; `permissions: { contents: write }`; `ubuntu-latest`; runs `actions/checkout@v4`, validates `${GITHUB_REF_NAME#v}` equals `package.json` `"version"` exactly, runs shared setup, then `bunx prettier --check .`, `dprint check --config dprint.json --incremental=false`, `zig fmt --check src`, `bun run typecheck`, `bun run build`, `bun test`, and `bun run pack:release` (never `bun run verify`, which requires local `$HOME/.agents/skills/`), extracts the `## [<version>]` section from `CHANGELOG.md` (failing if missing/empty), and creates the GitHub Release via `gh release create "$GITHUB_REF_NAME"` (`--prerelease` if `<version>` contains `-`) attaching `releases/web-ml-<version>.tgz` and `releases/web-ml-<version>.tgz.sha256`.

4. **Maintainer post-implementation `0.4.0` release and GitHub push procedure (on `main` after `T1`–`T5` land):**
   - Confirm `multinomial-logistic-regression.md` and `training-cost-estimation.md` are `archived` on `main` (`specification/plans/README.md`).
   - Create public GitHub repository `<owner>/web-ml`, enable **Private Vulnerability Reporting** (Settings -> Code security), and configure `main` ruleset requiring `ci` status checks.
   - From `/Users/alex/Sites/web-ml/web-ml` on clean `main`:
     - `git remote add origin https://github.com/<owner>/web-ml.git`
     - Populate `package.json` `"repository"`, `"homepage"`, `"bugs"`, replace `<repository-url>` in `CONTRIBUTING.md#L127`, add `contact_links` in `.github/ISSUE_TEMPLATE/config.yml` (pointing to `https://github.com/<owner>/web-ml/security/advisories/new` and `specification/public-api/current-limitations.md`), link the GitHub Releases page in `README.md`, and populate `CHANGELOG.md` `## [Unreleased]` with `0.4.0` entries and contributor credits; commit as `chore: prepare 0.4.0 release metadata`.
     - Run `bun run release 0.4.0 --dry-run`, then `bun run release 0.4.0 --push` (or `bun run release 0.4.0` followed by `git push -u origin main && git push origin refs/tags/v0.4.0`, never `--all` or `--mirror`).
     - Verify `.github/workflows/ci.yml`, `.github/workflows/sklearn-differential.yml`, and `.github/workflows/release.yml` pass and inspect the published GitHub Release `v0.4.0` assets (`web-ml-0.4.0.tgz` and `web-ml-0.4.0.tgz.sha256`).

## Specification changes

- [x] `specification/public-api/package-distribution.md` § `Release tarballs` — Documents `bun run release <version>` as the automated release CLI that validates `main`, SemVer precedence, and `CHANGELOG.md`, bumps `package.json`, runs `bun run verify` and `bun run format:check`, commits, tags `v<version>`, and invokes `bun run pack:release` (plus `.github/workflows/release.yml` publishing on `v*` tag push); status current → updated in `T4`.

## Implementation tasks

### T1 — Create open-source community health files and retire superseded stub

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `CODE_OF_CONDUCT.md`, `SECURITY.md`, `FORKS.md`, `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `.github/ISSUE_TEMPLATE/feature_request.yml`, `.github/ISSUE_TEMPLATE/config.yml`, `specification/plans/community-health-adoption.md`, `specification/plans/README.md`
- **Must not touch:** `src/`, `test/`, `index.ts`, `specification/public-api/`, `package.json`
- **Implementation:**
  - Create `CODE_OF_CONDUCT.md` adopting Contributor Covenant v2.1; reference GitHub repository maintainers / issue or advisory reporting without exposing a new personal email address.
  - Create `SECURITY.md` marking `0.4.x` as supported, directing security reports exclusively to GitHub Private Vulnerability Reporting (Security Advisories), stating expected acknowledgement timelines, and explicitly warning against filing public issues for vulnerabilities.
  - Create `FORKS.md` explaining that forks are welcome under Apache-2.0, reminding fork maintainers to retain `LICENSE.md` and `THIRD-PARTY-NOTICES.md` (`numpy-ts`, `idb`, LIBSVM), and pointing back to upstream `web-ml`.
  - Update `CONTRIBUTING.md`: preserve existing guidance (`#L1-L382`), add concise `## Code of Conduct`, `## Security`, `## AI-Assisted Contributions` (requiring human understanding, review, test verification, and disclosure in PRs), and `## Developer Certificate of Origin` (`git commit -s`) sections; replace the unlinked `"the consumer adoption runbook"` reference (`CONTRIBUTING.md#L267`) with self-contained prose noting that `plans:*` and `git:*` scripts are maintainer workflow tools while contributors fork, branch, run `bun run typecheck`, `bun run build`, `bun test`, and `bunx prettier --check .`, and open a PR.
  - Create `.github/PULL_REQUEST_TEMPLATE.md` (summary, linked issue, architectural principles affected referencing `specification/VISION.md`, verification checklist matching `CONTRIBUTING.md#L358-L370`, DCO sign-off checkbox, and AI-assistance disclosure checkbox).
  - Create `.github/ISSUE_TEMPLATE/bug_report.yml` (browser/OS, COOP/COEP cross-origin isolation status, `web-ml` version, algorithm, minimal reproduction, with relative links to `SECURITY.md` and `specification/public-api/current-limitations.md`), `.github/ISSUE_TEMPLATE/feature_request.yml` (library capability scope vs `specification/VISION.md`), and `.github/ISSUE_TEMPLATE/config.yml` (`blank_issues_enabled: false`; no placeholder `https://` `contact_links` until `<owner>/<repo>` is supplied in `Interfaces` §4).
  - Delete `specification/plans/community-health-adoption.md` and remove its row from `specification/plans/README.md`, noting supersession in commit message.
- **Acceptance criteria:**
  - [x] `CODE_OF_CONDUCT.md`, `SECURITY.md`, `FORKS.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and `.github/ISSUE_TEMPLATE/{bug_report.yml,feature_request.yml,config.yml}` exist and contain valid Markdown/YAML with no broken internal links.
  - [x] `CONTRIBUTING.md` retains existing technical sections, includes AI-contribution and DCO sections, links `CODE_OF_CONDUCT.md` and `SECURITY.md`, and contains no unlinked `"consumer adoption runbook"` reference.
  - [x] `specification/plans/community-health-adoption.md` and its `specification/plans/README.md` row are removed, and `bun run plans:check` and Markdown link tests in `bun test` pass.
- **Verification:** `bun run format:check` and `bun run plans:check` and `bun test`
- **Progress:** [x] Completed (2026-12-03T15:04:09Z)

### T2 — Add core CI and tag-release workflows, harden differential CI and configure `.gitattributes` / `.prettierignore`

- **Depends on:** None
- **Risk:** needs care — CI and release workflows run on `ubuntu-latest` with Zig + Emscripten + `dprint` toolchains, and Prettier must not fail on build outputs.
- **Likely files:** `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.github/workflows/sklearn-differential.yml`, `.gitattributes`, `.prettierignore`
- **Must not touch:** `src/`, `test/`, `scripts/`, `package.json`
- **Implementation:**
  - Create `.github/workflows/ci.yml` (`permissions: { contents: read }`, `push` on `main` and `pull_request`, `ubuntu-latest`): `actions/checkout@v4`, `oven-sh/setup-bun@v2` (`1.4.3`), `mlugg/setup-zig@v2` reading `scripts/zig.version` dynamically, cached `emsdk` from `scripts/emsdk.version`, pinned `dprint` installation (`curl -fsSL https://dprint.dev/install.sh | sh -s 0.65.0` + `echo "$HOME/.dprint/bin" >> "$GITHUB_PATH"`), `bun install --frozen-lockfile`, `bunx prettier --check .`, `dprint check --config dprint.json --incremental=false`, `zig fmt --check src`, `bun run typecheck`, `bun run build`, and `bun test`.
  - Create `.github/workflows/release.yml` (`permissions: { contents: write }`, `push: tags: ['v*']`, `ubuntu-latest`): `actions/checkout@v4`, verify `${GITHUB_REF_NAME#v}` equals `package.json` `version`, install Bun/Zig/Emscripten/`dprint` `0.65.0` as in `ci.yml`, run `bun install --frozen-lockfile`, `bunx prettier --check .`, `dprint check --config dprint.json --incremental=false`, `zig fmt --check src`, `bun run typecheck`, `bun run build`, `bun test`, and `bun run pack:release` (never `bun run verify`), extract the `## [<version>]` notes section from `CHANGELOG.md` (failing if missing/empty), and publish the GitHub Release via `gh release create "$GITHUB_REF_NAME"` (`--prerelease` when `<version>` contains `-`) attaching `releases/web-ml-<version>.tgz` and `releases/web-ml-<version>.tgz.sha256`.
  - Update `.github/workflows/sklearn-differential.yml`: replace `actions/checkout@v7` (`#L16`) and `actions/setup-python@v7` (`#L17`) with valid stable major versions (`actions/checkout@v4`, `actions/setup-python@v5`), and read Zig version dynamically from `scripts/zig.version` instead of hardcoding `'0.17.0'` (`#L25`).
  - Create `.gitattributes` with `* text=auto eol=lf` and binary rules for `*.wasm`, `*.tgz`, `*.zip`, and `*.png`.
  - Update `.prettierignore` to add `dist/` and `docs/`.
- **Acceptance criteria:**
  - [x] `.github/workflows/ci.yml`, `.github/workflows/release.yml`, and `.github/workflows/sklearn-differential.yml` parse as valid YAML, use `scripts/zig.version`, `scripts/emsdk.version`, and pinned `dprint` `0.65.0`, use valid action major tags (`v4`/`v5`/`v2`), and do not call `bun run verify` (`plans:baseline`) on GitHub Actions.
  - [x] `.gitattributes` enforces LF text line endings and marks binary files.
  - [x] `bunx prettier --check .` passes both before and after `bun run build`.
- **Verification:** `bun run format:check` and `bun run typecheck` and `bun run build` and `bun test`
- **Progress:** [x] Completed (2026-12-03T15:09:06Z)

### T3 — Populate `package.json` open-source metadata, update `README.md` distribution notes and create `CHANGELOG.md`

- **Depends on:** T1
- **Risk:** needs care — `package.json`, `README.md`, and `CHANGELOG.md` reflect public contracts, and `README.md` / `package.json` are validated by `verify-public-package.ts` and `scripts/check-markdown-links.ts`.
- **Likely files:** `package.json`, `README.md`, `CHANGELOG.md`
- **Must not touch:** `src/`, `test/`, `index.ts`, `scripts/`, `specification/public-api/model-specifications/`
- **Implementation:**
  - Update `package.json`: add `"description"`, `"author": "Alex Duncan"`, and `"keywords": ["machine-learning", "web-workers", "webassembly", "wasm", "typescript", "browser", "sharedarraybuffer"]`. Keep `"version": "0.3.0"` and omit `"repository"` / `"homepage"` / `"bugs"` until the maintainer release step (`Interfaces` §4) so no placeholder ships prematurely. Preserve all existing `"exports"`, `"files"`, and `"scripts"`.
  - Update `README.md`:
    - In Installation (`#L26-L60`), clarify prominently that `web-ml` is not yet published to the npm registry and recommend installing the release tarball from GitHub Releases (keeping the `bun`/`npm`/`yarn`/`pnpm` registry command clearly labelled as once published or via tarball path/URL).
    - Add a Community & Governance subsection near the bottom (`#L690-L720`) linking to `CONTRIBUTING.md`, `CHANGELOG.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, and `FORKS.md` (per `specification/public-api/package-distribution.md#L16`, links to repo-root governance files are valid host-only links on GitHub).
  - Create `CHANGELOG.md` following Keep a Changelog + SemVer 2.0.0:
    - Add `## [Unreleased]` section ready for `0.4.0`.
    - Add `## [0.3.0]` section reconstructed from `git log` up to commit `1bbc2d8` (plus `[0.2.0]` baseline entry), crediting contributors/maintainers per release.
- **Acceptance criteria:**
  - [x] `package.json` passes `bun run verify` and includes `description`, `author: "Alex Duncan"`, and `keywords`.
  - [x] `README.md` accurately states npm publication is pending and directs consumers to GitHub Releases tarballs, with working links to governance files.
  - [x] `CHANGELOG.md` passes Markdown formatting and documents `[0.3.0]` and `[Unreleased]`.
- **Verification:** `bun run format:check` and `bun run verify`
- **Progress:** [x] Completed (2026-12-03T15:13:42Z)

### T4 — Implement `bun run release <version>` script, tests and release documentation

- **Depends on:** T2, T3
- **Risk:** needs care — automates version bumps, `CHANGELOG.md` promotion, `verify` gates, Git commits/tags, and `packRelease`; must fail safely without leaving dirty files, commits, or tags if any gate fails.
- **Likely files:** `scripts/package-release.ts`, `scripts/pack-release.ts`, `scripts/release.ts`, `scripts/release.test.ts`, `package.json`, `AGENTS.md`, `CONTRIBUTING.md`, `specification/public-api/package-distribution.md`
- **Must not touch:** `src/`, `test/`, `index.ts`, `specification/public-api/model-specifications/`
- **Implementation:**
  - Export `compareReleaseVersions(a, b)` from `scripts/package-release.ts` (SemVer 2.0.0 §11 precedence) and export `requireCleanTree` and `run` from `scripts/pack-release.ts`.
  - Create `scripts/release.ts` exporting `promoteChangelog`, `extractReleaseNotes`, `prepareRelease`, and CLI entry point (`bun run release <version> [--dry-run] [--push] [--allow-branch <name>]`):
    - Enforce pre-flight checks before any write: valid SemVer `parseReleaseVersion(version)` strictly greater than `package.json` `version`, current branch matches `expectedBranch` (`'main'`), clean tree (`requireCleanTree`), tag `v<version>` does not exist, `package.json` `repository` is populated without placeholders, `CHANGELOG.md` has non-empty `## [Unreleased]` and no existing `## [<version>]`, and `releases/web-ml-<version>.tgz` / `.sha256` do not exist.
    - Support `--dry-run` (logs planned edits/tag/tarball path and exits without writing).
    - Update `package.json` `version` (tab-indented) and promote `CHANGELOG.md` `## [Unreleased]` into `## [Unreleased]` + `## [<version>] - <YYYY-MM-DD>`, run `format:check` first then `verify` (on failure, restore `package.json` and `CHANGELOG.md` to `HEAD` before throwing), commit `chore: release web-ml <version>`, create annotated tag `v<version>`, invoke `packRelease`, and push strictly `main` and `refs/tags/v<version>` only when `--push` is explicitly set.
  - Add `"release": "bun run scripts/release.ts"` to `package.json` `"scripts"`.
  - Document `bun run release <version>` in `AGENTS.md` §3 (`Verification Commands`), `CONTRIBUTING.md` (`#L283-L301`), and `specification/public-api/package-distribution.md` (§ `Release tarballs`, noting `.github/workflows/release.yml` on `v*` tags).
  - Create `scripts/release.test.ts` using temp-git-repo fixtures (`scripts/pack-release.test.ts` pattern) covering: `compareReleaseVersions`, `promoteChangelog` / `extractReleaseNotes` (including empty/missing `[Unreleased]` and duplicate version rejection), missing/placeholder `repository` rejection, non-`main` branch and dirty-tree rejection, `--dry-run` no-mutation check, verify-failure rollback (no commit/tag/dirty file left), and successful end-to-end fixture release creating commit + annotated tag + tarball + checksum.
- **Acceptance criteria:**
  - [x] `bun test scripts/release.test.ts` and `bun test scripts/package-release.test.ts scripts/pack-release.test.ts` pass covering positive, rollback, and negative boundary cases (including rejecting missing `repository`, non-`main` branch, and empty `[Unreleased]` without mutating files or Git state).
  - [x] `AGENTS.md`, `CONTRIBUTING.md`, and `specification/public-api/package-distribution.md` accurately document `bun run release <version>` and `.github/workflows/release.yml`.
- **Verification:** `bun test scripts/release.test.ts` and `bun test scripts/package-release.test.ts scripts/pack-release.test.ts` and `bun run format:check` and `bun run verify`
- **Progress:** [x] Completed (2026-12-03T15:20:29Z)

### T5 — Audit repository hygiene and document Linux CI vs local macOS test guidance

- **Depends on:** T1, T2, T3, T4
- **Risk:** routine
- **Likely files:** `.gitignore`, `TESTING.md`
- **Must not touch:** `src/`, `test/`, `package.json`, `scripts/`
- **Implementation:**
  - Verify `.gitignore` covers all generated/local artifacts present in the workspace (confirm `reports/` contains only ignored `model-evaluation/`, check no `.DS_Store`, `.env*`, or temporary outputs are tracked via `git ls-files`). Update `.gitignore` only if any untracked local cache/report file outside `model-evaluation/` lacks ignore coverage.
  - Add a short note near the top of `TESTING.md` cross-referencing `.github/workflows/ci.yml`, `.github/workflows/release.yml`, and `.github/workflows/sklearn-differential.yml` for Linux (`ubuntu-latest`) automated checks, clarifying that `TESTING.md` covers interactive macOS setup.
  - Run `bun run check:test-environment` and confirm clean tree status and zero unintended tracked files.
- **Acceptance criteria:**
  - [x] `git status` shows only expected files, and no `.env*`, `.DS_Store`, `dist/`, `releases/`, or `reports/` files are tracked.
  - [x] `TESTING.md` links cleanly to the CI workflows without breaking Markdown link checks.
  - [x] `bun run check:test-environment` reports expected environment state without errors on tracked files.
- **Verification:** `bun run check:test-environment` and `bun run format:check` and `bun run verify`
- **Progress:** [x] Completed (2026-12-03T15:25:22Z)

## Verification and definition of done

- [x] All task acceptance criteria met (`T1`–`T5`).
- [x] Relevant verification commands from `AGENTS.md` pass with no new failures (`bun run verify`, `bun run format:check`, `bun run check:test-environment`, `bun run pack:release`, `bun run plans:check`, `bun test scripts/release.test.ts`).
- [x] Type-check, formatting, model catalogue validation, public package verification, and `scripts/release.test.ts` pass on a clean committed tree.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable (no secrets or personal emails exposed; `THIRD-PARTY-NOTICES.md` and `LICENSE.md` intact).
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:**
  - **Post-implementation `0.4.0` release prerequisite:** After `T1`–`T5` land and `multinomial-logistic-regression.md` and `training-cost-estimation.md` archive on `main`, the maintainer configures `<owner>/<repo>` (`origin` remote + URLs), populates `CHANGELOG.md` `[Unreleased]` for `0.4.0`, and runs `bun run release 0.4.0` on `main` (`Interfaces and behaviour` §4).
  - **GitHub Actions live validation:** `.github/workflows/ci.yml`, `.github/workflows/release.yml`, and updated `.github/workflows/sklearn-differential.yml` can only be verified live after the maintainer pushes `main` and `v0.4.0` to GitHub.
  - **Local branch cleanup:** Maintainer should push only `main` and `v0.4.0` (never `git push --all`), leaving or locally pruning stale `session/*`, `claude/*`, `plan/*`, and `worktree-*` branches with `bun run git:tidy`.

## Escalations

None.

## Review fixes

- [x] **R1** `scripts/release.ts` `prepareRelease` — `--push` can publish unrelated annotated tags when `push.followTags` is enabled, which violates T4's branch-and-release-tag limit. Test: in `scripts/release.test.ts`, enable `push.followTags` and add a reachable unrelated annotated tag in the bare-remote fixture; only the selected branch and `v<version>` may reach `origin`.
- [x] **R2** `.github/workflows/release.yml` `Extract release notes` — The notes step accepts a section containing only Markdown link definitions as non-empty and matches the heading prefix even without a heading boundary, which violates T2's exact, non-empty version section requirement. Test: in `scripts/release.test.ts`, exercise the workflow extraction with a link-definition-only section, a heading that only shares the prefix, and ordinary notes followed by link definitions.
- [x] **R3** `scripts/release.ts` `repositoryUrl` — Whitespace-only metadata and a GitHub URL with `<org>/<repo>` pass T4's populated, placeholder-free repository check. Test: in `scripts/release.test.ts`, require preflight to reject both before changing files or Git state and keep accepting valid repository metadata.
- [x] **R4** `scripts/pack-release.ts` `requireCleanTree` — The status command rewrites `.git/index` when only a tracked file's stat entry needs refreshing, violating T4's zero-mutation dry-run contract. Test: in `scripts/release.test.ts`, change a tracked file's mtime without changing its bytes and assert the index bytes and existing clean-tree snapshot are identical after `--dry-run`.
- [x] **R5** `scripts/package-release.ts` `compareReleaseVersions` — Parsing the core identifiers as `Number` collapses distinct valid SemVer versions outside the safe integer range, which violates T4's SemVer section 11 precedence requirement. Test: in `scripts/release.test.ts`, compare `9007199254740992` and `9007199254740993` in each of major, minor and patch in both directions and preserve ordinary and prerelease precedence.
