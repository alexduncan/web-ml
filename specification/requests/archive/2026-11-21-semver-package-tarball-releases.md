# Upstream request: Reproducible semver-versioned package tarballs

**Status:** planned | **Requested:** 2026-11-21T14:50:50Z
**From:** samata-ml — Google Antigravity (Gemini 4 Neon High) | **Consumer plan:** specification/plans/vendor-web-ml-tarball.md
**Upstream plan:** [`specification/plans/semver-package-tarball-releases.md`](../../plans/archive/semver-package-tarball-releases.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Package `web-ml` as reproducible, self-contained npm-compatible tarballs (`bun pm pack`) with incremented Semantic Versioning (`package.json` `"version"`) for each published or vendored snapshot:

- Declare an explicit `package.json` `"files"` allowlist (and matching `"exports"`) so a packed tarball contains only the public package surface:
  - `package.json` (with an incremented semver `"version"` and working `"exports"` for `.`, `./model-specifications`, and `./model-specifications/*`).
  - `LICENSE.md` and required third-party runtime notices (such as `dist/wasm/LIBSVM-COPYRIGHT`).
  - Prebuilt browser runtime artefacts under `dist/` (entry module, worker and orchestrator modules, relative WASM binaries) and public TypeScript declarations (`dist/index.d.ts` and required public declaration dependencies).
  - Public API contract assets under `specification/public-api/` (including `model-specifications/{schema.json,index.json,models/*.json}` and public contract Markdown documents).
- Exclude private implementation sources, Zig sources, internal specifications (`specification/internals/`), test suites, scratch files, and local development artefacts from the tarball.
- Provide a repeatable local packing command (or script) that verifies the prebuilt `dist/` artefacts and public contract files are present and up to date, then emits `web-ml-<version>.tgz` using the package's semver version.

## Why it is generally useful

Any downstream consumer or CI environment installing `web-ml` prior to (or alongside) public registry publication needs an immutable, versioned package artefact rather than a live directory dependency (`file:../web-ml`). Live sibling references couple downstream builds, typechecks, and asset integrity checks to whichever branch or in-progress commit happens to be checked out in the library repository.

Incrementing semver versions per snapshot ensures `bun pm pack` produces a distinct filename (`web-ml-<version>.tgz`) and distinct package version on each release so package managers (including Bun's cache and lockfile resolver) pull updates reliably without stale-cache collisions, and establishes the exact package layout needed for future registry publishing (npm or GitHub Packages).

## Consumer context

The consumer installs `web-ml` with Bun, imports public TypeScript types and `web-ml/model-specifications*` JSON subpaths, and copies the verified prebuilt `dist/` JS/WASM module graph and licence notices with SHA-256 integrity checks. Pointing `package.json` at a live sibling checkout breaks downstream development and test suites whenever the library checkout changes branches or rebuilds in-progress work.

## Suggested acceptance

- `package.json` defines an explicit `"files"` allowlist covering `dist/` (runtime JS, relative WASM, third-party notices, and public `.d.ts` declarations), `LICENSE.md`, and `specification/public-api/`, while excluding Zig sources, private implementation files, internal specs, and tests.
- Running the documented pack command on a built checkout emits `web-ml-<version>.tgz` whose filename matches `package.json`'s incremented semver version and installs cleanly in a standalone consumer (`bun add <tarball>` and `bun install --frozen-lockfile --ignore-scripts`) with no sibling `web-ml` checkout present.
- All declared package `exports` (`.`, `./model-specifications`, `./model-specifications/*`) and relative worker/WASM paths inside `dist/` resolve cleanly from the extracted `node_modules/web-ml` package.
- The pack command fails with a clear diagnostic if required prebuilt `dist/` files, public declarations, public-API contract files, or licence notices are missing.
- Maintainer documentation specifies the semver increment convention (using patch/minor/pre-release increments rather than `+build` metadata, which semver precedence ignores) and the steps to cut a packed tarball release.

## Constraints and open questions

- **Public/private boundary:** Private Zig sources, `specification/internals/`, and private implementation sources must never be packed into distributed tarballs.
- **Relative asset layout:** Relative paths between `dist/index.js`, worker/orchestrator scripts, and `dist/wasm/*.wasm` must remain intact inside the tarball so browser consumers can serve the prebuilt graph without rebundling.
- **Open question (versioning scheme):** Before `1.0.0`, should packed releases use patch increments (`0.1.1`, `0.1.2`, …) or pre-release increments (`0.1.0-dev.1`, `0.1.1-rc.1`)?
- **Open question (integrity metadata):** Should the pack script also emit a companion SHA-256 manifest for the tarball and runtime graph, or leave integrity pinning solely to consumers?
- **Open question (initial baseline tarball):** Can `web-ml` cut an initial packed tarball matching the current verified `0.1.0` contract (or bump to `0.1.1` with only packaging metadata added) so downstream consumers can decouple from `file:../web-ml` before later API additions land?

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"semver-package-tarball-releases"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "Declare an explicit `package.json` `\"files\"` allowlist (and matching `\"exports\"`)",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:package.json",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/package-release.test.ts#L177",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/package-distribution.md"
			]
		},
		{
			"item": "Q2",
			"passage": "Provide a repeatable local packing command (or script)",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/pack-release.ts#L94",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/pack-release.ts#L166",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/pack-release.test.ts#L129",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/pack-release.test.ts#L171",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:CONTRIBUTING.md#L277"
			]
		},
		{
			"item": "Q3",
			"passage": "**Open question (versioning scheme):**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:CONTRIBUTING.md#L277",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/package-distribution.md"
			]
		},
		{
			"item": "Q4",
			"passage": "**Open question (integrity metadata):**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/pack-release.ts#L166",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/pack-release.test.ts#L171",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/semver-package-tarball-releases.md#L95"
			]
		},
		{
			"item": "Q5",
			"passage": "**Open question (initial baseline tarball):**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/semver-package-tarball-releases.md#L94",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/semver-package-tarball-releases.md#L318",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/semver-package-tarball-releases.md#L320"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:12Z",
		"body_sha256": "fd05f12b5115fb0d731c539804ad915f5c0d5e9c62f9fdca74f9712aeb1c3fdf",
		"inventory_sha256": "59b6e0063c018dca4ed059bb04aa66fdbb130840ec72988d5f0c2bbac82769c5"
	}
}
```
