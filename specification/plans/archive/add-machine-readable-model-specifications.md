# Add machine-readable specifications for implemented models

**Status:** archived | **Updated:** 2026-11-19T09:57:13Z
**Created by:** Codex (GPT-6) | **Created:** 2026-11-12T13:06:29Z
**Verified by:** — | **Verified:** — | **Verification:** pending
**Verified hash:** —

> **Maintainer override (2026-11-19):** This plan was created and implemented before the current agent-workflow so it lacks the verification hashes required by the scripts. No futher work is required so I have manually set it to `archived`.

## Goal

**Current behaviour:** The implemented model catalogue, options, and metrics are documented across `specification/public-api/models.md`, `specification/public-api/hyperparameters.md`, and `specification/public-api/metrics.md`. Public training requests use model IDs as `algorithm` discriminators in `createTrainingClient().train(...)`. There is no machine-readable per-model catalogue. The current result API also has no generic `result.metrics` object: models expose different fitted diagnostics, while standalone metrics, tuning scores, nested-CV metrics, and run timing are separate surfaces.

**Target behaviour:** Provide a versioned JSON document for every concrete implemented model, with its public name and ID, task type, last-updated date, configurable hyperparameters, and model-specific reported metrics. Define the complete document and index shapes, publish the files and their linked documentation as package assets, test validator and packaging failures, and require contributors to update the JSON with every relevant model contract change.

**Why:** Integrators can discover model IDs and inspect supported options and outputs with ordinary JSON tooling, without scraping Markdown or depending on internal TypeScript types.

## Scope

**In scope**

- Add a JSON Schema, a JSON catalogue index, and one JSON file for each of the 16 concrete models in the implemented table in `specification/public-api/models.md`.
- Include the requested fields plus `schemaVersion`, `familyId`, `status`, `acronym`, a short `description`, and documentation paths to files that ship in the package.
- Describe each supported hyperparameter with its public option name, a JSON Schema `valueSchema`, required status, explicit default semantics, description, and any alias or applicability notes.
- Describe model-specific metrics and diagnostics that the fitted model or its progress events actually expose, including the public accessor or event field, value type, meaning, and availability conditions. Allow an empty `metrics` array where the model exposes no model-specific metric or diagnostic.
- Add a Bun validator and negative-case tests; publish the catalogue, schema, model JSON files, and linked documentation through package exports/files.
- Add user-guide and README examples, and update relevant specifications and agent instructions so model changes update the JSON documents in the same change.

**Out of scope**

- Changing model behavior, training requests, fitted estimators, metric calculations, or the public TypeScript API.
- Adding a generic evaluation-metrics result. The JSON `metrics` array documents actual model outputs; it does not claim that external scores are returned by an estimator.
- Creating entries for future model proposals, the `pca-pipeline` training composition, or the `hyperparameter-tuning` orchestration request. The pipeline has dynamic component options and inherits its task from its downstream estimator; it is not one concrete model in the implemented inventory.
- Adding a runtime metadata-loading API or generating JSON from TypeScript at runtime.
- Making the proposed `run.result.metrics` or `liveMetrics` design in `specification/public-api/metrics.md` part of the current model documents before that proposal is implemented.

**Constraints and invariants**

- Each `id` must match the model's `algorithm` discriminator accepted by the public training API.
- Use strict JSON and JSON Schema Draft 2020-12 with closed objects; do not add a runtime dependency solely for metadata validation.
- Existing detailed specifications remain authoritative for behavior. JSON files are the machine-readable projection of the supported contract and must not silently diverge from them or the public implementation.
- `lastUpdated` uses `YYYY-MM-DD` and changes whenever the corresponding model document's contract metadata changes; formatting-only changes do not require a date update.
- `schemaVersion` is the integer `1` in the first release. Bump it when an incompatible document structure or meaning is required; adding a metric that fits the existing shape does not by itself require a bump.
- Documentation paths are POSIX paths relative to the installed package root. Every referenced file must be included in the package allow-list.
- Keep all metadata browser-neutral. No Node-only behavior or native backend types belong in the documents.

## Codebase context

- **Relevant specifications:** `specification/VISION.md` and `specification/README.md` — required orientation and authority; `specification/public-api/models.md` — implemented IDs, names, families, and task descriptions; `specification/public-api/hyperparameters.md` — canonical option tables; `specification/public-api/metrics.md` — implemented versus proposed metrics and separate result/progress/tuning/CV surfaces; `specification/public-api/current-limitations.md` — per-model constraints; `specification/internals/testing/unit-tests.md` — Bun test placement and workflow.
- **Relevant implementation:** `src/training/types.ts` — public `algorithm` discriminators and result/event shapes; `src/training/training-engine.ts:4243` — private `validateOptionKeys` allow-list; `src/training/hydrate.ts` and fitted model files under `src/models/` — public fitted outputs; `scripts/verify-public-package.ts` and `package.json` — package verification, exports, and included files.
- **Tests and commands:** Add `bun run validate:model-specifications`, `scripts/validate-model-specifications.test.ts`, and `scripts/verify-public-package.test.ts`. `bun run build` and `bun run test` are the existing full build/test commands; focused checks are specified under each task.
- **Assumptions requiring verification:** `metrics` means model-specific fit diagnostics/statistics exposed by fitted models or current progress events. It excludes standalone evaluation functions and tuning/CV scores, which are computed by separate APIs and are not attached to an ordinary fitted-model result.

## Technical decisions

| Decision                          | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Rejected alternative / trade-off                                                                                                                                                     |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| File layout and schema            | Add `specification/public-api/model-specifications/README.md`, `schema.json`, `index.json`, and `models/<model-id>.json`. The model schema applies to every per-model file. The index has a separately documented, closed object shape.                                                                                                                                                                                                                                                                                                                                                                                                                                           | A single large JSON file is harder to update and package per model.                                                                                                                  |
| Model document fields             | Require `schemaVersion` (integer `1`), `id` (lowercase kebab-case), non-empty `name`, `lastUpdated` (JSON Schema `format: date`), `taskType`, `familyId`, `status` (`implemented`), `acronym` (string or null), non-empty `description`, `documentation`, `hyperparameters`, and `metrics`. `familyId` is one of `bayesian`, `distance-based`, `linear`, `neural-networks`, `support-vector-machines`, `trees`, `clustering`, or `dimensionality-reduction`. `taskType` is one of `classification`, `regression`, `clustering`, or `dimensionality-reduction`. K-Means maps from the inventory's “Unsupervised learning” to `clustering`; PCA maps to `dimensionality-reduction`. | Free-form task labels make machine filtering unreliable.                                                                                                                             |
| Hyperparameter shape              | Require `name`, `valueSchema` (a JSON Schema Draft 2020-12 subschema), `required`, `defaultKind`, and `description`. `defaultKind` is exactly `fixed`, `data-derived`, `conditional`, `random-if-omitted`, or `unspecified`. `default` is present only for `fixed` (and may be null); other kinds require `defaultNote`. Optional `appliesWhen` is an array of plain-language strings, `aliasOf` is a public option name, and `aliasPrecedence` is `primary-wins` or `alias-wins` when `aliasOf` is present. Optional `example` is a JSON value. `appliesWhen` is descriptive, not an executable expression language.                                                             | Free prose for ranges/defaults is hard to validate; a new condition expression language would add complexity and maintenance.                                                        |
| Metric shape                      | Require `id`, `name`, `kind`, `surface`, `accessor`, `valueType`, and `description`. `kind` is `training-diagnostic` or `fit-statistic`; `surface` is `fitted-model-property`, `fitted-model-method`, or `progress-event`; `valueType` is `number`, `number-array`, `numeric-tensor`, `training-history`, or `numeric-record`. Optional `direction` is `lower-is-better`, `higher-is-better`, or `informational`; optional `unit` is a string and `availability` is an array of plain-language strings. Empty arrays are valid.                                                                                                                                                   | Do not present standalone metric functions, tuning scores, or nested-CV scores as estimator outputs.                                                                                 |
| Documentation paths               | `documentation` has exactly `modelGuide`, `inventory`, `hyperparameters`, and `metrics`. Values are package-root-relative POSIX paths: `user-guide/models/<model-id>.md`, `specification/public-api/models.md`, `specification/public-api/hyperparameters.md`, and `specification/public-api/metrics.md`, respectively. Include every target in the npm `files` allow-list.                                                                                                                                                                                                                                                                                                       | Repository-relative links that point outside the published package would be broken for installed consumers.                                                                          |
| Index and versioning              | `index.json` has `schemaVersion: 1` and a `models` array of objects with exactly `id`, `name`, `taskType`, and `file`; `file` is relative to `specification/public-api/model-specifications/`. Keep each document's `schemaVersion` at integer `1`. Bump the schema version when an incompatible shape or meaning is needed. If the proposed metrics feature later adds an output that fits the existing shape, update the relevant model JSON and `lastUpdated` without a schema bump; if it requires a new `surface` or incompatible field semantics, introduce schema version 2 and maintain the old schema for v1 documents.                                                  | Inferring a document's version from the package version couples metadata schema evolution to unrelated library releases.                                                             |
| Source and checks                 | `models.md` implemented rows are the exact inventory source. Hyperparameter names are parsed from each matching `**Algorithm:**` section and its `Hyperparameter` table in `hyperparameters.md`. The script performs these comparisons; reviewers manually audit model IDs against `BaseTrainingAlgorithm`, option tables against the private allow-list at `validateOptionKeys` and exported option types, and metric accessors against fitted classes, hydration, progress emission, and tests.                                                                                                                                                                                 | The private allow-list and runtime accessors are not exposed as a pure registry that a metadata script can safely import; don't claim the script proves semantics it cannot inspect. |
| Validation and publishing         | Use standard JSON Schema Draft 2020-12 for consumer validation and a zero-dependency Bun validator for the specific v1 contract, index/inventory/option-table consistency, path existence, and package paths. Unit-test invalid fixtures for both metadata and package allow-list/export validation.                                                                                                                                                                                                                                                                                                                                                                              | Adding a runtime dependency for static metadata is unnecessary; validating only the happy path would miss broken links and stale IDs.                                                |
| Source of truth and update policy | Detailed Markdown specifications and public types remain authoritative; JSON manifests are a checked machine-readable projection. Update affected model JSON, `index.json`, and `lastUpdated` in the same change as any public ID, task, option/default/constraint, or exposed-output change.                                                                                                                                                                                                                                                                                                                                                                                     | Two independently authoritative copies would create competing contracts.                                                                                                             |

### Interfaces and behaviour

Individual documents are addressed by the exact `algorithm` value, for example `linear-regression`. Use these export targets: `./model-specifications` → `./specification/public-api/model-specifications/index.json`; `./model-specifications/schema` → `./specification/public-api/model-specifications/schema.json`; and `./model-specifications/*` → `./specification/public-api/model-specifications/models/*.json`. Document JSON imports with an import attribute in the user guide. The metadata does not change the runtime entry point.

The validator reads the implemented table between `## Implemented models` and `## Future model proposals` in `specification/public-api/models.md`; it must not infer models from the pipeline or tuning APIs. It parses option names from the matching algorithm/table blocks in `specification/public-api/hyperparameters.md` and requires an exact set match with each model's `hyperparameters` entries. The script cannot prove that Markdown or metric accessors match implementation: contributors must manually compare IDs with `BaseTrainingAlgorithm`, each options table with `validateOptionKeys` and the exported model option interface, and each metric accessor with the fitted model class, `hydrate.ts`, current progress emission, and relevant tests. State this validation boundary in the validator's output/documentation.

Reject malformed JSON, schema violations, invalid dates, duplicate or mismatched IDs, stale/missing index entries, missing documentation/package paths, option-name mismatches, and invalid `schemaVersion`/enum values. Do not include coefficients or other fitted parameters as metrics. The common `TrainingMetrics.durationMs` measurement is run-level metadata and is not duplicated in model entries.

The model inventory lists 16 concrete implemented model IDs. `pca-pipeline` remains a composition and `hyperparameter-tuning` an orchestration mode, not model entries. The catalogue's `taskType` maps K-Means to `clustering` even though the human-readable inventory groups it under “Unsupervised learning”. The proposed metrics section remains explicitly future-facing; v1 lists only currently exposed values.

Additional fields recommended for later evolution, if consumers need them, are structured input/target constraints, prediction and transform capabilities, probability support, serialization capabilities, tuning compatibility, browser/runtime requirements, implementation backend, and concise known limitations. Keep v1 focused on discovery of IDs, options, and reported outputs; these broader fields duplicate more operational specifications and should be added only with clear consumers and maintenance rules.

## Implementation tasks

### T1 — Define the versioned JSON Schema contract

- **Depends on:** None
- **Risk:** needs care — the schema defines a published JSON contract
- **Likely files:** `specification/public-api/model-specifications/README.md`, `specification/public-api/model-specifications/schema.json`
- **Must not touch:** None
- **Implementation:** Define the model-document schema and index shape before authoring data. Require the exact top-level and hyperparameter/metric fields and enum values listed in Technical decisions. Define JSON Schema conditionals for `defaultKind`, `aliasOf`/`aliasPrecedence`, closed objects, `schemaVersion: 1`, date format, and the documentation path keys. Specify that documentation paths are package-root-relative and identify the files T3 must include in the package.
- **Acceptance criteria:**
    - [x] Schema v1 explicitly defines every required property, type, enum, conditional rule, index entry, and documentation path key; no implementer has to invent a public field shape.
    - [x] The schema accepts a fixed default of `null`, distinguishes non-fixed default kinds, and permits an empty metrics array.
    - [x] The schema itself is valid strict JSON and uses Draft 2020-12.
- **Verification:** `python3 -m json.tool specification/public-api/model-specifications/schema.json`; manually inspect the schema against the field contract in this plan.
- **Progress:** [x] Complete

### T2 — Author model files and validate inventory and option coverage

- **Depends on:** T1
- **Risk:** needs care — the catalogue and validator must agree with the documented model contract
- **Likely files:** `specification/public-api/model-specifications/index.json`, `specification/public-api/model-specifications/models/*.json`, `scripts/validate-model-specifications.ts`, `scripts/validate-model-specifications.test.ts`, `package.json`
- **Must not touch:** None
- **Implementation:** Create one file per ID in the implemented model table, plus an index. The validator must parse IDs/names/family/task from the rows between the named implemented/future headings in `models.md`; parse each model's supported option names from its `**Algorithm:**` block and `Hyperparameter` table in `hyperparameters.md`; and require exact set equality with each JSON file. It must validate the schema-v1 fields/enums/conditional rules, ISO dates, index/file/documentation paths and duplicate IDs, with file/field-specific errors. State that this script does not inspect TypeScript semantics: manually audit the parsed inventory against `BaseTrainingAlgorithm`, options against `validateOptionKeys` and the exported option interfaces, and metric accessors against fitted model classes, `hydrate.ts`, current progress emission, and relevant tests. Add a zero-dependency CLI and package script `validate:model-specifications`; invoke it from `build:types` after the metadata/package files are available.
- **Acceptance criteria:**
    - [x] The 16 model files match `models.md` exactly; `pca-pipeline` and `hyperparameter-tuning` are excluded, and K-Means is encoded as `taskType: "clustering"`.
    - [x] Every file's hyperparameter names exactly match its corresponding `hyperparameters.md` table, including aliases.
    - [x] The validator reports a clear failure for malformed JSON, invalid enum/date/default rules, duplicate IDs, missing/extra model files, stale index paths, missing doc paths, and option-table mismatches.
    - [x] Tests cover those invalid fixtures as well as a valid full-catalogue fixture; metric accessor/code correspondence is clearly identified as a manual audit, not an automated assertion.
    - [x] `build:types` runs the metadata validator in addition to the existing public-package verifier.
- **Verification:** `bun run validate:model-specifications`; `bun test scripts/validate-model-specifications.test.ts`; manual source audit against `src/training/types.ts`, `src/training/training-engine.ts`, exported option interfaces, `src/training/hydrate.ts`, model files, and tests.
- **Progress:** [x] Complete

### T3 — Document package consumers in the user guide

- **Depends on:** T2
- **Risk:** routine
- **Likely files:** `README.md`, `user-guide/model-specifications.md`, `user-guide/getting-started.md`
- **Must not touch:** None
- **Implementation:** Add an end-user guide explaining the package subpaths, index/schema, `schemaVersion`, `taskType`, date semantics, default handling, and distinction between reported model diagnostics and evaluation scores. Include practical JSON-import examples using the package subpaths defined in T1. Link the guide from the root README and Getting Started guide. Keep every guide section accompanied by a practical example per AGENTS.md.
- **Acceptance criteria:**
    - [x] The guide demonstrates importing a real model JSON file and reading its ID, task, options, and metric metadata.
    - [x] The guide states documentation paths are package-root-relative and identifies the package files that will ship them.
    - [x] README and Getting Started links resolve and do not claim model JSON adds a runtime API.
- **Verification:** Review examples against the agreed package subpaths and v1 schema; check Markdown links.
- **Progress:** [x] Complete

### T4 — Publish package files and test packaging failures

- **Depends on:** T2, T3
- **Risk:** needs care — package export and allow-list changes affect installed consumers
- **Likely files:** `package.json`, `scripts/model-specifications-package.ts`, `scripts/verify-public-package.ts`, `scripts/verify-public-package.test.ts`, `user-guide/model-specifications.md`
- **Must not touch:** None
- **Implementation:** Add exports for the catalogue, schema, and wildcard model IDs. Include `specification/public-api/model-specifications/`, `specification/public-api/models.md`, `specification/public-api/hyperparameters.md`, `specification/public-api/metrics.md`, `user-guide/models/`, and `user-guide/model-specifications.md` in `files`. Extract metadata-specific path/allow-list assertions into a pure helper used by `verify-public-package.ts`, so tests can pass a fixture manifest without requiring built WASM artifacts.
- **Acceptance criteria:**
    - [x] Package subpaths resolve the catalogue, schema, and all 16 model files; every `documentation` path exists and is included by the package file patterns.
    - [x] Negative tests prove the package check rejects a missing documentation directory/file pattern, missing model export, and stale export target with a clear error.
    - [x] Existing package verification still checks its prior declarations/runtime/WASM invariants.
- **Verification:** `bun test scripts/verify-public-package.test.ts`; `bun run build` (which runs the existing public-package verifier after creating required artifacts).
- **Progress:** [x] Complete

### T5 — Update canonical specifications and agent maintenance rules

- **Depends on:** T1, T2, T3, T4
- **Risk:** routine
- **Likely files:** `AGENTS.md`, `specification/README.md`, `specification/public-api/models.md`, `specification/public-api/hyperparameters.md`, `specification/public-api/metrics.md`, `specification/public-api/model-specifications/README.md`
- **Must not touch:** None
- **Implementation:** Describe the schema/index, exact field meanings and enums, root-relative packaged documentation paths, manual-audit boundary, K-Means task mapping, and schema/date versioning policy. Link the corresponding model JSON from each implemented row in `models.md`, and add cross-links from hyperparameters/metrics. Explicitly label the existing `Proposed Metrics Implementation` content as non-current for JSON output purposes: v1 records only implemented fields; if future result metrics fit v1's existing shape, update model files and dates; introduce v2 if they require a new surface or incompatible semantics. Update `AGENTS.md` to require updating the model document and index in the same change whenever an ID, task, option, default, constraint, output, or availability changes, and require the metadata validator and relevant negative-case tests.
- **Acceptance criteria:**
    - [x] Repository guidance states exact situations that require a model JSON/date/index update and the command/tests to run.
    - [x] Detailed Markdown remains authoritative and doesn't imply proposed `run.result.metrics`/`liveMetrics` are implemented.
    - [x] All spec and guide links are valid; package-relative documentation paths resolve to files in the package allow-list.
- **Verification:** Run `bun run validate:model-specifications` and review links. Run `bun run format`, then run `bun run plans:check specification/plans/add-machine-readable-model-specifications.md` and `bun run plans:review check specification/plans/add-machine-readable-model-specifications.md --require-ready`. Run `bun run test` after verifying the build.
- **Progress:** [ ] Incomplete — the full test suite has two failing TrainingClient assertions, and `bun run format` reported EPERM for read-only skill files.

## Verification and definition of done

- [ ] All task acceptance criteria are met for the full set of implemented model IDs.
- [ ] JSON documents validate against the checked-in schema and match the implemented inventory and option tables exactly; source semantics receive the specified manual audit.
- [ ] Positive and negative Bun tests cover validator and package allow-list/export failures.
- [ ] Catalogue, schema, model documents, and all referenced guide/specification files are included and addressable through package exports/files.
- [ ] `bun run validate:model-specifications`, focused test files, `bun run build`, and `bun run test` pass.
- [ ] User guide, root README, specification links, and agent maintenance instructions are accurate.
- [ ] Formatting and plan validation both pass without losing review metadata; no model behavior or estimator API changed.
- [ ] No known mismatch remains between the manifest and the currently implemented public contract.

## Risks and open questions

- **Blocking:** Resolve E1–E3 before submitting a revised plan for independent review.
- **Non-blocking:** Standalone evaluation-metric compatibility is not included in the per-model `metrics` array because current ordinary results do not return those scores. A future `evaluationMetrics` field can describe external scoring compatibility.
- **Non-blocking:** `pca-pipeline` and `hyperparameter-tuning` are public training discriminators but not model entries; the inventory and user guide explain their exclusion. If consumers later need every training discriminator, add a separate composition/operation schema rather than weakening the model task type.

## Escalations

- [ ] **E1 (T1):** The legacy approval no longer matches after the specification move in `588382e`. The implemented schema in `033bc31` omits the planned `status` field, requires `defaultBy` for conditional defaults instead of `defaultNote`, and adds `enumDescriptions`. The schema, validator tests, and consumer guide agree on those shipped fields. Decide which public shape to approve before editing the package contract or accepting T1.
- [ ] **E2 (T2):** The linear and logistic regression manifests have empty `metrics` arrays, although both expose a worker-hydrated `getTrainingHistory()` (see `src/training/hydrate.ts:129–151`). The catalogue also omits worker progress `metrics.loss` for linear, polynomial, logistic, and MLP fits and `metrics.inertia` for K-Means (see `src/training/training-engine.ts:1925–1941,2452–2460,2516–2519,2800–2808,3002–3010,3079–3089`). Audit diagnostic availability across all models and reconcile the omissions.
- [ ] **E3 (T5):** The implemented rows in `specification/public-api/models.md` have no per-model JSON links, although T5 and `specification/public-api/hyperparameters.md` say they do. The `AGENTS.md` model JSON rule lists IDs, options, constraints, and metrics, with further triggers and the date policy in the catalogue README. Reconcile the missing links and confirm where the full maintenance rule belongs.

## Review fixes

None.

## Implementation and verification log

| When (UTC)           | Task | Agent (model) | Outcome / commands / evidence                                                                        |
| -------------------- | ---- | ------------- | ---------------------------------------------------------------------------------------------------- |
| 2026-11-12T14:38:03Z | T1   | —             | Added schema.json and README.md; `python3 -m json.tool ...` PASS; contract inspection PASS; next T2. |

| 2026-11-12T14:46:16Z | T2 | — | Added 16 model JSON documents, index, validator, negative-case tests, and validation package script; validator and focused tests PASS (5 tests / 12 assertions); public discriminator audit PASS. `bun run typecheck` FAIL due errors in pre-existing dirty diagnostics/training files; preserved. Next T3. |
| 2026-11-12T14:46:16Z | T3 | — | Added model-specifications user guide and README/Getting Started links with JSON import examples; manual review of subpaths and field names PASS; Markdown links resolve by repository paths. Next T4. |

| 2026-11-12T14:49:15Z | T4 | — | Added package exports/files and pure package assertions with negative tests. Package tests PASS (4 tests / 5 assertions); package JSON import checks PASS (16 models, index, schema); `bun run scripts/verify-public-package.ts` PASS. `bun run build` FAIL: installed emcc 6.0.13, required 3.1.64; `bun run build:types` FAILS earlier in TypeScript on pre-existing dirty diagnostics/training files. T4 remains incomplete; stop before dependent T5. |

| 2026-11-12T15:11:56Z | T4 | — | Retry. Auto-selected pinned SDK after installing the already-present emsdk component; SVM WASM, Zig WASM, JS bundles, validator, focused tests (9 tests / 17 assertions), and public-package verifier PASS. `bun run build` FAILS at `build:types` on TypeScript errors in pre-existing diagnostics/training files. T4 remains incomplete; dependent T5 not started. |

| 2026-11-12T15:26:35Z | T4 | — | Completion. `bun run build` PASS after pinned SDK auto-selection; metadata validator and public-package verifier PASS; package exports and focused negative tests previously PASS. The affected diagnostics/training test selection had 69 pass and 2 unrelated failures in logistic option behavior and an MLP unsupported-option assertion; tracked for final verification. Next T5. |

| 2026-11-12T15:29:00Z | T5 | — | Updated AGENTS.md and canonical model/hyperparameter/metrics specs; updated inventory links and model-JSON policy. Validator, package tests, build:types, and Markdown link check PASS. `bun run format` had EPERM on read-only .agents skill files; `bun run test` FAIL (273 pass, 2 existing TrainingClient assertion failures). T5 remains incomplete; no next task. |
| 2026-11-19T09:57:13Z | Migration | Codex (GPT-6) | The original implementation is in `033bc31`, with predecessor `22d2d20`. The specification layout moved in `588382e`. `bun run typecheck` and `bun run build` passed, including the public-package check. `bun run validate:model-specifications` validated all 16 entries. `bun test scripts/validate-model-specifications.test.ts scripts/verify-public-package.test.ts` passed (13 passed, 0 failed). `bun run test` passed (309 passed, 0 failed), superseding the old TrainingClient failures. All 16 concrete IDs and option-name sets match `BaseTrainingAlgorithm` and `validateOptionKeys`. E1–E3 track the remaining contract and documentation discrepancies. |

## Plan review history

| Reviewed (UTC)       | Agent (model)                 | Decision          | Findings                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------- | ----------------------------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-12T13:39:56Z | Claude Code (claude-opus-5-5) | changes-requested | MAJOR: validator contract contradictory/unsourced (Interfaces "must verify option names" vs T2 "where practical"; inventory source unspecified; code allow-list in validateOptionKeys, src/training/training-engine.ts:4243). MAJOR: published schema shapes undefined (constraints, appliesWhen, defaultBehavior, surface/valueType enums, doc-link key/form, schemaVersion). MAJOR: no negative-case tests for validator or package checks (AGENTS.md section 7). MINOR: user-guide/ omitted; K-Means taskType mapping; metrics.md proposed run.result.metrics section not addressed; T1 verification depends on T2. |
| 2026-11-12T14:34:27Z | Claude Code (claude-opus-5-5) | approved          | Re-review: prior MAJORs resolved. Verified 16 hyperparameters.md tables parse and match validateOptionKeys exactly; BaseTrainingAlgorithm and all user-guide/models/<id>.md exist; schema, sources, negative tests and T1-T5 order are explicit. Non-blocking: shipped Markdown keeps links to unshipped files (current-limitations.md, timing.md, ../src); index schema placement within schema.json left to $defs; consider bun pm pack --dry-run for allow-list checks.                                                                                                                                             |

## Change log

| When (UTC)           | Change                                                                                                                                                                                        | Reason                                                                                                          |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| 2026-11-12T13:06:29Z | Initial draft                                                                                                                                                                                 | User request for machine-readable per-model specifications and agent maintenance instructions.                  |
| 2026-11-12T13:10:05Z | Clarified schema validation and restored the required metadata position after formatting.                                                                                                     | The local plan validator requires metadata immediately after the H1, while Prettier inserts a blank line there. |
| 2026-11-12T13:58:46Z | Resolved review findings: fixed schema contract and data sources, added failure tests and user guidance, clarified task mapping and metrics versioning, and made T1 independently verifiable. | Attached independent review identified underspecified public fields and validator checks.                       |
| 2026-11-12T13:59:19Z | Added formatter and post-format review-gate validation to T5.                                                                                                                                 | Keep the repository's required formatting step from silently invalidating the plan's review structure.          |
| 2026-11-12T14:00:18Z | Specified the current manual restoration step after formatting.                                                                                                                               | The known formatter behavior contradicts the plan validators' strict metadata and separator parsing.            |
| 2026-11-12T14:00:33Z | Replaced the verification placeholder with the plan's exact validator paths.                                                                                                                  | Keep the handoff commands directly executable.                                                                  |
| 2026-11-12T14:01:09Z | Reordered user documentation ahead of package allow-listing.                                                                                                                                  | Avoid a T3/T4 dependency cycle because T4 includes the guide introduced in T3.                                  |
| 2026-11-12T14:02:43Z | Specified exact package export targets.                                                                                                                                                       | Remove the remaining package-path choice from implementation.                                                   |
| 2026-11-19T09:57:13Z | Migration returned plan to draft                                                                                                                                                              | Stored hash matched neither legacy nor v2 fingerprint                                                           |
