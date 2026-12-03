# Adopt workflow records and reconcile web-ml requests

**Status:** archived | **Updated:** 2026-11-25T12:27:59Z
**Authors:** Codex (gpt-6.2-sol) | **Created:** 2026-11-25T11:26:19Z
**Verified by:** Codex (gpt-6.2-astra) | **Verified:** 2026-11-25T11:40:49Z | **Verification:** approved
**Verified hash:** sha256:b99f357bde30202c19e46d5ef69bd8b325fb77efb4cd5d2fda82a6c6efd5dc1f
**Implementation verified by:** Codex (gpt-6.2-astra) | **Implementation verified:** 2026-11-25T12:27:59Z

## Goal

**Current behaviour:** web-ml uses the installed planning gates and keeps legacy request bodies in `specification/requests/`, including requests with archived owners. Its public limitation notes describe both shipped constraints and known gaps. The plan index uses `Author(s)` in its existing five-column table.

**Target behaviour:** Use the independently tested workflow candidate to consolidate confirmed improvements into one local backlog, record the inventory and its disposition, preserve canonical URLs for historical requests, and enable the new receipt format once the receiver has passed the compatibility checks.

**Why:** The web-ml migration is part of T9 in agent-workflow's approved `workflow-records-and-request-archiving` plan. It gives maintainers one place to find agreed deferred work and gives request readers a durable decision and source.

## Scope

**In scope**

- Repository-local workflow script registration, the plan index header required by the candidate, evidence-led records migration and receiver adoption.
- Documented limitations, tracked requests and notes, active and archived plan evidence, and genuine maintainer actions in any existing project queue.

**Out of scope**

- Numerical code, runtime dependencies, build and test implementation, public API changes, active plan content or approval stamps, and historical plan bodies.
- Updating global skill links, writing into other projects, and integrating non-specification changes into `main` before the parent rollout's independent approval.

**Constraints and invariants**

- Preserve factual public API constraints and current request bodies in full, including legacy decision context and links. Keep active and open requests in the inbox. Use the candidate's compatibility receipt for a legacy request archived after independent item review.
- The primary worktree stays on `main`. After review and branch creation, land implementation on `plan/workflow-records-adoption` from a session branch.
- Skip generated and ignored trees and private pending originals. Inspect pending state in the owning checkout and preserve live requests until the responsible session finishes intake.

## Required reading

- `AGENTS.md`, `specification/README.md`, `specification/VISION.md` and `specification/plans/README.md` for local gates, boundaries and ownership.
- `specification/public-api/current-limitations.md`, `specification/internals/testing/unit-tests.md`, `specification/internals/notes/classification-metrics.md`, `specification/internals/roadmap.md` and `specification/requests/README.md` for the manual inventory pass.
- The approved agent-workflow `workflow-records-and-request-archiving` plan interfaces 1–8 and T9, and its `docs/consumer-adoption.md`, from the reviewed candidate revision supplied by the rollout owner.

## Codebase context

- **Relevant specifications:** The public limitation page records shipped behaviour. The archived owner plans and relevant tests establish which request outcomes shipped. The plan index identifies owners of active work.
- **Relevant implementation:** `package.json` registers existing `plans:*` and `git:*` wrappers against installed skills. The candidate adds transaction-backed records operations and requires the index header `Authors`.
- **Scout evidence:** `src/training/worker-compute.ts:1125` and `src/metrics/probability.ts:128–154` confirm two documented numerical gaps. `src/training/TuningClient.test.ts:791–802` covers the previously missing scaled PCA regression. Archive evidence also has concrete test anchors in `src/metrics/model-comparison.test.ts:205–565`, `src/training/holdout-validate.test.ts:1153–1397` and `scripts/pack-release.test.ts:129–249`.
- **Tests and commands:** `bun run typecheck`, `bun run build`, and `bun run validate:model-specifications` pass with the frozen dependencies. `bun run build` builds both WASM families and the worker package, emits declarations, validates the catalogue in `build:types`, and verifies the published package contracts. The focused browser benchmark suite passed seven tests with its local loopback server enabled after the full build. The installed full plan check at baseline 9fd1c016a0fdff9ce36b64be423c60e739fab19a reports three unrelated fingerprint mismatches in `decision-tree-categorical-splits.md`, `duration-definitions-and-combined-dataset-order.md` and `pre-training-dataset-diagnostics.md`. The pinned candidate initially also rejects the legacy `Author(s)` index header.
- **Web guidance:** None. Operational Markdown and commands have no browser interface.
- **Visual reference:** None.
- **Domain skills:** None. Existing tests exercise the built artifacts through their normal commands.
- **Assumptions requiring verification:** Use the tested agent-workflow candidate at 31530fcb41fae255a9d26d688f032f9fcf8de3ef, or record the subsequently verified revision used. Verify the legacy decorated status, compound owner fields, historical Verification owner and linked-request batch with the receiving checkout. Report failures as incomplete migration evidence.

## Technical decisions

| Decision              | Chosen approach and rationale                                                                                                                                                                                                         | Rejected alternative / trade-off                                                                                               |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Candidate selection   | Use a worktree-local `AGENT_WORKFLOW_SKILLS` setting for the reviewed revision. Existing registrations retain the installed default.                                                                                                  | Global links are shared by unrelated sessions.                                                                                 |
| Source records        | Pin inventory to the inspected web-ml commit. Use a TSV ledger with repository path, line or section, class and evidence or owner for each candidate.                                                                                 | A backlog alone loses the reason an inventory match was excluded.                                                              |
| Deferred improvements | Put confirmed residuals in `specification/plans/BACKLOG.md` once. Keep technical constraints on the public page and assign planned outcomes to their indexed plans.                                                                   | An exhaustive feature wishlist would give existing product boundaries and speculative roadmap items the status of commitments. |
| Legacy intake         | Candidate dry run precedes its transaction. Independently attest all outcomes before archiving a finished request. Check that legacy canonical URLs resolve and confirm new intake compatibility before changing the receiver marker. | A filename, completed task checkbox or plan status cannot establish semantic coverage of a request.                            |

### Interfaces and behaviour

- Use the shared `plans:records` inventory, backlog and request contracts. The ledger classes are delivered, planned, human action, duplicate, deferred and irrelevant. Record the evidence, owner, canonical backlog key or rationale appropriate to the class.
- Preserve existing active and archived plan fingerprints. Compare candidate targetless plan validation with the installed baseline and report every unrelated failure. Use scoped validation for the adoption plan.
- Run `verify` as `bun run typecheck && bun run build && bun run plans:baseline`. The build already validates the model catalogue. Register `plans:baseline` to execute the candidate's `implement/scripts/check_baseline.py` once against the full suite. Preserve the existing `test` script for developers. The migration adds no test failure allowances.
- For unresolved legacy decisions, record the exact request, missing outcome or parser failure and owner. Complete the inventory independently. Leave archive and receiver activation pending until the evidence or candidate support is available.

## Specification changes

- [x] `specification/README.md` and `specification/plans/README.md` link the local backlog and migration ledger. The plan table uses the shared five-column header.
- [x] `specification/plans/BACKLOG.md` contains a canonical record for each evidenced deferred improvement.
- [x] `specification/requests/README.md` documents the inbox, archive, receipts and active owners. It announces v2 after receiver compatibility is confirmed.

## Implementation tasks

### T1 — Register the workflow and classify the inventory

- **Depends on:** None
- **Risk:** needs care — legacy records and unrelated active plan stamps coexist in the repository.
- **Likely files:** `AGENTS.md`, `package.json`, `.gitignore`, `specification/README.md`, `specification/plans/README.md`, `specification/plans/BACKLOG.md`, `specification/notes/workflow-records-migration.tsv`, `specification/public-api/current-limitations.md`, `specification/internals/testing/unit-tests.md`, `specification/HUMAN.md`
- **Must not touch:** `src/`, `test/`, `scripts/`, `specification/plans/archive/`, `specification/requests/`
- **Implementation:** Register `plans:records`, `plans:baseline` and the repository `verify` wrapper, ignore worktree-local workflow state and pending intake, and adopt the existing five-column table's required header. Run pinned inventory and the manual review. Classify each source in the ledger and create portable backlog entries for confirmed residual work. Keep actionable maintainer decisions in the owning queue when present. Retain public constraints.
- **Acceptance criteria:**
    - [x] The ledger gives the inspected revisions, one disposition per candidate and counts. A rerun at the original revision matches its automatic-candidate coverage.
    - [x] Backlog sources and keys are stable and unique. Remaining planned work has an identified owner, and factual API constraints remain readable.
    - [x] The candidate can parse the index and backlog. Existing baseline plan failures and any other exceptions are recorded with exact results.
    - [x] The new `verify` passes through full typechecking, WASM and worker packaging, declarations, catalogue checks and exactly one JUnit-backed test suite.
- **Verification:** `bun run plans:check`, `bun run plans:check specification/plans/workflow-records-adoption.md`, and `bun run verify`, candidate `plans:records inventory` and `backlog-list` after registration.
- **Progress:** [x] Completed (2026-11-25T11:47:55Z)

### T2 — Independently review and reconcile completed requests

- **Depends on:** T1
- **Risk:** needs care — archive receipts are permanent and new producers depend on the receiver marker.
- **Likely files:** `specification/requests/`, `specification/plans/BACKLOG.md`, `specification/notes/workflow-records-migration.tsv`, `specification/README.md`, `specification/HUMAN.md`
- **Must not touch:** `src/`, `test/`, `scripts/`, `specification/plans/archive/`, `specification/requests/.pending/`
- **Implementation:** Record each distinct ask in eligible legacy requests with source passages and current test, implementation or deferred evidence. Have a fresh reviewer attest coverage and confirm ownership. Dry run the candidate reconciler, apply only approved changes, then repeat the dry run. Check preserved request URLs and decision session IDs. Exercise legacy and v2 receipt behaviour in disposable candidate fixtures, including the linked-request batch. Confirm the current receiver format, pending old intake and live legacy sessions in the primary checkout before preparing the tracked v2 marker. At approved publication to `main`, the maintainer rechecks those three preconditions in the primary checkout before enabling new producers. Keep requests with open, planned or unresolved outcomes at their current paths.
- **Acceptance criteria:**
    - [x] Approved legacy archives retain the original source material and stable URLs through receipts. No open request or historical plan changes. The repeat run produces no changes.
    - [x] The documented receiver format matches the successfully exercised protocol and its activation prerequisites. Any remaining exception names the owner and evidence needed.
    - [x] Record the candidate SHA, web-ml base and implementation commit, class counts, verification results and exceptions for the parent T9 audit.
- **Verification:** `bun run plans:check`, `bun run verify` after registration, candidate `plans:records reconcile` dry run and retry, and independent fixture and receipt checks.
- **Progress:** [x] Completed (2026-11-25T12:16:15Z)

## Verification and definition of done

- [x] All acceptance criteria met and every specification change verified.
- [x] The existing check suite has no new failures. Exact commands, counts and exceptions are recorded.
- [x] A fresh auditor can reproduce ledger coverage, ownership, preserved URLs and backlog sources from the recorded revisions.
- [x] Product accessibility and browser API checks are N/A. The change operates on local workflows and Markdown.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** The rollout owner supplies a tested compatible candidate. The consumer verifier reports any remaining legacy compatibility, active-intake or evidence issue and leaves affected archival and receiver activation pending.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| ---------- | ---- | ------------- | ----------------------------- |
| —          | —    | —             | Not started                   |
| 2026-11-25T11:47:55Z | T1 | Codex (gpt-6.2-sol) | Observed bun run verify exit 0 at 2026-11-25T11:47:47Z (test counts unavailable). Candidate 31530fcb41fa. Inventory matched 94 tracked marker candidates and 103 manual findings at web-ml 9fd1c016a0fd; six additional adoption-plan process matches are listed. Backlog-list returned 19 unique entries. Scope 8 paths, zero warnings; scoped plans:check 2 passes. Targetless plans:check 35 passes, 5 unrelated failures: three baseline fingerprint mismatches named in this plan, plus stricter scope syntax on naive-bayes-probability-edge-cases T4 and training-cost-estimation T1–T6. Recorded verify passed typecheck, full WASM and worker/package build, 16-model catalogue and Bun baseline (1074 pass, 6 skip, 0 fail across 88 files; no allowances). Public limitation prose and existing plan bodies preserved. |
| 2026-11-25T12:16:15Z | T2 | Codex (gpt-6.2-sol) | Observed bun run verify exit 0 at 2026-11-25T11:56:49Z (test counts unavailable). Candidate 31530fcb41fa; web-ml original source 9fd1c016a0fd, approved plan base 443870b556cd; independent attestation 977d545448eb covered eight requests and 50 outcomes (46 delivered, 3 planned, 1 attached to existing backlog key). Six legacy archives and six canonical receipts matched the first dry run, preserved original prose and link targets and kept absent decision-session identities null. Repeat dry run returned zero paths. Inspection and nested tuning still have active owners; the open request and historical plans are unchanged. Cutover checked legacy primary, clean intake across 20 other local worktrees and no pending directories; publication recheck remains required. Candidate legacy/v2 fixtures passed all 255 tests. Scoped plans check 2 passes; targetless remains 35 passes and 5 unrelated failures detailed in T1. Recorded verify: full build and structured baseline 1074 pass, 6 skip, 0 fail across 88 files. Ledger 258 rows; 19 unique backlog items. |
| 2026-11-25T12:18:17Z | Implement | Codex (gpt-6.2-sol) | Marked implemented |
| 2026-11-25T12:23:12Z | Review | Codex (gpt-6.2-astra) | Independently checked the implementation at b1ba5d9b754f8a4c240b8e4c49ca42ed84479f7c against approved base 443870b556cd5548dce0aff3118e6edb0b2127fb and candidate 31530fcb41fae255a9d26d688f032f9fcf8de3ef. The pinned inventory reproduced all 94 original path, line and section tuples at 9fd1c016a0fdff9ce36b64be423c60e739fab19a. Checked 103 inventory rows, 105 manual findings and 50 request outcomes. Published their disposition totals beside the ledger link in the plan index. A fresh scout checked all 138 distinct evidence references, the six original URLs and archive bodies, all eleven original link targets, and the eight attestations at 977d545448eb. The two partially delivered requests have active owners. The fourteen other request bodies and historical plan bodies match the original revision. Reconciliation returned no paths. The approval fingerprint, task completion and both scoped validation checks passed. The full plan check reproduced the five unrelated failures recorded in T1. The primary checkout must repeat the receiver, pending intake and live-session checks when publishing the v2 marker. |
| 2026-11-25T12:27:59Z | Review | Codex (gpt-6.2-astra) | Closed: Independent consumer verification passed twice, including after the documentation update. Each run passed typechecking, both WASM builds, worker bundles, declarations, the 16-model catalogue, public-package checks and one JUnit-backed suite with 1074 passed, 6 skipped and 0 failed across 88 files and zero allowances. All 255 candidate fixture tests passed. The reconciler reproduced twelve paths before archive and zero afterwards. The ledger has 64 delivered, 43 planned, 20 deferred, 24 duplicate, 107 irrelevant and zero human-action findings. Candidate and consumer checks, receipts and publication preconditions are recorded above. |

## Plan review history

| Reviewed (UTC)       | Agent (model)         | Decision          | Findings                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| -------------------- | --------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-25T11:33:35Z | Codex (gpt-6.2-astra) | changes-requested | MAJOR: Interfaces line 64 and T1 omit the full build required by CONTRIBUTING.md:336–342. package.json:41–48 shows test rebuilds only WASM. A passing verify would miss worker bundle, declaration and public-package failures. Specify a local verify composition that includes the full build, typecheck, catalogue and full suite, preserving the test entry point. Follow candidate docs/consumer-adoption.md:14 and templates/web-ml-AGENTS.md:76–101 for a single plans:baseline stage or document an authorised staged exception. T2: recheck the receiver version, pending intake and live legacy sessions in the primary at marker publication on main. A plan-branch-only check can expire before integration. The scout verified the source/test anchors, compound owners and protected scope. fd8d125 cannot archive the holdout sibling link or rigorous-evaluation Verification link. Use a tested revision including 31530fc and its linked-body cases. Reconciliation is one batch and can remain pending under line 65. Documentation, local CLI and storage contracts, T1/T2 scope and migration evidence otherwise match the cited sources. Worker, ML API and accessibility changes are outside scope. No repository decision checklist exists. |
| 2026-11-25T11:40:49Z | Codex (gpt-6.2-astra) | approved | Fresh independent review of f6e8bf3 and read-only scout verification found no blockers. T1 now requires typecheck, the full WASM, worker, catalogue, declaration and public-package build, and exactly one JUnit-backed suite with no new allowances. T2 checks receiver version, pending intake and live legacy sessions in the primary checkout again at publication. Candidate 31530fcb41fa covers the decorated status, compound owners, historical Verification owner and linked-request batch. The scout confirmed the cited source and regression anchors. Documentation, CLI and storage contracts, T1 and T2 scope and migration evidence meet the decision checklist. Product APIs, worker interfaces and accessibility are outside scope. Scoped validation passed. The full plan validator reproduced the three documented unrelated fingerprint errors. Runtime verification and item-by-item independent attestation remain implementation obligations. |

## Change log

| When (UTC)           | Change                     | Reason                                                                                                                                                               |
| -------------------- | -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-25T11:26:19Z | Initial draft              | Consumer-local delivery of T9 in the approved agent-workflow rollout.                                                                                                |
| 2026-11-25T11:35:33Z | Address independent review | Specify full build and one baseline-wrapped verification run, pin linked-request compatibility, and require the primary receiver cutover check again at publication. |
