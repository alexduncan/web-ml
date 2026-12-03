# Specification context quick wins: history sidecars, single indexes, link checks and accurate setup docs

**Status:** archived | **Updated:** 2026-12-01T13:42:44Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-11-30T10:19:33Z
**Verified by:** Claude Code (claude-opus-5-5) | **Verified:** 2026-11-30T13:53:59Z | **Verification:** approved
**Verified hash:** sha256:f88e203806131e78856b32d390730f8617015c4126f5fab5930519ca31c1291d
**Implementation verified by:** Codex (GPT-6) | **Implementation verified:** 2026-12-01T13:42:44Z

**History:** [history/spec-context-quick-wins.md](history/spec-context-quick-wins.md)

## Goal

**Current behaviour:** At `main` `f7ba0b9`, a documentation and agent-context audit on 2026-11-30 found eight quick wins. Between the audit's base `ab86dba` and `f7ba0b9`, only `.claude/settings.json`, `bun.lock` and three `package.json` lines changed. Line numbers below were rechecked at `65b361e`; since `f7ba0b9` only plan files, their sidecars and two `specification/plans/README.md` index rows changed. Line numbers are locators only: every edit below names the text it changes, and that text governs if lines shift again.

- Eight `ready` plans keep 271,238 bytes of `## Implementation and verification log`, `## Plan review history` and `## Change log` inline: `training-cost-estimation` 60,703, `multiclass-strategy-wrappers` 40,378, `naive-bayes-probability-edge-cases` 39,808, `cost-sensitive-and-subgroup-metrics` 37,002, `application-worker-inference-recipe` 29,340, `tuning-trial-training-scores` 29,240, `mlp-early-stopping-and-weight-decay` 18,321 and `multinomial-logistic-regression` 16,446. Each has exactly one of each section, no `**History:**` pointer and no sidecar. `specification/plans/history/` does not exist yet.
- `specification/README.md` §Plans (L100–139) is a second, incomplete plan list: 30 plan entries against 44 index rows (42 at `f7ba0b9`). The same section also links the request index, plan index, backlog and migration ledger.
- `specification/plans/README.md` repeats its lifecycle list and its AGENTS-links paragraph. The first copy is the `## Lifecycle` heading, six status bullets and the "See [Workflow & Domain Skills]…" paragraph (L56–67). The second copy is six identical bullets and an identical "See …" paragraph after the backlog and ledger paragraph (L77–86).
- `specification/notes/workflow-records-migration.tsv` (72 KB, the only file in `specification/notes/`) is not in `.ignore`. Its citations are `specification/README.md` L134, `specification/plans/README.md` L71 and the archived `workflow-records-adoption.md` L80 and L95.
- The normative public specs carry provenance and stale-roadmap text:
  - `hyperparameters.md` L10–11 ("…current public worker path, audited on 11 October 2026."), L21–22 ("Future options below are suggestions…"), the two-sentence migration note at L62–63 ("Migration: new fits … locale collation. Re-check priors written for the old order when refitting.") and 16 `**Unsupported / possible future options:**` labels (L147–L509).
  - `current-limitations.md` L8–10 (recheck dates) and L76–78 (stale former-README proposals).
  - `models.md` L58–64 (former-README status note).
  - `metrics.md` L313 heading `### Proposal corrections`.
- No check covers Markdown links. Today there are three broken README links to the git-ignored `docs/` directory (L20, L392, L690) and a broken same-file anchor at `specification/internals/model-backends.md` L29 (`#polynomial-regression-migration-work`; the heading at L45 slugs to `polynomialregression-migration-work`).
- `TESTING.md` §Set up macOS (L29–167) repeats most of `CONTRIBUTING.md` §Local development setup (L63–208). The literal pins Zig `0.17.0` and emsdk `3.1.64` appear on 32 lines of tracked Markdown outside the plans directory: `CONTRIBUTING.md` 16, `TESTING.md` 14 (13 in §Set up macOS and one in §Troubleshooting, L304), `svm.md` 1 and `differential-testing.md` 1. `CONTRIBUTING.md` L260 wrongly says there is no `format:check` script, but `package.json` L58 defines it.
- `specification/requests/README.md` has drifted:
  - It omits two open bodies, `2026-11-26-calibration-bin-outcome-counts.md` and `2026-11-26-pairwise-feature-association.md`.
  - It lists the archived `2026-11-23-06-pre-training-dataset-diagnostics.md` (now a receipt) under active work.
  - It omits the archived receipt `receipts/2026-11-28-long-running-fitted-model-hooks.md`.
  - `bun run plans:records reconcile` (dry run) printed no paths and exited 0 at `f7ba0b9`. No tool maintains these README sections.
- The catalogue records LinearRegression and PolynomialRegression `learningRate` as a fixed `0.01` (`models/linear-regression.json` L82–89, `models/polynomial-regression.json` L112–119). The code default is `0.001` for Adam and `0.01` otherwise (`src/models/linear/linear-regression.ts` L126). Any other explicit value with Adam throws (L153–158).

**Target behaviour:**

- Every eligible long-history plan reads without its history, which sits in `specification/plans/history/<slug>.md`. Each split plan keeps its status, `Verified hash` and check result.
- One plan index: `specification/plans/README.md`.
- The `specification/notes/` ledger is hidden from search but keeps every citation.
- The public specs state only current contracts.
- `bun test` fails on any broken relative link or anchor in the checked Markdown, or on a spec document missing from `specification/README.md`.
- `TESTING.md` keeps only macOS-specific differences and points to `CONTRIBUTING.md` and the version files.
- The request index matches the request files.
- The catalogue's `learningRate` defaults match the code.
- Every non-quick-win audit item is a backlog entry with its figures.

**Why:** This removes about 290 KB from routine agent reads and stops two kinds of drift: broken links and duplicated version pins. It also fixes one catalogue accuracy defect without changing runtime behaviour.

## Scope

**In scope**

- Audit items 1, 3, 8, 9, 10, 15, 16 and 17 as decided below.
- The catalogue `learningRate` correction for LinearRegression and PolynomialRegression (audit F1).
- Backlog entries for audit items 2, 4, 5, 6, 7, 11, 12, 13, 14 and 18, accuracy findings F2, F3, F6 and F8, the second half of item 16 (index description length), the agent-instruction-file findings, and the deferred future-option move.

**Out of scope**

- Any runtime behaviour change in `src/`. This plan adds no new public API, option, metric or default.
- `current-limitations.md` §Classification fixes in recommended order (L12–23). The `ready` plan `naive-bayes-probability-edge-cases` owns its removal (its Specification changes, L173).
- Moving the per-estimator unsupported-option lists out of `hyperparameters.md`. The maintainer chose relabelling in place (see Technical decisions); the move becomes backlog key `estimator-option-proposals-roadmap`.
- `models.md` §Future model proposals table (L37–56) and `internals/roadmap.md` beyond what T4 states.
- The shared index boilerplate owned by agent-workflow. The parallel agent-workflow quick-wins plan may change it, so T3 edits only web-ml's own prose. The tooling parses only the index table (`plan_index.HEADER`).
- Deleting untracked local directories (`reports/`, `dist/`, `scratch/`, `docs/`, `releases/`, `demo-dist.zip`). That is the maintainer's call.
- History sections of archived plans. `history-split` refuses archived plans.

**Constraints and invariants**

- `history-split` moves the three history sections byte for byte. It refuses (`BLOCKED:`) any split that would change the plan's fingerprint or its `plans:check` result (`create-plan/scripts/plan_records.py` `history_split`, the `before_result` and `stamp_algorithm` comparisons). History sections are excluded from the review fingerprint, so a split `ready` plan stays approved. A refusal is an acceptable per-plan outcome: leave that plan unchanged and record the message.
- Do not split a plan that has a live `plan/<slug>` branch or an in-flight session when T1 runs. At plan time `bun run git:status` listed no `plan/<slug>` branch for any of the eight.
- Request bodies are consumer data. T2 edits only `specification/requests/README.md`, and `reconcile --apply` writes request records.
- Public-spec edits remove or relabel text only. No requirement changes meaning. L44–45 of `hyperparameters.md` ("…formerly accepted zero weight remain readable") is a restoration-compatibility guarantee and stays.
- The link checker is a script under `scripts/` with a colocated Bun test, so it runs in `bun test`, `bun run plans:baseline` and `bun run verify`. It adds no package script and no runtime code to `src/`, so `AGENTS.md` Verification Commands do not change.

## Required reading

- `specification/VISION.md`, `specification/README.md` — governing documents and the index this plan edits.
- `specification/plans/README.md` (whole file, 86 lines at `65b361e`) — the index table and the duplicated prose.
- `specification/public-api/model-specifications/README.md` L16–26 and L62–74 — the meaning of `defaultKind: "conditional"`, `defaultBy` and `appliesWhen`, and the `lastUpdated` rule.
- `specification/public-api/model-specifications/models/logistic-regression.json` L135–157 — the existing conditional `learningRate` entry to mirror.
- `CONTRIBUTING.md` L63–272 and `TESTING.md` L1–170 — for T6.
- `scripts/validate-model-specifications.test.ts` L1–43 — the fixture and test pattern for T5 and T7.

## Codebase context

- **Relevant specifications:**
  - `specification/public-api/hyperparameters.md` L10–11, L21–22, L44–45, L62–63, and the 16 labels at L147, 177, 213, 241, 268, 292, 318, 348, 369, 385, 403, 423, 446, 471, 491 and 509; LinearRegression `learningRate` row L137, PolynomialRegression L169. Both rows already say `0.01` with "Adam is fixed at `0.001`", which is correct.
  - `specification/public-api/current-limitations.md` L8–10, L72–78.
  - `specification/public-api/models.md` L58–64.
  - `specification/public-api/metrics.md` L313–315.
  - `specification/internals/model-backends.md` L29 and L45.
  - `specification/internals/testing/unit-tests.md` L248–252 (the script-test bullets).
  - `specification/internals/svm.md` L37–39 and `specification/internals/testing/differential-testing.md` L192 (the pins).
- **Relevant implementation:**
  - `src/models/linear/linear-regression.ts` L99 (`readonly learningRate`), L126 (default) and L153–158 (Adam guard). TSDoc L42 is already accurate.
  - `src/models/linear/polynomial-regression.ts` L92–96 forwards options to `LinearRegression` and has no default of its own.
  - `scripts/public-guide-examples.ts` L165 has the only heading-to-name code. It is not a GitHub slug, and no slug helper exists.
  - `bunfig.toml` L1–2 sets only a preload, so `bun test` discovers `scripts/**/*.test.ts`.
  - `tsconfig.scripts.json` covers `scripts/**/*.ts`, but `bun run typecheck` does not use it (`package.json` L46).
  - `.githooks/pre-commit` runs Prettier on staged `.ts` (L12, L48) and dprint on `.md` (L62).
- **Tests and commands:**
  - `bun test scripts/validate-model-specifications.test.ts` and `bun run validate:model-specifications` cover the catalogue. The validator compares option names with `hyperparameters.md` but never compares defaults (`scripts/validate-model-specifications.ts` L413–427).
  - `bun run plans:check`, `bun run plans:records reconcile` and `bun run plans:records history-split <plan>` cover the plan records.
  - A prototype link checker run at plan time found exactly the four documented problems in the in-scope files. It also found one forward reference in an active plan (`application-worker-inference-recipe.md` L222 → `user-guide/worker-inference.md`, a file that plan creates). Active plan bodies are therefore outside the checker's scope.
  - Every `specification/**/*.md` outside `plans/` and `requests/` is already linked from `specification/README.md`.
- **Web guidance:** None — documentation and tooling only.
- **Visual reference:** None.
- **Domain skills:** None. No `.zig`, bridge, `*-wasm.ts` or WASM build script changes.
- **Assumptions requiring verification:** None. T1 and T2 re-run their dry checks at execution time.

## Technical decisions

| Decision                      | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                                                                                                       | Rejected alternative / trade-off                                                                                                       |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| History split (item 1)        | Run `history-split` once per plan, in the listed order. Its fingerprint and check-result guards are what keep `ready` approvals valid.                                                                                                                                                                                                                                                                                              | Hand-moving sections: no fingerprint guard.                                                                                            |
| Spec index (item 3)           | Replace §Plans with "Plans and records": four links (plan index, consumer requests, backlog, migration ledger) and the sentence "Plans are listed only in the plan index."                                                                                                                                                                                                                                                          | Removing the section: drops the requests, backlog and ledger links.                                                                    |
| Plan index prose (item 16)    | Delete both lifecycle lists, the `## Lifecycle` heading and both "See …" paragraphs, identified by content (T3), not line number. Add one line under the table naming the six statuses in order and linking `../../AGENTS.md#2-workflow--domain-skills`. Keep the backlog and ledger paragraph ("Use the `[backlog](BACKLOG.md)` …" to "…19 distinct backlog items.") byte-identical.                                               | Keeping one full list: AGENTS.md and the table's Status column already carry it.                                                       |
| Ledger (item 10)              | Add `specification/notes/` to `.ignore`. Every citation stays valid.                                                                                                                                                                                                                                                                                                                                                                | Moving the ledger: breaks four citations, one in an archived plan.                                                                     |
| Future-option lists (item 15) | Maintainer decision (2026-11-30): relabel each `**Unsupported / possible future options:**` as `**Unsupported options:**` and reword L21–22. The three `ready` plans that edit these lists (multinomial, Naive Bayes, MLP) stay valid. Record the move as backlog.                                                                                                                                                                  | Moving all 16 lists now: invalidates approved edits in three ready plans.                                                              |
| Provenance (item 15)          | Delete the dated audit and recheck statements and the stale former-README notes. Keep present-tense scope and compatibility sentences. Rename `### Proposal corrections` to `### Diagnostic scope`; no link targets `#proposal-corrections`.                                                                                                                                                                                        | Deleting the L315 content: it states what diagnostics do not report, which is a contract.                                              |
| Link checker scope (item 8)   | Root `*.md`, `user-guide/**/*.md`, and `specification/**/*.md` except `specification/plans/**` (only `plans/README.md` and `plans/BACKLOG.md` are checked) and request bodies (`specification/requests/*.md` other than `README.md`, and `specification/requests/archive/`). Request receipts are checked.                                                                                                                          | Checking active plans: they hold forward references to files their own tasks create. Request bodies are immutable consumer data.       |
| Link target existence         | Candidate files are `git ls-files -z --cached --others --exclude-standard`: tracked, plus untracked files that are not ignored. A link to an ignored path such as `docs/` fails. A directory target passes when any candidate file lies under it. The pure checker takes the file list as input, so fixture tests need no Git.                                                                                                      | Disk existence alone: passes `docs/` links in a checkout where TypeDoc output exists.                                                  |
| Anchor rule                   | GitHub slug of each ATX heading outside fenced code: inline links reduced to their text, HTML tags removed, lower-cased, every character that is not a Unicode letter, number, space, `-` or `_` removed, then spaces turned into `-`. Repeats get `-1`, `-2` and so on. `<a id="…">` and `<a name="…">` also count. A fragment matching `L\d+(-L\d+)?` is accepted on any file. Fragments on non-Markdown targets are not checked. | A Markdown parser dependency: unnecessary for this grammar.                                                                            |
| README API links              | L20 and L690 point at local TypeDoc output that is never tracked or packaged. Replace them with plain text naming `bun run docs`. L392 links to `user-guide/evaluation.md#what-is-nested-cross-validation`, which is packaged.                                                                                                                                                                                                      | Linking `src/` TSDoc: not in the npm package.                                                                                          |
| `learningRate` catalogue (F1) | Mirror `logistic-regression.json` L141–157: `defaultKind: "conditional"`, `defaultBy` with `{solver: "sgd"} → 0.01` and `{solver: "adam"} → 0.001`, and `appliesWhen: ["solver is 'sgd'"]`. Set `lastUpdated` to the implementation date. `index.json` carries identity only and does not change.                                                                                                                                   | Fixed `0.01` with a note: contradicts `model-specifications/README.md` L21–22 ("each solver's effective default").                     |
| Version pins (item 9)         | In prose, link to `scripts/zig.version` or `scripts/emsdk.version` instead of the number. Shell blocks read the version into a variable from the repository root (`ZIG_VERSION="$(cat scripts/zig.version)"`, `EMSDK_VERSION="$(cat scripts/emsdk.version)"`) before any `cd`.                                                                                                                                                      | Keeping literals in commands: they drift on every bump.                                                                                |
| Backlog (non-quick wins)      | T8 adds the keys below with `bun run plans:records backlog-add`. Each source is a historical ref `web-ml@f7ba0b97296c1c6deb230d0a5eb969502618ec8e:<path>#<anchor>`, unique across the backlog.                                                                                                                                                                                                                                      | Adding them while planning: create-plan's write boundary covers plans and indexes. A reviewed task keeps the keys and figures checked. |

### Interfaces and behaviour

`scripts/check-markdown-links.ts` (new; no package script) exports:

```ts
export interface MarkdownLinkProblem {
	file: string; // repository-relative POSIX path of the source Markdown
	line: number; // 1-based
	target: string; // link target as written
	reason: 'missing-target' | 'ignored-target' | 'outside-repository' | 'missing-anchor';
}
export function githubSlug(heading: string): string;
export function markdownAnchors(text: string): Set<string>;
export function isCheckedMarkdown(path: string): boolean; // the scope rule above
export function checkMarkdownLinks(root: string, candidates: readonly string[]): MarkdownLinkProblem[];
export function specificationIndexGaps(root: string, candidates: readonly string[]): string[]; // unlinked spec docs
export function repositoryCandidates(root: string): string[]; // git ls-files -z --cached --others --exclude-standard
```

Link grammar:

- Inline `[text](target)` and `![alt](target)`, with an optional `"title"` or `<target>` form.
- Reference definitions `[label]: target` at line start.
- Fenced blocks (` ``` ` or `~~~`) and inline code spans are skipped.
- Targets with a URI scheme (`^[A-Za-z][A-Za-z0-9+.-]*:`) or starting `//` are skipped.
- An empty path means the source file itself.
- Paths are percent-decoded and resolved against the source file's directory.

Reasons:

- `ignored-target`: the path exists on disk but is not a candidate.
- `missing-target`: the path does not exist on disk.
- `outside-repository`: the path resolves above the root.

`specificationIndexGaps` returns every candidate `specification/**/*.md` outside `specification/plans/` and `specification/requests/` (and other than `specification/README.md`) that no link in `specification/README.md` resolves to.

## Specification changes

- [x] `specification/README.md` §Plans → "Plans and records": four links and the single-index sentence; the duplicated plan list is removed.
- [x] `specification/plans/README.md` — one status line in place of the duplicated lifecycle lists and AGENTS paragraphs.
- [x] `specification/public-api/hyperparameters.md` — no audit date; unsupported options relabelled; no migration note at L62–63.
- [x] `specification/public-api/current-limitations.md` — no recheck dates; no stale former-README sentence.
- [x] `specification/public-api/models.md` — no former-README status paragraph.
- [x] `specification/public-api/metrics.md` — `### Diagnostic scope` in place of `### Proposal corrections`.
- [x] `specification/public-api/model-specifications/models/linear-regression.json`, `polynomial-regression.json` — conditional `learningRate` defaults.
- [x] `specification/internals/model-backends.md` L29 — anchor `#polynomialregression-migration-work`.
- [x] `specification/internals/svm.md`, `specification/internals/testing/differential-testing.md` — version pins become pointers.
- [x] `specification/internals/testing/unit-tests.md` — bullet for the Markdown link checker test.
- [x] `specification/requests/README.md` — sections match the request files.
- [x] `specification/plans/BACKLOG.md` — the T8 keys.

## Implementation tasks

### T1 — Move long plan histories into sidecars

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `specification/plans/training-cost-estimation.md`, `specification/plans/multiclass-strategy-wrappers.md`, `specification/plans/naive-bayes-probability-edge-cases.md`, `specification/plans/cost-sensitive-and-subgroup-metrics.md`, `specification/plans/application-worker-inference-recipe.md`, `specification/plans/tuning-trial-training-scores.md`, `specification/plans/mlp-early-stopping-and-weight-decay.md`, `specification/plans/multinomial-logistic-regression.md`, `specification/plans/history/` — the eight sidecars.
- **Must not touch:** `specification/plans/archive/` — archived plans keep their history inline.
- **Implementation:**
  1. Run `bun run git:status` and record its output. Skip any of the eight plans that now has a `plan/<slug>` branch, or whose status is no longer `ready` or `ready-for-review`, and record why.
  2. For each remaining plan, in the order listed, run `bun run plans:records history-split specification/plans/<slug>.md`. On `OK:` keep the result. On `BLOCKED:` leave the plan byte-identical and record the message; this is an acceptable outcome.
  3. Run `bun run plans:check specification/plans/<slug>.md` for every split plan.
  4. Record per-plan outcomes and bytes moved in the implementation log.
- **Acceptance criteria:**
  - [x] Each split plan's `git diff` shows only the three history sections removed and one `**History:** [history/<slug>.md](history/<slug>.md)` line plus a blank line added after header line 8. Its Status, Verified and `Verified hash` lines are unchanged, and `bun run plans:check` passes.
  - [x] Each `specification/plans/history/<slug>.md` starts with `# History:` and links back to its plan.
  - [x] Each skipped or refused plan is byte-identical to `main`, and the log names the reason.
- **Verification:** `bun run plans:check specification/plans/<slug>.md` for each split plan; `bun run git:status`
- **Progress:** [x] Completed (2026-11-30T14:25:27Z)

### T2 — Reconcile the request index

- **Depends on:** None
- **Risk:** needs care — `--apply` moves request records.
- **Likely files:** `specification/requests/README.md`, `specification/requests/archive/`, `specification/requests/receipts/`, `specification/plans/BACKLOG.md` — the last three only through a reviewed `reconcile --apply`
- **Must not touch:** `specification/requests/.pending/` — the ignored inbox; request bodies change only through the tool.
- **Implementation:**
  1. Run `bun run plans:records reconcile` and record its output.
  2. If it prints no paths (as at `f7ba0b9`), do not run `--apply`.
  3. If it prints paths, check each one: the request's disposition owners are all archived plans, and its dispositions carry an attestation. Run `bun run plans:records reconcile --apply` only when every listed path passes. Otherwise stop and escalate with the list.
  4. Edit `specification/requests/README.md` so that each request file appears in exactly one section:
     - **Open requests:** every direct `specification/requests/<dated>.md` body with `**Status:** open`. Add `[Exact calibration bin outcome counts](2026-11-26-calibration-bin-outcome-counts.md)` and `[Pairwise association between raw feature columns](2026-11-26-pairwise-feature-association.md)`.
     - **Requests with active work:** planned bodies that are not receipts. Remove `2026-11-23-06-pre-training-dataset-diagnostics.md`.
     - **Archived request receipts:** every canonical-path legacy receipt (first line `# Request receipt for`) and every `receipts/*.md` whose JSON `location` is `archived`. Add `[Pre-training dataset diagnostics](2026-11-23-06-pre-training-dataset-diagnostics.md)` and `[Long-running fitted-model hooks](receipts/2026-11-28-long-running-fitted-model-hooks.md)`.
  5. Do not change the prose at L1–11.
- **Acceptance criteria:**
  - [x] A listing of `specification/requests/*.md` (excluding `README.md`) and `specification/requests/receipts/*.md` maps one-to-one onto README entries in the section the rules above give.
  - [x] `bun run plans:records reconcile` prints no paths after the task.
- **Verification:** `bun run plans:records reconcile`; `bun run plans:records inventory`
- **Progress:** [x] Completed (2026-11-30T14:30:08Z)

### T3 — One plan index, compact index prose and a hidden ledger

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `specification/README.md`, `specification/plans/README.md`, `.ignore`
- **Must not touch:** `AGENTS.md` — no command change. The index table rows (`specification/plans/README.md` L8–52) are tool-maintained and stay byte-identical.
- **Implementation:**
  1. In `specification/README.md`, replace everything from the ``## Plans (`plans/`)`` heading up to (not including) the blank line before `## Finding specifications for a change` (L100–139) with `## Plans and records`. It holds the sentence "Plans are listed only in the `[plan index](plans/README.md)`; do not add plan entries here." and four bullets:
     - `[Plan index](plans/README.md)`: status table and lifecycle.
     - `[Consumer requests](requests/README.md)`.
     - `[Deferred work](plans/BACKLOG.md)`.
     - `[Workflow records migration ledger](notes/workflow-records-migration.tsv)`.

     Keep each bullet's existing description, trimmed to one line.
  2. In `specification/plans/README.md`, locate blocks by content (line numbers at `65b361e` in brackets are locators only; rows added to the table shift them):
     - Keep the `<!-- dprint-ignore-end -->` line (L54) and everything above it byte-identical.
     - Delete the first block: the `## Lifecycle` heading, its six `- **<status>** — …` bullets and the three-line paragraph starting "See [Workflow & Domain Skills]" (L56–67).
     - Delete the second block: the six identical status bullets and the identical "See [Workflow & Domain Skills]…" paragraph that follow the backlog and ledger paragraph (L77–86), and the blank line before them (L76).
     - Keep the backlog and ledger paragraph, from "Use the `[backlog](BACKLOG.md)` for deferred obligations." to "…map to 19 distinct backlog items." (L69–75), byte-identical.
     - In place of the first block, between the existing blank lines that surrounded it (L55 and L68), insert the single line "Statuses run `stub` → `draft` → `ready-for-review` → `ready` → `implemented` → `archived`; see `[Workflow & Domain Skills](../../AGENTS.md#2-workflow--domain-skills)` and `[Verification Commands](../../AGENTS.md#3-verification-commands)`."
     - The file then ends with the backlog and ledger paragraph and one trailing newline.
  3. Append `specification/notes/` to `.ignore`.
- **Acceptance criteria:**
  - [x] `specification/README.md` links no file under `plans/` other than `plans/README.md` and `plans/BACKLOG.md`, and keeps the requests and ledger links.
  - [x] `specification/plans/README.md` contains no `## Lifecycle` heading, no `- **stub** —` bullet and no "for the shared skills and local plan checks" sentence; the six-status line appears once; the `<!-- dprint-ignore-end -->` marker and the whole backlog and ledger paragraph are unchanged (`git diff` shows only removed lines plus the one added status line). `bun run plans:check` still parses the index (run it on any active plan).
  - [x] `.ignore` lists `specification/notes/`, and the four ledger citations are unchanged.
- **Verification:** `bun run plans:check specification/plans/spec-context-quick-wins.md`; `bun test scripts/check-markdown-links.test.ts` (after T7)
- **Progress:** [x] Completed (2026-11-30T14:34:34Z)

### T4 — Remove provenance and stale roadmap text from the public specs

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `specification/public-api/hyperparameters.md`, `specification/public-api/current-limitations.md`, `specification/public-api/models.md`, `specification/public-api/metrics.md`
- **Must not touch:** `specification/internals/roadmap.md` — the move is deferred. In `current-limitations.md`, L12–23 (§Classification fixes in recommended order) stay unchanged: `naive-bayes-probability-edge-cases` owns them.
- **Implementation:**
  1. `hyperparameters.md`:
     - L10–11: delete ", audited on 11 October 2026" so the sentence ends "This describes the current public worker path."
     - L21–22: replace "Future options below are suggestions, not accepted properties or implementation promises." with "Each estimator's **Unsupported options** list names notable options it rejects; listing one is not an implementation commitment."
     - Replace all 16 `**Unsupported / possible future options:**` with `**Unsupported options:**`.
     - Delete the two sentences "Migration: new fits of a mixed or locale-sensitive string axis (such as `['B', 'a']`) use this order instead of the browser's locale collation." and "Re-check priors written for the old order when refitting." (L62–63). The preceding sentence ("Malformed, sparse, … before PCA runs.") stays and ends its paragraph.
     - Keep L44–45.
  2. `current-limitations.md`:
     - Replace L8–10 with "Model support here refers to the exported library and its production worker path."
     - In the L72–78 bullet, delete the sentences from "Some former README evaluation proposals were stale" to the end of the bullet.
  3. `models.md`: delete the paragraph at L58–64. Roadmap L30–34 already records threshold tuning as implemented.
  4. `metrics.md`: rename L313 `### Proposal corrections` to `### Diagnostic scope` and keep L315.
- **Acceptance criteria:**
  - [x] `git grep -n -e 'audited on' -e 'rechecked on' -e 'possible future options' -e 'Proposal corrections' -e 'Migration: new fits' -e 'former README also listed' -e 'proposals were stale' -- specification/public-api` prints nothing.
  - [x] `hyperparameters.md` contains exactly 16 `**Unsupported options:**` labels, and every option table row is unchanged.
  - [x] `bun run validate:model-specifications` passes.
- **Verification:** `bun run validate:model-specifications`; `bun test scripts/validate-model-specifications.test.ts`
- **Progress:** [x] Completed (2026-11-30T14:38:43Z)

### T5 — Correct the catalogue `learningRate` defaults

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `specification/public-api/model-specifications/models/linear-regression.json`, `specification/public-api/model-specifications/models/polynomial-regression.json`, `scripts/validate-model-specifications.test.ts`
- **Must not touch:** `src/` — the code is the source of truth here; `specification/public-api/model-specifications/index.json` — identity only.
- **Implementation:**
  1. In both JSON files, replace the `learningRate` object with this, keeping its position:
     - `"valueSchema": {"type": "number"}`, `"required": false`, `"defaultKind": "conditional"`.
     - `"description": "Step size configurable when solver is 'sgd' (default 0.01). When solver is 'adam', the step size is fixed at 0.001 (an explicit 0.001 is accepted and any other value is rejected); 'ols' ignores this option."`
     - `"defaultBy"`: `[{"when": {"solver": "sgd"}, "value": 0.01}, {"when": {"solver": "adam"}, "value": 0.001}]`.
     - `"appliesWhen": ["solver is 'sgd'"]`.
  2. Set each file's `lastUpdated` to the implementation date (UTC, `YYYY-MM-DD`).
  3. Add a test to `scripts/validate-model-specifications.test.ts` that reads both real catalogue files. It asserts that the two `learningRate` entries are deep-equal and have the `defaultBy` above, and that `new LinearRegression({ solver: 'sgd' }).learningRate === 0.01` and `new LinearRegression({ solver: 'adam' }).learningRate === 0.001` (import from `../src/models/linear/linear-regression`).
- **Acceptance criteria:**
  - [x] Both catalogue entries are conditional with the two rules, and `bun run validate:model-specifications` passes.
  - [x] The new test fails if either JSON entry reverts to a fixed `0.01`, or if the code default for Adam changes.
- **Verification:** `bun run validate:model-specifications`; `bun test scripts/validate-model-specifications.test.ts`
- **Progress:** [x] Completed (2026-11-30T14:43:18Z)

### T6 — Reduce TESTING.md to macOS differences and point pins at version files

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `TESTING.md`, `CONTRIBUTING.md`, `specification/internals/svm.md`, `specification/internals/testing/differential-testing.md`
- **Must not touch:** `scripts/zig.version`, `scripts/emsdk.version` — the pins themselves do not change.
- **Implementation:**
  1. `TESTING.md` §Set up macOS (L29–167):
     - Keep the intro and the tools table. Its Zig and Emscripten version cells become "Exactly the version in ``[`scripts/zig.version`](scripts/zig.version)``" and likewise for emsdk.
     - Replace steps 1–6 with one `### Toolchain, repository and build` subsection. It sends the reader to `[CONTRIBUTING.md § Local development setup](CONTRIBUTING.md#local-development-setup)` through "Build the library", then lists only the macOS differences:
       - `xcode-select --install`, then `brew install git xz` (Homebrew from brew.sh).
       - Pick the Zig archive with `zig-$(uname -m | sed 's/arm64/aarch64/')-macos-${ZIG_VERSION}.tar.xz`, with `ZIG_VERSION` set from `scripts/zig.version` as in the CONTRIBUTING.md Zig block.
       - If Homebrew's `zig` is exactly the pinned version, keep it and run `brew pin zig`.
       - Homebrew's `emscripten` is a different `emcc`; source `$HOME/emsdk/emsdk_env.sh`.
       - The per-worktree `.cache/emscripten` makes the first LIBSVM build slower.
       - Run `bun install --frozen-lockfile` after every pull.
     - Keep steps 7–9 (Python, Chromium, every new terminal) as `### Python 3.12 and scikit-learn 1.9.1`, `### Chromium` and `### In every new terminal`.
     - Replace every step-number reference with a link to the new heading. At `65b361e` they are: L20 ("setup steps 1–6", "step 7", "step 8"), L31 ("steps 1–6"), L149 ("after step 5") and L155 ("in step 5"), both inside the kept Chromium subsection, L173 ("steps 1–8"), L308 ("Repeat step 9") and L309 ("run step 8"). Steps 1–6 and step 5 map to `#toolchain-repository-and-build`, step 7 to `#python-312-and-scikit-learn-191`, step 8 to `#chromium`, step 9 to `#in-every-new-terminal`, and "steps 1–8" becomes "the toolchain, Python and Chromium setup above". After the edit, `grep -n -i -E '(^|[^a-z])steps? [0-9]' TESTING.md` prints nothing.
     - §Troubleshooting L304: replace the bullet with "- **The Zig build says it expected a different version:** compare `zig version` with ``[`scripts/zig.version`](scripts/zig.version)``, and make sure that version's directory comes first on your `PATH`."
  2. `CONTRIBUTING.md`:
     - In §Install the pinned Zig compiler, §Install and activate the pinned Emscripten SDK and the two Zig bullets of §Troubleshooting toolchain builds (L136–184, L265–266 at `65b361e`; find them by heading, since `community-health-adoption` may add a CONTRIBUTING.md section), replace every literal `0.17.0` or `3.1.64` with a pointer to the version file in prose, or with `${ZIG_VERSION}` or `${EMSDK_VERSION}` in shell. Each shell block sets the variable from the repository root before any `cd`. The archive table uses `<version>` placeholders.
     - A line that the reader adds to a shell startup file must hold the expanded version, not the variable. In prose (L161) write the path as `$HOME/.local/opt/zig-<version>` with `<version>` from `scripts/zig.version`; in a shell block, append it with double quotes so the version expands (`echo "export PATH=\"\$HOME/.local/opt/zig-${ZIG_VERSION}:\$PATH\"" >> ~/.zshrc`).
     - Replace the sentence "The `format` package script is write-only; there is no separate `format:check` or `lint` package script." (L260, §Run tests) with "`bun run format` writes and `bun run format:check` only checks; there is no `lint` package script." Keep the rest of that paragraph.
  3. `svm.md` L39 and `differential-testing.md` L192: drop the literal versions and keep the version-file links.
  4. Edit boundary in `TESTING.md`: outside §Set up macOS, change only (a) the step-number references at L20 (§Test overview), L173 (§Run the tests › Prepare), L308 and L309 (§Troubleshooting), and (b) the Zig troubleshooting bullet at L304. Leave every other line of §Run the tests unchanged, because `evaluation-runner-progress` edits its "These runners print nothing until they finish." paragraph (L259).
- **Acceptance criteria:**
  - [x] `git grep -n -e '0\.17\.0' -e '3\.1\.64' -- '*.md' ':!specification/plans/'` prints nothing.
  - [x] Every shell block that used a literal version still runs from the repository root as written, and its variable is set before use.
  - [x] `TESTING.md` has no Zig or emsdk install command block of its own, contains no numbered step reference, and its new heading links resolve (checked by T7).
  - [x] `git diff` of `TESTING.md` outside §Set up macOS touches only L20, L173, L304, L308 and L309 (by content).
  - [x] `CONTRIBUTING.md` no longer denies `format:check`.
- **Verification:** `bun test scripts/check-markdown-links.test.ts` (after T7); manual read of each changed shell block
- **Progress:** [x] Completed (2026-11-30T14:52:07Z)

### T7 — Markdown link, anchor and specification-index checks

- **Depends on:** T2, T3, T4, T6
- **Risk:** needs care — a new repository-wide test.
- **Likely files:** `scripts/check-markdown-links.ts`, `scripts/check-markdown-links.test.ts`, `README.md`, `specification/internals/model-backends.md`, `specification/internals/testing/unit-tests.md`, `CONTRIBUTING.md`, `TESTING.md`, `user-guide/`, `specification/README.md`, `specification/public-api/`, `specification/internals/` — link-only fixes for anything else the checker finds.
- **Must not touch:** `specification/plans/archive/`, `specification/requests/archive/`, `package.json`, `AGENTS.md` — no new command; `src/`
- **Implementation:**
  1. Implement the exports in _Interfaces and behaviour_ as pure functions with `node:fs` and `node:path`. `repositoryCandidates` is the only place that runs Git (`Bun.spawnSync(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], { cwd: root })`). It throws with Git's stderr on a non-zero exit.
  2. Write `scripts/check-markdown-links.test.ts`:
     - **Repository tests:** `checkMarkdownLinks(repoRoot, repositoryCandidates(repoRoot))` deep-equals `[]`, and `specificationIndexGaps` deep-equals `[]`. On failure, print each problem as `file:line target (reason)`.
     - **Fixture tests** (mkdtemp, explicit candidate lists, cleaned up in `afterEach`):
       - A missing file, an ignored target (exists on disk but not a candidate), and a path escaping the root.
       - A bad anchor; a duplicate heading's `-1` anchor; `<a id>`; `#L12-L20` on a `.ts` file.
       - Links inside fenced and inline code ignored; `https:` and `mailto:` ignored; a reference definition; a same-file anchor.
       - Slugs: `2. Workflow & Domain Skills` → `2-workflow--domain-skills`, `PolynomialRegression migration work` → `polynomialregression-migration-work`, a heading with backticks and a link.
       - `isCheckedMarkdown`: active-plan bodies and request bodies are excluded, while `plans/README.md`, `plans/BACKLOG.md`, `requests/README.md` and a receipt are included.
       - `specificationIndexGaps`: an unlinked `specification/internals/x.md` is reported.
  3. Fix the known problems:
     - `README.md` L19–20, the two-line sentence "See `[supported models](#supported-models)`, `[limitations](#important-limitations)`, and the `[API reference](docs/index.html)`.", becomes "See `[supported models](#supported-models)` and `[limitations](#important-limitations)`. Run `bun run docs` in a repository checkout to generate the TSDoc API reference in `docs/`."
     - `README.md` L392, the link `[nested-CV result details](docs/interfaces/NestedCrossValidationResult.html)`: change only its target to `user-guide/evaluation.md#what-is-nested-cross-validation` (heading "What is Nested Cross-Validation?", `user-guide/evaluation.md` L229).
     - `README.md` L690, the `- [API reference](docs/index.html)` bullet under `## Documentation`, becomes "API reference: `bun run docs` in a repository checkout (generated into `docs/`, not tracked or packaged)".
     - `model-backends.md` L29: the link target `#polynomial-regression-migration-work` becomes `#polynomialregression-migration-work`.
     - Line numbers here are locators at `65b361e`; `community-health-adoption` may add README lines near L685, so find each edit by the quoted text.
     - Any further problem in the checked files: fix the link only. If the right target is unclear, escalate.
  4. Add a `unit-tests.md` bullet after L249–252: "`[Markdown links](../../../scripts/check-markdown-links.test.ts)`: relative links, anchors and `specification/README.md` coverage across root, user-guide and specification Markdown, with fixtures for each failure reason and the slug rule."
- **Acceptance criteria:**
  - [x] `bun test scripts/check-markdown-links.test.ts` passes on the branch.
  - [x] Each fixture failure case reports the documented reason.
  - [x] Reintroducing `docs/index.html` in `README.md`, or the old `model-backends.md` anchor, makes the repository test fail.
  - [x] No `package.json` script or `AGENTS.md` change.
- **Verification:** `bun test scripts/check-markdown-links.test.ts`; `bun test`
- **Progress:** [x] Completed (2026-11-30T16:27:35Z)

### T8 — Record the non-quick-win audit items in the backlog

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `specification/plans/BACKLOG.md`
- **Must not touch:** None — `backlog-add` merges and leaves existing rows unchanged.
- **Implementation:** Run one `bun run plans:records backlog-add --key <key> --summary '<summary>' --source '<source>'` per row below. `<sha>` is `f7ba0b97296c1c6deb230d0a5eb969502618ec8e`; pass sources exactly as listed. Pass each summary as one single-quoted shell word, writing each embedded single quote as `'\''` (five summaries contain them, for example `agent-workflow's` and `'Phase 2'`). Do not use double quotes: interactive zsh and bash apply history expansion to `!` (the `model-catalogue-default-accuracy` summary contains `!includeBias`). Pass the text exactly as in the table, without the Markdown backticks. Each command must print `BACKLOG: <key>`. On a different-summary or source-ownership error, stop and escalate.

| Key                                  | Summary                                                                                                                                                                                                                                                                                                                                                                                                              | Source                                                                                                   |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `plan-decision-section-reads`        | Make plan technical decisions addressable by section: turn bold §n paragraphs into ### headings and have plans:task or implement print only the sections a task cites. multiclass-strategy-wrappers holds §1–§10 in 161 KB with lines up to 4,617 bytes; one task read would fall from about 285 KB to 30–60 KB. Skill behaviour is agent-workflow's; reformatting plans is web-ml's.                                | `web-ml@<sha>:specification/plans/multiclass-strategy-wrappers.md#technical-decisions`                   |
| `readme-walkthrough-trim`            | Cut README.md L94–679 (about 25 KB of walkthroughs duplicated in the user-guide training, tuning, evaluation and logistic-regression pages) to one training example plus links, saving 18–20 KB, and resolve the README contradictions on headers, throws and multi-label (L84 and L92 against L635–637; L580 against L387). Keep features, install, runtime and limitations because README is the npm landing page. | `web-ml@<sha>:README.md#L94-L679`                                                                        |
| `generated-hyperparameter-tables`    | Generate the hyperparameters.md option tables (type, default, description) from model-specifications/models/*.json between markers, with a freshness check in validate:model-specifications; keep Range, equations and interactions as prose. Saves 15–18 KB (35–40% of the 63 KB file) and would catch catalogue default drift such as the LinearRegression Adam learningRate. Range is not in the JSON yet.        | `web-ml@<sha>:specification/public-api/hyperparameters.md#L130-L520`                                     |
| `metric-formula-single-source`       | Make TSDoc the single source for the metric formulas in metrics.md L332–583 and link to it, saving 9–10 KB; build metric-docs.test.ts's equation list from the exports instead of a hand list. Keep definitions for planned metrics in the spec until the code exists.                                                                                                                                               | `web-ml@<sha>:specification/public-api/metrics.md#L332-L583`                                             |
| `unit-test-inventory-gate`           | Generate the per-file table in internals/testing/unit-tests.md (41.9 KB, dated 21 November; about 49 of 104 test files unlinked), or add a test that every src/**/*.test.ts is referenced or allowlisted. Keep the coverage-gaps judgement as prose. Saves 20–30 KB and stops staleness.                                                                                                                             | `web-ml@<sha>:specification/internals/testing/unit-tests.md#L1`                                          |
| `guide-example-compilation-coverage` | Make scripts/public-guide-examples.ts compile every ts fence in user-guide with an opt-out instead of an allow-list of 50 headings. user-guide/getting-started.md L28 and training.md L83 import 'web-ml/training', which package.json L8–29 does not export, so broken examples go uncaught.                                                                                                                        | `web-ml@<sha>:scripts/public-guide-examples.ts#L19`                                                      |
| `agents-rule-gates`                  | Gate the AGENTS.md §6 rules: a lint step or Bun scan for any, @ts-ignore and node: imports in src/ (eslint-plugin-tsdoc is installed but unconfigured), TypeDoc validation.notDocumented with treatWarningsAsErrors, types: [] in tsconfig.json, and typechecking tsconfig.test.json and tsconfig.scripts.json, which no script uses today. Enabling these may surface existing errors.                              | `web-ml@<sha>:tsconfig.json#L1`                                                                          |
| `catalogue-option-type-parity`       | Add a checker test that every model JSON option name is a property of its TypeScript options interface and every metric accessor exists on its class, retiring the manual-audit caveat in validate-model-specifications.ts L475 and model-specifications/README.md L64–74. Defaults are runtime expressions and stay unchecked.                                                                                      | `web-ml@<sha>:scripts/validate-model-specifications.ts#L475`                                             |
| `package-contract-derived-entries`   | Derive the worker, orchestrator and WASM entries in verify-public-package.ts from MODEL_WASM_MODULES instead of the hand-listed requiredDeclarations (L49–236) and internalDeclarations (L244–294) substring checks.                                                                                                                                                                                                 | `web-ml@<sha>:scripts/verify-public-package.ts#L49-L294`                                                 |
| `limitations-single-source`          | Make current-limitations.md the single source for limitations: cut README L563–618 and the repeated hyperparameters.md passages (MLP unsupported list, the Naive Bayes defect, threshold tuning) to links, saving 4–5 KB.                                                                                                                                                                                            | `web-ml@<sha>:README.md#L563-L618`                                                                       |
| `model-catalogue-default-accuracy`   | Correct the remaining catalogue accuracy findings: the PolynomialRegression fitIntercept default is recorded as fixed true in polynomial-regression.json L166–173 and hyperparameters.md L174, but the code uses !includeBias (polynomial-regression.ts L94); the SVC and SVR degree, DecisionTreeClassifier log_loss and pca.json fixed-default descriptions are wrong or borrowed.                                 | `web-ml@<sha>:specification/public-api/model-specifications/models/polynomial-regression.json#L166-L173` |
| `public-scope-summary-gaps`          | Add datetime feature expansion to the public scope summaries and document the exported initializeSvmWasm, which no README, user-guide or public-api page mentions.                                                                                                                                                                                                                                                   | `web-ml@<sha>:index.ts#initializeSvmWasm`                                                                |
| `internals-stale-statements`         | Refresh stale internals statements: dataset-provider.md L36 'Phase 2', worker-training.md L508 lock and L430 file location, and ARCHITECTURE.md L120–129.                                                                                                                                                                                                                                                            | `web-ml@<sha>:specification/internals/dataset-provider.md#L36`                                           |
| `estimator-option-proposals-roadmap` | Move the 16 per-estimator Unsupported options lists from hyperparameters.md to one roadmap location (internals/roadmap.md) once multinomial-logistic-regression, naive-bayes-probability-edge-cases and mlp-early-stopping-and-weight-decay, whose approved edits change those lists, are archived. About 5 KB.                                                                                                      | `web-ml@<sha>:specification/public-api/hyperparameters.md#L21`                                           |
| `plan-index-description-cap`         | Cap plan index description cells (up to 999 bytes today) at about 250 bytes, saving about 10 KB from every index read; the index format belongs to the agent-workflow template and adoption.                                                                                                                                                                                                                         | `web-ml@<sha>:specification/plans/README.md#L8-L52`                                                      |
| `agent-instruction-file-dedup`       | Agent instruction files: drop the CLAUDE.md symlink once every Claude Code surface is v2.1.281 or later and the agent-workflow skill lines, consumer-adoption.md L16 and the web-ml template are updated; align GEMINI.md's @./AGENTS.md import with the documented symlink; consider moving the plan-and-request-only parts of AGENTS.md (about 4 KB, 35% of its 11.5 KB) on demand. Mostly agent-workflow-owned.   | `web-ml@<sha>:GEMINI.md#L1`                                                                              |

- **Acceptance criteria:**
  - [x] `bun run plans:records backlog-list` lists all 16 keys as deferred with these summaries and sources.
  - [x] Existing rows are unchanged.
- **Verification:** `bun run plans:records backlog-list`
- **Progress:** [x] Completed (2026-11-30T16:31:53Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] `bun run verify` passes with no new failures. If `node_modules` is missing in the worktree, ask the maintainer to run `bun install` there.
- [x] Type-check, lint, and build checks pass; the staged-file hook and landing gate enforce formatting.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable. N/A — no UI. The only contract change is the catalogue projection now matching runtime defaults.
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Resolved:** The maintainer answered the future-option question on 2026-11-30: relabel in place and defer the move (backlog key `estimator-option-proposals-roadmap`).
- **Non-blocking:**
  - **Splitting another plan's file.** T1 edits other `ready` plans. If one of them gets a `plan/<slug>` branch before T1 runs, T1 skips it. If one is branched after T1 lands, the sidecar arrives through the normal `git:sync`. Closing a split plan relies on agent-workflow's integrated sidecar handling in `plans:close`. Owner: T1 implementer.
  - **Plans that list themselves in §Plans.** `evaluation-runner-progress` (Specification changes L178) and `application-worker-inference-recipe` (T5, conditional) tell their implementers to list or refresh themselves in `specification/README.md` §Plans. After T3 that section says plans are listed only in the index, so a re-added entry would be harmless drift. Owner: those plans' implementers and reviewers.
  - **TESTING.md overlap.** `evaluation-runner-progress` edits the "These runners print nothing until they finish" paragraph in `TESTING.md` §Run the tests. In that section T6 changes only the step reference at L173 (§Prepare), well away from L259, so the only conflict risk is a plain text merge. Owner: whichever lands second.
  - **Links to unpublished docs.** Public specs already link to `specification/internals/`, which the npm package does not include. The checker checks repository links, not packaged ones; this plan does not change that. Owner: backlog if it matters to consumers.
  - **Links to plans and requests that later move.** After T7, `bun test` fails on any checked link whose target moves. The workflow tools already handle the routine moves: `plans:close` rewrites links to the archived plan across tracked Markdown, including `specification/plans/BACKLOG.md` `planned ([plan](<slug>.md))` cells (`verify-implementation/scripts/close_plan.py`), and both closure and `plans:records reconcile --apply` retarget links to a request body that moves to `receipts/` or `archive/`, or refuse when the citing file is itself a request record (`create-plan/scripts/reconcile_requests.py` `project_request_links`). A link that a manual move or a future tool change leaves stale makes `bun test` fail, which is the intended drift check. Owner: the session that moves the file fixes the link in the same change.
  - **Overlap with `community-health-adoption`.** That stub will add a CONTRIBUTING.md section (AI-contribution policy, DCO) and a README.md pointer near L685 to `CONTRIBUTING.md` and `CHANGELOG.md`, while T6 edits CONTRIBUTING.md and T7 edits README.md. T6 and T7 locate every edit by quoted text and heading, so whichever plan lands second rebases on the other with a plain text merge. Once T7 lands, that stub's new root `FORKS.md` and `CHANGELOG.md` become checked root Markdown, so links to governance documents in other repositories must be absolute URLs and relative links must resolve. Owner: whichever plan lands second; the `community-health-adoption` author when expanding that stub.
  - **Untracked docs during development.** The checker accepts untracked, non-ignored files, so a new linked document does not need staging before `bun test`.

## Escalations

- [x] **E1 (T1):** Worktree dependencies are missing — **Command:** `bun run check:test-environment` — **Environment evidence:** `FAIL  node-modules  node_modules not found`; `/Users/alex/.codex/worktrees/19b1/web-ml/node_modules` returned ENOENT inside the writable worktree; the check reported no filesystem denial — **Decision needed:** Can the maintainer run `bun install --frozen-lockfile` in this worktree and confirm it succeeds? Resolved 2026-11-30T14:01:51Z: bun run check:test-environment passed.
- [x] **E2 (T1):** The required recorded bun run verify failed in unchanged browser benchmark and nested cross-validation tests. T1 only moves Markdown history, and changing the affected tests or runtime is outside approved scope. **Decision needed:** Can the maintainer reproduce bun run verify outside the sandbox and resolve or explicitly reconcile the unrelated failures before T1 resumes? **Evidence:** Typechecking and build passed. Full suite: 1331 passed, 3 failed, 6 skipped. Focused browser benchmark: 5 passed, 2 failed with Bun.serve listen EADDRINUSE on port 0. Focused cross-validation: 63 passed, 1 failed because the remap allocation fault was not injected at src/training/cross-validation.test.ts:356. Eight plans and sidecars passed scope, structure and exact history comparison. All T1 edits preserved in the worktree. Resolved 2026-11-30T14:21:08Z: maintainer authorised the test fix in 13083be. The cross-validation file passed all 64 tests. The browser benchmark file passed all 7 tests with local loopback access. T1 still requires recorded full verification.
- [x] **E3 (T7):** Both required T7 bun test runs failed at the existing PolynomialRegression Efron Diabetes benchmark. T7 only changes Markdown and the link checker, so changing the regression test or model is outside approved scope. **Decision needed:** May the implementer diagnose and fix the independent polynomial-regression suite failure in a separate prerequisite change, then resume T7? **Evidence:** Both full Bun runs: 1342 pass, 1 fail, 6 skip. The failure is src/models/linear/polynomial-regression.test.ts:96, training R2 was 0 against expected greater than 0.4. The same file passed 9/9 on the focused T6 rerun. T7 focused Markdown tests passed 8/8; the negative repository run detected exactly the three old README links and the old polynomial migration anchor. T7 edits remain preserved. Resolved 2026-11-30T16:17:56Z: the maintainer approved the prerequisite fixed in ed88855. An isolated forced native allocation failure reproduced training R² 0 and passed after the vector solve with training R² 0.4806735065 and test R² 0.5042059199. The linear test group passed 47/47 and typechecking passed.

## Review fixes

- [x] **R1** `scripts/check-markdown-links.ts` `markdownLinks` — T7's approved grammar skips fenced blocks and inline code spans and checks inline links and images. The line-by-line scanner reports broken links in multiline inline code, quoted fenced code, and escaped link text. It misses real links split across lines, images in linked badges, and destinations with nested balanced parentheses. Test: in a temporary Markdown fixture with an existing outer badge link, assert that the missing image, the missing destination containing nested parentheses, and the missing multiline link destination each report `missing-target` on the source link's opening line. Assert that the three literal examples produce no problems. Keep the current repository and fixture tests passing.
