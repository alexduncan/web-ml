# Serialised tuning stage-pool acquisition: no leaked or replaced-in-start-up worker pools

**Status:** archived | **Updated:** 2026-11-28T19:19:05Z
**Authors:** Claude Code (claude-opus-5-5), Codex (GPT-6) | **Created:** 2026-11-25T02:11:35Z
**Verified by:** Codex (GPT-6.2 Astra) | **Verified:** 2026-11-28T18:58:38Z | **Verification:** approved
**Verified hash:** sha256:48d097be3b6de975670e39751c815ac92cf665afb4738be9f8e2f9aa83db535b
**Implementation verified by:** Codex (GPT-6.1 Sol) | **Implementation verified:** 2026-11-28T19:19:05Z

## Goal

**Current behaviour:** In `executeTuningRun` (`src/training/training-engine.ts`), `acquireStagePool` checks for a matching pool and awaits `releaseRung()` before constructing a replacement. At the start of Random Search or a Hyperband rung, several `mapConcurrent` lanes in `src/training/Tuner.ts` can pass that check before any pool is installed. Even an empty release yields. The lanes then create separate pools, overwrite the stage state and `run.pool`, and leave all but the last pool outside the normal cleanup path.

**Target behaviour:** One holder processes acquisitions and releases in call order. Acquiring includes startup. Concurrent same-key trials share one started pool. Replacement and release wait for startup to settle before terminating the held pool. Startup failure reaches the same-key acquisitions already waiting when the failure is handled, even if operations for other keys intervene. Every pool leaves the holder on replacement, startup failure or release. The existing search cleanup releases the final pool on success, failure or cancellation.

**Why:** A leaked pool holds compute workers and memory past the end of an origin-locked training run.

## Scope

**In scope**

- An internal generic stage-pool holder, fake-pool interleaving tests, and a real-worker regression test through the training client.
- The holder integration in `executeTuningRun` and the stage-pool lifecycle in `specification/internals/worker-training.md`.

**Out of scope**

- Pool user leases, interrupting queued acquisitions with an abort signal, changes to `WorkerPool` or `Tuner.ts`, public API changes, and duration definitions.

**Constraints and invariants**

- The key is `resource`, `profile`, `backendIdentity` and `shared`, compared with `===`. Pool size only affects construction.
- Preserve the closure names, parameter lists, defaults, call sites, and wiring of worker events and run cancellation. Preserve trial scheduling, scoring, result shapes and timing boundaries.
- One estimator algorithm per tuning request and one resource per rung keep concurrent candidates on the same key. Rungs settle before release, PCA-pipeline trials run one at a time, and refit follows settled candidates. Callers must finish using the held pool before requesting replacement or release.
- The browser-only worker path, native-memory boundary, and strict TypeScript rules still apply. Keep the holder internal.

## Required reading

- `specification/ARCHITECTURE.md` §Orchestrator runtime and §Compute workers and worker profiles.
- `specification/internals/worker-training.md` §Orchestrator runtime and scheduling and §Tuning and nested cross-validation.
- `src/training/training-engine.ts` `executeTuningRun`, `WorkerPool.beginRun`, `WorkerPool.initialize` and `WorkerPool.terminate`; the pump's `run.pool` cleanup.
- `src/training/Tuner.ts` `TuningExecutionContext`, the Random Search and Hyperband loops, refit, `mapConcurrent` and `isFatal`.
- `src/training/tabular-tuning.test.ts` `rawSource`, `directRequest` and the winner snapshot test; `test/tabular-fixtures.ts` `recordComputeDispatch`.

## Codebase context

- **Relevant specifications:** `specification/internals/worker-training.md` describes candidate concurrency under the origin training lock. The sibling timing plan owns duration semantics.
- **Relevant implementation:** At the refreshed base, the engine's stage closures are at `training-engine.ts` L1230–1293, including `pool.beginRun` at L1283. `WorkerPool.initialize` (L5521–5539) already cleans up started slots on startup failure. `Tuner.ts` L619–656 and L1651–1680 cover rung separation and lane startup. The engines' tuning and refit callbacks retain their pool acquisition, shard and timing logic.
- **Tests and commands:** `tabular-tuning.test.ts` L151–168 builds a direct holdout request; L351–409 uses it in a passing cache-related test. The real-worker harness forwards compute worker requests to native workers. The new lifecycle recorder is separate from `recordComputeDispatch`, whose current callers assert its exact log shape. Use the registered focused tests and verification record.
- **Web guidance:** None. This change has no UI.
- **Visual reference:** None.
- **Domain skills:** None. This change leaves numerical kernels, native source, WASM wrappers and build scripts alone.
- **Assumptions requiring verification:** T2 must reproduce the leak against the unchanged engine using the current fixture before applying the fix.

## Technical decisions

| Decision        | Chosen approach and rationale                                                                                                                                                                                                                      | Rejected alternative / trade-off                                                                                                    |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Ownership       | One FIFO promise chain per tuning run. Each acquisition includes startup, and a failed operation leaves the chain available for the next operation.                                                                                                | Rechecking after an empty release addresses the initial race alone.                                                                 |
| Failed startup  | Track acquisitions still waiting for their turn. On failed creation or startup, mark each pending equal-key acquisition with the original error. Those calls reject on their turns. Other keys and new calls remain eligible.                      | A single cached failure cleared on success loses the error if a different key succeeds ahead of an already waiting matching caller. |
| Cleanup         | The holder issues one termination call per created pool and invokes its cleanup callback afterwards. The real WorkerPool retains its own idempotent startup failure cleanup. The callback clears `run.pool` only if it still identifies that pool. | Changing WorkerPool globally would affect ordinary training.                                                                        |
| Caller contract | Settled trial groups, rung sequencing, and single-lane PCA searches let the holder replace or release the pool without tracking leases.                                                                                                            | Adding leases would change trial and refit call sites.                                                                              |
| Timing          | Keep the trial clock before pool acquisition.                                                                                                                                                                                                      | Duration definitions belong to the duration and combined dataset order plan.                                                        |

### Interfaces and behaviour

`src/training/stage-pool.ts` (new; every export `@internal`, with TSDoc stating the rules below):

```ts
import type { WorkerProfile } from './worker-protocol';

/** @internal Identity of a tuning stage pool. Pool size is deliberately not part of it. */
export interface StagePoolKey {
	readonly resource: number | undefined;
	readonly profile: WorkerProfile;
	readonly backendIdentity: string;
	readonly shared: boolean;
}

/** @internal The part of a worker pool that the holder drives. */
export interface StagePoolLifecycle {
	initialize(): Promise<void>;
	terminate(): void;
}

/** @internal Serialised owner of at most one tuning stage pool. */
export interface StagePoolHolder<P extends StagePoolLifecycle> {
	acquire(key: StagePoolKey, size: number): Promise<P>;
	release(resource?: number): Promise<void>;
}

/** @internal */
export function createStagePoolHolder<P extends StagePoolLifecycle>(
	create: (key: StagePoolKey, size: number) => P,
	afterTerminate?: (pool: P) => void
): StagePoolHolder<P>;
```

Rules:

1. Queue `acquire` and `release` synchronously in call order. Start each after its predecessor settles, regardless of rejection.
2. On its turn, remove an acquisition from the pending set. If it carries a recorded startup failure, reject with that exact value. Otherwise reuse a held equal-key pool, or clear and terminate a differently keyed one before creating the replacement. Key equality uses the four `===` comparisons.
3. If the factory returns a pool, hold it and await `initialize()` before resolving. On a factory or startup throw or rejected startup promise, mark the acquisitions still pending with the same key, clear the held state, and terminate the failed pool if it exists. Each marked caller rejects with the original error even when a different key succeeds or fails before that caller's turn. Calls queued after the failure is handled may retry. A failure marker must also distinguish a rejection with `undefined` from an unmarked acquisition.
4. On its turn, `release(resource?)` leaves a held pool alone if a supplied resource differs. Otherwise clear and terminate the held pool, if any. Call `afterTerminate` once per holder termination, after `terminate`. The factory and cleanup callback are internal and the real cleanup callback and `WorkerPool.terminate()` are expected to return normally.
5. The holder never has two live pools at once or issues a termination while startup is pending. An acquisition resolves with the pool it started or reused. Releasing or replacing the pool while a previous caller is actively using it violates the caller contract.

In `executeTuningRun`, replace only the stage state and the `releaseRung` and `acquireStagePool` definitions, and add the import. The holder's factory constructs `new WorkerPool(size, key.shared, key.profile, key.backendIdentity)`, calls `pool.beginRun((event) => run.stream.push(event), run.signal)`, then assigns `run.pool = pool` and returns the pool. The cleanup callback clears `run.pool` if it matches the terminated pool. Keep `resource?, requestedProfile = profile, requestedBackendIdentity = backendIdentity, requestedSize = poolSize, requestedShared = packed.shared` as the acquisition parameters and defaults. Forward those arguments to the holder as the four key fields and size. `releaseRung(resource?)` delegates to the holder.

## Specification changes

- [x] `specification/internals/worker-training.md` §Orchestrator runtime and scheduling — document one stage pool at a time, matching by resource, profile, backend identity and memory mode, serial acquisition and release through startup, same-key startup error fan-out for waiting trials, and cleanup on replacement, startup failure, rung completion and search exit. Status unchanged.

## Implementation tasks

### T1 — Serialised stage-pool holder with deterministic interleaving tests

- **Depends on:** None
- **Risk:** needs care — acquisition, cleanup and failure ordering.
- **Likely files:** `src/training/stage-pool.ts`, `src/training/stage-pool.test.ts`
- **Must not touch:** `src/training/training-engine.ts`, `src/training/index.ts`
- **Implementation:** Implement the internal interfaces and behaviour above. Give the factory TSDoc that describes the caller contract, parameters, result and failure paths. Use fake pools with deferred startup, observed construction and termination, and explicit microtask coordination.
- **Acceptance criteria:**
  - [x] Four same-key calls made together and a later same-key call reuse one pool. The pending calls settle after startup, and release terminates the pool once.
  - [x] With A, B and A acquisitions queued, construction and settlement follow that order. No earlier pool is terminated before its startup and acquisition settle.
  - [x] Changing only resource, profile, backend identity or shared mode replaces a pool. Changing only the size reuses it.
  - [x] With a failed A startup, equal-key waiters receive the exact error even when a B acquisition queued ahead of them succeeds or fails. New A calls can retry. A rejected startup with `undefined` is also propagated.
  - [x] Synchronous factory and initialisation throws reject the acquisition, clean up any created pool, and leave later eligible calls runnable.
  - [x] Empty and resource-mismatched release are no-ops. A matching or unqualified release waits for startup, terminates exactly once through the holder and calls the cleanup callback afterwards.
- **Verification:** `bun test src/training/stage-pool.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-28T19:05:15Z)

### T2 — Wire the holder into tuning runs with a real-worker regression test

- **Depends on:** T1
- **Risk:** needs care — shared runtime and adjacent sibling plans.
- **Likely files:** `src/training/training-engine.ts`, `src/training/tabular-tuning.test.ts`, `test/tabular-fixtures.ts`
- **Must not touch:** `src/training/Tuner.ts`, `src/training/types.ts`, `specification/public-api/timing.md`
- **Implementation:** Add a separate `recordComputeWorkerLifecycle` helper using the Worker wrapper pattern in `recordComputeDispatch`. Count construction and first termination for each `training-worker-` URL and track peak live workers. Restore the constructor in `finally`. In the regression use `directRequest(rawSource(trainRows, columns, trainTargets), rawSource(benignHold, columns, holdTargets), overrides)` with no cache key or threshold tuning. Set categorical learning rates `[0.01, 0.02, 0.05, 0.1]`, Random Search with four trials, `randomState: 3` and `maxWorkers: 4`. Await the result through `createTrainingClient().train(...)`. With 12 training rows, each individual stage pool has one worker and the run can evaluate four candidates concurrently. Run this regression before changing the engine, record the observed counts, then implement the engine wiring under Interfaces and behaviour.
- **Acceptance criteria:**
  - [x] The new regression observes a leak before the fix. Record constructed, terminated and peak live counts. After the fix the run returns four trials, constructed is at least one, terminated equals constructed and peak live is one.
  - [x] The engine diff is limited to the import and stage-pool definitions. Acquisition defaults, callbacks, trial timing, sharding, worker event forwarding and the abort signal are preserved.
  - [x] The existing tuning tests and the exact `recordComputeDispatch` log checks pass.
- **Verification:** `bun test src/training/tabular-tuning.test.ts`, `bun test src/training/stage-pool.test.ts src/training/Tuner.test.ts src/training/TuningClient.test.ts src/training/training-engine.test.ts`, `bun run typecheck`. Build required WASM artifacts with `bun run build:zig-wasm` and `bun run build:svm-wasm` when absent.
- **Progress:** [x] Completed (2026-11-28T19:09:54Z)

### T3 — Specification and full verification

- **Depends on:** T2
- **Risk:** routine
- **Likely files:** `specification/internals/worker-training.md`
- **Must not touch:** `specification/public-api/timing.md`, `user-guide/`
- **Implementation:** Add the stage-pool lifecycle after the candidate concurrency paragraph in §Orchestrator runtime and scheduling. Tick the specification item. Keep the trial-duration text as it stands.
- **Acceptance criteria:**
  - [x] The lifecycle paragraph covers the specification item and the timing text is unchanged.
  - [x] The registered verification passes, including public declaration and package checks and the full Bun suite. The staged hook and landing gate confirm formatting on changed paths.
- **Verification:** `bun run verify`
- **Progress:** [x] Completed (2026-11-28T19:13:21Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] Relevant verification commands from `AGENTS.md` pass with no new failures.
- [x] Type-check, lint, formatting, and build checks pass.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable.
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** [Duration definitions and combined dataset order](../duration-definitions-and-combined-dataset-order.md) owns the trial timing text. [Multiclass strategy wrappers](../multiclass-strategy-wrappers.md), [training cost estimation](../training-cost-estimation.md), [tuning trial training scores](../tuning-trial-training-scores.md) and [observable training queue](../queued-training-runs.md) use or edit neighbouring engine code. Preserve the closure interface, worker counts, trial timing comment, callback calls and pump so these plans can build on the change. A future scheduler that overlaps users of different keys needs a separate ownership design. Cancellation while startup is pending keeps the current startup wait.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC)           | Task      | Agent (model)         | Outcome / commands / evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| -------------------- | --------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| —                    | —         | —                     | Not started                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 2026-11-28T19:05:15Z | T1        | Codex (GPT-6.1 Terra) | Observed bun run verify exit 0 at 2026-11-28T19:05:11Z (test counts unavailable). Focused stage-pool tests: 7 pass, 0 fail; typecheck passed. Recorded verification with host-authorized local loopback: 1258 pass, 6 skip, 0 fail; build and package checks passed. Added stage-pool.ts and stage-pool.test.ts.                                                                                                                                                                                                               |
| 2026-11-28T19:09:54Z | T2        | Codex (GPT-6.1 Terra) | Observed bun run verify exit 0 at 2026-11-28T19:09:48Z (test counts unavailable). Red before engine change: 35 pass, 1 expected failure; 4 constructed, 1 terminated, peak live 4. Green: 36 pass, 0 fail; 1 constructed, 1 terminated, peak live 1. Related focused tests: 122 pass, 1 skip, 0 fail; typecheck passed. Recorded full verification with host-authorized loopback: 1259 pass, 6 skip, 0 fail; build and package checks passed. Changed training-engine.ts, tabular-tuning.test.ts and test/tabular-fixtures.ts. |
| 2026-11-28T19:13:21Z | T3        | Codex (GPT-6.1 Terra) | Observed bun run verify exit 0 at 2026-11-28T19:13:15Z (test counts unavailable). Documented lifecycle in worker-training.md; trial timing text unchanged. Recorded full verification with host-authorized loopback: 1259 pass, 6 skip, 0 fail; typecheck, build, catalogue and package checks passed. Changed specification/internals/worker-training.md and plan specification item.                                                                                                                                         |
| 2026-11-28T19:13:52Z | Implement | Codex (GPT-6.1 Terra) | Marked implemented                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |

| 2026-11-28T19:18:07Z | Review | Codex (GPT-6.1 Sol) | Fresh independent audit of d0a31a2..ca141a8, with read-only scout evidence: all T1–T3 criteria and DoD items confirmed. FIFO startup, exact-error fan-out, replacement/release cleanup, engine defaults/events/cancellation and settled scheduler users match the approved contract. Focused tests: holder 7 pass; tabular 36 pass; related 122 pass, 1 skip; all 0 fail. Independently ran bun run verify: 1259 pass, 6 skip, 0 fail across 100 files, 4044539 assertions; typecheck, WASM/browser/declaration build, catalogue and package checks passed; baseline has no allowances. Environment check: 7 pass, 0 fail, one optional Python-version warning. Sandbox approval was scoped to Git writes and full verification's local-loopback access. Decision checklist: internal worker-training.md is updated; no public API/types/catalogue or guide change is required; tests and original red/green evidence establish the regression; T1 ddd4d1b, T2 7c0c212 and T3 b4e147e respect likely/must-not-touch paths. Approved prose, links, reviewer/time/hash are preserved; no amendments or linked requests. WCAG is N/A (no UI), native-memory audit is N/A (no native/wrapper/build-script changes); worker-only execution, ownership and contract compatibility are preserved. No findings or R items. |
| 2026-11-28T19:19:05Z | Review | Codex (GPT-6.1 Sol) | Closed: Independent T1-T3 requirement and diff audit found no defects; full verify passed 1259 pass, 6 skip, 0 fail, no allowances; focused suites passed 7, 36 and 122 tests (one related skip); approval, scope, links and internal lifecycle specification verified. |

## Plan review history

| Reviewed (UTC)       | Agent (model)         | Decision | Findings                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------- | --------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-28T18:58:38Z | Codex (GPT-6.2 Astra) | approved | Verified FIFO startup, original-error propagation, settled scheduler lanes and final cleanup against the engine and Tuner. Scout confirmed four trial lanes and one worker per pool in the proposed regression. T1–T3 and verification commands are bounded. Minor locator: rawSource is imported by tabular-tuning.test.ts and defined in test/tabular-fixtures.ts. No blockers. |

## Change log

| When (UTC)           | Change                    | Reason                                                                                                                                                                                 |
| -------------------- | ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-25T02:11:35Z | Initial draft             | Pre-existing defect found by plan reviewers (duration-definitions-and-combined-dataset-order Risks (2)); empty-state double-create in `acquireStagePool` confirmed by `codebase-scout` |
| 2026-11-28T18:55:35Z | Invalidated approval      | Refresh the engine wiring and fixture against main, define failure fan-out across interleaved keys, and update task verification and scope to current repository rules                 |
| 2026-11-28T18:55:35Z | Refreshed submitted draft | Preserve the current engine diagnostics, specify failure propagation for interleaved keys, align tests with the current fixture and update verification and path fields.               |
