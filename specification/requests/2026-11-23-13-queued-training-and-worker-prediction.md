# Upstream request: Queued training runs across pages, and prediction off the main thread

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports multi-tab behaviour in `samata-ml/specification/state-and-storage.md`)
**Upstream plan:** [`queued-training-runs.md`](../plans/archive/queued-training-runs.md) (§1; no opt-in flag, because runs already wait) and [`application-worker-inference-recipe.md`](../plans/application-worker-inference-recipe.md) (§2). The library-owned asynchronous prediction client in §2 was declined: `VISION.md` "Asynchronous training, synchronous inference" keeps inference synchronous, and the maintainer chose a documented application-managed worker recipe (with `initializeModelBackends` and KMeans persistence) instead.

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

`current-limitations.md` says: "Only one training run may be active per origin" (L131-132). "Prediction can block the UI. The public API provides synchronous prediction, not a prediction worker service" (L149-151). The SharedWorker path "does not provide a single shared in-memory queue across pages" (L413-415). Requested:

### 1. Queued training

- An opt-in `queue: true` (or `waitForLock`) on training, cross-validation, tuning and nested requests. A run that finds the origin's training lock held waits in a FIFO queue instead of failing.
- Queue position and state events (`queued`, `started`) on the run's event stream, so callers can show "waiting for another training run".
- Cancellation via `signal` while queued removes the run without starting it.
- Queued time stays excluded from `durationMs` (consistent with the TSDoc).

### 2. Worker-backed prediction

- An asynchronous prediction service, for example `createPredictionClient()` with `predict`, `predictProba`, `decisionFunction`, `kneighbors` and `featureContributions`. It runs on a fitted model transferred to a worker, or on a model fitted there, and returns typed arrays.
- Batched requests with `signal` support, so large prediction or explanation jobs don't block the page.
- It must not take the training lock, so prediction stays available while training runs.

## Why it is generally useful

Users routinely open several tabs, and an immediate failure is a poor default when the run could simply wait. Long synchronous prediction (KNN on large training sets, contributions over many rows, permutation importance) freezes UIs. Worker prediction is the expected pattern for browser ML libraries.

## Consumer context

samata-ml trains one model per request, and learners build several models to compare, sometimes in more than one tab. It also shows example-row explanations (neighbours, decision paths, contributions) after training. Today it must hold its own per-model locks, report a second concurrent run as blocked, and extract explanations inside its own worker to avoid blocking the page.

## Suggested acceptance

- With two pages each starting a queued run, both complete in order. The second reports `queued` and then `started`. Neither fails with a lock error.
- Aborting a queued run removes it, and the next one starts.
- Worker predictions equal synchronous predictions bit for bit on fixtures. The main thread stays responsive during a long prediction (for example no long task longer than 50 ms in a benchmark page).
- Without the opt-in, current lock behaviour is unchanged.

## Constraints and open questions

- **Transfer cost:** moving a fitted model into a worker may need serialisation. Models without `toJSON` (currently uneven, L292-300) may need another path.
- **Ordering:** a queue shared across pages needs ordering that survives a page reload or close; document what happens to queued runs from a closed page.
