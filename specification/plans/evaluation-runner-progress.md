# Per-case progress reporting for the evaluation runners

**Status:** ready-for-review | **Updated:** 2026-11-22T16:30:17Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-11-22T16:27:15Z
**Verified by:** — | **Verified:** — | **Verification:** pending
**Verified hash:** —
**Implementation verified by:** — | **Implementation verified:** —

## Goal

**Current behaviour:** The Layer B, C and D runners (`scripts/evaluation/quality.ts`, `scripts/evaluation/robustness.ts`, `scripts/evaluation/browser-benchmark.ts`) write nothing to the terminal while they run. Each `import.meta.main` block calls `runQualityEvaluation` (quality.ts L1182), `runRobustnessEvaluation` (robustness.ts L885) or `runBrowserBenchmark` (browser-benchmark.ts L1091), waits for it to return, and only then writes the summary to stdout with `Bun.stdout.write`; stderr carries only a final error message. `--profile dissertation` gives each runner a one-hour budget (`maxRuntimeMs`, `scripts/evaluation/cli.ts` L145) and 120 s per case (`caseTimeoutMs`, cli.ts L146), so an interactive run looks hung for a long time. The usual invocation pipes both streams through `tee` (`… 2>&1 | tee reports/model-evaluation/logs/quality.txt`), so stderr is normally a pipe, not a TTY.

**Target behaviour:** While a runner executes its case schedule it reports progress on **stderr only**: a line saying it is preparing, a line giving the case count and run budget, one newline-terminated line per finished case (index/total, status, model, dataset, seed/repeat/fold or the runner's equivalent, elapsed time and any reason), and a closing line with total time and status counts. When stderr is a TTY it also shows one in-place animated line for the case in progress. When stderr is not a TTY it writes only plain newline-terminated lines with no carriage returns or escape sequences, so `tee`'d logs stay readable. `--no-progress` turns all of it off. Stdout, `--format` output, result/manifest/evidence JSON, hashes and exit codes are unchanged.

**Why:** Users running long evaluations, for example to collect evidence for a written report, need to see that the run is alive and roughly how far it has got without counting files in the output directory from a second terminal.

## Scope

**In scope**

- A new dependency-free progress module `scripts/evaluation/progress.ts` with a TTY and a plain renderer, a silent reporter and a `--no-progress` argument helper.
- Wiring the reporter into the case loops of the three runners and into their `import.meta.main` blocks.
- Bun tests for TTY output, non-TTY output, the silent reporter, the flag, and each runner's per-case lines.
- Updating `specification/internals/testing/model-evaluation.md`, `specification/internals/testing/unit-tests.md`, the plan indexes and, when present on the base branch at implementation time, the "These runners print nothing until they finish" note in `TESTING.md`.

**Out of scope**

- Progress for `scripts/evaluation/report.ts` (it does not train and finishes quickly) and for `bun run benchmark:sklearn` (Layer A).
- Estimated time remaining, colours, cursor hiding, or progress within a case (training events, browser phases, native repeats).
- Any change to the case-worker subprocess paths (`--case-worker` in quality.ts L1163 and robustness.ts L859), the scheduling order, budgets, timeouts, statuses, evidence files, `summary.csv`, `timings.csv`, `report.md`, the manifest's `resolved_config` keys, hashes or exit codes.
- Any `src/` change; this is repository tooling, not the published library.

**Constraints and invariants**

- Progress goes to stderr through the reporter only. No progress text reaches stdout, any file in `--output`, or any JSON record.
- The three exported run functions stay silent by default: callers that do not pass a reporter (all existing tests and programmatic uses) see no progress output. Only the `import.meta.main` blocks create a stderr reporter.
- `EvaluationOptions` gains no field, so `resolved_config: { ...config }` in each run manifest keeps its current keys. The manifest's `command` field already records `process.argv.slice(1)` verbatim; it records `--no-progress` only when the user typed it, which is the existing behaviour for every argument.
- A failing progress write (for example a closed pipe) is swallowed and never changes results, files or exit codes.
- The TTY timer is `unref()`ed and always cleared, so it can never keep the process alive or leave a half-drawn line after an exception, `SIGINT` or budget exhaustion.
- Browser-first library rules are unaffected; the runners already use Bun APIs and `process` and remain Bun scripts outside `src/`.

## Required reading

- `specification/internals/testing/model-evaluation.md` §Reproduction — runner flags, exit-code and interruption rules that must stay unchanged.
- `scripts/evaluation/cli.ts` L24–154 — `parseCli` flag handling and the defaults the plan must not alter.
- `scripts/evaluation/quality.ts` L74–78, L610–632, L821–928, L1140–1194 — dependencies, run setup, case loop, return and main block.
- `scripts/evaluation/robustness.ts` L623–655, L666–775, L845–898 — run setup, case loop, return and main block.
- `scripts/evaluation/browser-benchmark.ts` L121–126, L639–700, L695–979, L1075–1104 — dependencies, run setup, case loop, return and main block.
- `scripts/evaluation/quality.test.ts` L150–218 — existing CLI subprocess test whose stdout assertion must keep passing.

## Codebase context

Facts read directly from `scripts/evaluation/` (repository tooling outside `src/` and `test/`), so downstream agents need not re-sweep the tree.

- **Relevant specifications:** `specification/internals/testing/model-evaluation.md` — four-layer protocol; §Reproduction lists the runner commands, flags, exit codes and interruption behaviour. `specification/internals/testing/unit-tests.md` §Differential comparison helpers (L296–302) — summarises offline `scripts/evaluation` test coverage.
- **Relevant implementation:**
  - `scripts/evaluation/cli.ts` — `EvaluationOptions` (L4–20), `parseCli` (L24–154). Boolean flags are handled before the value-taking branch (`--help` L53, `--native-only` L57); any other unknown flag throws `CliError` (exit 2). `report` shares `parseCli`.
  - `scripts/evaluation/quality.ts` — `QualityDependencies { web?, reference?, clock? }` (L74–78); `runQualityEvaluation(config, dependencies)` (L610) builds `work` (one entry per case manifest), persists evidence, then loops `for (const item of work)` (L829–928). Each iteration builds `record` with `model_id`, `dataset_id`, `split_seed`, `fold_index`, `repeat_index`, then sets `status` to `not-comparable`, `error` (`interrupted` / `budget-exceeded`), `error` (caught exception) or leaves `pass`/`warn`, and pushes it (L927). Aggregates and `report.md` are written after the loop; the function returns at L1142 inside `try … finally` (L1145–1148). Main block L1162–1194; `--case-worker` branch L1163–1172.
  - `scripts/evaluation/robustness.ts` — `Scenario { id, model_id, seed, dataset, operation, expected, … }` (L35–55); `id` is `${model_id}/${suffix}` (L296). `runRobustnessEvaluation(options: RobustnessOptions, adapter: Adapter = isolated)` (L623) loops `for (const s of schedule)` (L666–775), sets `record.status` to `unsupported`, `error` (`interrupted` / `budget-exceeded`), `fail` or `error`, and pushes at L774. Returns at L848 inside `try … finally` (L851–854). Main block L858–898; `--case-worker` branch L859–875.
  - `scripts/evaluation/browser-benchmark.ts` — `BrowserDependencies { native?, browser?, chromiumPath?, now? }` (L121–126); `TimingCase { work: BrowserWork, dataset, fixture, case_sha256, … }` (L98–107), where `work` has `model_id`, `n`, `p` and `fixture.seed` is the design seed (L550–565). `runBrowserBenchmark(config, dependencies)` (L639) loops `for (const item of schedule)` (L695–979) with a local `status: 'pass' | 'warn' | 'unsupported' | 'error'` and `reason`, pushing the record at L954. Returns at L1075 inside `try … finally` (L1076–1080). Main block L1082–1104 (no case-worker branch).
  - No file under `scripts/` currently reads `isTTY` or writes ANSI escapes.
- **Tests and commands:** `scripts/evaluation/quality.test.ts`, `scripts/evaluation/robustness.test.ts`, `scripts/evaluation/browser-benchmark.test.ts` use mock adapters and injected clocks (`clock`, `now`) and run under `bun test` without Python or Chromium. `quality.test.ts` L191–214 spawns `bun run evaluation:quality … --max-runtime-ms 1 --format csv` with piped stderr and asserts stdout equals `summary.csv` and exit code 1; it does not read stderr. `tsconfig.evaluation.json` includes `scripts/evaluation/**/*.ts`, so `bun run typecheck` covers new files.
- **Web guidance:** None — terminal output only.
- **Visual reference:** None.
- **Domain skills:** None — no `.zig`, `libsvm-bridge.cpp`, `*-wasm.ts` or WASM build change.
- **Assumptions requiring verification:** `TESTING.md` exists only on branch `claude/web-ml-test-setup-macos-94ffc6` (commit `4366ebe`), not on `main`, at plan time. T4 checks the base branch again before editing.

## Technical decisions

| Decision                       | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                                                                     | Rejected alternative / trade-off                                                                                                                        |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Output stream                  | All progress through `process.stderr.write`, wrapped in `try/catch`. Stdout stays byte-identical, so `--format json\|csv\|md` piping and existing stdout assertions are unaffected.                                                                                                                                                                                                               | Writing to stdout would corrupt `--format json`/`csv` output.                                                                                           |
| Mode selection                 | `tty` mode when `stream.isTTY === true`; `plain` otherwise; `silent` when `--no-progress` is given.                                                                                                                                                                                                                                                                                               | Environment variables (`CI`, `TERM=dumb`) — not needed; a pipe already selects plain mode.                                                              |
| TTY rendering                  | Permanent per-case lines identical to plain mode, plus one in-place line for the running case, redrawn every 250 ms with `\r\x1b[2K` and truncated to `columns − 1` so it never wraps. Scroll-back keeps one line per case. No colours, no cursor hiding.                                                                                                                                         | Overwriting a single line only would lose the per-case history; hiding the cursor risks leaving the terminal broken after a crash.                      |
| Plain rendering                | Newline-terminated lines only, no `\r`, no escape sequences, no timer. One line per finished case.                                                                                                                                                                                                                                                                                                | Periodic heartbeat lines in plain mode — noisy in logs; a case is bounded by `caseTimeoutMs`, so the gap between lines is bounded too.                  |
| Opt-out                        | `--no-progress`, accepted by quality, robustness and browser and stripped from argv by `takeProgressFlag` before `parseCli`, so `EvaluationOptions` and the manifest's `resolved_config` keys do not change. `report` keeps rejecting it (exit 2). Justification: a user who merges stderr into a saved log (`2>&1 \| tee`) may want only the summary; `2>/dev/null` would also hide real errors. | No flag — leaves no clean way to keep errors but drop progress. Adding `progress` to `EvaluationOptions` — changes `resolved_config` in every manifest. |
| Default for programmatic calls | The run functions default to a silent reporter; only `import.meta.main` creates a stderr reporter. Existing tests and callers stay quiet.                                                                                                                                                                                                                                                         | Defaulting to stderr inside the run functions — every `bun test` run would print progress.                                                              |
| Injection point                | `progress?: ProgressReporter` on `QualityDependencies` and `BrowserDependencies`; a new third parameter `progress: ProgressReporter = silentProgress` on `runRobustnessEvaluation`. This follows each function's existing dependency style.                                                                                                                                                       | A global singleton — hard to test and leaks between tests.                                                                                              |
| Elapsed time                   | Measured by the reporter between `start` and `finish` with an injectable `now` (default `Date.now`), independent of the runners' own clocks, so it never affects budgets.                                                                                                                                                                                                                         | Reusing the runners' `clock`/`now` — the quality tests inject step clocks that would make progress depend on call counts.                               |
| Write failure                  | Each write is in `try/catch`; after the first failure the reporter stops writing and clears its timer.                                                                                                                                                                                                                                                                                            | Propagating the error — could change exit codes.                                                                                                        |

### Interfaces and behaviour

New module `scripts/evaluation/progress.ts`:

```ts
export type ProgressRunner = 'quality' | 'robustness' | 'browser';
export interface ProgressCase {
	model: string;
	dataset: string;
	/** Ordered key/value pairs; entries whose value is null or undefined are omitted. */
	details: readonly (readonly [string, string | number | null | undefined])[];
}
export interface ProgressReporter {
	prepare(): void; // before schedule construction
	begin(total: number, runBudgetMs: number): void; // immediately before the case loop
	start(index: number, item: ProgressCase): void; // 0-based index, once per case
	finish(status: string, reason: string | null): void; // once per case, after the record is complete
	end(): void; // after all output files are written, before returning
	close(): void; // idempotent; clears the timer and any in-place line; called from every runner's finally
}
export interface ProgressStream {
	write(text: string): unknown;
	isTTY?: boolean;
	columns?: number;
}
export interface ProgressOptions {
	runner: ProgressRunner;
	stream?: ProgressStream; // default process.stderr
	enabled?: boolean; // default true; false returns silentProgress
	now?: () => number; // default Date.now
	intervalMs?: number; // default 250
	timers?: {
		setInterval(callback: () => void, ms: number): unknown;
		clearInterval(handle: unknown): void;
	}; // default globalThis timers; the handle is unref()ed when it has unref
}
export const silentProgress: ProgressReporter; // every method is a no-op
export function createProgressReporter(options: ProgressOptions): ProgressReporter;
export function formatDuration(ms: number): string;
export function takeProgressFlag(args: readonly string[]): { args: string[]; progress: boolean };
```

`formatDuration(ms)`: negative or non-finite values are treated as 0. Below 60 000 ms: seconds with one decimal and `s` (`0.0s`, `3.4s`, `59.9s`). Below one hour: `<m>m<ss>s` (`1m00s`, `12m05s`). Otherwise `<h>h<mm>m<ss>s` (`1h00m00s`). Seconds in the last two forms are floored.

`takeProgressFlag(args)` returns `args` with every exact `--no-progress` element removed and `progress: false` if any was removed, otherwise `progress: true`. It does not inspect other elements.

Lines (`R` is the runner name, `T` the total, `I` the 1-based index left-padded with spaces to the width of `T`, `D` the case description `<model> <dataset>` followed by ` key=value` for each non-null detail in order):

| Call                     | Plain and TTY permanent line                                                                                                                                                                                                                                                                                                      |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `prepare()`              | `R: preparing schedule`                                                                                                                                                                                                                                                                                                           |
| `begin(T, budget)`       | `R: T cases, run budget <formatDuration(budget)>` (`1 case` when `T` is 1)                                                                                                                                                                                                                                                        |
| `finish(status, reason)` | `R [I/T] <status> D <formatDuration(caseElapsed)>` then, when `reason` is non-null, ` — <reason>` with every run of whitespace collapsed to one space and truncated to 160 characters, the 160th replaced by `…` when longer                                                                                                      |
| `end()`                  | `R: finished <N> cases in <formatDuration(total)> — <counts>` where `N` is the number of `finish` calls, `total` is measured from `begin`, and `<counts>` lists `<status> <n>` joined by `, ` in the fixed order `pass, warn, fail, error, unsupported, not-comparable` then any other status in first-seen order, omitting zeros |

Every permanent line ends with `\n`. In `tty` mode each permanent line is preceded by `\r\x1b[2K`. Between `start` and `finish`, `tty` mode draws `\r\x1b[2K<frame> R [I/T] running D <formatDuration(caseElapsed)> (total <formatDuration(sinceBegin)>)` without a newline, truncated to `max(20, (columns ?? 80) − 1)` characters; it draws once at `start` and then on every timer tick. Frames cycle `|`, `/`, `-`, `\`. The timer starts at the first `start` and is cleared by `end` and `close`. `close()` in `tty` mode writes `\r\x1b[2K` only if an in-place line is currently drawn. `plain` mode writes nothing for `start`, never starts a timer and never writes `\r` or `\x1b`. Calls after `close()` are no-ops. `finish` without a preceding `start` uses the next index and 0 elapsed.

Per-runner case descriptions:

| Runner     | `model`              | `dataset`                 | `details`                                                           | `status` / `reason` passed to `finish` |
| ---------- | -------------------- | ------------------------- | ------------------------------------------------------------------- | -------------------------------------- |
| quality    | `c.model_id`         | `c.dataset_id`            | `seed=c.split_seed`, `repeat=c.repeat_index`, `fold=c.fold_index`   | `record.status`, `record.reason`       |
| robustness | `s.model_id`         | `s.dataset.dataset_id`    | `case=<s.id with the leading "<model_id>/" removed>`, `seed=s.seed` | `record.status`, `record.reason`       |
| browser    | `item.work.model_id` | `item.dataset.dataset_id` | `n=item.work.n`, `p=item.work.p`, `seed=item.fixture.seed`          | local `status`, `reason`               |

Example plain output for a two-case quality run:

```text
quality: preparing schedule
quality: 2 cases, run budget 1h00m00s
quality [1/2] pass logistic-regression iris seed=17 repeat=0 fold=0 3.4s
quality [2/2] error logistic-regression iris seed=17 repeat=0 fold=1 0.0s — budget-exceeded
quality: finished 2 cases in 3.5s — pass 1, error 1
```

Main-block wiring (same shape in all three runners, non-case-worker branch only):

```ts
const { args, progress: progressEnabled } = takeProgressFlag(Bun.argv.slice(2));
const config = parseCli('<runner>', args);
// --help handling unchanged
const progress = createProgressReporter({ runner: '<runner>', enabled: progressEnabled });
try {
	const result = await run…(config, …progress…);
	// stdout write and exit code unchanged
} finally {
	progress.close(); // belt and braces: process.exit inside try skips this, so each run function's own finally is the guarantee
}
```

Each usage string gains ` [--no-progress]`. A `CliError` from `parseCli` is raised before the reporter exists, so invalid-flag runs print no progress.

## Specification changes

- [ ] `specification/internals/testing/model-evaluation.md` §Reproduction — Quality, robustness and browser runners report progress on stderr: a preparing line, a case-count line, one line per finished case with index/total, status, model, dataset, seed/repeat/fold (quality), case/seed (robustness) or n/p/seed (browser), elapsed time and reason, and a closing line with counts. A TTY additionally shows one animated in-place line; any other stderr receives plain newline-terminated lines. `--no-progress` disables it. Progress never changes stdout, `--format` output, evidence, manifests, hashes or exit codes; `report` has no progress and rejects `--no-progress`.
- [ ] `specification/internals/testing/unit-tests.md` §Differential comparison helpers — offline `scripts/evaluation` tests also cover progress rendering in TTY, plain and silent modes and each runner's per-case progress lines.
- [ ] `specification/plans/README.md` and `specification/README.md` §Plans — list this plan with its current status.

## Implementation tasks

### T1 — Progress reporter module and flag helper

- **Depends on:** None
- **Risk:** needs care — timer lifetime and exact line formats are relied on by later tasks and tests.
- **Likely files:** `scripts/evaluation/progress.ts`, `scripts/evaluation/progress.test.ts`
- **Must not touch:** `scripts/evaluation/cli.ts` — `takeProgressFlag` lives in `progress.ts` so `parseCli` and `EvaluationOptions` stay unchanged; `src/`
- **Implementation:** Create `progress.ts` exactly as specified under _Interfaces and behaviour_, with no imports other than types. `createProgressReporter` with `enabled: false` returns `silentProgress`. Mode is `tty` when `stream.isTTY === true`, otherwise `plain`. Keep the most recent `start` description and start time for the in-place line and the next `finish`. Wrap every `stream.write` in `try/catch`; on the first throw, mark the reporter broken, clear the timer and make every later call a no-op. When the timer handle has an `unref` method, call it. Add TSDoc to every export (`@param`, `@returns`, `@throws` where applicable, and an `@example`).
- **Acceptance criteria:**
  - [ ] Plain mode with a fake non-TTY stream and fake `now`: `prepare`, `begin(2, 3_600_000)`, two `start`/`finish` pairs and `end` produce exactly the five-line example above (given matching elapsed values); the captured text contains no `\r` and no `\x1b`, every write ends with `\n`, and no timer is created (fake `timers.setInterval` never called).
  - [ ] TTY mode with a fake stream (`isTTY: true`, `columns: 60`) and fake timers: `start` draws one in-place line beginning `\r\x1b[2K| quality [1/2] running` with no `\n`; invoking the captured timer callback twice redraws with frames `/` and `-` and an updated elapsed time; every drawn in-place line is at most 59 characters after the `\r\x1b[2K` prefix; `finish` writes `\r\x1b[2K` followed by the same permanent line as plain mode; `end` clears the interval via the fake `clearInterval`.
  - [ ] `close()` after `start` (no `finish`) clears the interval and writes `\r\x1b[2K` once; a second `close()` writes nothing; calls after `close()` write nothing.
  - [ ] A reason containing newlines and 300 characters is collapsed and truncated to 160 characters ending in `…`; a `null` reason adds no `—` suffix; details with `null` values are omitted.
  - [ ] `begin(1, …)` prints `1 case`; `end()` counts list `pass 2, error 1, custom 1` for finishes `pass, error, custom, pass`.
  - [ ] A stream whose `write` throws on the first call: no exception escapes any method, and `write` is not called again.
  - [ ] `silentProgress` and `createProgressReporter({ runner: 'quality', enabled: false, stream })` never call `stream.write`.
  - [ ] `formatDuration` returns `0.0s` for `-5` and `NaN`, `3.4s` for 3 449, `59.9s` for 59 949, `1m00s` for 60 000, `12m05s` for 725 999, `1h00m00s` for 3 600 000.
  - [ ] `takeProgressFlag(['--profile', 'fast', '--no-progress'])` returns `{ args: ['--profile', 'fast'], progress: false }`; without the flag it returns the same elements and `progress: true`; the input array is not mutated.
- **Verification:** `bun test scripts/evaluation/progress.test.ts`, `bun run typecheck`
- **Progress:** [ ] Not started

### T2 — Quality runner progress

- **Depends on:** T1
- **Risk:** needs care — the loop has several early branches; every case must produce exactly one `start`/`finish` pair without altering records.
- **Likely files:** `scripts/evaluation/quality.ts`, `scripts/evaluation/quality.test.ts`
- **Must not touch:** `scripts/evaluation/cli.ts`, `scripts/evaluation/manifest.ts`, `scripts/evaluation/report.ts` — no output or schema change
- **Implementation:** Add `progress?: ProgressReporter` to `QualityDependencies`; in `runQualityEvaluation` use `const progress = dependencies.progress ?? silentProgress`. Call `progress.prepare()` as the first statement inside the existing `try`. Call `progress.begin(work.length, config.maxRuntimeMs)` immediately before the case loop at L829. Inside the loop, call `progress.start(index, …)` (using the quality row of the per-runner table) right after `record` is built and before the status branches, and `progress.finish(record.status, record.reason)` immediately after `records.push(record)`. Call `progress.end()` immediately before `return` at L1142. Add `progress.close()` as the first statement of the existing `finally`. In the `import.meta.main` non-case-worker branch, use `takeProgressFlag`, create the reporter and close it in a `finally`, exactly as in _Main-block wiring_; add ` [--no-progress]` to the usage string. Leave the `--case-worker` branch unchanged.
- **Acceptance criteria:**
  - [ ] An existing mock-adapter quality test, rerun with a capturing non-TTY reporter, receives one `finish` line per returned record in record order; each line's status, model, dataset, seed, repeat and fold match the record; the `begin` line's total equals `records.length`; the records' `status` and `reason` arrays equal those of the same run with no reporter.
  - [ ] A not-comparable case and a budget-exceeded case each still produce exactly one line, with `not-comparable` / `error` and their reasons.
  - [ ] The CLI subprocess test (quality.test.ts L191–214) still sees stdout equal to `summary.csv` and exit code 1, and now also asserts that stderr contains `quality: preparing schedule`, three lines matching `^quality \[\d+/3\] error .* — budget-exceeded$` and a `quality: finished 3 cases` line, and contains no `\r` or `\x1b`.
  - [ ] The same subprocess with `--no-progress` produces empty stderr, the same stdout bytes as `summary.csv`, and exit code 1.
  - [ ] A thrown error escaping `runQualityEvaluation` still leaves the reporter closed (assert with a fake TTY stream that the interval was cleared).
- **Verification:** `bun test scripts/evaluation/quality.test.ts`, `bun test scripts/evaluation/progress.test.ts`, `bun run typecheck`
- **Progress:** [ ] Not started

### T3 — Robustness and browser runner progress

- **Depends on:** T1
- **Risk:** routine
- **Likely files:** `scripts/evaluation/robustness.ts`, `scripts/evaluation/robustness.test.ts`, `scripts/evaluation/browser-benchmark.ts`, `scripts/evaluation/browser-benchmark.test.ts`
- **Must not touch:** `scripts/evaluation/browser-harness.ts`, `scripts/evaluation/browser-harness.html`, `scripts/evaluation/cli.ts` — no harness or CLI parsing change
- **Implementation:**
  - Robustness: add a third parameter `progress: ProgressReporter = silentProgress` to `runRobustnessEvaluation`. Call `prepare()` before `buildRobustnessSchedule` (after the dataset-filter `CliError` check, so an invalid call prints nothing), `begin(schedule.length, config.maxRuntimeMs)` before the loop at L666, `start` after `record` is built and before the status branches, `finish(record.status, record.reason)` after `records.push(record)`, `end()` before `return` at L848, and `close()` first in the `finally`. Because `prepare()` runs before the `try`, wrap nothing else; if `buildRobustnessSchedule` throws, no timer exists yet.
  - Browser: add `progress?: ProgressReporter` to `BrowserDependencies`; `const progress = dependencies.progress ?? silentProgress`. Call `prepare()` after the dataset-filter `CliError` check, `begin(schedule.length, config.maxRuntimeMs)` before the loop at L695, `start` after the `refs.push(…)` call and before the status branches, `finish(status, reason)` after `records.push(…)` at L954, `end()` before `return` at L1075, and `close()` first in the `finally`.
  - Both main blocks: `takeProgressFlag`, reporter creation, `finally { progress.close(); }`, and ` [--no-progress]` in the usage string, as in _Main-block wiring_. Leave the robustness `--case-worker` branch unchanged.
- **Acceptance criteria:**
  - [ ] A robustness run over one model with a mock adapter and a capturing non-TTY reporter emits one `finish` line per record in order, each with the record's status, `model_id`, `dataset_id`, `case=<suffix>` and `seed=17`; `unsupported` scenarios appear with their reason; the records' `status`, `reason` and `observed` arrays equal those of the same run without a reporter.
  - [ ] A browser `--native-only` run with mock native adapter and a capturing reporter emits one line per schedule item with `n=`, `p=` and `seed=` matching the fixture; MLP/SVC/SVR cost-capped items appear as `unsupported` with the cost-cap reason; `rows` equal those of the same run without a reporter apart from `run_id`.
  - [ ] Both runners still throw `CliError` for dataset filters and write nothing to the reporter stream in that case.
  - [ ] A test spawns (`Bun.spawn`, as in quality.test.ts L192) `bun run evaluation:robustness -- --no-progress --help` and `bun run evaluation:browser -- --no-progress --help`; each prints a usage string containing `[--no-progress]` to stdout, writes nothing to stderr and exits 0. A spawned `bun run evaluation:report -- --no-progress --input <tmp>` exits 2.
- **Verification:** `bun test scripts/evaluation/robustness.test.ts`, `bun test scripts/evaluation/browser-benchmark.test.ts`, `bun run typecheck`
- **Progress:** [ ] Not started

### T4 — Specification and guide updates

- **Depends on:** T2, T3
- **Risk:** routine
- **Likely files:** `specification/internals/testing/model-evaluation.md`, `specification/internals/testing/unit-tests.md`, `TESTING.md` — only if it exists on the base branch when this task runs
- **Must not touch:** `src/`, `user-guide/` — the runners are repository tooling, not library API
- **Implementation:** Apply the _Specification changes_ items for `model-evaluation.md` and `unit-tests.md` in present tense. Check whether `TESTING.md` exists at the repository root of the implementation branch; if it does, replace the paragraph that begins **These runners print nothing until they finish.** and its `ls … | wc -l` workaround with a short note that each runner prints one progress line per finished case on stderr (with an animated line in an interactive terminal), that the lines also appear in a `2>&1 | tee` log, and that `--no-progress` turns them off; keep the Activity Monitor sentence. If it does not exist, record "TESTING.md absent on base; not edited" in the implementation log.
- **Acceptance criteria:**
  - [ ] `model-evaluation.md` §Reproduction states the stderr-only progress contract, TTY versus plain behaviour, `--no-progress`, and that stdout, evidence, manifests, hashes and exit codes are unchanged.
  - [ ] `unit-tests.md` mentions progress coverage in the `scripts/evaluation` paragraph.
  - [ ] `TESTING.md`, when present, no longer says the runners print nothing and no longer recommends counting prediction files as the progress check.
- **Verification:** `bun run format`, `bun run plans:check specification/plans/evaluation-runner-progress.md`
- **Progress:** [ ] Not started

## Verification and definition of done

- [ ] All task acceptance criteria met.
- [ ] `bun test` passes with no new failures; `bun test scripts/evaluation/progress.test.ts`, `bun test scripts/evaluation/quality.test.ts`, `bun test scripts/evaluation/robustness.test.ts` and `bun test scripts/evaluation/browser-benchmark.test.ts` pass.
- [ ] `bun run typecheck` and `bun run format` pass.
- [ ] Maintainer manual check (outside the implementer's command allowlist): `bun run evaluation:robustness -- --profile fast --model gaussian-nb --output <tmp>` in an interactive terminal shows an animated line and one permanent line per case; the same command piped through `| cat` shows only plain lines; adding `--no-progress` shows only the stdout summary.
- [ ] Contract check: no progress text in any file under the output directory; stdout and exit codes match a run with `--no-progress`.
- [ ] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [ ] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:**
  - When stdout and stderr are merged (`2>&1 | tee`), Bun's `process.stderr.write` and `Bun.stdout.write` are separate file descriptors; ordering between the final progress line and the summary depends on both being flushed. The reporter writes `end()` before the run function returns and the summary is written afterwards, so the summary normally follows. Mitigation: the T2 subprocess test reads the streams separately; the manual check above confirms merged ordering. Owner: implementer.
  - A closed stderr pipe can emit an asynchronous `EPIPE` error event that `try/catch` around `write` does not catch. Existing runners already write errors to stderr and have the same exposure; no handler is added. Owner: none unless observed.
  - `TESTING.md` may merge to `main` after this plan is implemented. If so, its "print nothing" note must be updated in the merge or a follow-up `docs:` commit. Owner: whoever lands the macOS guide.
  - Dissertation-profile quality schedules produce one line per case (hundreds of lines). This is intended so a saved log records every case; `--no-progress` covers users who do not want them.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| ---------- | ---- | ------------- | ----------------------------- |
| —          | —    | —             | Not started                   |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| -------------- | ------------- | -------- | -------- |

## Change log

| When (UTC)           | Change        | Reason                                                                                                                          |
| -------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-22T16:27:15Z | Initial draft | Users running long `--profile dissertation` evaluations saw no terminal output and could not tell whether the runner was alive. |
