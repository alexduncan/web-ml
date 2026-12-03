# Upstream request: pairwise association between raw feature columns

<!-- request-body-format: 2 -->

**Status:** open | **Requested:** 2026-11-26T13:44:02Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** samata-ml `specification/plans/compare-feature-importance.md` (deferred item)
**Upstream plan:** —

## Capability needed

A dataset diagnostic that measures how strongly each pair of raw (pre-encoding) feature columns moves together, without using the target.

- **Input:** a tabular dataset or provider with typed columns (numeric, categorical, boolean), an optional list of columns, and the same missing-value handling as the preprocessing pipeline (rows missing either value in a pair are skipped for that pair, and the pair's row count is reported).
- **Measures, by column-type pair:**
  - numeric–numeric: Spearman's rank correlation, reported as `|ρ|`, with ties handled by average ranks;
  - categorical–categorical (booleans count as categorical): bias-corrected Cramér's V (Bergsma, 2013);
  - numeric–categorical: the correlation ratio η.
- **Output:** for each unordered pair, the two column names, the measure used, the strength in `[0, 1]` and the row count used. Optionally, a threshold argument that returns only pairs at or above it.
- **Failure:** a constant column, or a pair with fewer than two usable rows, yields a strength of `null` with a reason rather than `NaN`. Unsupported column types are rejected with a typed error.

## Why it is generally useful

Correlated inputs share credit in permutation importance, coefficients and impurity importance, so any inspection tool needs to warn when two inputs move together. Request `2026-11-23-06` asks for Pearson correlation on numeric columns, but Pearson misses monotone non-linear relationships and does not cover categorical columns. These three measures are the usual mixed-type set, for example in `dython` and `pandas-profiling`/`ydata-profiling`. Each measure is scaled to `[0, 1]`, so the measures can be compared. This could extend request 06's diagnostics rather than add a separate entry point.

## Consumer context

samata-ml plans to mark a feature in its importance charts when at least one other column moves with it at or above a heuristic threshold (initially 0.7). It would compute the associations once per dataset version, on raw columns, in a worker. Today it has no public API for this, and its repository boundary forbids computing statistical diagnostics itself.

## Suggested acceptance

- **Q1:** Each unordered pair of the requested columns appears once, with the measure chosen by the column types as listed above, a strength in `[0, 1]` and its row count.
- **Q2:** Spearman agrees with a reference implementation within `1e-9` on tied and untied data. Bias-corrected Cramér's V and η agree with published worked examples within `1e-9`.
- **Q3:** Missing values exclude only the affected pair's rows. Constant columns and pairs with fewer than two rows give `null` with a reason, never `NaN` or `Infinity`.
- **Q4:** It runs in a Web Worker, needs no target and no fitted model, and is deterministic.
- **Q5:** With a threshold, only pairs whose strength is at or above it are returned, in descending order of strength.

## Constraints and open questions

- Cost is quadratic in the column count. Should there be a column limit or a streaming form for wide datasets?
- Should it live with request 06's dataset diagnostics (proposed) or under inspection?
- Should high-cardinality categorical columns (for example over 50 levels) be reported, skipped or flagged?
