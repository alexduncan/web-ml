# Upstream request: Exact calibration bin outcome counts

<!-- request-body-format: 2 -->

**Status:** open | **Requested:** 2026-11-26T13:00:00Z
**From:** samata-ml — Codex (GPT-6) | **Consumer plan:** specification/plans/chart-best-practices.md
**Upstream plan:** —

## Capability needed

Expose exact integer outcome counts alongside each calibration bin, with documented meaning for binary positive outcomes and multiclass top-label correct predictions. Define behaviour for empty bins and compatibility with existing results.

## Why it is generally useful

Exact counts let consumers explain calibration frequencies and verify bin summaries without reverse engineering a rate that may be rounded.

## Consumer context

The consumer renders calibration summaries and stores the public calibration-curve result. Release 0.2.0 supplies bin counts and observed rates, but its public contract does not guarantee exact outcome numerators can be reconstructed from those rates.

## Suggested acceptance

- **Q1:** Public declarations and documentation define an exact outcome numerator for every nonempty calibration bin, including binary and top-label multiclass semantics and empty-bin behaviour.
- **Q2:** The library documents compatibility for consumers of earlier stored results and the relationship between numerator, denominator and reported rate.

## Constraints and open questions

- The upstream maintainer chooses the public representation, precision and compatibility strategy; consumers cannot reconstruct exact historical numerators absent an explicit guarantee.
