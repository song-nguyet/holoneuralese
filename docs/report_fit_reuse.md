# Reusing the decoder's global LS fit in report and redaction paths

Date: 2026-12-31. Script: `benchmarks/report_fit_reuse.py`. Raw rows:
`benchmarks/report_fit_reuse_results.jsonl`.

## Question

`decode_all_residual_report` previously called `decode_all_residual_checked`
and then `explained_energy_fraction`, which recomputed role/codebook FFTs and
the K × K Gram least-squares fit. Single/batch codebook redaction similarly
called checked decoding and then `_fit_chosen_branches` again. The spectral
decoder already performs the global LS fit (or can compute it once from its
already-built spectral matrices). How much does sharing that fit save, and
does it preserve the reported energy and redaction vectors?

## Changes

- The internal spectral core `_joint_decode_scores_prepared` can return a
  `fit_info` record containing final score-picked codebook indices, LS
  coefficients, and fitted energy.
- For refined solutions whose internal picks match the final score argmax,
  the already-computed fit is reused. For greedy-only paths or non-converged
  refinement where final score picks differ, the core computes the LS fit
  once on the final picked branches (avoiding a second set of FFTs and a
  separate public call).
- `decode_all_residual_report` and both `redact_role_codebook` /
  `redact_roles_codebook` use a shared `_decode_checked_with_fit` helper.
  `decode_all_residual_checked` now shares `_checked_mapping_from_scores`.
- Refusal gates (`min_cosine`, `min_explained_energy`) validate before
  mutation, as before; decoded concept mappings are unchanged.

## Protocol

Owner-run synthetic, `d=1024`, `M=256` unit-unitary codebook
(`namespace_seed=20301230`), equal unit weights, fixed seeds; 2 trials, 3
timed calls per variant (medians reported).

- **Report cells:** `K in {48, 96, 112}`, `refine_passes in {0, 8}`.
  `old_report` calls `decode_all_residual_checked` +
  `explained_energy_fraction`; `new_report` calls
  `decode_all_residual_report`. Compare time, decoded mapping equality, and
  max `explained_energy_fraction` difference.
- **Batch redaction:** `K=96`, remove 24 targets (`roles[::4]`),
  `refine_passes=8`. Old path runs checked decode + `_fit_chosen_branches` +
  simultaneous subtraction in the script; new path calls
  `redact_roles_codebook`. Compare time, remaining roles, final `psi`, and
  explained energy.

## Results

### Report path

| K | refine | old ms | new ms | speedup | max energy diff | decoded equal |
|---:|---:|---:|---:|---:|---:|---|
| 48 | 0 | 28.64 | 23.07 | **1.24x** | 2.22e-16 | yes |
| 96 | 0 | 40.01 | 35.75 | **1.12x** | 3.33e-16 | yes |
| 112 | 0 | 47.80 | 43.29 | **1.10x** | 6.66e-16 | yes |
| 48 | 8 | 25.17 | 20.68 | **1.22x** | 2.22e-16 | yes |
| 96 | 8 | 57.85 | 50.56 | **1.14x** | 3.33e-16 | yes |
| 112 | 8 | 86.47 | 77.18 | **1.12x** | 8.88e-16 | yes |

### Batch redaction path (K=96, 24 targets, refine8)

| old ms | new ms | speedup | max psi diff | energy diff | remaining roles match |
|---:|---:|---:|---:|---:|---|
| 52.43 | 42.96 | **1.22x** | 0.0 | 0.0 | yes |

Energy differences are limited to floating-point roundoff (`<1e-15`), and
final redaction vectors/roles are identical in these fixed seeds.

## Caveats

Owner-run synthetic timings on one Android/Termux VM; 2 trials × 3 timed
calls per cell, device/load-dependent, not independent replication. Timing
gains depend on the duplicate fit cost relative to decoding (smaller at high
K/refine cost); only one redaction cell was timed. The optimization changes
no decoder/redaction semantics or safety caveats; `min_cosine` and
`min_explained_energy` remain heuristics. Correctness was checked on the
fixed synthetic seeds and by the unit suite, not as a proof for arbitrary
codebooks.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/report_fit_reuse.py
```
