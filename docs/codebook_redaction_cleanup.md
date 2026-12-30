# Sequential codebook redaction: raw projection vs joint least-squares amplitude

Date: 2026-12-30. Script:
`benchmarks/codebook_redaction_cleanup.py`. Raw rows:
`benchmarks/codebook_redaction_cleanup_results.jsonl`.

## Question

`HolographicThoughtCapsule.redact_role_codebook` decodes a role jointly against
a codebook and then subtracts its branch from `psi`. The original subtraction
reused `surgical_redact(known_value=...)`, whose coefficient is the raw
projection `coeff = <unbind(role, psi), v>`. In a K-branch superposition that
projection also contains cross-talk from the other K-1 branches. This study
measures whether that bias matters for repeated single-role redactions, and
whether fitting the amplitude jointly by least squares fixes it.

## Protocol

- Clean synthetic capsules: `d=1024`, `M=256` unit-norm unitary codebook
  vectors (`namespace_seed=20301230`), `K in {48, 96, 112}` distinct roles,
  equal unit branch weights, float64.
- Fixed-seed trials: 2 per `(K, method)` cell.
- At each step the first remaining manifest role is decoded with
  `decode_all_residual_checked` / `redact_role_codebook`
  (`refine_passes=8`, `min_cosine=0.5`) and subtracted.
- `projection`: legacy `coeff = <unbind(role, psi), v>` via
  `surgical_redact(known_value=...)`.
- `joint_ls`: `redact_role_codebook` fits coefficients for all decoded
  manifest branches by least squares (shared `_fit_chosen_branches` helper,
  same Gram fit used by `explained_energy_fraction`), then subtracts the
  selected branch with `surgical_redact(..., known_amplitude=...)`.
- Both paths use the same decoder, refinement budget, and |cosine| refusal
  gate. A separate block feeds 20 random-Gaussian `psi` capsules (16 manifest
  roles each, `refine_passes=0`, `min_cosine=0.5`) to check refusal.

## Results

`residual` is `||psi_after||^2 / ||psi_before||^2` after the loop stops.
`first removed` is the removed energy fraction of the first redaction; `1/K`
is the equal-weight uniform reference (not an exact expectation because
branches are not mutually orthogonal).

| K | method | full cleanup | mean steps | refused trials | mean residual (max) | first removed (1/K) |
|---:|---|---:|---:|---:|---:|---:|
| 48 | projection | 2/2 | 48.0 | 0 | 0.016569 (0.017156) | 0.015020 (0.020833) |
| 48 | joint_ls | 2/2 | 48.0 | 0 | 1.16e-18 (1.22e-18) | 0.021988 (0.020833) |
| 96 | projection | 0/2 | 36.5 | 2 | 0.605228 (0.679810) | 0.009802 (0.010417) |
| 96 | joint_ls | 2/2 | 96.0 | 0 | 1.10e-18 (1.10e-18) | 0.010394 (0.010417) |
| 112 | projection | 0/2 | 32.0 | 2 | 0.692498 (0.720144) | 0.006454 (0.008929) |
| 112 | joint_ls | 2/2 | 112.0 | 0 | 1.11e-18 (1.13e-18) | 0.008943 (0.008929) |

No wrong-concept removals occurred in any completed step
(`wrong_concepts_total=0` in all six rows). Random-noise gate: **20/20
refused** (`accepted=0`).

## Interpretation

- At K=48 raw projection completes the cleanup but leaves ~1.66% of the
  initial energy in `psi` because each subtraction removes a small cross-talk
  component of other branches / misses the exact branch amplitude.
- At K=96 and K=112 the accumulated bias corrupts later extractions until the
  |cosine| >= 0.5 gate refuses (mean 36.5/96 and 32.0/112 roles removed;
  residual 0.605 and 0.692 are mostly unremoved branches).
- Joint least-squares amplitudes remove all K branches in every trial and
  leave only numerical residual (~1e-18 of initial energy). In these fixed
  trials the mean first-step fraction was already close to 1/K for both
  methods; the difference is the accumulation over many redactions.

## Caveats

Owner-run synthetic results, not independently replicated. Clean float64
capsules with unit weights, one fixed codebook seed, and 2 trials per cell;
role order is deterministic (first manifest role each step). Noisy capsules,
unequal weights, real learned embeddings, external codebooks, and other
redaction orders were not tested here. `min_cosine` is a heuristic threshold,
not a calibrated error probability; the random-noise gate does not establish
false-accept behaviour on structured non-codebook inputs. None of this is a
safety guarantee.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/codebook_redaction_cleanup.py
```
