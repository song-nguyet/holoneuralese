# Batch multi-role codebook redaction

Date: 2026-12-30. Script: `benchmarks/batch_codebook_redaction.py`. Raw rows:
`benchmarks/batch_codebook_redaction_results.jsonl`.

## Question

`redact_role_codebook` removes one target role by decoding all manifest roles,
fitting branch amplitudes jointly by least squares, and subtracting one
component. Removing several targets sequentially repeats the joint decode/fit
once per target. `redact_roles_codebook` decodes/fits once and subtracts all
selected components simultaneously. How much time does batching save on clean
synthetic capsules, and does it preserve exact cleanup and untouched roles?

## API and behavior

`HolographicThoughtCapsule.redact_roles_codebook(roles_to_redact, names,
codebook, min_cosine=0.5, refine_passes=8, restarts=0,
min_explained_energy=None)`:

- Validates a nonempty, duplicate-free list of manifest roles before any
  mutation.
- Decodes all manifest roles jointly once (`decode_all_residual_checked`),
  refuses the whole batch if any target is below `min_cosine` or the optional
  global `min_explained_energy` gate fails, and leaves `psi` and
  `manifest_roles` untouched on refusal.
- Fits all chosen branches jointly via the shared `_fit_chosen_branches`
  Gram least-squares fit, then subtracts the selected target components
  simultaneously and removes those roles from `manifest_roles`.
- Returns `redactions` (list of `{role, concept, cosine,
  removed_energy_fraction}` in target order), `remaining_roles`,
  `explained_energy_fraction`, top-level actual `removed_energy_fraction`
  (capsule energy drop) and `residual_energy_fraction_after`.
- MCP `holo_redact_codebook` exposes the same batch path via a `roles` array
  (mutually exclusive with single `role`; one of the two is required). Its
  batch response contains `redacted_ntp_uri`, `semantic_rff`, `redactions`
  with `decoded_concept`/`decoded_cosine`/`removed_energy_fraction` per role,
  `explained_energy_fraction`, `removed_energy_fraction`,
  `residual_energy_fraction_after`, and `remaining_roles`; duplicate or
  unknown roles and missing/dual role arguments are rejected.

## Protocol

- Clean float64 synthetic capsules, `d=1024`, `M=256` unit-unitary codebook
  (`namespace_seed=20301230`), equal unit branch weights, fixed seeds; 2
  trials/cell.
- Full cleanup cells: `K in {48, 96, 112}`, remove all `K` roles.
- Partial cell: `K=96`, remove every 4th role (24 targets); check remaining
  roles decode correctly.
- Both paths use `refine_passes=8`, `min_cosine=0.5`.
- Sequential path calls `redact_role_codebook` once per target; batch path
  calls `redact_roles_codebook` once. Timings are wall-clock on one
  Android/Termux VM and are device/load-dependent.
- A separate block feeds 10 random-Gaussian `psi` capsules (16 manifest roles)
  to batch redaction of 4 targets with `refine_passes=0`, `min_cosine=0.5`.

## Results

`residual` is `||psi_after||^2 / ||psi_before||^2`; for partial redaction the
remaining ~0.745 is the untouched 72/96 branch superposition plus cross terms.
`max psi diff` compares the final batch and sequential capsule vectors.

| scope | K | targets | sequential ms | batch ms | speedup | wrong concepts (seq/batch) | max residual (seq / batch) | max psi diff |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| full | 48 | 48 | 1061.1 | 31.8 | **33.4x** | 0 / 0 | 1.10e-18 / 1.10e-18 | 1.26e-15 |
| full | 96 | 96 | 3318.1 | 76.9 | **43.1x** | 0 / 0 | 1.04e-18 / 1.04e-18 | 1.69e-15 |
| full | 112 | 112 | 5195.2 | 140.9 | **36.9x** | 0 / 0 | 1.22e-18 / 1.22e-18 | 2.80e-15 |
| partial | 96 | 24 | 1461.0 | 79.4 | **18.4x** | 0 / 0 | 0.745127 / 0.745127 | 8.88e-16 |

In the partial cell, both paths left `remaining_roles` identical and the
remaining-role joint decode Top-1 was **1.0000** for both trials. All 10
random-noise capsules were refused (**10/10 refused, 0 accepted**).

## Interpretation

- On clean capsules the LS fit already represents all branches accurately, so
  subtracting all selected components in one shot gives the same result as
  sequential refits to ~1e-15 while avoiding `O(targets)` joint decodes:
  33-43x faster for full cleanup and 18.4x for removing a quarter of a K=96
  capsule.
- The per-role `removed_energy_fraction` in the result is each component's
  energy fraction before subtraction; the top-level `removed_energy_fraction`
  is the actual capsule energy drop (including cross terms).
- Refusal is all-or-nothing: if one requested target fails the confidence or
  energy gate, the batch is refused before mutation.

## Caveats

Owner-run synthetic timings on one Android/Termux VM, 2 trials/cell, clean
float64 capsules with equal unit weights and one codebook seed; not
independent replication. Noisy capsules, unequal weights, approximate
out-of-codebook targets, large target sets with overlapping components, real
learned embeddings, and MCP/CLI exposure of batch redaction were not tested.
`min_cosine` and `min_explained_energy` remain heuristics, not calibrated
safety thresholds; batch redaction is not an autonomous safety guarantee.
The all-target clean result is expected algebraically from the exact LS
representation and should not be read as a noisy-channel guarantee.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/batch_codebook_redaction.py
```
