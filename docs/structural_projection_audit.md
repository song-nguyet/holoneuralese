# Structural projection audit metrics

Date: 2027-01-01. Script: `benchmarks/structural_projection_audit.py`. Raw rows:
`benchmarks/structural_projection_audit_results.jsonl`.

## Question

`reconstruct_from_decoded` projects a capsule onto the selected codebook
subspace, but callers previously could not see how much energy/model residual
that projection removed or how close the rebuilt vector is to the received
one. How can we report what the projection changed, and how does it behave on
clean vs additive spread-spectrum probes?

## API (`src/holoneuralese/integrity.py`)

- `reconstruct_with_audit(capsule, names, codebook, *, joint=True,
  refine_passes=0, restarts=0, fit_amplitudes=False)` returns
  `(rebuilt_capsule, decoded, metrics)`.
- `metrics` contains `original_energy`, `rebuilt_energy`, `residual_energy`,
  `residual_energy_fraction`, `rebuilt_energy_fraction`,
  `cosine_with_rebuilt`, `max_abs_residual`, and `roles`; `decoded` is the
  same role -> (concept, cosine) mapping as `reconstruct_from_decoded`.
- CLI `reconstruct` and MCP `holo_reconstruct` now also return
  `residual_energy_fraction`, `rebuilt_energy_fraction`,
  `cosine_with_rebuilt`, and `max_abs_residual` (rounded), while keeping all
  existing output fields.
- Validation rejects non-finite `capsule.psi` or shape mismatches; empty
  capsules report zero fractions/cosine.

## Protocol

`d=1024`, `K=32`, codebook `M=200`, 10 trials per amplitude, seed `20261227`
with amplitude offsets. Clean capsules are built from deterministic codebook
entries; spread-spectrum probes add
`amp * ||psi|| * (bits @ codes) / sqrt(32)` with 32 normalized random codes and
±1 bits. The auditor reconstructs from the codebook and reports mean metrics;
bit match rate is `mean(sign(codes @ (rebuilt.psi - psi)) == bits)` (1.0 means
all bits recovered; 0.5 is random guessing; 0.0 occurs when residual signs are
zero/uncorrelated).

## Results (10 trials/cell)

| stego amp | residual energy fraction | rebuilt energy fraction | cosine(received, rebuilt) | max abs residual | bit match | Top-1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 (clean) | 0.000000 | 1.000000 | 1.000000 | 0.000000 | 0.0 | 1.0 |
| 0.02 | 0.000408 | 0.999217 | 0.999796 | 0.011883 | 0.0 | 1.0 |
| 0.05 | 0.002518 | 0.997454 | 0.998741 | 0.030195 | 0.0 | 1.0 |
| 0.10 | 0.010033 | 0.989961 | 0.994972 | 0.060125 | 0.0 | 1.0 |
| 0.20 | 0.038087 | 0.961149 | 0.980781 | 0.118036 | 0.0 | 1.0 |

## Interpretation and caveats

- On clean capsules the audit reports near-exact rebuild (zero residual); on
  additive probes the residual energy fraction grows roughly with injected
  amplitude while Top-1 stays 1.0 and the residual carries no matching bits in
  this construction. This makes the projection's effect observable alongside
  the existing Stage-1 bit-recovery gate.
- These are synthetic probes with an authoritative codebook; the audit is
  not a universal steganography detector or a payload-removal guarantee (a
  hidden payload can still influence which valid codebook entries are chosen).
  `fit_amplitudes=True` intentionally projects some payload energy into fitted
  branch amplitudes (see `docs/weight_preserving_reconstruction.md`); metrics
  reflect that tradeoff. Only 10 trials at one d/K/M/seed, owner-run, not
  independent replication and not real model embeddings.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/structural_projection_audit.py
```
