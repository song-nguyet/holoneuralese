# Weight-preserving reconstruction and its steganography tradeoff

Date: 2026-12-31. Script: `benchmarks/weight_preserving_reconstruction.py`.
Raw rows: `benchmarks/weight_preserving_reconstruction_results.jsonl`.

## Question

`reconstruct_from_decoded()` rebuilds a capsule from decoded codebook values.
Its default path writes every selected branch with unit weight, which is exact
for equal-weight capsules but loses unequal or negative weights. Can a
least-squares amplitude fit preserve original branch weights without giving up
the structural spread-spectrum erasure property? The answer is a tradeoff:
`fit_amplitudes=True` fixes weighted reconstruction but leaks a fraction of
an additive spread-spectrum payload, so it remains opt-in.

## API

`reconstruct_from_decoded(capsule, names, codebook, *, joint=True,
refine_passes=0, restarts=0, fit_amplitudes=False)`:

- `fit_amplitudes=False` (default): original unit-weight rebuild.
- `fit_amplitudes=True`: after decoding all manifest roles, jointly fit
  branch amplitudes over the selected codebook values with the shared
  `_fit_chosen_branches` least-squares fit and write those weights. Returns the
  same `(rebuilt, decoded)` pair. Empty manifests are handled without fitting.
- Non-bool `fit_amplitudes` raises `ValueError`.
- MCP `holo_reconstruct` exposes the same operation: `ntp_uri`,
  `candidate_concepts`, optional `roles` subset (must match manifest),
  `semantic_rff`, `joint`, `refine_passes`, `restarts`, `fit_amplitudes`
  (default false), and output `bits` (`4/8/"g4"/"g3"`). Response includes
  `rebuilt_ntp_uri`, `quantization`, `fit_amplitudes`, `joint`, `decoded`
  concepts/cosines, and `remaining_roles`.
- CLI `holoneuralese reconstruct --uri ... --concepts a,b,c` supports
  `--roles`, `--refine`, `--restarts`, `--[no-]joint`, `--fit-amplitudes`,
  `--bits 4/8/g4/g3`, and optional `--out/--out-format
  uri/binary/binary-zlib`.

## Protocol

Owner-run synthetic experiments, fixed seed `20261231`:

1. **Weighted fidelity** (`d=512`, `M=64`, `K=16`, `refine_passes=8`,
   10 trials/mode): unit weights, `U(0.25,2.0)` positive-unequal weights, and
   signed weights `U(-1.5,1.5)` (non-near-zero). Reports cosine and relative
   L2 error between original and rebuilt `psi`, and Top-1 after re-decoding
   the rebuilt capsule.
2. **Spread-spectrum tradeoff** (same probe as `tests/test_stage1_integrity.py`:
   `d=1024`, `M=200`, `K=32`, 10 trials per amplitude `0.02/0.05/0.1/0.2`);
   payload = `amp * ||clean|| * (bits @ random_unit_codes) / sqrt(32)` added
   to clean capsule. Reports bit-match rate of `sign(codes @ (rebuilt - clean))`,
   relative leakage `||rebuilt - clean|| / ||payload||`, and decoded Top-1.

## Results

### Weighted fidelity

| weight mode | method | mean cosine | mean relative error | rebuilt Top-1 |
|---|---|---:|---:|---:|
| unit | unit weights | 1.00000 | 0.000000 | 1.0000 |
| unit | fit amplitudes | 1.00000 | 0.000000 | 1.0000 |
| positive unequal | unit weights | 0.90636 | 0.434647 | 1.0000 |
| positive unequal | **fit amplitudes** | **1.00000** | **0.000000** | 1.0000 |
| signed | unit weights | **−0.14837** | 1.667571 | 1.0000 |
| signed | **fit amplitudes** | **1.00000** | **0.000000** | 1.0000 |

Without amplitude fitting, signed-weight capsules are badly reconstructed
(mean cosine −0.148) even though every branch concept was decoded correctly;
fitted amplitudes restore the capsule to numerical precision (~1e-9 residual
with ridge 1e-9).

### Spread-spectrum leakage tradeoff

| payload amplitude | method | bit match | mean leak ratio | decoded Top-1 |
|---:|---|---:|---:|---:|
| 0.02 | unit weights | 0.0000 | 0.0000 | 1.0000 |
| 0.02 | fit amplitudes | **0.8406** | 0.1714 | 1.0000 |
| 0.05 | unit weights | 0.0000 | 0.0000 | 1.0000 |
| 0.05 | fit amplitudes | **0.8562** | 0.1887 | 1.0000 |
| 0.10 | unit weights | 0.0000 | 0.0000 | 1.0000 |
| 0.10 | fit amplitudes | **0.8344** | 0.1724 | 1.0000 |
| 0.20 | unit weights | 0.0000 | 0.0000 | 1.0000 |
| 0.20 | fit amplitudes | **0.8250** | 0.1707 | 1.0000 |

The unit-weight default rebuilds the clean branch sum exactly, leaving zero
payload projection in the tested probes. Least-squares amplitude fitting
projects ~17-19% of the payload's energy into the branch subspace; because
the fitted projection preserves a positive component along the random probe
directions, the sign estimator matches ~82-86% of payload bits even at that
small energy ratio. Fitting amplitudes therefore **weakens** the spread-
spectrum erasure property and is not enabled by default.

## Interpretation and guidance

- Use `fit_amplitudes=True` when the sender uses unequal/negative weights and
  the receiver wants a faithful reconstructed capsule (or needs original
  sign/weight structure for downstream algebra).
- Keep `fit_amplitudes=False` for sanitization pipelines where erasing
  additive spread-spectrum content matters more than preserving branch
  amplitudes. For weighted capsules in that setting, unit-weight rebuilding
  still preserves decoded concept names/Top-1 in these trials but changes the
  continuous vector.
- Neither setting is a universal steganography defense or an authentication
  mechanism; CRC32 remains corruption detection only.

## Caveats

Owner-run synthetic results on one Android/Termux VM, fixed seeds, 10 trials
per cell, one `d/M/K` per block, unit-unitary codebook, and Gaussian probe
codes. The stego probe uses a specific spread-spectrum construction from the
Stage-1 gate; other payloads, nonlinear encodings, and real embeddings may
behave differently. `fit_amplitudes=True` uses ridge 1e-9, which leaves
~1e-9-level reconstruction residual. Not independently replicated.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/weight_preserving_reconstruction.py
```
