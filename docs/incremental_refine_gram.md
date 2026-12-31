# Incremental Gram/rhs updates in joint refinement

Date: 2026-12-31. Script: `benchmarks/incremental_refine_gram.py`. Raw rows:
`benchmarks/incremental_refine_gram_results.jsonl`.

## Question

Block-coordinate refinement in the joint decoder previously recomputed the
full K × K Parseval Gram matrix and rhs vector on every refinement pass after
only a subset of role picks changed. Can updating only the changed Gram
rows/columns and rhs entries preserve decoded results while reducing runtime
at high load?

## Change

In the refinement loop of `_joint_decode_scores_prepared`, after replacing
`f_bound[changed]` for the roles whose picks changed:

```text
fw_changed = conj(f_bound[changed]) * w
new_rows   = Re(fw_changed @ f_bound.T) / dim
gram[changed, :] = new_rows
gram[:, changed] = new_rows.T
rhs[changed]     = Re(fw_changed @ f_psi) / dim
solve (gram + ridge) coef = rhs
```

Initial solutions still build the full Gram once; restarts reuse the same
incremental path. No API or decoding threshold changed.

## Protocol

Owner-run synthetic clean capsules: `d=1024`, `M=256` unit-unitary codebook
(`seed=20301230`), equal unit weights, `K in {48, 96, 112, 128}`,
`refine_passes=8`, 3 fixed-seed trials/cell, 2 timed calls per variant/trial
(medians). The reference function in the script reproduces the previous
full-Gram-per-pass refinement loop. Decoded concept names and cosines are
compared on every call.

## Results

| K | full-refit ms | incremental ms | speedup | same concepts | max cosine diff |
|---:|---:|---:|---:|---|---:|
| 48 | 38.99 | 40.04 | 0.97x | yes | 0.0 |
| 96 | 67.20 | 66.29 | 1.01x | yes | 0.0 |
| 112 | 73.99 | 64.55 | **1.15x** | yes | 0.0 |
| 128 | 143.79 | 108.01 | **1.33x** | yes | 0.0 |

At low/moderate load the changed-role fraction is large enough (or fit cost
is small relative to the batched `irfft + matmul` scoring) that the speedup is
within timing noise. At high load (`K=112/128`), refinement keeps running
longer and changes fewer rows per pass, giving a clear 1.15-1.33x speedup.
Decoded concepts and cosines are identical in every measured call.

## Caveats

Owner-run synthetic timings on one Android/Termux VM, 3 trials × 2 timed calls
per cell, clean unit-unitary codebooks and equal weights; not independent
replication. The benchmark's legacy reference mirrors the previous loop but is
implemented inside the script; timing ratios are device/load-dependent. The
optimization preserves mathematical equivalence up to floating-point addition
order (measured max cosine diff 0.0 here; unit suite covers accuracy,
determinism, redaction/report consistency). Results do not change decoder
capacity or heuristic-confidence caveats.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/incremental_refine_gram.py
```
