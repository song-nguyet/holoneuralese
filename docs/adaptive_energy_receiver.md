# Energy-gated low-SNR fallback for the robust capsule receiver

Date: 2026-12-30. Script: `benchmarks/adaptive_energy_receiver.py`. Raw rows:
`benchmarks/adaptive_energy_receiver_results.jsonl`.

## Question

`space_joint_receiver.py` showed that 4-sigma MAD winsorization plus joint
residual decoding helps clean, sparse impulse/burst/fade channels and AWGN
0 dB, but the joint decoder is **worse** than independent single-role decoding
under diffuse low-SNR AWGN (-6 to -10 dB), because wrong-branch cancellation
compounds errors. Can an opt-in energy gate select single-role decoding only
when the joint solution looks like selection-overfit noise, without hurting
clean/sparse channels?

## Rule and API

`channel_robust.decode_capsule_robust(..., energy_fallback_margin=m)` adds an
optional gate (disabled by default, so existing behavior is unchanged):

```text
noise_floor = min(1, K * log2(max(2, M)) / dim)
joint = decode_all_residual_report(..., refine_passes=refine_passes)
if explained_energy_fraction < min(1, noise_floor + m):
    fall back to independent decode_against_codebook per role on the same
    winsorized vector
```

The noise-floor term is the counting-bound ratio `K log2(M) / d` (a heuristic
for the energy that greedy/refined joint selection can fit from noise alone,
not a theorem). The fallback restores the single-role baseline; it does not
add FEC or recover SNR.

The same gate is exposed through the shared helper
`decode_roles_with_energy_fallback` (used by `decode_capsule_robust`), the CLI
`holoneuralese decode-all --energy-fallback-margin M`, and MCP
`holo_decode_all` argument `energy_fallback_margin` (0..1, optional). The CLI
and MCP responses include `energy_fallback_margin` and
`used_single_role_fallback`; `explained_energy_fraction` is recomputed for the
returned single-role concepts when fallback triggers. Default `None` leaves
existing behavior unchanged.

## Protocol

- Synthetic owner-run experiment, `d=1024`, unit-unitary codebook
  (`sample_unitary_codebook`, seed `20300102`), unit branch weights.
- Calibration pool: `M=128`, `K in {16, 48}` (seed base `771000000`).
- Held-out validation pool: `M in {128, 256}`, `K in {16, 48}`
  (seed base `991000000`).
- Scenarios: clean, cosmic impulse, 16-sample burst, 20% block fade, and AWGN
  at SNR `{-10, -8, -6, -4, -2, 0, 4}` dB; 15 trials/cell.
- Each trial measures single-role accuracy, joint `refine_passes=8` accuracy,
  and its `explained_energy_fraction` once; fallback accuracy for margins
  `{0.0, 0.05, 0.10, 0.12, 0.15, 0.20}` is evaluated from the same cached
  outcomes. Margin `0.15` was selected by highest calibration mean Top-1
  (smaller margin on exact ties), then evaluated on the held-out seeds.
- A separate API check calls `decode_capsule_robust(...,
  energy_fallback_margin=selected)` on 12 validation cases (3 scenarios × 4
  `(M,K)` cells) and compares with the offline rule; it found 0 mismatches.

## Results

### Calibration and held-out validation summary

Overall means across all 11 scenarios; AWGN means over the 7 AWGN SNR cells;
control means over clean/impulse/burst/fade.

| phase | method | overall Top-1 | AWGN mean Top-1 | control mean Top-1 |
|---|---|---:|---:|---:|
| calibration | single-role | 0.7671 | 0.6513 | 1.0000 |
| calibration | joint refine8 | 0.7717 | 0.6412 | 1.0000 |
| calibration | adaptive m=0.15 | **0.7922** | **0.6735** | 1.0000 |
| validation | single-role | 0.7515 | 0.6283 | 1.0000 |
| validation | joint refine8 | 0.7550 | 0.6150 | 1.0000 |
| validation | adaptive m=0.15 | **0.7760** | **0.6481** | 1.0000 |

### Validation by `(M, K)` (AWGN mean / control mean)

| M | K | AWGN single / joint / adaptive (m=0.15) | control single / joint / adaptive |
|---:|---:|---|---|
| 128 | 16 | 0.8369 / 0.8191 / **0.8458** | 1.0000 / 1.0000 / 1.0000 |
| 128 | 48 | 0.4776 / 0.4563 / **0.5079** | 0.9400 / 1.0000 / 1.0000 |
| 256 | 16 | 0.7893 / 0.7922 / **0.7976** | 1.0000 / 1.0000 / 1.0000 |
| 256 | 48 | 0.4093 / 0.3923 / **0.4409** | 0.9292 / 1.0000 / 1.0000 |

Control fallback rate was 0.0 for all non-AWGN scenarios at every tested
margin; joint refine8 remained 1.0000 on all validation controls, while
adaptive preserved that value. The gain is concentrated in low-SNR AWGN
cells where fallback triggers; at moderate/high SNR the gate normally leaves
the joint solution intact.

### Margin sensitivity (validation, held-out seeds)

| margin | overall Top-1 | AWGN mean Top-1 | control fallback rate |
|---:|---:|---:|---:|
| 0.00 (no margin) | 0.7550 | 0.6150 | 0.0000 |
| 0.05 | 0.7702 | 0.6389 | 0.0000 |
| 0.10 | 0.7774 | 0.6502 | 0.0000 |
| 0.12 | **0.7776** | **0.6505** | 0.0000 |
| 0.15 (selected) | 0.7760 | 0.6481 | 0.0000 |
| 0.20 | 0.7716 | 0.6410 | 0.0000 |

The calibration-selected 0.15 is slightly below 0.10-0.12 on held-out
aggregate (within sampling noise, 15 trials/cell), and at `M=256, K=48, AWGN
0 dB` margin 0.15 caused false fallback on ~40% of trials (adaptive 0.743 vs
joint 0.794); margin 0.10/0.12 avoided that while still falling back at
low SNR. The API intentionally has no universal default margin; callers
should validate one for their codebook, weight distribution and channel.

## Interpretation

- The gate turns the receiver's poor low-SNR behavior (joint worse than
  single-role) into approximately the single-role baseline at low SNR while
  keeping joint cancellation's large gains at higher SNR and on clean/sparse
  channels in this synthetic grid.
- It is a **selection rule**, not denoising or error correction: adaptive
  accuracy never exceeds single-role accuracy in the cells where fallback
  triggers, and at AWGN 0 dB it stays close to joint except when the gate is
  too aggressive.
- `noise_floor` is motivated by the counting-bound ratio but remains a
  heuristic. It does not account for unequal weights, correlated codebooks,
  different `M`/`K`/`d` ratios, or non-Gaussian diffuse noise.

## Caveats

Owner-run synthetic results on one Android/Termux VM, fixed seeds, 15
trials/cell, unit weights, unitary codebooks at `d=1024`; not independent
replication and not real RF/channel-trace validation. Only one margin grid
and a small set of SNRs/channels were tested; threshold selection was tuned on
the calibration seed set, and margin 0.15 was not the held-out optimum. The
adaptive rule adds an extra report/energy fit on every call when enabled
(runtime was not benchmarked separately). The fallback uses independent
`decode_against_codebook` ranking (signed cosine ordering), whereas the joint
decoder ranks by `|cosine|`; with negative weights their fallback semantics
differ. This is not a general low-SNR receiver guarantee or safety feature.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/adaptive_energy_receiver.py
```
