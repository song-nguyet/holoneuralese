# Early-stop multi-start restarts and near-boundary recovery

Date: 2026-12-31. Script: `benchmarks/restart_early_stop.py`. Raw rows:
`benchmarks/restart_early_stop_results.jsonl`.

## Question

The joint decoder's `restarts=R` option runs R deterministic random-order
greedy+refined starts after the confidence-ordered first start and keeps the
highest-energy solution. It previously skipped the loop only when the *first*
start was near-exact, and otherwise always scanned every restart. Once any
restart reaches the near-exact energy threshold (`(1 - 1e-6) * ||psi||^2`),
no remaining start can materially improve the fit. How much time does stopping
there save, does it preserve the selected solution, and how does the restart
budget affect the hard K=128 boundary?

## Change

During the restart loop in `_joint_decode_scores_prepared`, after an
improving start is accepted, break immediately when its least-squares energy
reaches `(1 - 1e-6) * total_energy` (same near-exact threshold used for the
initial skip). Deterministic random order generation and selection by
highest energy are unchanged. The benchmark's legacy full-scan reference is
produced by toggling the private `_EARLY_STOP_RESTARTS` flag (default `True`).

## Protocol

- Synthetic clean capsules: `d=1024`, `M=256` unit-unitary codebook (default
  seed), `K=128` (heuristic counting ratio 1.0), weights `U(0.5,1)`, fp16
  URI round-trip.
- `refine_passes=8`, restart budgets `R in {0,1,4,8,16}`, 12 fixed-seed
  trials/cell; each variant timed once per trial after one warmup call.
- Compare full-scan vs early-stop time, Top-1, concept/cosine equality.
- Owner-run synthetic timings on one Android/Termux VM; device/load-dependent,
  not independent replication.

## Results

| restarts R | full-scan ms | early-stop ms | speedup | mean Top-1 (both) | same solution | max cos diff |
|---:|---:|---:|---:|---:|---|---:|
| 0 | 168.41 | 163.07 | 1.03x | 0.8262 | yes | 0.0 |
| 1 | 252.99 | 258.80 | 0.98x | 0.8262 | yes | 0.0 |
| 4 | 469.91 | 457.08 | 1.03x | 0.8685 | yes | 0.0 |
| 8 | 884.43 | 782.98 | **1.13x** | 0.9154 | yes | 0.0 |
| 16 | 1296.21 | 958.26 | **1.35x** | **0.9434** | yes | 0.0 |

All variants produced identical decoded concepts and cosines (`max cos diff
0.0`). Increase in restart budget recovered hard boundary trials: mean Top-1
rose from 0.8262 (R=0) to 0.8685 (R=4), 0.9154 (R=8), and 0.9434 (R=16) in
this fixed 12-trial set. Early stop saves time only when a restart rescues the
capsule early; for R≤4 the savings are within timing noise.

## Interpretation

- Use `restarts > 0` when near-boundary accuracy matters more than runtime;
  R=16 substantially improved this fixed K=128 set, and early stop lowers its
  cost (1.35x at R=16) without changing the chosen solution.
- Early stop cannot make a hopeless trial faster when no restart reaches
  near-exact; in those cases all R starts still run.
- The restart loop remains heuristic multi-start; it is not a global-optimum
  guarantee. Results are one fixed seed set and do not establish capacity for
  learned codebooks or noisy channels.

## Caveats

Owner-run synthetic study, 12 fixed-seed trials/cell, one K/d/M, clean equal
weights, fp16 round-trip; timings ran under shared host load and are noisy.
The near-exact threshold allows a theoretical energy shortfall of ≤1e-6
relative to a hypothetical slightly better start; observed concepts/cosines
were identical here. Higher R increases worst-case latency (R+1 starts); MCP
and CLI already expose `restarts` up to 64.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/restart_early_stop.py
```
