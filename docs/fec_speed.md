# GF(256) FEC speedup: inner-dimension GF matmul and systematic fast path

Date: 2027-01-01. Script: `benchmarks/fec_speed.py`. Raw rows:
`benchmarks/fec_speed_results.jsonl`.

## Question

The Reed-Solomon FEC implementation (`docs/ntp_erasure_fec.md`) is pure
Python/NumPy. `_gf_mat_mul` previously looped over output rows and inner
columns (`rows * inner` Python iterations, each a vector XOR over shard bytes),
and every decode recomputed the selected generator-row inverse and performed a
GF matrix multiply even when all `k` original data shards were present. How
much can basic algorithmic changes speed up encode/decode without changing
any wire bytes or outputs?

## Changes

1. **Inner-dimension broadcast GF(256) matmul** (`_gf_mat_mul`): loop over the
   inner dimension `t` only, broadcasting `_MUL[a[:, t][:, None],
   b[t][None, :]]` across the output matrix. Python loop count drops from
   `rows * inner` to `inner`; results are verified bit-exact against the
   legacy row-oriented reference in tests and benchmark.
2. **Systematic data-only fast path** (`_reconstruct_bytes`): if the selected
   `k` shards are exactly indices `0..k-1` (all original data shards present),
   concatenate them directly; no generator inverse or GF matmul is needed.
3. **Bounded selected-inverse cache** (`_selected_inverse`, `lru_cache(128)`):
   caches the read-only inverse of selected generator rows by
   `(data_shards, parity_shards, indices)`.

## Benchmark protocol

Four `(k, m, shard_size)` configs, deterministic random payload bytes,
generator matrix warmed once (its `(k, m)` cache build is excluded from warm
encode time), GF matmul timed on dense random operands of encode shape
`(m, k) x (k, shard_size)` and decode shape `(k, k) x (k, shard_size)`
against the inline legacy reference. Decode timings use real `NTF1` packets:
data-only (`0..k-1`), repeated mixed subset (`0..k-m-1` + all parity), and
24 varied random `k`-of-`k+m` subsets (cycled to 96 calls). Every
reconstruction was asserted equal to the original payload.

Owner-run synthetic microbenchmark on one host; wall-clock timings depend on
CPU, Python/NumPy versions, and system load. Not independent replication.

## Results

| k | m | shard B | warm encode ms | encode MB/s | data-only decode ms | mixed decode ms (repeat) | varied subset decode ms | matmul speedup encode / decode |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 1024 | 0.443 | 18.51 | 0.031 | 0.715 | 0.713 | 0.87× / 1.19× |
| 16 | 16 | 256 | 0.771 | 5.31 | 0.052 | 0.823 | 0.828 | 2.03× / 2.01× |
| 32 | 32 | 128 | 1.485 | 2.76 | 0.097 | 1.625 | 1.666 | 3.29× / 3.31× |
| 64 | 64 | 64 | 3.020 | 1.36 | 0.190 | 3.627 | 3.286 | 5.84× / 5.84× |

- Dense GF matmul improves **2.0–5.8×** at 16/32/64-square generator shapes
  and is roughly flat/slightly slower (**0.87× encode-shape**) in the small
  4×8×1024 regime due to broadcast overhead over a large output width; decode
  shape there is 1.19× faster.
- Data-only decode is **0.031–0.190 ms**, ~8–23× faster than mixed recovery
  on the same payload (no GF inverse/multiply). This is the common no-erasure
  case for systematic packets.
- Mixed decode costs 0.72–3.63 ms per 4–8 KB payload on this host. The
  bounded inverse cache did not show a large timing difference between
  repeated and varied-subset loops here (inverse work is a minor share versus
  matmul/packet parsing); it remains bounded to 128 read-only matrices.

## Caveats

Microbenchmark only (4 configs, fixed random data, one host); absolute
numbers are not portable, and the small 8×4 dense matmul shows no speedup.
The systematic fast path assumes all `k` data shard indices are present and
validated by the caller (`FecShardSet.decode` / packet parser check lengths
and CRC); it changes no wire format or erasure tolerance. The inverse cache is
process-local and bounded (`maxsize=128`), so distinct erasure patterns can
evict entries. Pure-Python/NumPy GF arithmetic remains slower than native C
for large `k`; the benchmark verifies correctness of all timed outputs.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/fec_speed.py
```
