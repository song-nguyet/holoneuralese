# Learned-embedding precision probe / Protocol đo trên embedding học được

**Android-native export and evaluation harness; protocol pinned for MiniLM + STS-B test.**

## Export method / Phương pháp export

Python ML wheels are not installed in this Termux environment. The model was
therefore exported locally through the pinned ONNX Runtime Android ARM64 AAR
and a small C++ runner, with no inference-provider token or cloud inference.
The separate exporter is
[`benchmarks/export_minilm_stsb_test_embeddings.py`](../benchmarks/export_minilm_stsb_test_embeddings.py);
the native runner is
[`benchmarks/android_minilm_onnx_runner.cpp`](../benchmarks/android_minilm_onnx_runner.cpp).

## Input contract / Định dạng đầu vào

Create an NPZ containing:

- `embeddings`: a finite `[N,d]` numeric matrix, one row per candidate. The
  script L2-normalizes every row and requires `N >= 256`, even dimension, and
  `d >= 16`.
- Optional `texts`: a one-dimensional Unicode array aligned row-for-row with
  `embeddings`. It enables a raw UTF-8 text byte baseline. Do not use an object
  array; the script loads NPZ files with pickle disabled.

The command also requires a pinned model identifier/revision and dataset
identifier/split. Those identifiers are recorded with the NPZ SHA-256. The
precision harness never downloads a model and never infers provenance from
vector shape; the pinned exporter is a separate script.

```sh
PYTHONPATH=src python benchmarks/learned_embedding_precision_frontier.py \
  --input learned_vectors.npz \
  --model-id 'sentence-transformers/all-MiniLM-L6-v2@PINNED_REVISION' \
  --dataset-id 'DATASET@REVISION/SPLIT'
```

## Locked probe / Phép thử

The script samples 50 independently seeded candidate subsets of `M=256`
vectors from the supplied pool. Subsets may overlap. Each subset gets four
independently sampled capsule compositions at each of four loads, computed
from `K log2(M)/d` ratios `{0.875,1.0,1.125,1.25}`. Within a subset/load, the
same capsules are encoded as f16/i4/g4 and scored by single, greedy and
refine8 decoders. The main reported precision contrast is paired g4−i4
refine8 Top-1 at the nearest realized ratio to 1.0.

Bootstrap intervals are conditional on the fixed input pool and describe
seeded subset variation; overlapping subsets do not amount to independent
datasets, models, or external reproduction. Report all four loads and the
actual realized K/ratio because K is rounded for model dimensions that do not
divide evenly by eight.

## Byte baselines / Baseline số byte

Two transparent references are reported beside capsule frame size:

1. **Shared-codebook direct IDs:** role order is known; each branch transmits
   one codeword-index byte and one uint8 weight, plus a 16-byte header. This
   sends exact identities by address and is not a superposition encoding.
2. **Raw UTF-8 text:** when `texts` is supplied, each branch transmits a
   two-byte text length, the original UTF-8 text and one uint8 weight, plus
   the same header. This baseline does not assume the receiver shares the
   embedding codebook.

Both direct references recover identity by construction, so their Top-1 is
not evidence of semantic retrieval. Their actual byte counts expose the
tradeoff; the report must state the receiver assumptions and must not call
unequal payload sizes an equal-bit-budget comparison.

## Current status / Trạng thái

The pinned exporter produced a local 2,552 × 384 NPZ from 1,379 STS-B test
pairs; benchmark labels were not used to construct the vectors. The NPZ stays
in temporary storage and is not committed. The 50-subset × 4-capsule sweep is
complete; the analysis and raw aggregate artifact are in
[`learned_embedding_precision_frontier_stsb.md`](learned_embedding_precision_frontier_stsb.md)
and `benchmarks/learned_embedding_precision_frontier_stsb_results.jsonl`.
This single model/split remains a bounded evaluation, not external replication.
