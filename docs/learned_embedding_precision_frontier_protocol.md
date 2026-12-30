# Learned-embedding precision probe / Protocol đo trên embedding học được

**Evaluation harness is ready; no learned-embedding run has been made in this checkout.**

## Why it is not a result yet / Vì sao chưa có kết quả

The local environment contains no learned-embedding vectors or cached model,
and it has no `onnxruntime`, `torch`, `transformers`, or
`huggingface_hub` installation. A Termux package lookup for ONNX Runtime also
failed at the selected mirror with HTTP 429. The existing repository contains
older scripts for model-backed embedding work, but their exported NPZ files
are not present here. Random or Bochner-generated vectors would not answer the
learned-embedding question, so this probe requires an actual embedding export.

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
script never downloads a model and never infers provenance from vector shape.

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

The harness has not been run because the required learned vectors are absent.
Upload the NPZ described above or provide a model/data source and this script
can produce the result artifact. Until then, there is no empirical claim here
about learned embedding codebooks.
