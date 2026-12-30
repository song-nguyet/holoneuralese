# Learned-embedding STS-B probe / Đăng ký phép thử embedding STS-B

**Analysis-locked before embedding inference · 2026-12-30**

This is a single-model, single-dataset study of retrieval over real sentence
embeddings. It does not score semantic similarity or use STS-B labels. The
candidate strings come only from the held-out `test` split of the
`sentence-transformers/stsb` dataset; both sentence columns are pooled and
exact duplicate strings are removed in first-seen order.

## Pinned sources / Nguồn đã pin

- Model: `sentence-transformers/all-MiniLM-L6-v2`, Hub revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, standard float ONNX graph
  `onnx/model.onnx` (SHA-256 recorded by the export script). The public model
  card identifies a 384-dimensional sentence embedding and Apache-2.0
  licensing: [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Data: `sentence-transformers/stsb`, revision
  `ab7a5ac0e35aa22088bdcf23e7fd99b220e53308`, split `test` (1,379 pairs;
  sentence strings are deduplicated before embedding):
  [dataset card](https://huggingface.co/datasets/sentence-transformers/stsb).
- Android inference: ONNX Runtime Android AAR 1.32.0, `arm64-v8a`; the
  exporter and runner verify downloaded file hashes. ONNX Runtime's Android
  distribution exposes C/C++ headers and the ARM64 shared library:
  [official install instructions](https://onnxruntime.ai/docs/install/).

## Frozen method / Phương pháp đã khóa

- Tokenize with the pinned model's BERT vocabulary, uncased BERT normalization
  and WordPiece. Truncate at 256 WordPieces, add CLS/SEP, mask pads.
- Run the pinned float ONNX model on CPU and mean-pool token hidden states
  using the attention mask, then L2-normalize to 384 dimensions. No quantized
  model or provider-side inference is used.
- Candidate codebook size `M=256`; dimensions `d=384`; role namespace seed
  `2026`; weights `U(0.5,1)`; codeword indices sampled without replacement
  within each capsule.
- Loads `K={42,48,54,60}`, giving ratios
  `K log2(M)/d={0.875,1.0,1.125,1.25}`.
- 50 independently seeded codebook subsets, sampled without replacement
  inside each subset but with overlap allowed between subsets; four capsule
  compositions per subset/load. Subset and capsule seed formulas are recorded
  in the runner/harness.
- Each capsule is round-tripped through f16/i4/g4 and scored by single, greedy
  and refine8. Primary endpoint is paired g4−i4 refine8 branch Top-1 at K=48.
- Primary two-sided 95% percentile bootstrap CI resamples the 50 codebook
  subset groups, with four capsule draws averaged inside each group (10,000
  resamples). Positive benefit is supported if the lower bound is above 0;
  “material ≥2 pp” is used only if the lower bound exceeds +2 pp. CI including
  zero means inconclusive, not equivalence.
- Other loads, formats, decoders, cosine and frame size are reported as
  secondary/descriptive outcomes without multiplicity-adjusted claims.
- Also record actual byte counts for a direct shared-codebook index+weight
  baseline and (when text rows are provided) a raw UTF-8 text+weight baseline.
  These are identity references, not superposition methods; direct IDs assume
  a shared codebook and fixed role order.

## Limits / Giới hạn

This evaluates one English model and one benchmark test split, not multiple
models, languages, RF channels, or external replication. The 50 codebook
subsets can overlap and are sampled from one fixed text pool, so bootstrap
intervals describe subset-seed variation conditional on that pool; they do
not represent population uncertainty over datasets or models. The model card
does not establish that every test string is absent from its pretraining
corpora, although this experiment does not use the benchmark similarity
labels. Do not make broad semantic-capacity claims from this one probe.
