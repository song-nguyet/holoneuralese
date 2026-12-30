# Learned-embedding AG News follow-up / Đăng ký trước phép thử AG News

**Analysis-locked before the AG News embedding export and precision sweep · 2026-12-30**

## Question and scope / Câu hỏi và phạm vi

Does the g4-versus-i4 refine8 Top-1 difference at the learned-embedding
boundary observed on STS-B transfer to a distinct news-text pool when the
encoder and benchmark protocol are held fixed? This is a second-dataset
generalization probe, not an independent external reproduction or a second
model-family result. AG News was selected because the repository already has
a downstream study on this corpus; this follow-up tests codebook precision,
not the earlier routing endpoint.

## Pinned inputs / Dữ liệu đã pin

- Encoder: `sentence-transformers/all-MiniLM-L6-v2`, revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, ONNX SHA-256
  `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`.
- Dataset: `fancyzhx/ag_news`, revision
  `eb185aade064a813bc0b7f42de02595523103ca4`, config `default`, split `test`
  (7,600 rows), `text` column only. Rows are read in dataset order and exact
  duplicate strings are removed in first-seen order. No row filtering,
  balancing, label access, or score-based selection is allowed.
- The dataset card reports the license as unknown. Do not publish source text
  or embedding vectors; publish only aggregate benchmark output and source
  hashes. The test split and source revision are described in the
  [dataset card](https://huggingface.co/datasets/fancyzhx/ag_news).
- Use the same pinned Android ONNX Runtime ARM64 AAR, tokenizer, masked mean
  pooling, normalization, learned-embedding harness, seeds, byte baselines,
  and analysis as the completed STS-B experiment.

## Frozen benchmark and primary endpoint / Benchmark và endpoint chính

- Pool all unique test `text` strings and embed them locally with the pinned
  float ONNX graph. Keep the NPZ, texts, and vectors in temporary storage.
- Use `M=256`, `d=384`, ratios `{0.875, 1.0, 1.125, 1.25}` and therefore
  `K={42,48,54,60}`; 50 independently seeded candidate subsets and four
  capsule draws per subset/load; f16/i4/g4; single, greedy, and refine8.
- The one primary endpoint is paired g4−i4 refine8 branch Top-1 at K=48.
  Bootstrap the 50 subset-cluster means with 10,000 percentile resamples and
  seed `20261231`. Subsets may overlap within the fixed pool.
- Report all other loads, formats, decoders, cosine, latency, frame size, and
  direct shared-codebook ID / raw UTF-8 byte baselines as descriptive results.
  Direct baselines have exact identity by construction and are not
  superposition methods.
- Decision rule: a CI lower bound above zero supports a positive effect for
  this dataset/protocol; a lower bound above +2 percentage points is required
  to call it material. A CI crossing zero is inconclusive, not equivalence.
  A CI wholly below zero is evidence against g4 at this endpoint. Report the
  point estimate and CI even when the result is inconclusive.
- Do not change the endpoint, thresholds, seeds, or analysis after inspecting
  AG News embeddings or benchmark output.

## Limits / Giới hạn

The model is unchanged from the STS-B experiment, so this isolates a dataset
shift but does not establish cross-model generality. This remains an
owner-run study; codebook subsets overlap and the bootstrap is conditional on
one fixed AG News test pool. The AG News dataset card lists its license as
unknown. No raw text or vectors will be committed. A positive result would
support only this pinned model, split, and protocol; it would not show general
semantic capacity or arbitrary LLM hidden-state exchange.
