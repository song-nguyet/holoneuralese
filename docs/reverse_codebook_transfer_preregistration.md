# Reverse-mapped receiver codebook for cross-model Holo capsules

**Protocol locked 2026-12-31 before this experiment is run.** This is a follow-up to the completed geometry-aware MiniLM→BGE/E5 study. Its prior outcomes and the embedding pools are known; the reverse-codebook outcomes below are not inspected.

## Question and falsifiable claim

Can cross-model retrieval improve when the sender's MiniLM capsule stays in its native coordinate system and only the receiver's candidate codebook is mapped back into that system? This differs from the earlier forward-map condition, which transforms every sender vector into receiver coordinates before capsule composition.

The primary contrast is reverse-codebook minus centered-forward Procrustes capsule refine8 Top-1 at SST-2/E5, 512 anchors, K=32, g4. The materiality threshold is +5 percentage points. The secondary engineering comparison is reverse-codebook versus E5 self-space, with a −5 pp non-inferiority margin. A positive but smaller effect is evidence of a relative gain, not practical equivalence to receiver self-space.

## Frozen inputs and split

- AG News: the 7,600 unique ordered test sentences from `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`.
- SST-2: all 872 unique sentence strings in `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`. Sentiment labels and row IDs are not loaded or used.
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- Receivers: `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd` and `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`.
- The E5 embedding procedure uses query-prefixed input, attention-mask mean pooling and L2 normalization, per the [pinned model card](https://huggingface.co/intfloat/e5-small-v2). Input text order and all paired text strings must match exactly. Keep embeddings and source text outside Git; publish hashes and aggregate outputs only.
- Each of 50 replicates uses `anchor_seed = 15300041 + 1000003*r`. The first 256 or 512 rows of that permutation are anchors. A common 256-row candidate codebook is drawn from outside the first 512 rows using `candidate_seed = 17400007 + 1048573*r`. The candidate rows are not used to fit a transform. The SST-2 candidate-eligible pool has 360 rows.

## Conditions and transformation

Use paired anchor matrices A (MiniLM) and B (receiver), with row vectors. Fit means `mu_A`, `mu_B` and centered orthogonal Procrustes rotation `R` to minimize `||(A-mu_A) @ R - (B-mu_B)||_F`. Fit only on anchors.

Six conditions share candidate identities, capsule role selections and weights:

1. `minilm_self`: MiniLM capsule and MiniLM candidate codebook.
2. `receiver_self`: receiver capsule and receiver candidate codebook.
3. `minilm_unaligned`: MiniLM capsule and untransformed receiver codebook.
4. `minilm_orthogonal_forward`: uncentered anchor Procrustes maps MiniLM capsule rows forward; receiver codebook stays native.
5. `minilm_centered_forward`: `(A_candidate-mu_A) @ R + mu_B` maps MiniLM capsule rows forward; receiver codebook stays native.
6. `receiver_codebook_centered_reverse`: leave MiniLM capsule rows unchanged and map receiver candidates as `(B_candidate-mu_B) @ R.T + mu_A`.

Normalize candidate vectors after a map. Use QR-reduced Procrustes SVD; when anchors are fewer than dimensions, pair deterministic QR nullspace completions. This is one reproducible optimum on directions the anchor data cannot identify.

## Capsule experiment and analysis

- Evaluate MiniLM→BGE on AG News, MiniLM→E5 on AG News, and MiniLM→E5 on SST-2.
- Fixed grid: 50 paired replicates, anchor counts 256 and 512, codebook size M=256, K={16,32,48}, four capsule compositions per replicate/load, role namespace seed 2026 and weights drawn uniformly from [0.5,1.0].
- Run g4 throughout. At the primary SST-2/E5/512-anchor/K=32 cell, also run f16 and i4 for all six methods.
- Score actual NTP encode/decode followed by `decode_all_residual(..., refine_passes=8)`. Report branch Top-1, isolated-vector fp16 Top-1, paired cosine, frame bytes and decode time.
- Primary interval: percentile bootstrap over the 50 paired replicate differences, 10,000 resamples, seed 20261231. Positive CI indicates an improvement over centered-forward; the registered practical threshold is +5 pp. Report a separate reverse-minus-E5-self contrast against the −5 pp non-inferiority margin. Also report paired reverse-minus-uncentered-forward and reverse-minus-unaligned contrasts descriptively.
- Exact shared-codebook IDs and raw-text lookup are identity baselines under their stated shared lookup assumptions. Their wire sizes differ from capsule payloads and are not equal-bit-budget comparisons.
- Planned output: 6,000 per-replicate cell rows (including primary precision variants), 120 summaries and 72 paired contrasts, plus one metadata row. Store no embeddings, text, labels or per-sentence predictions.

## Interpretation limits

The bootstrap is conditional on each fixed text pool, and candidate subsets overlap across replicates. SST-2 is one English movie-review validation pool and E5 is one third encoder. The result tests identity retrieval in this Holo capsule implementation; it does not establish free-form thought exchange, arbitrary hidden-state compatibility, multilingual transfer or downstream agent task performance. This is an owner-run follow-up, not external replication.
