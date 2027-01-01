# Confirmatory fixed-rank CCA transfer on BANKING77 / Xác nhận CCA hạng cố định trên BANKING77

**Prospective protocol locked 2027-01-01 before Banking77 embeddings or capsule outcomes are inspected.** The rank-32 result on AG News and SST-2 is known and motivated this holdout test. This study does not reuse those text pools.

## Question and claim

Does rank-32 paired CCA improve Holo multi-role branch recovery over centered-forward Procrustes on an unseen, non-review domain? The primary comparison is MiniLM→E5 on BANKING77 test, 512 anchors, K=32, g4. A positive paired difference supports replication of the previously observed low-rank effect; the registered materiality threshold is +5 percentage points. Also compare with E5 self-space using a −5 pp non-inferiority margin. MiniLM→BGE is a prespecified secondary receiver replication.

## Frozen pool and models

- Dataset: `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`, exactly 3,080 unique strings from the `text` field. The ordered, length-prefixed UTF-8 text hash is `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`; the dataset-server response SHA-256 is `71639440ceab80dffd23ac884ea997563b7eee1354220c1200d0465ea19741b0`. The 77 intent labels and row IDs are not read or used. BANKING77 is described as fine-grained banking customer-service queries; its test split has 3,080 rows in the [dataset card](https://huggingface.co/datasets/PolyAI/banking77/blob/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/README.md).
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- Primary receiver: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`. Use query prefix, attention-mask mean pooling and L2 normalization per the [E5 model card](https://huggingface.co/intfloat/e5-small-v2).
- Secondary receiver: `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd`, CLS pooling and L2 normalization.
- Publish model and pool hashes plus aggregate metrics only. Keep texts, labels and vectors outside Git.

## Split, CCA and conditions

Use 50 paired replicates with `anchor_seed = 15300041 + 1000003*r`. The first 256 or 512 permuted rows form nested anchor sets. Draw a shared 256-item candidate codebook from outside the first 512 anchors using `candidate_seed = 17400007 + 1048573*r`. Candidates never fit CCA or Procrustes.

Five conditions use the same candidate IDs, role choices and weights: MiniLM self-space; receiver self-space; unaligned MiniLM against receiver candidates; centered-forward orthogonal Procrustes; and rank-32 paired CCA. CCA uses paired anchor means and covariance regularization `C + 0.05*trace(C)/384*I`; QR-reduced SVD with deterministic nullspace completion produces the paired bases. Project each encoder's candidates onto the first 32 canonical axes, zero-pad to dimension 384, then L2-normalize. No candidate data or labels select or fit those axes.

## Capsule run and analysis

- Primary MiniLM→E5; secondary MiniLM→BGE; fixed grid: 50 replicates, anchor counts {256,512}, M=256, K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), role namespace seed 2026.
- Run g4 throughout. At the primary E5/512-anchor/K=32 cell, also run f16 and i4 for all five conditions.
- Every score uses actual NTP encode/decode and `decode_all_residual(..., refine_passes=8)`. Record capsule Top-1, direct fp16-vector Top-1, paired cosine, frame bytes and decode time.
- Primary interval: percentile bootstrap over 50 paired replicate differences, 10,000 resamples, seed 20270101. Report the point estimate and CI; a lower CI bound above zero is directional replication, and a point estimate of at least +5 pp is material replication.
- Compare rank-32 with E5 self-space at the primary cell against the −5 pp non-inferiority margin. Report BGE results as a secondary receiver replication, without changing the E5 primary decision.
- Exact shared-codebook IDs and raw UTF-8 lookup are unequal-size identity references, not equal-bit-budget controls.
- Planned artifact: 3,500 per-replicate cells, 70 summaries, 36 paired contrasts and one metadata row. It contains no source texts, labels, embeddings or per-sentence predictions.

## Limits

This is a new text pool and domain, but it uses the same three encoder checkpoints and owner-run environment. The test set labels are deliberately ignored; the endpoint is codebook identity recovery, not intent classification. The bootstrap is conditional on this fixed 3,080-string pool, and candidate subsets overlap across replicates. A positive result would support this rank-32 method for this measured setting, not prove general latent-state interoperability, agent-task utility, multilingual transfer or outside replication.
