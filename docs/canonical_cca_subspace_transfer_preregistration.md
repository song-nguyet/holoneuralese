# Rank-truncated paired CCA for cross-model Holo capsule transfer

**Protocol locked 2026-12-31 before the CCA capsule sweep.** The earlier Procrustes, whitening and reverse-codebook results are known. The CCA outcomes in this protocol have not been inspected.

## Question and hypotheses

Does a paired, anchor-fitted canonical correlation analysis (CCA) help cross-model Holo capsule recovery by discarding weak or unstable shared directions? The method places both the MiniLM candidate vectors and the receiver candidate codebook in the same CCA coordinate system. It is a different strategy from transforming only the sender or only the receiver codebook.

The primary endpoint is `cca_r128` minus centered-forward orthogonal Procrustes capsule refine8 Top-1 for SST-2/E5, 512 anchors, K=32, g4. The registered improvement threshold is +5 percentage points. The secondary engineering comparison is `cca_r128` versus E5 self-space at that same cell, with a −5 pp non-inferiority margin. The fixed ranks other than 128 are a descriptive rank sweep; they cannot replace the primary rank after outcomes are seen.

## Inputs and split

- AG News: 7,600 unique ordered test sentences from `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`.
- SST-2: 872 unique validation sentence strings from `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`. Do not read or use sentiment labels or row IDs.
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- Receivers: `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd` and `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`.
- Embeddings are 384-dimensional and L2-normalized. For E5, use query-prefixed input, attention-mask mean pooling and L2 normalization per the [E5 model card](https://huggingface.co/intfloat/e5-small-v2). Verify exact ordered-text identity across each pair. Keep source text and vector arrays outside Git; publish aggregate results and input hashes only.
- Use 50 paired replicates. Anchor permutation seed is `15300041 + 1000003*r`; the first 256 or 512 rows are nested anchor sets. Draw one shared 256-row candidate codebook outside the first 512 anchors with seed `17400007 + 1048573*r`. The candidates are excluded from every fit. SST-2 has 360 rows eligible outside the first 512 anchors.

## Fixed comparison conditions

Every condition shares the candidate identities, role selections and role weights within each replicate:

1. `minilm_self`: MiniLM capsule and MiniLM candidate codebook.
2. `receiver_self`: receiver capsule and receiver candidate codebook.
3. `minilm_unaligned`: raw MiniLM capsule against the raw receiver codebook.
4. `minilm_centered_forward`: centered paired-anchor orthogonal Procrustes maps MiniLM candidates into the receiver space; this is the primary baseline.
5. `cca_r32`, `cca_r64`, `cca_r128`, `cca_r256`, `cca_r384`: sender and receiver candidate vectors are projected into the first r paired canonical directions and zero-padded to the Holo dimension 384.

For centered anchor matrices X and Y, calculate `Cx=X.T@X/n`, `Cy=Y.T@Y/n`, and `Cxy=X.T@Y/n`. Regularize each covariance as `C + 0.05 * trace(C)/384 * I`. Compute the SVD `Cx_reg^-1/2 @ Cxy @ Cy_reg^-1/2 = U @ S @ V.T`. Project MiniLM as `(A_candidate-mu_A) @ Cx_reg^-1/2 @ U[:, :r]`; project the receiver as `(B_candidate-mu_B) @ Cy_reg^-1/2 @ V[:, :r]`. Zero-pad both to 384 dimensions and L2-normalize. Fit all means and bases on paired anchors only. Do not tune shrinkage, rank or feature directions using candidates or labels.

The regularized covariance permits 384 canonical axes even for 256 anchors. This deliberately includes ranks above the unregularized centered sample rank of at most 255, so held-out candidate retrieval can expose anchor overfit rather than hiding it. All rank settings use the same number of anchors and candidate identities within a replicate.

## Numerical implementation amendment (2026-12-31, before full rerun)

The initial sweep stopped during replicate 27 because the direct 384×384 SVD of the regularized whitened cross-covariance did not converge on a rank-deficient anchor fit. No summary or paired contrast was produced, and no cell Top-1 values were inspected. To use a numerically stable equivalent CCA factorization, the runner now QR-reduces the two whitened anchor matrices and takes the SVD of their reduced cross-product. If the reduced anchor width is below 384, it completes each side with a deterministic QR orthonormal complement; the added singular values are zero. This preserves the same CCA objective on anchor-supported directions and makes the fixed-rank nullspace behavior reproducible. The partial JSONL was discarded; the full sweep restarts from replicate zero under this amended runner and records the amendment in metadata.

## Capsule protocol and analysis

- Pairs: AG News/MiniLM→BGE, AG News/MiniLM→E5 and SST-2/MiniLM→E5.
- 50 replicates; anchor counts {256,512}; M=256; K={16,32,48}; four capsule compositions per replicate/load; weights U(0.5,1.0); role namespace seed 2026.
- Run g4 over the full grid. At the primary cell, also run f16 and i4 for all nine conditions.
- Score actual NTP frame encode/decode and `decode_all_residual(..., refine_passes=8)`. Report capsule Top-1, direct fp16-vector Top-1, paired cosine, frame bytes and decode time.
- Primary CI: percentile bootstrap over the 50 paired replicate differences, 10,000 resamples, seed 20261231. A positive lower bound supports improvement over centered forward; a point estimate of at least +5 pp is the registered material effect. Compare `cca_r128` with receiver self-space against the −5 pp non-inferiority margin.
- Compare each fixed CCA rank against centered-forward across all pool/anchor/load cells descriptively. Also report `cca_r128` versus unaligned transfer. Rank-sweep comparisons are not multiplicity-adjusted and do not change the primary decision.
- Exact shared-codebook IDs and raw UTF-8 string lookup are identity references under shared lookup assumptions; sizes differ from capsule frames and are not equal-bit-budget controls.
- Planned output: 9,000 per-replicate cells, 180 condition summaries, 126 paired contrasts and one metadata row. Store no source text, labels, embeddings or per-sentence predictions.

## Limits

The CCA model and rank sweep are owner-run on fixed English pools, with overlapping candidate subsets across replicates. SST-2 is one movie-review validation pool and only two receiver checkpoints are used. This tests candidate-identity recovery for a 384-dimensional Holo capsule; it does not establish free-form latent exchange, multilingual transfer, agent task success, or external reproducibility. The same anchors fit CCA and evaluate its canonical scores only through the separate held-out candidate codebook.
