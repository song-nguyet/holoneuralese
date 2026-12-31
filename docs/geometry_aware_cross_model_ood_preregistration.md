# Geometry-aware cross-model capsule transfer with an out-of-domain encoder

**Prospective protocol locked 2026-12-30 before E5 or SST-2 inference.** The prior MiniLM→BGE AG News result is known and motivates this follow-up; the new E5 and SST-2 outcomes have not been inspected.

## Question and falsifiable claim

Does regularized covariance-aware (whitened) Procrustes improve actual Holo capsule branch recovery over an orthogonal map when the source and receiver embedding geometries differ? Does any improvement hold with a third encoder and on a movie-review text pool outside AG News?

The primary contrast is whitened-Procrustes minus centered-orthogonal-Procrustes refine8 Top-1 for MiniLM→E5 on SST-2 validation, with 512 anchors, K=32, g4. A positive difference tests the geometric-map hypothesis. The registered materiality threshold is +5 percentage points. The second registered engineering comparison is whitened MiniLM→E5 versus E5 self-space, with a −5 pp non-inferiority margin.

## Pinned pools and encoders

- In-domain reference: the 7,600 unique AG News test texts from fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test; MiniLM and BGE embeddings are from the preceding registered study. AG News labels are not used.
- Out-of-domain pool: all 872 unique sentence strings in nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation. The ordered, length-prefixed UTF-8 text hash is 848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6; dataset-server response hash is 72d57f87db8f004856ab23a8d43f04036b74faa290b1668a4b6f8268765251a8. Only the sentence column is read; sentiment labels and row IDs are ignored.
- Sender: sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41.
- Receiver 1: onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd.
- Third encoder and primary receiver: intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52, full-precision model.onnx (SHA-256 4b8205be2a3c5fc53c6534d76a2012064f7309c162b806f2889c6ec8ec4fdcba, 133,093,468 bytes), BERT tokenizer vocab.txt (SHA-256 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3), mean pooling over the attention mask and L2 normalization. Prefix every E5 input with the literal text query colon followed by one space, as the model card recommends for symmetric similarity tasks. See the [E5 model card](https://huggingface.co/intfloat/e5-small-v2) and [GLUE/SST-2 dataset card](https://huggingface.co/datasets/nyu-mll/glue). Do not use its quantized ONNX file.
- All embeddings are 384-dimensional and normalized. Verify exact ordered text identity for every paired pool. Keep texts and vectors outside Git; publish aggregate metrics and hashes only.

## Frozen split and map methods

For each of 50 replicates, use a deterministic permutation of the pool with anchor_seed = 15300041 + 1000003*r. The first 256 and 512 rows form nested anchor sets. Draw one shared 256-row candidate codebook without replacement from the complement of the first 512 rows using candidate_seed = 17400007 + 1048573*r. This leaves 360 candidate-eligible SST-2 rows and ensures no anchor/candidate overlap.

Fit all maps only from each replicate's paired anchors:

1. unaligned: use MiniLM rows unchanged.
2. orthogonal: uncentered row-vector Procrustes, W = U @ Vt from SVD(A.T @ B).
3. centered_orthogonal: subtract anchor means, fit Procrustes on centered anchors, apply the rotation to centered held-out rows, then add the receiver anchor mean.
4. whitened_procrustes: center both anchor matrices. Let Cx=A.T@A/n, Cy=B.T@B/n, and Cxy=A.T@B/n. Regularize each covariance by adding 0.05 * trace(C)/d * I; apply symmetric inverse-square-root whitening, fit orthogonal Procrustes to Cx_reg^-1/2 @ Cxy @ Cy_reg^-1/2, then map with Cx_reg^-1/2 @ U @ Vt @ Cy_reg^1/2. Add the receiver mean to transformed held-out source rows. L2-normalize all mapped rows before capsule insertion.
5. receiver_self: use the receiver's own candidate vectors as the upper reference.

The covariance shrinkage coefficient is fixed at 0.05. No candidate rows or labels may be used to fit or tune a map or its shrinkage.

## Capsule run and endpoints

- Each pool/receiver pair uses the same candidate set, role selections and weights across all map conditions at a replicate.
- Candidate codebook size M=256; K={16,32,48}; four independent capsule compositions per replicate/load; weights U(0.5,1.0); Holo dimension 384; role namespace seed 2026.
- Use g4 for the full 50-replicate × anchor × load grid. At the primary SST-2/E5/512-anchor/K=32 cell, also evaluate f16 and i4 for all five conditions.
- Every score must come from a real NTP frame encode/decode and decode_all_residual(..., refine_passes=8).
- Primary endpoint: paired whitened-minus-centered-orthogonal branch Top-1, SST-2/E5/512/K=32/g4. Bootstrap the 50 replicate means 10,000 times with seed 20261231. A lower CI bound above 0 supports a positive effect; above +5 pp meets the registered materiality rule.
- Secondary non-inferiority endpoint: whitened MiniLM→E5 minus E5 self-space at the same cell, with −5 pp margin.
- Report all other pool/receiver/anchor/load cells descriptively, with paired bootstrap intervals. Secondary comparisons do not replace the primary decision.
- Report isolated-vector nearest-neighbor Top-1, paired cosine, anchor rank, precision, frame bytes and decode time. Also report exact shared-codebook IDs, raw UTF-8 lookup and direct fp16 vectors with their receiver assumptions and unequal wire sizes.

## Limits

The primary result is one English movie-review validation pool and one third encoder. Its bootstrap is conditional on this fixed 872-text pool; candidate subsets overlap across replicates. The AG News reference is a second domain but MiniLM/BGE results from that pool were already known when this follow-up was designed. Neither dataset tests free-form thought exchange, arbitrary LLM hidden states, multilingual transfer or agent task success. The E5 model is a pinned public ONNX artifact; independent external replication remains absent.



## Numerical implementation amendment (before full rerun)

The initial sweep stopped at replicate 26, AG News→BGE, 256 anchors: the
full 384×384 SVD of the whitened cross-covariance did not converge on this
rank-deficient anchor cell. No primary endpoint or accuracy summaries were
computed or inspected. The benchmark now computes the same whitened
orthogonal Procrustes objective by QR-reducing the two whitened anchor matrices,
then taking the SVD of the reduced cross-product. When anchors are fewer than
the embedding dimension, a deterministic QR completion pairs the
unidentified nullspaces. This is one explicit orthogonal Procrustes optimum. At 512 anchors the raw
paired cross-product has rank 382/384, leaving two directions completed by
the reduced SVD; the 256-anchor condition has the larger ambient nullspace and
uses the deterministic QR completion. The partial JSONL from the failed
implementation was overwritten before the
full sweep. The revised runner supports deterministic resume from complete
replicate checkpoints; any incomplete replicate is discarded and recomputed
with the amended QR method.
