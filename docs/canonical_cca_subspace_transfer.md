# Rank-truncated paired CCA for cross-model Holo capsules / CCA ghép cặp cắt hạng cho capsule Holo xuyên model

**Owner-run registered study · 2026-12-31**  
Protocol and numerical amendment: [frozen preregistration](canonical_cca_subspace_transfer_preregistration.md). The protocol, runner and numerical amendment were on both `main` branches before the complete rerun.

## Main finding

The registered primary rank, r=128, **did not improve** over centered-forward Procrustes. At SST-2/E5, 512 anchors, K=32, g4, `cca_r128` scored **6.92%** versus **9.13%**; paired change **−2.203 percentage points [95% CI −3.141, −1.234]**. A lower, preregistered descriptive rank, r=32, scored **16.41%**, or **+7.281 pp [6.062, 8.547]** over the same baseline. This secondary rank result is promising but is part of the unadjusted rank sweep, not the registered primary test.

## Inputs and protocol

- AG News: 7,600 ordered unique test sentences from `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`; ordered text SHA-256 `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
- SST-2: 872 validation sentences from `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`; labels and row IDs were not used; ordered text SHA-256 `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`.
- MiniLM sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- BGE receiver: `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd`.
- E5 receiver: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`; query prefix, attention-mask mean pooling and L2 normalization follow the [E5 model card](https://huggingface.co/intfloat/e5-small-v2).
- The full grid uses 50 paired replicates; nested anchor counts {256,512}; 256 held-out candidate vectors; K={16,32,48}; four role compositions per replicate/load; role namespace seed 2026. All conditions share candidate IDs, roles and weights. Candidate rows are excluded from model fitting. The full grid uses g4; the SST-2/E5/512/K=32 cell also uses f16 and i4 for all nine conditions.

CCA fits paired anchor means and regularized covariances `C + 0.05*trace(C)/384*I`. SVD of `Cx^-1/2 @ Cxy @ Cy^-1/2` yields paired canonical bases. Sender and receiver candidates are each projected into the first r shared canonical coordinates, zero-padded to the Holo dimension 384 and L2-normalized. The five fixed ranks are 32, 64, 128, 256 and 384. Controls are MiniLM self-space, receiver self-space, unaligned MiniLM and centered-forward orthogonal Procrustes. Every score uses NTP frame encode/decode and `decode_all_residual(..., refine_passes=8)`.

The initial full 384×384 CCA SVD stopped during replicate 27 because NumPy did not converge on a rank-deficient anchor fit. No score summaries were made or inspected. The partial checkpoint was discarded. Before the full rerun, the published amendment changed the numerical factorization to QR-reduce the whitened anchor matrices, SVD their reduced cross-product, and pair deterministic QR nullspace completions when the anchor count is below dimension. The full rerun completed all 50 replicates. This changes the numerical implementation only; it preserves the same CCA objective on anchor-supported directions.

## Registered primary result: SST-2 / E5 / 512 anchors / K=32 / g4

| Condition | Capsule Top-1 [95% CI] | Direct fp16-vector Top-1 | Mean paired cosine |
|---|---:|---:|---:|
| MiniLM self-space | 100.00% [100.00, 100.00] | 100.00% | 1.0000 |
| E5 self-space | 86.83% [83.86, 89.72] | 100.00% | 1.0000 |
| MiniLM unaligned | 2.77% [2.33, 3.23] | 97.83% | 0.2809 |
| Centered-forward Procrustes | 9.13% [8.33, 9.92] | 99.80% | 0.7799 |
| CCA r=32 | 16.41% [15.39, 17.41] | 93.44% | 0.6962 |
| CCA r=64 | 12.42% [11.56, 13.31] | 97.89% | 0.6106 |
| **CCA r=128, registered primary** | **6.92% [6.33, 7.52]** | **98.08%** | **0.4861** |
| CCA r=256 | 1.78% [1.48, 2.09] | 91.77% | 0.3003 |
| CCA r=384 | 0.83% [0.64, 1.03] | 67.94% | 0.1827 |

The fixed primary contrast, r=128 minus centered forward, was **−2.203 pp [95% CI −3.141, −1.234]**. Only 11 of 50 paired differences were positive. This rejects the registered r=128 improvement hypothesis and is below the +5 pp materiality threshold. CCA r=128 versus E5 self-space was **−79.906 pp [−82.950, −76.880]**, far outside the −5 pp non-inferiority margin.

The fixed rank sweep shows a sharp low-rank pattern. At r=32, the paired change over centered forward was **+7.281 pp [6.062, 8.547]**; at r=64 it was **+3.297 pp [2.031, 4.578]**. The higher ranks were worse: r=256 was −7.344 pp [−8.219, −6.484] and r=384 was −8.297 pp [−9.141, −7.453]. These rank contrasts were preregistered as descriptive but not multiplicity-adjusted, so r=32 requires a separate confirmatory study before it becomes a promoted primary method.

At SST-2/E5/K=32, the r=32 capsule result was stable across the preplanned wire precisions: g4 **16.41%** [15.39,17.41], f16 **17.05%** [16.03,18.11], and i4 **16.83%** [15.67,18.00]. This score gain coexists with lower isolated-vector Top-1 (93.44% versus 99.80% for centered forward) and lower paired cosine (0.6962 versus 0.7799). In this codebook task, higher single-vector similarity did not predict better superposed branch recovery.

## Cross-pool rank-32 check at 512 anchors / K=32 / g4

| Pool / receiver | Centered forward | CCA r=32 | Paired change [95% CI] |
|---|---:|---:|---:|
| AG News / BGE | 10.52% [9.73,11.31] | 26.08% [24.50,27.69] | +15.563 pp [+13.86,+17.28] |
| AG News / E5 | 10.22% [9.52,10.92] | 21.08% [20.02,22.23] | +10.859 pp [+9.73,+12.02] |
| SST-2 / E5 | 9.13% [8.33,9.92] | 16.41% [15.39,17.41] | +7.281 pp [+6.06,+8.55] |

CCA r=32 had a positive point estimate against centered forward in all 18 pool × anchor × load cells. These secondary contrasts are descriptive, without multiplicity adjustment. It still falls well short of receiver self-space: at the SST-2 primary pool/load, receiver self-space was 86.83%.

## Interpretation and limits

The registered r=128 method failed, while the prespecified descriptive r=32 variant performed better than centered forward at every tested 512-anchor/K=32 pair and in all 18 pool/anchor/load point estimates. The results suggest that preserving only the strongest 32 shared canonical directions can help this capsule decoder, even though it loses some isolated-vector nearest-neighbor accuracy. Increasing canonical rank sharply hurts measured capsule Top-1 in these pools. The unadjusted sweep is evidence for a rank-sensitive effect, not a final confirmatory result for r=32.

The CCA coordinates are data-dependent and need anchor calibration; each paired codebook is mapped from public model vectors using anchors. All methods still leave a very large gap to receiver self-space. This experiment does not show arbitrary LLM hidden-state interoperability, free-form thought exchange, multilingual transfer, downstream agent task success, or external reproducibility. The bootstrap is conditional on fixed English pools, and candidate subsets overlap across replicates.

## Artifact and reproduction

The aggregate-only JSONL has 1 metadata row, 9,000 per-replicate cells, 180 condition summaries and 126 paired contrasts. SHA-256: `267914eb7211590051b75206227d5eeae94a9d051abc7c996d386b26e4219fa4`. No source texts, labels, embedding vectors or per-sentence predictions are in the artifact. The full sweep took 855.35 seconds on the owner device; runtime versions and all five input NPZ hashes are in metadata.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python benchmarks/canonical_cca_subspace_transfer.py \
  --agnews-minilm "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --agnews-bge "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --agnews-e5 "$TMPDIR/e5_agnews_test_embeddings.npz" \
  --sst2-minilm "$TMPDIR/minilm_sst2_validation_embeddings.npz" \
  --sst2-e5 "$TMPDIR/e5_sst2_validation_embeddings.npz" \
  --bootstrap 10000 --bootstrap-seed 20261231 \
  --output benchmarks/canonical_cca_subspace_transfer_results.jsonl --resume
~~~

Runner: `benchmarks/canonical_cca_subspace_transfer.py`. Results: `benchmarks/canonical_cca_subspace_transfer_results.jsonl`.

## Kết quả tiếng Việt

Hạng CCA chính đã đăng ký, r=128, **không cải thiện** so với Procrustes có tâm. Ở SST-2/E5, 512 anchor, K=32, g4, CCA r=128 đạt **6,92%**, còn ánh xạ thuận đạt **9,13%**; chênh lệch ghép cặp **−2,203 điểm phần trăm [KTC 95% −3,141 đến −1,234]**. Chỉ 11/50 chênh lệch replicate dương. So với E5 tự thân, CCA r=128 thấp hơn **79,906 điểm**, ngoài xa biên không-kém-hơn −5 điểm. Vì vậy giả thuyết chính bị bác bỏ.

Phép quét hạng cố định cho thấy r=32 tốt hơn baseline thuận **7,281 điểm [KTC 95% 6,062–8,547]**, còn r=64 tốt hơn **3,297 điểm**. Các hạng cao kém hơn rõ rệt. r=32 là kết quả phụ đã được định trước nhưng chưa điều chỉnh cho nhiều phép so sánh; cần thí nghiệm xác nhận độc lập trước khi xem nó là phương pháp đã được xác nhận.

Ở K=32/512 anchor, r=32 đạt 16,41% trên SST-2/E5, 26,08% trên AG News/BGE và 21,08% trên AG News/E5; chênh lệch với ánh xạ thuận lần lượt là +7,281, +15,563 và +10,859 điểm. Dù vậy, E5 tự thân vẫn đạt 86,83%. CCA r=32 cũng có Top-1 vector fp16 thấp hơn baseline (93,44% so với 99,80%) và cosine thấp hơn (0,6962 so với 0,7799), nhưng Top-1 capsule cao hơn. Trong các pool và tải đã đo, độ tương đồng vector đơn lẻ không dự đoán đầy đủ chất lượng giải mã chồng chập.

Kết luận có giới hạn: giữ 32 hướng CCA chung là một tín hiệu hứa hẹn trong sweep này, còn hạng chính r=128 thất bại và khoảng cách với self-space vẫn lớn. Đây là nghiên cứu owner-run trên pool tiếng Anh cố định, không chứng minh trao đổi trạng thái ẩn LLM tổng quát hay tác vụ agent thực tế.
