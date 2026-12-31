# Geometry-aware cross-model capsule transfer / Truyền capsule xuyên model có hiệu chỉnh hình học

**Prospective owner-run study · 2026-12-31**  
Protocol and numerical amendment: [preregistration](geometry_aware_cross_model_ood_preregistration.md).

This follow-up tests whether covariance whitening can repair the cross-model Holo capsule failure observed with paired-anchor Procrustes. It compares MiniLM→BGE on AG News, adds E5-small-v2 as a third encoder, and tests MiniLM→E5 on SST-2 movie-review text.

## Pinned inputs

- AG News: 7,600 unique ordered test texts from fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test. Labels were not used. Ordered text pool SHA-256: 2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3.
- Out-of-domain pool: 872 unique SST-2 validation sentence strings from nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation. No sentiment labels or row IDs were used. Ordered text SHA-256: 848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6. Dataset-server response SHA-256: 72d57f87db8f004856ab23a8d43f04036b74faa290b1668a4b6f8268765251a8.
- MiniLM sender: sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41; ONNX SHA-256 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452.
- BGE receiver: onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd; BGE source NPZ SHA-256 cbae7b8bdaa60a29e2d19282bc61cb182a7863d39ca626a50a89a531600014c2.
- E5-small-v2 receiver: intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52; full-precision ONNX SHA-256 4b8205be2a3c5fc53c6534d76a2012064f7309c162b806f2889c6ec8ec4fdcba (133,093,468 bytes). Tokenizer vocabulary SHA-256 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3. E5 receives query-prefixed text, uses attention-mask mean pooling and L2 normalization, following the [E5 model card](https://huggingface.co/intfloat/e5-small-v2). The full-precision ONNX file was used; the quantized file was excluded.
- Runtime: Android ARM64, ONNX Runtime 1.32.0 C++ API; Python 3.14.10, NumPy 2.5.5. The E5 vectors were exported locally and are not stored in Git. All input NPZ files were checked for exact ordered-text equality.

Input NPZ SHA-256 values:

| Pool/model | SHA-256 |
|---|---|
| AG News / MiniLM | 4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f |
| AG News / BGE | cbae7b8bdaa60a29e2d19282bc61cb182a7863d39ca626a50a89a531600014c2 |
| AG News / E5 | d3b10993c749be1be548d0687afea9fe9ca7bfb34602235d88d2a103f6b8e541 |
| SST-2 / MiniLM | ce11f788ef0218683e3abc92b57cbd10848ff79a915f8fbf33498a1eebf6e5e4 |
| SST-2 / E5 | a9a9fe6151d92640261fa712443f2dbb71e2442dacb1ed32d8d3e701528f4181 |

## Method

The fixed grid uses 50 paired replicates, nested anchor counts {256,512}, an M=256 held-out receiver codebook drawn outside the first 512 anchors, role loads K={16,32,48}, and four capsule compositions per replicate/load. All conditions share role choices and weights. Each result passes through an actual NTP frame and refine8 residual decoding. The full grid uses g4; the primary SST-2/E5 cell also runs f16 and i4.

Five source conditions are compared: receiver self-space, unaligned MiniLM, uncentered orthogonal Procrustes, centered orthogonal Procrustes, and regularized whitened Procrustes. Covariance regularization is fixed at 0.05 times the mean feature variance. Maps use anchor rows only. No labels or candidate rows tune the transform.

The primary endpoint was fixed before E5 and SST-2 inference: whitened-minus-centered-orthogonal capsule refine8 Top-1 at SST-2/E5, 512 anchors, K=32, g4. CIs are percentile bootstrap intervals over 50 replicate means, with 10,000 resamples and seed 20261231. The registered material effect was +5 pp. The secondary non-inferiority margin against E5 self-space was −5 pp.

The initial full-matrix SVD stopped at a 256-anchor AG News→BGE cell because its cross-covariance was rank deficient. No accuracy results were inspected. The implementation was amended to compute the same orthogonal Procrustes objective with QR-reduced whitened anchor matrices and a deterministic QR completion for the ambient nullspace when anchors are fewer than dimension. At 512 anchors the raw paired cross-product had rank 382/384, leaving two directions completed by the reduced SVD. A map-only numerical pass converged for all 300 pair/replicate/anchor fits. The full 50-replicate experiment was then run with this published amendment and resumable checkpoints.

## Primary result: SST-2 MiniLM→E5

At the registered primary cell, whitening raised paired mean cosine from 0.7799 to 0.8484 versus centered Procrustes. Yet Top-1 fell from 9.13% to 5.03%, and isolated fp16-vector Top-1 fell from 99.80% to 93.39%.

| Condition | Capsule Top-1 [95% CI] | Direct fp16 vector Top-1 | Paired cosine |
|---|---:|---:|---:|
| E5 self-space | 86.83% [83.94, 89.75] | 100.00% | 1.0000 |
| MiniLM unaligned | 2.77% [2.33, 3.22] | 97.83% | 0.2809 |
| MiniLM orthogonal | 8.38% [7.63, 9.09] | 99.86% | 0.6001 |
| MiniLM centered orthogonal | 9.13% [8.33, 9.92] | 99.80% | 0.7799 |
| MiniLM whitened Procrustes | 5.03% [4.39, 5.70] | 93.39% | 0.8484 |

The registered paired contrast was **−4.09 pp [95% CI −4.94, −3.25]** for whitened minus centered orthogonal. Only 5 of 50 replicate differences were positive and 2 were zero. This is opposite the registered +5 pp improvement claim; the interval lies below zero.

Whitened versus E5 self-space was **−81.80 pp [−84.70, −78.81]**, far outside the registered −5 pp non-inferiority margin. Whitening did not preserve practical capsule transfer.

## Cross-domain and third-encoder checks

The secondary results also favored centered orthogonal Procrustes over whitening. These intervals are descriptive and are not multiplicity-adjusted:

| Pool / receiver | Centered orthogonal Top-1 | Whitened Top-1 | Whitened − centered [95% CI] |
|---|---:|---:|---:|
| AG News / BGE | 10.52% | 7.33% | −3.19 pp [−4.16, −2.27] |
| AG News / E5 | 10.22% | 5.06% | −5.16 pp [−5.94, −4.38] |
| SST-2 / E5, primary | 9.13% | 5.03% | −4.09 pp [−4.94, −3.25] |

At SST-2/E5, K=32, increasing anchors from 256 to 512 raised centered-map Top-1 from 5.17% to 9.13% and whitened-map Top-1 from 3.14% to 5.03%. At 512 anchors, the load sweep for centered versus whitened was 26.16%/12.75% at K=16, 9.13%/5.03% at K=32, and 4.79%/2.89% at K=48. Whitening remained worse at each measured load.

At the primary cell, precision changes did not rescue whitening:

| Precision | Centered orthogonal | Whitened Procrustes |
|---|---:|---:|
| f16 | 9.06% [8.25, 9.89] | 5.34% [4.77, 5.94] |
| i4 | 8.09% [7.38, 8.83] | 4.80% [4.28, 5.31] |
| g4 | 9.13% [8.33, 9.92] | 5.03% [4.39, 5.70] |

The whitening transform increases average paired cosine on SST-2 while reducing direct nearest-neighbor identity recovery. Cosine alone therefore overstates the useful alignment for this codebook task. The failure appears before or alongside superposition, not only in quantization.

## Wire accounting

At SST-2/E5/K=32, mean g4 capsule frame size was 441.68 bytes. Shared-codebook IDs plus role weights use 80 bytes and are exact by construction under a shared candidate order. Raw UTF-8 text plus weights averages 3,516 bytes and is exact under receiver-side string lookup. Direct fp16 vectors use 24,624 bytes and give the isolated-vector scores above. These are unequal-size identity baselines, not equal-bit-budget tests.

A serialized 384×384 float32 map plus source and receiver mean vectors takes 592,896 bytes. The experiment does not charge this one-time setup if both sides share model checkpoints and anchors and compute the map locally.

## Conclusion and limits

**EN.** The registered covariance-whitening hypothesis failed. On the primary out-of-domain SST-2→E5 capsule endpoint, whitening reduced Top-1 by 4.09 pp relative to centered Procrustes, with a 95% CI wholly below zero. It also reduced direct vector identity recovery despite higher paired cosine. The same direction appeared in AG News→BGE and AG News→E5. This rejects the tested whitening map as a practical repair for Holo cross-model superposition; it does not rule out every non-orthogonal or learned map. The remaining gap to receiver self-space is very large.

**VI.** Giả thuyết whitening hiệp phương sai đã đăng ký không được ủng hộ. Ở phép thử chính SST-2→E5 ngoài miền AG News, whitening làm Top-1 capsule giảm **4,09 điểm phần trăm** so với Procrustes có tâm; KTC 95% nằm hoàn toàn dưới 0. Whitening còn làm giảm khả năng truy xuất đúng của vector fp16 riêng lẻ dù cosine ghép cặp cao hơn. Cùng chiều kết quả xuất hiện ở AG News→BGE và AG News→E5. Kết quả bác bỏ phương pháp whitening đã thử như một cách sửa thực tiễn cho chồng chập capsule xuyên model; chưa bác bỏ mọi phép ánh xạ phi trực giao hay học được. Khoảng cách với BGE/E5 tự thân vẫn rất lớn.

This is an owner-run study with overlapping candidate subsets from fixed pools. It is not external replication, multilingual coverage, arbitrary hidden-state exchange, or an agent-task evaluation.

## Reproduction

The AG News MiniLM/BGE source pools use the pinned exports documented in the [prior capsule-transfer report](cross_model_capsule_transfer_agnews.md). Export SST-2 MiniLM vectors, then E5 vectors for both pools:

~~~sh
python benchmarks/export_minilm_stsb_test_embeddings.py \
  --dataset-id nyu-mll/glue \
  --dataset-revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c \
  --dataset-config sst2 --split validation --text-columns sentence \
  --padding-mode buckets \
  --output "$TMPDIR/minilm_sst2_validation_embeddings.npz"

python benchmarks/export_e5_paired_embeddings.py \
  --input "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --output "$TMPDIR/e5_agnews_test_embeddings.npz" \
  --expected-rows 7600 \
  --expected-text-sha256 2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3

python benchmarks/export_e5_paired_embeddings.py \
  --input "$TMPDIR/minilm_sst2_validation_embeddings.npz" \
  --output "$TMPDIR/e5_sst2_validation_embeddings.npz" \
  --expected-rows 872 \
  --expected-text-sha256 848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6
~~~

Then run the full geometry-aware sweep:

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python benchmarks/geometry_aware_cross_model_ood.py \
  --agnews-minilm "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --agnews-bge "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --agnews-e5 "$TMPDIR/e5_agnews_test_embeddings.npz" \
  --sst2-minilm "$TMPDIR/minilm_sst2_validation_embeddings.npz" \
  --sst2-e5 "$TMPDIR/e5_sst2_validation_embeddings.npz" \
  --bootstrap 10000 --bootstrap-seed 20261231 \
  --output benchmarks/geometry_aware_cross_model_ood_results.jsonl \
  --resume
~~~

Aggregate artifact: benchmarks/geometry_aware_cross_model_ood_results.jsonl  
SHA-256: 33813527fd0a38c9220fd75c45ba36c7662a16ce5fc4de98b461590596cdfe4c  
Rows: 1 metadata + 5,000 per-replicate cells + 100 summaries + 54 paired contrasts. No texts, labels or embedding vectors are included.

