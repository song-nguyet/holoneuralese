# Reverse-mapped receiver codebook for cross-model Holo capsules / Đảo ánh xạ codebook nhận cho capsule Holo xuyên model

**Owner-run registered experiment · 2026-12-31**  
Protocol: [reverse-codebook preregistration](reverse_codebook_transfer_preregistration.md). The protocol and runner were pushed to both repositories' `main` branches before the sweep.

## Result in one sentence

Keeping MiniLM capsules native and mapping the E5 codebook backward did improve over no alignment, but it did not beat the centered forward map: on the registered SST-2/E5 cell, reverse mapping scored **7.94%** versus **9.13%**; paired change **−1.188 percentage points [95% CI −2.141, −0.250]**. It remains far below E5 self-space at **86.83%**.

## Inputs and frozen split

- AG News: 7,600 unique ordered test sentences from `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`; text-pool SHA-256 `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
- SST-2: 872 unique validation sentence strings from `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`; labels and row IDs were not read; text-pool SHA-256 `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`.
- MiniLM: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- BGE: `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd`.
- E5: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`. E5 inputs use the query prefix, attention-mask mean pooling and L2 normalization from its [model card](https://huggingface.co/intfloat/e5-small-v2).
- The five NPZ input hashes, all pinned model revisions, runtime versions, seeds and pool fingerprints are recorded in the artifact metadata. Embeddings and texts remain outside Git.

Each of 50 replicates used nested paired-anchor sets of 256 and 512 rows. A 256-item candidate codebook was sampled outside the first 512 anchors, leaving 360 eligible SST-2 candidates. The same candidate IDs, role selections and weights were reused across conditions for each replicate. Map fitting never saw candidate rows.

## Conditions and measurement

For paired anchor matrices A (MiniLM) and B (receiver), fit anchor means `mu_A`, `mu_B`, and centered orthogonal row-vector Procrustes rotation R. The reverse condition uses `normalize((B_candidate - mu_B) @ R.T + mu_A)` as the decoder codebook; sender capsule vectors remain MiniLM vectors. Other conditions are MiniLM self-space, receiver self-space, unaligned MiniLM against the receiver codebook, uncentered forward Procrustes, and centered forward Procrustes.

The grid has three pairs (AG News/MiniLM→BGE, AG News/MiniLM→E5, SST-2/MiniLM→E5), two anchor counts, K={16,32,48}, 50 replicates and four capsule compositions per replicate/load. All scores use NTP encode/decode and `decode_all_residual(..., refine_passes=8)`. The full grid uses g4; the primary cell also uses f16 and i4. Bootstrap intervals resample 50 replicate means 10,000 times using seed 20261231. Since anchor counts are below dimension at 256 anchors, the implementation uses QR-reduced Procrustes and pairs deterministic QR nullspace completions. Logged centered cross-product rank was 255/384 at 256 anchors and 382/384 at 512 anchors for every pair/replicate.

## Registered primary result: SST-2 / E5 / 512 anchors / K=32

| Condition | Capsule Top-1 [95% CI] | Direct fp16-vector Top-1 | Mean paired cosine |
|---|---:|---:|---:|
| MiniLM self-space | 100.00% [100.00, 100.00] | 100.00% | 1.0000 |
| E5 self-space | 86.83% [83.86, 89.72] | 100.00% | 1.0000 |
| MiniLM unaligned | 2.77% [2.33, 3.23] | 97.83% | 0.2809 |
| MiniLM uncentered forward | 8.38% [7.62, 9.13] | 99.86% | 0.6001 |
| MiniLM centered forward | 9.13% [8.36, 9.92] | 99.80% | 0.7799 |
| Receiver codebook centered reverse | 7.94% [7.28, 8.63] | 99.77% | 0.6204 |

The preregistered reverse-minus-centered-forward contrast was **−1.188 pp [95% CI −2.141, −0.250]**. Only 19 of 50 paired replicate differences were positive and one was zero. The interval excludes zero on the negative side, so the tested reverse-codebook strategy is worse than the best forward baseline in this primary setting. It does not meet the registered +5 pp improvement criterion.

Reverse mapping was **+5.172 pp [4.391, 5.906]** above unaligned MiniLM, a descriptive secondary result. Against E5 self-space it was **−78.891 pp [−81.734, −75.984]**, far beyond the registered −5 pp non-inferiority margin. Thus moving the map to the codebook recovers some value over no alignment but does not make the capsule practically equivalent to a receiver-native capsule.

### Cross-pool check at 512 anchors / K=32 / g4

| Pool / receiver | Centered forward | Reverse codebook | Reverse − centered [95% CI] |
|---|---:|---:|---:|
| AG News / BGE | 10.52% [9.73, 11.30] | 10.08% [9.27, 10.91] | −0.438 pp [−1.594, +0.703] |
| AG News / E5 | 10.22% [9.52, 10.94] | 8.12% [7.44, 8.83] | −2.094 pp [−3.094, −1.109] |
| SST-2 / E5 | 9.13% [8.36, 9.92] | 7.94% [7.28, 8.63] | −1.188 pp [−2.141, −0.250] |

Reverse was below centered forward in 14 of the 18 tested pool × anchor × load point estimates. It improved on unaligned transfer at all three 512-anchor/K=32 pairs: +8.047 pp for BGE, +5.844 pp for AG News/E5 and +5.172 pp for SST-2/E5. These secondary cells are descriptive, without multiplicity adjustment.

At SST-2/E5, K=32, the precision sweep did not rescue the reverse strategy: centered-forward versus reverse Top-1 was 9.06% versus 7.73% for f16 and 8.09% versus 8.09% for i4 (rounded means). These are descriptive precision-cell results; only the g4 contrast was registered as primary.

## Interpretation

The experiment rejects the specific claim that applying the paired-anchor inverse map to the receiver codebook is a better practical transfer strategy than mapping sender vectors forward. It does support a narrower statement: reverse mapping can outperform unaligned cross-model lookup, while preserving almost-perfect isolated-vector identity (99.77% fp16 Top-1 here). Capsule recovery is still low, showing that near-perfect single-vector nearest-neighbor retrieval does not guarantee multi-role superposition recovery.

This is a direct falsification of one adaptation placement under these codebooks and loads. It does not prove that all receiver-side adaptation, nonlinear maps, learned maps, or retrieval protocols fail. Results are conditional on fixed English text pools with overlapping candidate subsets across replicates; this is not outside replication, arbitrary LLM hidden-state exchange, or a downstream agent-task evaluation.

## Wire and artifact accounting

At the primary cell, mean g4 frame size was 441.76 bytes. Shared-codebook IDs plus role weights use 80 bytes and are exact if both sides share the candidate order. Raw text plus weights averages 3,516 bytes and is exact under receiver string lookup. A direct fp16 vector batch uses 24,624 bytes. These are different-size identity baselines, not equal-bit-budget comparisons. A float32 384×384 rotation plus two 384-float means is 592,896 bytes if serialized; that one-time setup cost is not charged to the capsule frame.

The aggregate-only JSONL has 1 metadata row, 6,000 per-replicate cell rows, 120 summaries and 72 paired contrasts. SHA-256: `710f7dbf8b339e708ca09f548a98b6bd8d9ec17297d359a774ed9d10153483af`. No text, label, embedding vector or per-sentence prediction is included. The run completed in 490.58 seconds on the owner device.

## Reproduction

With the five pinned embedding NPZ files at `$TMPDIR`, run:

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python benchmarks/reverse_codebook_cross_model_transfer.py \
  --agnews-minilm "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --agnews-bge "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --agnews-e5 "$TMPDIR/e5_agnews_test_embeddings.npz" \
  --sst2-minilm "$TMPDIR/minilm_sst2_validation_embeddings.npz" \
  --sst2-e5 "$TMPDIR/e5_sst2_validation_embeddings.npz" \
  --bootstrap 10000 --bootstrap-seed 20261231 \
  --output benchmarks/reverse_codebook_cross_model_transfer_results.jsonl \
  --resume
~~~

Runner: `benchmarks/reverse_codebook_cross_model_transfer.py`. Aggregate artifact: `benchmarks/reverse_codebook_cross_model_transfer_results.jsonl`.

## Kết quả tiếng Việt

Giữ capsule MiniLM nguyên trong hệ tọa độ của bên gửi rồi ánh xạ codebook E5 ngược về MiniLM **tốt hơn truyền không căn chỉnh**, nhưng **không tốt hơn** ánh xạ Procrustes có tâm theo chiều thuận. Ở ô SST-2/E5 đã đăng ký (512 anchor, K=32, g4), phép đảo đạt **7,94%**, còn ánh xạ thuận đạt **9,13%**; chênh lệch ghép cặp là **−1,188 điểm phần trăm [KTC 95% −2,141 đến −0,250]**. Khoảng tin cậy nằm dưới 0, vì vậy giả thuyết rằng chuyển phép biến đổi sang codebook nhận sẽ cải thiện so với baseline thuận bị bác bỏ trong điều kiện này.

Phép đảo vẫn cao hơn baseline không căn chỉnh **5,172 điểm** [KTC 95% 4,391–5,906], nhưng thấp hơn E5 tự thân **78,891 điểm** [−81,734 đến −75,984], không đạt biên không-kém-hơn −5 điểm đã đăng ký. Vector fp16 riêng lẻ vẫn truy xuất gần hoàn hảo (99,77%), trong khi capsule nhiều vai chỉ đạt 7,94%. Điều đó cho thấy truy xuất vector đơn lẻ không bảo đảm giải mã chồng chập nhiều vai.

Ở 512 anchor/K=32, chiều reverse thấp hơn chiều thuận có tâm trong cả ba cặp: BGE −0,438 điểm, AG News/E5 −2,094 điểm và SST-2/E5 −1,188 điểm. Trong 18 tổ hợp pool/anchor/load, phép đảo có điểm thấp hơn chiều thuận ở 14 tổ hợp. Đây là nghiên cứu owner-run trên các pool văn bản tiếng Anh cố định, không phải tái lập độc lập hoặc chứng minh tương thích trạng thái ẩn LLM tổng quát. Kết quả bác bỏ riêng cách đặt phép căn chỉnh vào codebook nhận bằng phép đảo Procrustes đã thử; chưa bác bỏ mọi cách hiệu chỉnh phía nhận.
