# Confirmatory rank-32 CCA transfer on BANKING77 / Xác nhận CCA hạng 32 trên BANKING77

**Prospective owner-run replication · 2027-01-01**  
Protocol was pushed to both `main` branches before embedding inference or capsule outcomes: [registered protocol](canonical_cca_r32_banking77_replication_preregistration.md).

## Result

Rank-32 paired CCA reproduced on a new, non-review text pool. At the registered MiniLM→E5 cell (512 anchors, K=32, g4), CCA reached **80.16% Top-1 [95% CI 78.14, 82.05]**, versus **33.02% [31.77, 34.28]** for centered-forward Procrustes. The paired difference was **+47.141 percentage points [95% CI +45.062, +49.188]**; all 50 paired replicate differences were positive. This exceeds the registered +5 pp materiality threshold.

CCA was also non-inferior to E5 self-space under the registered −5 pp margin: CCA minus E5 self was **−0.359 pp [95% CI −4.406, +3.719]**. The lower bound is above −5 pp. This is a result for identity retrieval in this one pool/load, not equivalence across all tasks or models.

## Pool and encoder provenance

- Dataset: `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`. The pinned test split contains 3,080 rows; every text string is unique. The dataset describes fine-grained banking customer-service queries and lists 77 intent classes. We used only `text`; labels and row IDs were ignored. See the [pinned BANKING77 dataset card](https://huggingface.co/datasets/PolyAI/banking77/blob/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/README.md).
- Ordered length-prefixed UTF-8 text SHA-256: `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`.
- Dataset-server response SHA-256: `71639440ceab80dffd23ac884ea997563b7eee1354220c1200d0465ea19741b0`.
- MiniLM: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, mean pooling.
- Primary receiver E5: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`, `query: ` prefix, attention-mask mean pooling and L2 normalization as specified by the [E5 model card](https://huggingface.co/intfloat/e5-small-v2).
- Secondary receiver BGE: `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd`, CLS pooling and L2 normalization.
- The three embedding NPZ hashes are in aggregate metadata. Exported model and tokenizer asset hashes are recorded here: MiniLM ONNX `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`; BGE ONNX `a2825cd804c4c2d144c517f493370170f871db75975bee55014cfc6eb358c857`, external data `aa8184d029db68ff515cc5254a2d5e57ec2a3a89c7479b14c61e0df19ea4006a`; E5 ONNX `4b8205be2a3c5fc53c6534d76a2012064f7309c162b806f2889c6ec8ec4fdcba`; shared vocab `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`; E5 tokenizer config `ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544`; E5 mean-pooling config `987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0`; ONNX Runtime Android 1.32.0 AAR `8e8dbb412ed4939675a157702f0c1e3621b436a645af7f7244536ac20bfad628`. Embeddings and text remain outside Git.

## Frozen experiment

For each of 50 deterministic replicates, paired anchor counts were 256 and 512. A shared 256-item candidate codebook was selected outside the first 512 anchor rows. Candidate items never fit the map. Each condition used the same candidates, role draws and weights within a replicate. Conditions were MiniLM self-space, receiver self-space, unaligned MiniLM, centered-forward orthogonal Procrustes, and fixed rank-32 paired CCA.

CCA uses paired anchor means, covariance regularization `C + 0.05 * trace(C)/384 * I`, QR-reduced SVD with deterministic nullspace completion, then the first 32 shared canonical axes. Both sender and receiver candidate vectors are projected into those axes, zero-padded to 384 dimensions and L2-normalized. The rank was fixed from the previous AG News/SST-2 study before this new dataset was evaluated.

The grid used K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), Holo dimension 384 and role namespace seed 2026. g4 was used throughout. The primary E5/512/K=32 cell also ran f16 and i4 for all five conditions. Every capsule result came through NTP encode/decode and `decode_all_residual(..., refine_passes=8)`. Percentile bootstrap intervals use 10,000 resamples of the 50 paired replicate means and seed 20270101.

## Primary E5 comparison

| Condition | Capsule Top-1 [95% CI] | Direct fp16-vector Top-1 | Mean paired cosine |
|---|---:|---:|---:|
| MiniLM self-space | 100.00% [100.00, 100.00] | 100.00% | 1.0000 |
| E5 self-space | 80.52% [77.14, 83.78] | 100.00% | 1.0000 |
| MiniLM unaligned | 2.08% [1.73, 2.44] | 83.22% | 0.2466 |
| Centered-forward Procrustes | 33.02% [31.77, 34.28] | 97.39% | 0.8717 |
| CCA rank 32 | **80.16% [78.14, 82.05]** | 97.92% | 0.9183 |

The primary +47.141 pp effect is far larger than the +5 pp criterion. CCA r=32 is nearly equal to E5 self-space in this registered cell, and the non-inferiority CI clears the −5 pp margin. The effect also survives the precision sweep: centered forward versus CCA r=32 was 34.23% versus 82.47% for f16, and 32.02% versus 78.75% for i4.

## Secondary BGE receiver replication

At BANKING77, 512 anchors, K=32, g4, MiniLM→BGE CCA r=32 reached **84.53% [82.97, 86.03]**, compared with **36.03% [34.56, 37.58]** for centered forward. Paired improvement was **+48.500 pp [95% CI +46.500, +50.562]**, positive in all 50 replicates. BGE self-space scored 98.92%; CCA minus self was **−14.391 pp [−16.266, −12.484]**, so it did not meet the registered E5-only non-inferiority condition. This supports the direction across a second receiver while preserving the large remaining BGE self-space gap.

At 512 anchors, the CCA vs centered-forward K sweep was:

| Receiver | K=16 | K=32 | K=48 |
|---|---:|---:|---:|
| E5 CCA r=32 | 94.81% vs 71.44% | 80.16% vs 33.02% | 24.18% vs 15.77% |
| BGE CCA r=32 | 95.19% vs 82.22% | 84.53% vs 36.03% | 25.58% vs 14.71% |

Every paired CCA-minus-centered point estimate in this receiver/load table was positive. Full anchor, load and paired intervals are in the JSONL artifact.

## Wire accounting and interpretation

At the primary E5 cell, both centered-forward and CCA r=32 used a mean g4 frame of **441.69 bytes**. Exact shared-codebook IDs plus role weights use 80 bytes; direct fp16 vectors use 24,624 bytes and achieved the isolated-vector scores shown above. These have unequal wire sizes and are identity references, not equal-bit-budget comparisons. Two float32 CCA bases plus two means would require 1,182,720 bytes if serialized; the measured capsule rows exclude this one-time setup.

This new-pool replication supports rank-32 CCA for the measured Banking77 identity-retrieval setting and shows a large improvement over centered Procrustes for both E5 and BGE. E5 CCA also meets the registered self-space non-inferiority margin at K=32. It is still an owner-run result with the same encoder families and Android inference environment; it is not independent external replication, intent-classification accuracy, free-form thought exchange, general LLM hidden-state interoperability or a downstream agent-task result. The bootstrap is conditional on this fixed test pool, and candidate subsets overlap across replicates.

## Artifact and reproduction

The aggregate JSONL contains 1 metadata row, 3,500 per-replicate cells, 70 summaries and 36 paired contrasts. SHA-256: `94a2f8ab60748348d9c9e35d38011abe299a9049b09557ec94aa92be5372a9d5`. No source text, labels, vectors, row IDs or per-sentence predictions are included.

First export MiniLM and the two paired receiver pools:

~~~sh
python benchmarks/export_minilm_stsb_test_embeddings.py \
  --dataset-id PolyAI/banking77 \
  --dataset-revision 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6 \
  --dataset-config default --split test --text-columns text \
  --padding-mode buckets --output "$TMPDIR/minilm_banking77_test_embeddings.npz"

python benchmarks/export_e5_paired_embeddings.py \
  --input "$TMPDIR/minilm_banking77_test_embeddings.npz" \
  --expected-rows 3080 \
  --expected-text-sha256 d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df \
  --output "$TMPDIR/e5_banking77_test_embeddings.npz"

python benchmarks/export_bge_paired_embeddings.py \
  --input "$TMPDIR/minilm_banking77_test_embeddings.npz" \
  --expected-rows 3080 \
  --expected-text-sha256 d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df \
  --dataset-id PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default \
  --split test --output "$TMPDIR/bge_banking77_test_embeddings.npz"
~~~

Then run the capsule sweep:

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python benchmarks/canonical_cca_r32_banking77_replication.py \
  --banking77-minilm "$TMPDIR/minilm_banking77_test_embeddings.npz" \
  --banking77-e5 "$TMPDIR/e5_banking77_test_embeddings.npz" \
  --banking77-bge "$TMPDIR/bge_banking77_test_embeddings.npz" \
  --bootstrap 10000 --bootstrap-seed 20270101 \
  --output benchmarks/canonical_cca_r32_banking77_replication_results.jsonl --resume
~~~

## Kết quả tiếng Việt

CCA ghép cặp hạng 32 đã lặp lại trên pool văn bản mới thuộc miền hỗ trợ ngân hàng. Ở ô MiniLM→E5 đã đăng ký (512 anchor, K=32, g4), CCA đạt **80,16% Top-1 [KTC 95% 78,14–82,05]**, so với **33,02% [31,77–34,28]** của Procrustes thuận có tâm. Chênh lệch ghép cặp là **+47,141 điểm phần trăm [KTC 95% +45,062 đến +49,188]**, cả 50/50 replicate đều dương và vượt xa ngưỡng thực tiễn +5 điểm đã đăng ký.

CCA không-kém-hơn E5 tự thân theo biên −5 điểm: chênh lệch CCA trừ E5 self là **−0,359 điểm [KTC 95% −4,406 đến +3,719]**, cận dưới vẫn cao hơn −5. Trên BGE, CCA đạt **84,53%** so với **36,03%** của baseline thuận, tăng **48,500 điểm [46,500–50,562]**; tuy nhiên còn thấp hơn BGE self **14,391 điểm**, nên không-kém-hơn self không được xác nhận cho BGE.

Kết quả này xác nhận mạnh phương pháp CCA r=32 trên pool Banking77 đã giữ lại ngoài nghiên cứu chọn hạng trước đó. Tuy vậy, đây vẫn là nghiên cứu owner-run trên task truy xuất identity, không phải phân loại intent, tái lập độc lập, hoặc bằng chứng về tương thích trạng thái ẩn LLM nói chung.
