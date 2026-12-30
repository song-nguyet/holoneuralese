# Learned sentence-embedding precision frontier / Biên precision trên sentence embedding học được

**Analysis-locked owner-run study · 2026-12-30**

The protocol was frozen in
[`learned_embedding_stsb_preregistration.md`](learned_embedding_stsb_preregistration.md)
before the full codebook/precision sweep. This is one pinned model and one
benchmark split, not an external reproduction.

## Sources and export / Nguồn và cách export

- Model: `sentence-transformers/all-MiniLM-L6-v2`, revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, float ONNX file
  `onnx/model.onnx`, SHA-256
  `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`.
  The model card describes 384-dimensional sentence embeddings and Apache-2.0
  licensing: [official model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Data: `sentence-transformers/stsb`, revision
  `ab7a5ac0e35aa22088bdcf23e7fd99b220e53308`, test split with 1,379 pairs.
  Both sentence columns were pooled and exact duplicate strings removed,
  leaving **2,552 candidates**. STS scores were not read by the exporter:
  [dataset card](https://huggingface.co/datasets/sentence-transformers/stsb).
- Runtime: ONNX Runtime Android AAR 1.32.0 `arm64-v8a`, C++ CPU API; AAR
  SHA-256 `8e8dbb412ed4939675a157702f0c1e3621b436a645af7f7244536ac20bfad628`.
  The [official installation guide](https://onnxruntime.ai/docs/install/)
  documents the Android AAR with native C/C++ headers and libraries.
- Tokenizer: pinned BERT vocabulary, uncased normalization and WordPiece;
  max sequence length 256. Actual STS-B pool max was 46 tokens (mean 14.377,
  including CLS/SEP). Output is attention-mask mean pooling followed by L2
  normalization. A 16-sentence check comparing dynamic length 13 with fixed
  length 256 padding had max absolute vector difference `9.27e-8` and mean
  cosine `1.000000`.
- Environment: Android ARM64/Termux, Python 3.14.10, NumPy 2.5.5. ONNX model
  was run locally; no provider token or hosted inference was used.
- Source response hash: `5e7bf6c42a846e3ae7b2977b181ccb82ccd28ddd223e8b1e8011b16541d0cbca`;
  local embedding NPZ hash: `e186225e53463f7640ec4bc026bc38e38fec9d370bc34d595f387de2f3c32047`.
  The NPZ and raw sentence texts remain outside the repository.

## Probe / Phép thử

- Learned candidate vectors: `d=384`, `M=256`. Loads `K={42,48,54,60}` give
  exact ratios `K log2(M)/d={0.875,1.0,1.125,1.25}`.
- 50 independently seeded candidate subsets; sampling is without replacement
  inside each 256-item subset and subsets may overlap within the fixed
  2,552-sentence pool. Each subset/load has four independent capsule draws.
- Role namespace seed `2026`; weights `U(0.5,1)`. The same four capsule
  compositions are encoded with f16, i4 and g4. Decoders are single, greedy
  and refine8. The primary contrast is paired g4−i4 refine8 branch Top-1 at
  K=48. Intervals are 10,000-resample percentile bootstrap over 50 subset
  groups, with capsule outcomes averaged inside each group.
- 800 source capsules × 3 precisions = 2,400 round-trips; 40,800 role
  decisions per precision/decoder.
- Byte references: shared-codebook direct value index + uint8 weight (role
  order known) and raw UTF-8 text + uint8 weight. Both return exact identity
  by construction; neither is a superposition encoder.

## Main result / Kết quả chính

| K (ratio) | f16 Top-1 [95% CI] | i4 Top-1 [95% CI] | g4 Top-1 [95% CI] | Paired g4−i4 |
|---|---:|---:|---:|---:|
| 42 (0.875) | 0.9812 [0.9648, 0.9950] | 0.9843 [0.9699, 0.9963] | 0.9763 [0.9587, 0.9910] | −0.80 pp [−2.57, +0.93] |
| 48 (1.000) | 0.7994 [0.7614, 0.8373] | 0.7221 [0.6841, 0.7602] | 0.7401 [0.7034, 0.7763] | **+1.80 pp [−2.32, +5.99]** |
| 54 (1.125) | 0.3786 [0.3539, 0.4053] | 0.3461 [0.3250, 0.3692] | 0.3551 [0.3387, 0.3725] | +0.90 pp [−1.44, +3.12] |
| 60 (1.250) | 0.2519 [0.2427, 0.2623] | 0.2470 [0.2373, 0.2569] | 0.2398 [0.2313, 0.2484] | −0.73 pp [−1.67, +0.26] |

At the registered primary K=48 cell, the g4−i4 interval includes zero and the
point estimate is below the preregistered +2 pp materiality threshold. The
result is **inconclusive**, not evidence of equivalence. The synthetic
50-codebook run's +6.86 pp boundary effect did not reproduce on this learned
sentence-codebook pool. g4's lower vector distortion still does not imply a
reliable Top-1 gain here.

## Fidelity and byte references / Độ trung thực và baseline số byte

| K | g4 cosine | i4 cosine | g4 frame bytes | i4 frame bytes | direct IDs bytes | raw UTF-8 bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.995358 | 0.991627 | 501.8 | 501.9 | 100 | 2,478 |
| 48 | 0.995319 | 0.991491 | 537.5 | 537.9 | 112 | 2,805 |
| 54 | 0.995414 | 0.991813 | 573.6 | 573.9 | 124 | 3,140 |
| 60 | 0.995270 | 0.991439 | 609.5 | 609.9 | 136 | 3,504 |

g4 improves whole-capsule cosine over i4 by about 0.0035–0.0039 at essentially
the same wire size. The shared-codebook direct-ID reference is about 4.5–5×
smaller than a g4 capsule and is exact by construction. Raw text is much larger
than the capsule. This is an actual byte-count comparison, not an equal-bit
comparison: the direct-ID receiver must already share the codebook and role
order. If the task is only to communicate identities from a shared candidate
set, the simple ID representation is a stronger rate/accuracy reference.
This probe does not measure other possible benefits of vector superposition,
such as algebraic composition or interoperability.

## Interpretation and limits / Diễn giải và giới hạn

**EN.** The synthetic boundary gain does not transfer to this one learned
sentence-embedding pool: the registered estimate is small and uncertain, while
the direct shared-codebook ID baseline uses far fewer bytes and preserves
identity exactly. The result narrows the claim to condition-dependent
quantization behavior. It does not establish performance across models,
languages, datasets, channel noise, or deployments. Subsets overlap and all
come from one fixed STS-B test pool; the bootstrap interval is conditional on
that pool. The model card does not establish that every sentence is absent
from the model's training corpora, although no STS score labels were used.

**VI.** Lợi ích g4 tại biên trong codebook tổng hợp không lặp lại trên pool
sentence embedding học được này: ước lượng đã đăng ký nhỏ và CI còn chứa 0,
trong khi baseline ID dùng codebook chia sẻ truyền ít byte hơn nhiều và giữ
đúng danh tính theo thiết kế. Vì vậy lợi ích lượng tử phụ thuộc điều kiện.
Kết quả không chứng minh khả năng tổng quát qua model, ngôn ngữ, dataset,
kênh nhiễu hay triển khai. Các subset có thể chồng lặp và đều lấy từ một pool
STS-B test cố định; CI chỉ có điều kiện trên pool đó. Model card không chứng
minh rằng mọi câu đều vắng mặt trong dữ liệu huấn luyện, dù phép thử không
dùng nhãn điểm STS.

## Reproduction / Tái lập

On Android ARM64 with `clang++`, NumPy and network access:

```sh
PYTHONPATH=src python benchmarks/export_minilm_stsb_test_embeddings.py \
  --output "$TMPDIR/minilm_stsb_test_embeddings.npz"
PYTHONPATH=src python benchmarks/learned_embedding_precision_frontier.py \
  --input "$TMPDIR/minilm_stsb_test_embeddings.npz" \
  --model-id "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41" \
  --dataset-id "sentence-transformers/stsb@ab7a5ac0e35aa22088bdcf23e7fd99b220e53308/test" \
  --codebooks 50 --capsules-per-cell 4 --bootstrap 10000 \
  --output benchmarks/learned_embedding_precision_frontier_stsb_results.jsonl
```

Raw aggregate rows: `benchmarks/learned_embedding_precision_frontier_stsb_results.jsonl`.
No sentence text or embedding vectors are included in that artifact.
