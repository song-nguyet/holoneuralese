# Cross-model Holo capsule transfer: MiniLM → BGE / Truyền capsule xuyên model: MiniLM → BGE

**Preregistered owner-run study · 2026-12-30**

Protocol frozen before this sweep:
[`cross_model_capsule_transfer_agnews_preregistration.md`](cross_model_capsule_transfer_agnews_preregistration.md).
The study takes the repository's learned sentence embeddings through a full
multi-role Holo capsule: MiniLM sender vectors are mapped with paired-anchor
orthogonal Procrustes, composed by role, transmitted in NTP frames, then
decoded by a BGE-small receiver against a held-out BGE codebook.

## Pinned paired inputs / Đầu vào đã pin

- Corpus: 7,600 unique ordered texts from the test split of
  `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`.
  Only texts were used. Topic labels were not read by the experiment.
- Sender: `sentence-transformers/all-MiniLM-L6-v2`, revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; vector NPZ SHA-256
  `4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f`.
- Receiver: `onnx-community/bge-small-en-v1.5-ONNX`, revision
  `4a9a46c7b88fa408e650a571a1800243f26309bd`; CLS-pooled, normalized vector
  NPZ SHA-256 `cbae7b8bdaa60a29e2d19282bc61cb182a7863d39ca626a50a89a531600014c2`.
  The BGE base card reports 384 dimensions and MIT licensing
  ([BAAI model card](https://huggingface.co/BAAI/bge-small-en-v1.5)); its
  ONNX export specifies normalized CLS pooling
  ([ONNX export card](https://huggingface.co/onnx-community/bge-small-en-v1.5-ONNX)).
- Both files contain the exact same ordered text strings, checked row-by-row.
  All vectors are normalized and 384-dimensional. Raw text and vectors stay
  in temporary storage; the published JSONL contains aggregate metrics only.

## Frozen procedure / Quy trình đã khóa

- 50 paired replicates. For each replicate, anchor rows are drawn from a
  deterministic permutation; nested anchor counts are 256, 512, and 1,024.
  The 256-item candidate codebook is sampled from the complement of the
  largest 1,024-anchor set, so anchors and evaluated candidates do not
  overlap. The same candidate set, role selections, and weights are paired
  across anchor counts and controls.
- Fit `W = U @ Vt` from the SVD of `MiniLM_anchor.T @ BGE_anchor`; transform
  held-out MiniLM codebook rows by `x @ W`, then L2-normalize. Record the
  numerical rank of the cross-covariance.
- Compare three sender conditions against the same BGE candidate codebook:
  BGE self-space, unaligned MiniLM, and Procrustes-aligned MiniLM.
- 50 replicates × 4 capsule draws × 3 loads (`K=16,32,48`) × 3 conditions
  use g4. At the registered primary cell (512 anchors, K=32), f16 and i4 are
  also evaluated for all three conditions. This is 1,650 aggregate cell rows
  and 6,600 per-capsule wire round-trips.
- Primary endpoint: aligned-MiniLM minus unaligned-MiniLM refine8 branch
  Top-1 at 512 anchors, K=32, g4. The 95% percentile bootstrap resamples 50
  replicate means 10,000 times with seed `20261231`. A lower CI bound above
  zero supports a positive alignment effect; a lower bound above +5 pp is the
  preregistered material-effect rule.
- The secondary engineering comparison is aligned MiniLM versus BGE
  self-space at the same cell, with a preregistered −5 pp non-inferiority
  margin.

## Primary result / Kết quả chính

| 512 anchors, K=32, g4 | refine8 Top-1 [95% CI] |
|---|---:|
| BGE self-space control | 0.9967 [0.9902, 1.0000] |
| MiniLM unaligned control | 0.0202 [0.0167, 0.0236] |
| MiniLM → BGE Procrustes | 0.0928 [0.0859, 0.0995] |
| Paired aligned − unaligned | **+7.27 pp [+6.52,+8.02]** |
| Paired aligned − BGE self-space | **−90.39 pp [−91.27,−89.41]** |

The primary alignment effect is positive and clears the preregistered +5 pp
material threshold: Procrustes alignment improves capsule Top-1 by 7.27 pp
over the unaligned MiniLM control. It does **not** meet the practical
cross-model transfer criterion. The aligned capsule is about 90 pp below the
BGE self-space control, far outside the −5 pp tolerance. This is a bounded
alignment benefit inside a very weak cross-model capsule result, not successful
near-lossless transfer.

The anchor trend is monotonic at K=32, but the absolute result remains low:

| Anchors | Aligned paired cosine | BGE self g4 Top-1 | Unaligned MiniLM g4 | Aligned MiniLM g4 | Aligned − unaligned [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.4808 | 0.9967 | 0.0202 | 0.0563 | +3.61 pp [+2.88,+4.34] |
| 512 | 0.5426 | 0.9967 | 0.0202 | 0.0928 | +7.27 pp [+6.52,+8.02] |
| 1,024 | 0.5829 | 0.9967 | 0.0202 | 0.1323 | +11.22 pp [+10.38,+12.06] |

Numerical rank was 256 with 256 anchors and 382 with both 512 and 1,024
anchors. More anchors improved paired alignment cosine and capsule retrieval,
but did not make the cross-model capsule approach the receiver-space control.

## Load, precision, and direct-vector controls / Tải, precision và baseline vector trực tiếp

At 512 anchors, g4 capsule accuracy fell as the role load increased:

| K | BGE self-space | Unaligned MiniLM | Aligned MiniLM→BGE |
|---:|---:|---:|---:|
| 16 | 1.0000 | 0.0650 | 0.3134 |
| 32 | 0.9967 | 0.0202 | 0.0928 |
| 48 | 0.3650 | 0.0132 | 0.0431 |

At the primary 512-anchor/K=32 cell, direct per-role fp16 vectors sent to
independent nearest-neighbor decoding recovered `100.0%` of aligned MiniLM
values and `97.97%` of unaligned MiniLM values. The same mapped vector choices
inside a g4 Holo superposition recovered only `9.28%`. The BGE self-space
capsule recovered `99.67%`. The collapse therefore appears after values are
superposed against the receiver model's different codebook geometry; it is
not explained by inability to identify an isolated aligned vector.

| 512 anchors, K=32 | f16 capsule bytes / Top-1 | i4 capsule bytes / Top-1 | g4 capsule bytes / Top-1 |
|---|---:|---:|---:|
| BGE self-space | 994.0 / 0.9975 | 441.8 / 1.0000 | 441.7 / 0.9967 |
| MiniLM unaligned | 994.0 / 0.0184 | 441.8 / 0.0188 | 441.7 / 0.0202 |
| MiniLM→BGE aligned | 994.0 / 0.0995 | 441.8 / 0.0950 | 441.7 / 0.0928 |

Changing precision from f16 to i4/g4 did not repair the cross-model capsule
failure. On the aligned condition, these formats differ by under one Top-1
point at the primary setting; mapping/geometry dominates the result here.

## Wire-size accounting / Hạch toán số byte

At K=32 the mean g4 NTP frame was `441.65` bytes. For this same identity task:

- Shared-codebook direct IDs plus one uint8 weight/role: **80 bytes**, exact
  by construction. The capsule is 5.52× larger. This baseline requires shared
  candidate order and fixed role order, which the experiment itself provides.
- Raw UTF-8 text plus uint8 weight/role: **7,671 bytes** on average, exact
  by construction under receiver-side exact-string lookup. The capsule is
  17.4× smaller, but has only 9.28% aligned Top-1.
- Direct aligned fp16 vectors plus uint8 weight/role: **24,624 bytes** for
  the batch, with 100% isolated vector Top-1. The capsule is 55.8× smaller,
  but loses most branch recoveries under superposition.
- A 384×384 float32 Procrustes matrix is **589,824 bytes** if serialized.
  Ignoring other setup costs, that is about 25 g4-versus-fp16-vector packet
  savings or 82 g4-versus-text packet savings. If both models and paired
  anchors are pre-shared and the map is computed locally, this matrix need not
  be sent; compute and calibration provisioning were not benchmarked. Direct
  IDs remain the smaller exact baseline for the known-codebook identity task.

## Exploratory geometry diagnostic / Chẩn đoán hình học thăm dò

After the preregistered endpoints were calculated, we compared the upper
triangle of the 256×256 candidate pairwise-cosine matrices for MiniLM and BGE.
Across 50 candidate subsets, Pearson correlation was `0.6749`
[95% bootstrap CI `0.6715,0.6781`], and pairwise-cosine RMSE was `0.4214`
[`0.4207,0.4221`]. An orthogonal Procrustes map preserves the sender's Gram
matrix, so extra anchors can rotate the space but cannot change these internal
pairwise similarities. This post-hoc geometry mismatch is consistent with
why isolated-vector nearest-neighbor retrieval is high while role-bound
superposition against the BGE codebook is poor; it is a diagnostic, not a
separately preregistered causal test.

## Conclusion and limits / Kết luận và giới hạn

**EN.** Paired-anchor Procrustes alignment gives a reproducible positive
improvement over unaligned MiniLM capsules and the effect grows with anchor
count. However, the aligned capsule retrieves only `9.28%` of branches at the
registered 512-anchor/K=32 cell, compared with `99.67%` for BGE self-space and
`100%` for separately transmitted fp16 vectors. This is a major limitation
for the core cross-model capsule claim: alignment that works on individual
vectors is insufficient to preserve compositional superposition geometry.
The shared-codebook ID baseline is also smaller and exact. These results are
specific to one English corpus and two pinned encoders, with overlapping
candidate subsets; they are owner-run and not external replication, a
multilingual study, or an agent task test.

**VI.** Căn chỉnh Procrustes bằng anchor ghép cặp tạo mức cải thiện dương,
lặp lại được so với capsule MiniLM chưa căn chỉnh; hiệu ứng tăng theo số
anchor. Tuy nhiên, tại ô đã đăng ký 512 anchor/K=32, capsule đã căn chỉnh chỉ
truy xuất đúng `9,28%` nhánh, trong khi capsule BGE tự thân đạt `99,67%` và
truyền từng vector fp16 đạt `100%`. Đây là giới hạn lớn với tuyên bố capsule
xuyên model: căn chỉnh tốt trên từng vector chưa đủ để giữ nguyên hình học
chồng chập tổ hợp. Baseline ID dùng codebook chung còn nhỏ hơn và chính xác.
Kết quả chỉ áp dụng cho một corpus tiếng Anh và hai encoder đã pin, với
candidate subset có thể chồng lặp; đây là thí nghiệm do nhóm tác giả tự chạy,
không phải tái lập độc lập, nghiên cứu đa ngôn ngữ hay phép thử tác vụ agent.

## Reproduction / Tái lập

Export the AG News text pool with the pinned MiniLM model, then the same text
pool with the pinned BGE model:

```sh
python benchmarks/export_minilm_stsb_test_embeddings.py \
  --dataset-id fancyzhx/ag_news \
  --dataset-revision eb185aade064a813bc0b7f42de02595523103ca4 \
  --dataset-config default --split test --text-columns text --padding-mode buckets \
  --output "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --work-dir "$TMPDIR/holoneuralese-minilm-agnews"
python benchmarks/export_bge_agnews_test_embeddings.py \
  --input "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --output "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --work-dir "$TMPDIR/holoneuralese-bge-agnews"
```

Then run the capsule transfer sweep:

```sh
PYTHONPATH=src python benchmarks/cross_model_capsule_transfer_agnews.py \
  --minilm-input "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --bge-input "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --bootstrap 10000 --bootstrap-seed 20261231 \
  --output benchmarks/cross_model_capsule_transfer_agnews_results.jsonl
```

Aggregate artifact SHA-256:
`25b28e278af317799f73980b196845c6d5e0c1d89512a293016af636dcc0f98f`.
No texts, labels, or embedding vectors are stored in the JSONL.
