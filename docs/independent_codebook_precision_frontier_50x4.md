# 50-codebook precision frontier / Biên precision trên 50 codebook

**Analysis-locked follow-up · owner-run synthetic study · 2026-12-30**

This run follows the protocol frozen in
[`precision_frontier_preregistration.md`](precision_frontier_preregistration.md).
The earlier 12-codebook pilot was already public, so this is a prospective
analysis-locked follow-up, not a blind preregistration or independent
replication.

## Question and design / Câu hỏi và thiết kế

**EN.** Does Gaussian Lloyd–Max g4 improve 8-pass joint retrieval over
uniform i4 at the counting-ratio boundary when codebooks and capsule
compositions are resampled? The single primary contrast is paired g4−i4
refine8 branch Top-1 at `d=1024`, `M=256`, `K=128` (ratio 1.0).

**VI.** g4 Gaussian Lloyd–Max có cải thiện Top-1 nhánh của refine8 so với i4
uniform tại biên tỷ số đếm khi lấy mẫu lại codebook và capsule hay không?
Phép so sánh chính duy nhất là g4−i4 tại `d=1024`, `M=256`, `K=128` (ratio
1.0).

- 50 independently seeded unitary codebooks, seed formula `910007 + 7919*i`.
- Four independently sampled capsule compositions per codebook and load;
  capsule seed formula `409009 + 104729*i`. The same capsule is round-tripped
  through all three precisions for paired comparison.
- Role namespace seed `2026`; roles `r0...r(K-1)`; branch weights
  `U(0.5,1)`; codeword indices sampled without replacement from `M=256`.
- `K={112,128,144,160}` with heuristic ratios `{0.875,1.0,1.125,1.25}`.
  Formats: f16, uniform signed i4, and Gaussian Lloyd–Max g4. Decoders: single,
  greedy residual and 8-pass refinement.
- 800 source capsules × 3 wire precisions = 2,400 precision round-trips.
  There are 108,800 role decisions per precision/decoder across the sweep.
- 95% percentile bootstrap intervals use 10,000 resamples of 50
  codebook-group means; paired intervals resample group-level g4−i4
  differences. Capsule draws are averaged within a codebook group.
- No noise, learned embeddings, or external lab are included.

## Primary result / Kết quả chính

At K=128, refine8 Top-1 was:

| Precision | Mean Top-1 | 95% codebook-group bootstrap CI |
|---|---:|---:|
| f16 | 0.8645 | [0.8332, 0.8946] |
| i4 | 0.7552 | [0.7220, 0.7896] |
| g4 | 0.8238 | [0.7898, 0.8577] |

The pre-registered paired g4−i4 difference was **+6.86 percentage points**
(95% CI **+3.09 to +10.64 pp**). The locked decision rule required the lower
CI bound to exceed +2 pp for a “practically material” gain. It did, so this
run meets that rule for this synthetic K=128 condition. f16 still exceeded g4
by 4.07 pp on the point estimate at the same load.

## All loads / Toàn bộ mức tải

Refine8 Top-1 means and 95% codebook-group CIs:

| K (ratio) | f16 | i4 | g4 | Paired g4−i4 |
|---|---:|---:|---:|---:|
| 112 (0.875) | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.00 pp [0.00, 0.00] |
| 128 (1.000) | 0.8645 [0.8332, 0.8946] | 0.7552 [0.7220, 0.7896] | 0.8238 [0.7898, 0.8577] | **+6.86 pp [+3.09, +10.64]** |
| 144 (1.125) | 0.3868 [0.3736, 0.4014] | 0.3570 [0.3469, 0.3685] | 0.3644 [0.3555, 0.3731] | +0.74 pp [−0.25, +1.68] |
| 160 (1.250) | 0.2711 [0.2643, 0.2774] | 0.2551 [0.2506, 0.2598] | 0.2644 [0.2592, 0.2698] | +0.93 pp [+0.47, +1.38] |

At K=144 the paired interval includes zero. At K=160 the interval is positive,
but the gain is below the pre-registered 2 pp materiality threshold. At K=112
all formats hit the ceiling. Secondary load contrasts are descriptive and
were not multiplicity-adjusted.

## Fidelity and byte size / Độ trung thực và kích thước

Whole-capsule transmit cosine remained higher for g4 than i4 at every load:
g4 was about `0.9952`, i4 about `0.9900`. Mean serialized sizes were nearly
identical within each load: around 1,254/1,255 bytes at K=112, 1,366/1,367 at
K=128, 1,478/1,479 at K=144 and 1,590/1,591 at K=160 (g4/i4). f16 frames
were approximately 2.77–3.10 kB. g4 therefore improves vector fidelity at the
same 4-bit wire budget; the Top-1 improvement is concentrated near K=128 and
does not restore high-load retrieval at K=144/160.

## Interpretation / Diễn giải

**EN.** Under the frozen synthetic protocol, the earlier 12-seed pilot's
uncertain K=128 g4/i4 difference becomes a positive, practically material
estimate with 50 codebook groups and four independent capsule draws per group.
This is meaningful evidence for g4 over i4 in the specified synthetic
boundary cell. It does not show that g4 beats f16, generalizes to learned
semantic codebooks, or removes capacity collapse above the heuristic boundary.
The K=144/160 results show that better quantization fidelity is not enough to
recover the lost retrieval accuracy at heavier load.

**VI.** Trong protocol tổng hợp đã khóa, chênh lệch K=128 vốn còn bất định ở
pilot 12 seed trở thành ước lượng dương và vượt ngưỡng thực dụng đã đặt trước
khi tăng lên 50 nhóm codebook và bốn capsule độc lập mỗi nhóm. Đây là bằng
chứng có ý nghĩa cho g4 so với i4 tại đúng ô biên synthetic này. Kết quả
không chứng minh g4 hơn f16, không khái quát sang codebook embedding ngữ nghĩa
học được, và không xóa suy giảm capacity trên biên heuristic. Ở K=144/160,
độ trung thực lượng tử tốt hơn không đủ khôi phục độ chính xác truy hồi.

## Limits / Giới hạn

- All codebooks are pseudorandom unitary vectors; one dimension and one
  codebook size were tested. Branch values are not learned sentence/model
  embeddings.
- The 50 clusters are independent PRNG-seeded synthetic groups from one
  owner-run environment, not 50 external replications.
- The bootstrap interval covers variation in these seeded codebook/capsule
  groups. It does not cover distribution shift, model/dataset selection,
  channel noise, or implementation differences on other devices.
- The primary rule was frozen after the 12-seed pilot was visible. This
  reduces analysis flexibility but does not remove pilot-informed selection.
- The heuristic ratio is not a theorem or universal capacity bound.

## Reproduction and artifacts / Tái lập và artifact

```sh
PYTHONPATH=src python benchmarks/independent_codebook_precision_frontier.py \
  --codebooks 50 --capsules-per-cell 4 --capsule-seed-mode independent \
  --output benchmarks/precision_frontier_50x4_results.jsonl
```

The raw JSONL contains 600 codebook/precision cells, 36 decoder summaries and
12 paired-difference summaries. Its metadata pins dimensions, seeds, counts,
Python and NumPy versions. The primary bootstrap was independently recomputed
from the raw per-capsule rows and matched the stored summary.

Learned-embedding evaluation remains a separate, currently unrun probe; see
[`learned_embedding_precision_frontier_protocol.md`](learned_embedding_precision_frontier_protocol.md).
