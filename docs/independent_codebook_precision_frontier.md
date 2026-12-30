# Independent-codebook precision frontier / Biên tải precision qua codebook độc lập

**Owner-run synthetic study · 2026-12-30**

## Question / Câu hỏi

**EN.** When role vectors and capsule assignments are held fixed, does
Gaussian Lloyd–Max 4-bit (`g4`) improve joint retrieval over uniform 4-bit
(`i4`) across independently seeded unitary codebooks? Does either 4-bit format
remain close to fp16 (`f16`) near and beyond the heuristic counting ratio
`K log2(M) / d = 1`?

**VI.** Khi giữ cố định role vectors và các nhánh capsule, Gaussian Lloyd–Max
4-bit (`g4`) có cải thiện truy hồi joint so với uniform 4-bit (`i4`) qua các
codebook đơn nguyên được sinh bằng seed độc lập hay không? Hai dạng 4-bit có
bám gần fp16 (`f16`) khi tiến đến và vượt tỷ số đếm heuristic
`K log2(M) / d = 1` hay không?

## Protocol / Phương pháp

- `d=1024`, `M=256`, loads `K={112,128,144,160}`; heuristic ratios are
  `{0.875,1.0,1.125,1.25}`.
- Twelve unitary codebooks use seeds `910007 + 7919 * codebook_index`.
- Role namespace seed is fixed at `2026`. The same two without-replacement
  branch-index sets and the same `U(0.5,1)` weights are reused for every
  codebook at each K (`capsule_draw_seed=20261230`). This common-random-number
  design isolates codebook-value variation, conditional on those two capsule
  draws.
- Each capsule is round-tripped through `f16`, uniform signed `i4`, or
  Gaussian Lloyd–Max `g4` bytes. Each precision is evaluated with independent
  single-role decoding, greedy joint residual decoding, and 8-pass joint
  refinement (`refine8`). Top-1 is the fraction of K roles whose selected
  codeword matches the known target.
- There are 12 × 4 × 2 = 96 source capsules and 288 precision round-trips;
  that gives 13,056 role decisions per precision. The precision comparisons
  are paired on the same source capsule.
- Reported 95% percentile bootstrap intervals use 10,000 resamples of the 12
  codebook-level means. The g4−i4 interval resamples paired codebook-level
  differences. These intervals describe codebook-seed variation conditional
  on the fixed capsule draws; they do not measure uncertainty over a broad
  population of capsule assignments.
- This is one owner-run synthetic study, not an external reproduction. No
  channel noise or natural-language embeddings are included.

## Main result: refined Top-1 / Kết quả chính: Top-1 sau refine8

| K (ratio) | f16 mean [95% CI] | i4 mean [95% CI] | g4 mean [95% CI] |
|---|---:|---:|---:|
| 112 (0.875) | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] |
| 128 (1.000) | 0.8626 [0.7702, 0.9463] | 0.7861 [0.6947, 0.8766] | 0.8154 [0.7272, 0.9020] |
| 144 (1.125) | 0.3767 [0.3516, 0.4036] | 0.3490 [0.3229, 0.3759] | 0.3484 [0.3336, 0.3646] |
| 160 (1.250) | 0.2633 [0.2443, 0.2828] | 0.2464 [0.2307, 0.2641] | 0.2674 [0.2549, 0.2797] |

Paired refined `g4 − i4` differences were **0.00 pp** at K=112 (both at the
ceiling), **+2.93 pp** at K=128 (95% CI −5.99 to +12.99 pp), **−0.06 pp** at
K=144 (−2.72 to +2.55 pp), and **+2.11 pp** at K=160 (+0.23 to +3.75 pp).
The K=160 interval is positive in this exploratory, uncorrected four-load
comparison; the size is small and should be checked with more seeds. At K=128
the interval is broad and compatible with gains or losses. At K=144 there is
no measurable g4 advantage in this run.

Greedy Top-1 also shows that precision effects depend on load: `f16/i4/g4`
means were `0.8229/0.7872/0.8218` at K=112, `0.5166/0.4762/0.5042` at K=128,
`0.3533/0.3374/0.3339` at K=144, and `0.2604/0.2469/0.2651` at K=160. The
full per-cell and per-capsule values, including single-role decoding, are in
the JSONL artifact.

### Fidelity and serialized size / Độ trung thực và kích thước

Across loads, mean whole-capsule transmit-vector cosine was about `0.990`
for i4 and `0.995` for g4 (f16 rounds to `1.000000` at the artifact's six
decimal places). Thus g4 consistently reduced quantization distortion versus
i4 in this sample. Mean binary frame size was about 1.25–1.59 kB for either
4-bit format, versus 2.77–3.10 kB for f16. i4 and g4 had effectively the same
wire size. Better cosine did not yield a consistent refined-retrieval gain:
the high-load differences were small, mixed in sign, or uncertain.

## Interpretation / Diễn giải

**EN.** This run supports a narrow engineering statement: g4 preserves the
transmitted capsule vector better than i4 at essentially the same serialized
size, while its retrieval benefit is not robust across loads. Refine8 reaches
the ceiling for all three precisions at K=112 in these 24 matched cases. At
K=128 f16 is materially higher on average than either 4-bit format, with
wide codebook variation. At K=144 all formats degrade sharply; at K=160 g4
has a small observed advantage over i4, while all remain low. The load trend
is consistent with increasing retrieval difficulty, but these points do not
prove an information-theoretic threshold or a universal capacity law.

**VI.** Lượt chạy này chỉ hỗ trợ một kết luận kỹ thuật hẹp: g4 giữ vector
capsule sau truyền tốt hơn i4 ở gần như cùng kích thước serialize, nhưng lợi
ích truy hồi không ổn định qua các mức tải. Refine8 đạt trần ở cả ba precision
tại K=112 trong 24 trường hợp ghép cặp này. Tại K=128, f16 có trung bình cao
hơn rõ so với hai dạng 4-bit, nhưng biến thiên giữa codebook còn lớn. Tại
K=144, cả ba dạng giảm mạnh; tại K=160, g4 nhỉnh hơn i4 một lượng nhỏ trong
lượt đo này, còn cả ba vẫn thấp. Xu hướng theo tải phù hợp với độ khó truy
hồi tăng dần, nhưng các điểm đo này không chứng minh ngưỡng lý thuyết thông
tin hay quy luật capacity phổ quát.

## Limits and next check / Giới hạn và bước kiểm tra tiếp

- Only 12 independently seeded codebooks and two capsule draws per load were
  used. Shared draws isolate codebook variation but condition the result on a
  small, fixed set of branch assignments and weights.
- Bootstrap intervals are descriptive and codebook-clustered. The study is
  owner-run; codebook seeds are not independent laboratories or data sources.
- Synthetic unitary codebooks, uniform positive weights, one dimension and one
  codebook size do not represent learned embedding distributions, correlated
  real codebooks, noisy transports, or real semantic tasks.
- The counting ratio is a heuristic coordinate for organizing this sweep, not
  a theorem. Continuous branch amplitudes and codebook geometry matter.
- The 50-codebook × 4-capsule analysis-locked follow-up is complete; see
  [`independent_codebook_precision_frontier_50x4.md`](independent_codebook_precision_frontier_50x4.md).
  The next evidence step is an actual learned-embedding run and external
  reproduction; a data-input harness and byte references are documented in
  [`learned_embedding_precision_frontier_protocol.md`](learned_embedding_precision_frontier_protocol.md).

## Reproduction / Tái lập

Run from a checkout of the main HoloNeuralese repository containing the joint
residual decoder and g4 serializer:

```sh
PYTHONPATH=src python benchmarks/independent_codebook_precision_frontier.py
```

The script writes
`benchmarks/independent_codebook_precision_frontier_results.jsonl`. Its
metadata records the seeds, runtime versions, protocol dimensions, and trial
counts. `--codebooks`, `--capsules-per-cell`, `--bootstrap`, and `--output`
can be supplied for smoke runs or alternate output paths.

## Tiếng Việt: kết luận ngắn

Thí nghiệm xác nhận g4 giảm méo vector truyền so với i4, trong khi dùng gần
như cùng số byte. Nhưng tăng độ trung thực vector chưa đồng nghĩa tăng Top-1
đều đặn. Ở K=128, refine8 cho f16 cao hơn g4 khoảng 4,7 điểm phần trăm theo
trung bình; ở K=144 gần như không khác; ở K=160 g4 cao hơn i4 khoảng 2,1 điểm,
nhưng đây là kết quả thăm dò với 12 codebook. Vì vậy chưa nên tuyên bố g4 giải
quyết suy giảm capacity gần/vượt ratio 1. Cần nhiều seed hơn, nhiều capsule
hơn và kiểm tra trên codebook embedding học được trước khi khái quát.
