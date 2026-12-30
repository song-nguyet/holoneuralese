# Precision-frontier follow-up protocol / Đăng ký trước protocol follow-up

**Protocol frozen before the 50-codebook run · 2026-12-30**

The 12-codebook pilot is already public in
[`independent_codebook_precision_frontier.md`](independent_codebook_precision_frontier.md).
This is a prospective, analysis-locked follow-up, not a blind preregistration
of the original question. Its purpose is to check whether the pilot's g4/i4
retrieval pattern persists with more codebooks and more independently sampled
capsules.

## Primary question and estimand / Câu hỏi và đại lượng chính

**EN.** At the heuristic boundary (`d=1024`, `M=256`, `K=128`), what is the
mean paired change in branch Top-1 from uniform i4 to Gaussian Lloyd–Max g4
after 8-pass joint refinement? The estimand is the mean across independently
seeded codebook groups, with four independently sampled capsule compositions
per group averaged within each codebook. `delta = Top1(g4) - Top1(i4)`.

**VI.** Tại biên heuristic (`d=1024`, `M=256`, `K=128`), mức thay đổi Top-1
nhánh trung bình khi chuyển từ i4 sang g4 sau refine8 là bao nhiêu? Đại lượng
chính là trung bình trên các nhóm codebook seed độc lập; trong mỗi nhóm lấy
trung bình bốn capsule composition được lấy mẫu độc lập. `delta = Top1(g4) -
Top1(i4)`.

## Locked design / Thiết kế đã khóa

- 50 codebooks, each generated from seed `910007 + 7919 * codebook_index`.
- `d=1024`, `M=256`, `K={112,128,144,160}`; ratios `{0.875,1.0,1.125,1.25}`.
- Role namespace seed `2026`; roles are `r0...r(K-1)`.
- Four capsule compositions per codebook/load. They are sampled without
  replacement from the 256 codeword indices; positive branch weights are
  `U(0.5,1)`. Capsule RNG seed is `409009 + 104729 * codebook_index`, so
  compositions vary between codebook groups and are shared across precisions
  inside each group/load.
- Each source capsule is round-tripped through `f16`, `i4`, and `g4`, then
  decoded by `single`, `greedy`, and `refine8` using the same target and
  candidate codebook. The primary endpoint is `refine8` branch Top-1.
- Primary contrast: paired g4−i4 `refine8` Top-1 at K=128. Primary interval:
  two-sided 95% percentile bootstrap over 50 codebook-group means, 10,000
  resamples, seed fixed in the script. No early stopping or exclusions except
  a reproducible execution failure; any rerun must use identical seeds.
- Secondary/descriptive outcomes: the same contrast at K=112/144/160; f16
  comparisons; single and greedy results; whole-capsule transmit cosine;
  serialized frame bytes. These do not replace the primary endpoint.
- No multiple-comparison-adjusted significance claims will be made for
  secondary loads. Report every load, including unfavorable results.

## Decision language / Cách diễn đạt kết luận

- If the primary CI lower bound is above 0, report evidence of a positive g4
  advantage in this synthetic protocol. Call the gain practically material
  (at least 2 percentage points) only if the CI lower bound is above +0.02.
- If the upper bound is below 0, report evidence that g4 loses to i4 here.
- If the CI contains 0, report the result as inconclusive; do not call it
  equivalence or proof of no effect.
- Report the point estimate and interval in all cases. These rules are
  conditional on this synthetic codebook family and the sampled capsule
  distribution.

## Known limits / Giới hạn đã biết

- Codebooks are pseudorandom unitary codebooks, not learned semantic
  embeddings. Capsule groups are owner-generated, not an external replication.
- Cluster intervals cover variation across independently seeded codebook and
  capsule groups. They do not justify claims about other dimensions, codebook
  sizes, role families, or data distributions.
- This follow-up was motivated by the disclosed pilot. The primary endpoint
  and decision wording are frozen before the follow-up run, but the study is
  not blind to prior results.
- Learned-embedding evaluation is a separate follow-up requiring actual
  normalized model vectors and a pinned model/data source. No synthetic
  substitute will be labeled “learned embeddings.”

## Reproduction command / Lệnh chạy

```sh
PYTHONPATH=src python benchmarks/independent_codebook_precision_frontier.py \
  --codebooks 50 --capsules-per-cell 4 --capsule-seed-mode independent \
  --output benchmarks/precision_frontier_50x4_results.jsonl
```

The command and source hash will be recorded with the resulting artifact.
