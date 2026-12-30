# Learned-embedding precision frontier: AG News / Biên precision embedding học được: AG News

**Analysis-locked owner-run follow-up · 2026-12-30**

The follow-up protocol was committed before this dataset was embedded or the
precision sweep was run:
[`learned_embedding_agnews_preregistration.md`](learned_embedding_agnews_preregistration.md).
It repeats the STS-B precision method on a news-text pool with the same pinned
MiniLM checkpoint. This is a second dataset domain, not an independent model
family or outside reproduction.

## Sources and export / Nguồn và export

- Model: `sentence-transformers/all-MiniLM-L6-v2`, revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, ONNX SHA-256
  `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`.
  See the [official model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Data: `fancyzhx/ag_news`, revision
  `eb185aade064a813bc0b7f42de02595523103ca4`, config `default`, test split.
  The exporter read only the `text` column, preserved source order, and
  deduplicated exact strings; all 7,600 rows were unique. It did not use the
  classification labels. See the
  [dataset card](https://huggingface.co/datasets/fancyzhx/ag_news), which
  lists the dataset license as unknown.
- Runtime: ONNX Runtime Android AAR 1.32.0, `arm64-v8a`, C++ CPU runner; AAR
  SHA-256 `8e8dbb412ed4939675a157702f0c1e3621b436a645af7f7244536ac20bfad628`.
  Android AAR/C++ packaging is documented in the
  [official ONNX Runtime install guide](https://onnxruntime.ai/docs/install/).
- Output: 7,600 × 384 locally generated, L2-normalized vectors; mean token
  count 52.743 including CLS/SEP; max length 256. Right-padding buckets had
  475 rows at 32, 5,972 at 64, 1,102 at 128, and 51 at 256 tokens. A four-row
  padding check spanning these buckets matched the final export exactly and
  differed from a single 256-padded pass by at most `8.94e-8` per component
  (minimum cosine 1.000000).
- Dataset response SHA-256:
  `f9e3e589ac1368c051ba2dc7f5aeb44a7491856b0f072e3e81fb8f0ab11fd857`.
  Temporary NPZ SHA-256:
  `4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f`.
  Published aggregate JSONL SHA-256:
  `ae39d78ee4e26135141db5873d1472d3e25fcb5bfb78adf874167b61bf03aa18`.
  The NPZ, source text, and vectors remain outside the repository.

## Frozen probe / Phép thử đã khóa

- `M=256`, `d=384`, `K={42,48,54,60}` and ratios
  `{0.875,1.0,1.125,1.25}`.
- 50 independently seeded candidate subsets, sampled without replacement
  inside each subset; subsets may overlap in the fixed 7,600-row pool. Each
  subset/load has four independent capsule draws.
- The same capsules were round-tripped through f16/i4/g4 and scored by
  single, greedy, and refine8 decoders: 2,400 round-trips and 40,800 role
  decisions per precision/decoder.
- Primary endpoint: paired g4−i4 refine8 branch Top-1 at K=48. The 95%
  percentile bootstrap resampled 50 subset means 10,000 times, with seed
  `20261231`. The CI is conditional on this one fixed pool.
- Direct shared-codebook ID+uint8-weight and raw UTF-8+uint8-weight baselines
  use the same fixed role order and 16-byte header. Both recover identity by
  construction; neither is a superposition encoder.

## Main result / Kết quả chính

| K (ratio) | f16 Top-1 [95% CI] | i4 Top-1 [95% CI] | g4 Top-1 [95% CI] | Paired g4−i4 refine8 |
|---|---:|---:|---:|---:|
| 42 (0.875) | 0.9943 [0.9856, 1.0000] | 0.9633 [0.9410, 0.9830] | 0.9788 [0.9632, 0.9919] | +1.55 pp [−0.44,+3.80] |
| 48 (1.000) | 0.7314 [0.6915, 0.7707] | 0.6490 [0.6098, 0.6892] | 0.6899 [0.6506, 0.7300] | **+4.09 pp [−0.20,+8.45]** |
| 54 (1.125) | 0.4018 [0.3794, 0.4235] | 0.3447 [0.3236, 0.3692] | 0.3644 [0.3439, 0.3856] | +1.96 pp [−0.05,+3.94] |
| 60 (1.250) | 0.2462 [0.2376, 0.2554] | 0.2401 [0.2291, 0.2516] | 0.2404 [0.2305, 0.2506] | +0.03 pp [−1.07,+1.13] |

At the registered K=48 endpoint, the point estimate is positive, but its CI
includes zero and its lower bound is below the preregistered +2 pp materiality
threshold. Under the frozen rule, this is **inconclusive**: it does not
establish a positive or material g4 benefit, and it is not evidence of
equivalence. The point estimate is larger than the STS-B estimate
`+1.80 pp [−2.32,+5.99]`, but the two intervals overlap broadly. The second
dataset therefore does not resolve the uncertainty.

## Fidelity and byte references / Độ trung thực và baseline byte

| K | g4 cosine | i4 cosine | g4 frame bytes | i4 frame bytes | direct IDs bytes | raw UTF-8 bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.995214 | 0.991231 | 501.7 | 502.0 | 100 | 10,063.5 |
| 48 | 0.995405 | 0.991882 | 537.5 | 538.0 | 112 | 11,459.6 |
| 54 | 0.995308 | 0.991525 | 573.5 | 573.9 | 124 | 12,917.0 |
| 60 | 0.995299 | 0.991435 | 609.6 | 609.9 | 136 | 14,289.9 |

At K=48, g4 improves transmit-vector cosine by about `0.0035` over i4 at
nearly the same capsule size. The 537.5-byte g4 frame is about 4.8× the
112-byte direct-ID baseline, while it is much smaller than transmitting the
texts. Direct IDs are exact only under the stated shared-codebook and fixed
role-order assumptions. These are byte counts with unequal payloads, not an
equal-bit semantic-utility comparison.

## Interpretation and limits / Diễn giải và giới hạn

**EN.** Across STS-B and AG News, the registered K=48 point estimates favor
g4 over i4, but both CIs include zero and neither clears the +2 pp materiality
rule. g4 has consistently better vector cosine, yet that fidelity advantage
does not establish a reliable Top-1 gain. The evidence supports only
condition-dependent precision behavior for one MiniLM checkpoint and two
English test pools. Subsets overlap within each fixed pool; these are
owner-run analyses, not independent replications. They do not demonstrate a
general benefit over direct IDs for known-codebook identity transfer,
cross-model interoperability, multilingual behavior, real-agent task wins,
or arbitrary LLM hidden-state communication. The raw AG News text and
embeddings are not committed because the dataset card lists its license as
unknown.

**VI.** Trên cả STS-B và AG News, ước lượng tại K=48 đều nghiêng về g4 so với
i4, nhưng cả hai CI đều chứa 0 và không vượt ngưỡng tác động thực tế +2 điểm
phần trăm. g4 giữ cosine vector cao hơn, song độ trung thực này chưa chứng
minh mức tăng Top-1 đáng tin cậy. Bằng chứng chỉ hỗ trợ nhận định rằng hành
vi lượng tử phụ thuộc điều kiện với một checkpoint MiniLM và hai pool tiếng
Anh. Các subset có thể chồng lặp trong mỗi pool; đây là phân tích do nhóm tác
giả tự chạy, không phải tái lập độc lập. Kết quả không chứng minh lợi ích
tổng quát so với ID trực tiếp khi codebook đã biết, khả năng liên thông xuyên
model, đa ngôn ngữ, thắng tác vụ với agent thật hay truyền hidden state LLM
bất kỳ. Không đưa văn bản AG News hay embedding vào repo vì thẻ dữ liệu ghi
giấy phép chưa rõ.

## Reproduction / Tái lập

On Android ARM64 with `clang++` and NumPy:

```sh
python benchmarks/export_minilm_stsb_test_embeddings.py \
  --dataset-id fancyzhx/ag_news \
  --dataset-revision eb185aade064a813bc0b7f42de02595523103ca4 \
  --dataset-config default --split test --text-columns text --padding-mode buckets \
  --output "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --work-dir "$TMPDIR/holoneuralese-minilm-agnews"
PYTHONPATH=src python benchmarks/learned_embedding_precision_frontier.py \
  --input "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --model-id "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41" \
  --dataset-id "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test" \
  --codebooks 50 --capsules-per-cell 4 --bootstrap 10000 --seed 20261231 \
  --output benchmarks/learned_embedding_precision_frontier_agnews_results.jsonl
```

Raw aggregate rows:
`benchmarks/learned_embedding_precision_frontier_agnews_results.jsonl`.
