# Learned-codebook precision on BGE-small / Precision codebook học được trên BGE-small

**Preregistered model-family follow-up · 2026-12-30**

This run follows the protocol committed before BGE inference:
[`learned_embedding_bge_agnews_preregistration.md`](learned_embedding_bge_agnews_preregistration.md).
It applies the existing learned-codebook precision harness to the same AG
News test text pool used for MiniLM, changing the pinned encoder and its
registered pooling method.

## Sources and embedding export / Nguồn và export embedding

- ONNX model: `onnx-community/bge-small-en-v1.5-ONNX`, revision
  `4a9a46c7b88fa408e650a571a1800243f26309bd`. The unquantized model is
  `onnx/model.onnx` (106,880 bytes, SHA-256
  `a2825cd804c4c2d144c517f493370170f871db75975bee55014cfc6eb358c857`) plus
  external data `onnx/model.onnx_data` (132,848,640 bytes, SHA-256
  `aa8184d029db68ff515cc5254a2d5e57ec2a3a89c7479b14c61e0df19ea4006a`). The
  [ONNX export card](https://huggingface.co/onnx-community/bge-small-en-v1.5-ONNX)
  identifies BAAI/bge-small-en-v1.5 as the base and requests CLS pooling with
  L2 normalization. The [BAAI model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
  lists 384 dimensions and MIT licensing.
- Tokenizer: `vocab.txt`, 231,508 bytes, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`;
  lowercase BERT normalization and WordPiece. Candidate texts were encoded
  without the retrieval query prefix; they occupy the candidate/document
  side of this identity-retrieval task.
- Data: the same 7,600 ordered AG News test texts as the MiniLM run. The
  source NPZ SHA-256 is
  `4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f`; the
  ordered, length-prefixed UTF-8 text-pool SHA-256 is
  `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
  Only its `texts` field was read. Dataset labels were not accessed.
- Runtime: ONNX Runtime Android AAR 1.32.0, ARM64 C++ CPU API; AAR SHA-256
  `8e8dbb412ed4939675a157702f0c1e3621b436a645af7f7244536ac20bfad628`.
- Local output: 7,600 × 384 vectors, all finite and L2-normalized; temporary
  NPZ SHA-256
  `cbae7b8bdaa60a29e2d19282bc61cb182a7863d39ca626a50a89a531600014c2`.
  The model card's `Hello world.` normalized CLS example matched in the first
  three coordinates to max absolute error `6.33e-8`; output norm was
  `0.99999994`. The NPZ, source texts, and vectors are not committed.

## Precision probe / Phép thử precision

- `M=256`, `d=384`, loads `K={42,48,54,60}` and ratios
  `{0.875,1.0,1.125,1.25}`.
- The same 50 seeded subset indices and four capsule draws per subset/load
  were used as in the MiniLM AG News run. Subsets are sampled without
  replacement internally and can overlap across subset seeds.
- Paired f16/i4/g4 round-trips use single, greedy, and refine8 decoders:
  2,400 round-trips and 40,800 role decisions per precision/decoder.
- Primary endpoint: paired g4−i4 refine8 branch Top-1 at K=48. The 95%
  percentile bootstrap resamples the 50 subset means 10,000 times with seed
  `20261231`. Its interval is conditional on this one fixed text pool.
- Direct shared-codebook ID+uint8-weight and raw UTF-8+uint8-weight baselines
  use fixed role order and a 16-byte header. Both recover identity by
  construction and are not superposition encoders.

## Results / Kết quả

| K (ratio) | f16 Top-1 [95% CI] | i4 Top-1 [95% CI] | g4 Top-1 [95% CI] | Paired g4−i4 refine8 |
|---|---:|---:|---:|---:|
| 42 (0.875) | 0.7596 [0.7289, 0.7900] | 0.6537 [0.6165, 0.6892] | 0.7186 [0.6750, 0.7646] | +6.49 pp [+1.12,+11.90] |
| 48 (1.000) | 0.3560 [0.3291, 0.3857] | 0.3324 [0.3097, 0.3578] | 0.3546 [0.3299, 0.3816] | **+2.22 pp [−0.55,+5.08]** |
| 54 (1.125) | 0.2394 [0.2279, 0.2515] | 0.2223 [0.2110, 0.2341] | 0.2178 [0.2075, 0.2282] | −0.45 pp [−1.82,+0.84] |
| 60 (1.250) | 0.1676 [0.1590, 0.1764] | 0.1540 [0.1469, 0.1617] | 0.1619 [0.1532, 0.1713] | +0.79 pp [−0.10,+1.66] |

At the registered K=48 endpoint, the estimate favors g4 by `2.22` pp, but the
95% CI includes zero and its lower bound is below the preregistered `+2` pp
materiality threshold. The result is **inconclusive**: neither a positive
effect nor equivalence is established. The secondary K=42 interval is above
zero, but it is descriptive and not multiplicity-adjusted. The effect does
not persist at K=54, where g4 is slightly below i4.

On the same AG News text pool, the MiniLM estimate was `+4.09 pp
[−0.20,+8.45]` at K=48. The BGE point estimate is smaller, but both intervals
cross zero and overlap; this study does not establish a model-dependent
difference in the quantization effect.

## Fidelity and bytes / Độ trung thực và byte

| K | g4 cosine | i4 cosine | g4 frame bytes | i4 frame bytes | direct IDs bytes | raw UTF-8 bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.995287 | 0.991396 | 501.6 | 502.0 | 100 | 10,063.5 |
| 48 | 0.995329 | 0.991604 | 537.5 | 538.0 | 112 | 11,459.6 |
| 54 | 0.995366 | 0.991724 | 573.6 | 574.0 | 124 | 12,917.0 |
| 60 | 0.995347 | 0.991813 | 609.5 | 609.9 | 136 | 14,289.9 |

At K=48, g4 improves transmit cosine over i4 by about `0.0037` at nearly
equal capsule size. The g4 frame is about 4.8× the direct-ID byte count;
direct IDs are exact only when both sides share the candidate codebook and
role order. This is an unequal-byte identity comparison, not an equal-rate
semantic-utility test.

## Interpretation and limits / Diễn giải và giới hạn

**EN.** The BGE run does not provide decisive evidence for g4 over i4 at the
registered boundary. Across the two encoders on the same AG News pool, both
K=48 intervals include zero; their point estimates alone do not prove a
model-family interaction. The K=42 BGE result is a secondary positive
contrast, while K=54 is slightly negative, showing that the precision effect
depends on load in this sample. BGE-small and MiniLM are two pinned encoders,
not broad coverage of languages, tasks, or model families. This remains an
owner-run study with overlapping subsets, not an outside replication or a
real-agent task evaluation. The AG News dataset card lists its license as
unknown, so the repo contains only aggregate rows and hashes.

**VI.** Phép thử BGE chưa đưa ra bằng chứng dứt khoát rằng g4 tốt hơn i4 tại
biên đã đăng ký. Với cùng pool AG News, CI K=48 của cả MiniLM lẫn BGE đều
chứa 0; riêng điểm ước lượng không chứng minh hiệu ứng phụ thuộc họ model.
Kết quả BGE ở K=42 là tương phản dương thứ cấp, còn K=54 hơi âm, cho thấy tác
động precision phụ thuộc tải trong mẫu này. Hai encoder đã pin không đại diện
đủ cho ngôn ngữ, tác vụ hay họ model khác. Đây là nghiên cứu do nhóm tác giả
tự chạy với các subset có thể chồng lặp, không phải tái lập độc lập hay đánh
giá tác vụ agent thật. Thẻ AG News ghi giấy phép chưa rõ, nên repo chỉ chứa
aggregate và checksum.

## Reproduction / Tái lập

```sh
python benchmarks/export_bge_agnews_test_embeddings.py \
  --input "$TMPDIR/minilm_agnews_test_embeddings.npz" \
  --output "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --work-dir "$TMPDIR/holoneuralese-bge-agnews"
PYTHONPATH=src python benchmarks/learned_embedding_precision_frontier.py \
  --input "$TMPDIR/bge_agnews_test_embeddings.npz" \
  --model-id "onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd" \
  --dataset-id "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test" \
  --codebooks 50 --capsules-per-cell 4 --bootstrap 10000 --seed 20261231 \
  --output benchmarks/learned_embedding_precision_frontier_bge_agnews_results.jsonl
```

Raw aggregate artifact SHA-256:
`c1dc1cb2ce3f2fc1be752d1f1a84620f8ec67dd5055ad798a9d4008a769a5871`.
No source text or embedding vectors are present in the artifact.
