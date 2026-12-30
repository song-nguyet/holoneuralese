# BGE-small learned-codebook follow-up / Đăng ký trước BGE-small

**Analysis-locked before BGE inference · 2026-12-30**

## Question / Câu hỏi

Does the learned-codebook g4-versus-i4 precision result at K=48 change when
the same AG News candidate pool is embedded by BGE-small instead of MiniLM?
This isolates encoder choice on one fixed corpus. It is a second model, not
independent external replication or a new dataset-domain test.

## Pinned input / Nguồn đã pin

- Model export: `onnx-community/bge-small-en-v1.5-ONNX`, revision
  `4a9a46c7b88fa408e650a571a1800243f26309bd`. Use the unquantized external-
  data ONNX pair only: `onnx/model.onnx` (106,880 bytes, SHA-256
  `a2825cd804c4c2d144c517f493370170f871db75975bee55014cfc6eb358c857`) and
  `onnx/model.onnx_data` (132,848,640 bytes, SHA-256
  `aa8184d029db68ff515cc5254a2d5e57ec2a3a89c7479b14c61e0df19ea4006a`).
  The repository model card identifies BAAI/bge-small-en-v1.5 as its base
  model and specifies CLS pooling plus L2 normalization:
  [ONNX model card](https://huggingface.co/onnx-community/bge-small-en-v1.5-ONNX).
- Tokenizer: pinned `vocab.txt`, 231,508 bytes, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`;
  `BertTokenizer`, lowercase, accent stripping, WordPiece. The model config
  reports hidden size 384. The encoder card reports MIT licensing:
  [BAAI model card](https://huggingface.co/BAAI/bge-small-en-v1.5).
- Data: use only the ordered `texts` array from the previously exported
  `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`
  pool. Its NPZ SHA-256 is
  `4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f`; its
  ordered, length-prefixed UTF-8 text-pool SHA-256 is
  `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
  The pool contains 7,600 rows. No AG News labels are accessed.
- Use ONNX Runtime Android AAR 1.32.0 ARM64 CPU, pinned tokenizer logic,
  truncation at 256 WordPieces, CLS hidden state pooling, and L2
  normalization. Do not prepend BGE's retrieval query instruction: every
  candidate here is encoded as a document/candidate, not as a query. Do not
  use the community export's fp16, quantized, or Q4 model files.
- The AG News card lists its dataset license as unknown. Keep all text and
  vectors outside Git; publish only aggregate benchmark rows and hashes.

## Frozen precision probe / Phép thử đã khóa

- `M=256`, `d=384`, ratios `{0.875,1.0,1.125,1.25}`, giving
  `K={42,48,54,60}`.
- 50 independently seeded candidate subsets, without replacement within each
  subset (overlap between subsets allowed), four capsule draws per subset/load.
- Reuse exactly the learned-embedding harness: paired f16/i4/g4 round-trips;
  single, greedy, and refine8 decoders; shared-codebook ID and raw UTF-8 byte
  baselines; seeds unchanged from the registered MiniLM probes.
- Primary endpoint: paired g4−i4 refine8 branch Top-1 at K=48. Report the
  10,000-resample percentile bootstrap over 50 subset means, seed `20261231`.
  The interval is conditional on this one fixed AG News pool.
- Decision: CI lower bound >0 supports a positive effect for this
  model/pool/protocol; CI lower bound >+2 pp is required to call it material.
  CI crossing zero is inconclusive, not equivalence; a wholly negative CI
  weighs against g4 at this endpoint. Report all four loads, formats, decoders,
  byte counts, cosine and latency descriptively.
- No model, endpoint, threshold, seed, or analysis changes after BGE inference
  or benchmark results are inspected.

## Scope / Phạm vi

This compares two pinned encoders on one English dataset pool. BGE is still a
single additional model and the ONNX artifact is a community export. Even a
positive result would not establish generality across languages, tasks,
model families, or deployments, and would not establish a benefit over direct
IDs when the receiver shares the codebook. This is an owner-run study, not
external replication.
