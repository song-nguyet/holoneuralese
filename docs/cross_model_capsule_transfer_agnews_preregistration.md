# Cross-model Holo capsule transfer on AG News / Đăng ký trước truyền capsule xuyên model

**Frozen before the transfer sweep · 2026-12-30**

## Question

Can paired-anchor orthogonal Procrustes alignment make a MiniLM sender's
held-out role-value vectors decodable by a BGE-small receiver after they are
superposed in a low-bit Holo capsule? This extends sentence-level alignment
into the repository's actual multi-role capsule path. It does not test
free-form hidden-state exchange or real-agent task completion.

## Pinned paired pool

- Text pool: the 7,600 unique, ordered `text` strings from
  `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`.
  Labels are not accessed.
- MiniLM vectors: `all-MiniLM-L6-v2` revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, source NPZ SHA-256
  `4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f`.
- BGE vectors: `onnx-community/bge-small-en-v1.5-ONNX` revision
  `4a9a46c7b88fa408e650a571a1800243f26309bd`, source NPZ SHA-256
  `cbae7b8bdaa60a29e2d19282bc61cb182a7863d39ca626a50a89a531600014c2`.
- Both vectors were created from the same source text order. The exporter
  checks will verify every paired string before analysis. Both vector rows
  are L2-normalized and have dimension 384.

## Split and alignment protocol

- Use 50 paired replicates, `replicate=0..49`.
- For replicate `r`, create a deterministic permutation with
  `anchor_seed = 8100001 + 7919*r`. The nested anchor sets are the first
  256, 512, or 1,024 indices of this permutation.
- Candidate codebook indices are sampled without replacement from the
  remaining pool after excluding all 1,024 anchor rows, using independent
  seed `candidate_seed = 9300007 + 104729*r`. This gives one shared M=256
  held-out candidate set for all anchor-count conditions in that replicate.
- Fit row-vector orthogonal Procrustes for each anchor count:
  `W = U @ Vt` from SVD of `MiniLM_anchor.T @ BGE_anchor`. Map held-out
  MiniLM vectors by `x @ W`; then L2-normalize for capsule insertion.
- Record numerical rank of each anchor cross-covariance. The 256-anchor
  condition is below the 384-dimensional mapping rank and is diagnostic;
  do not interpret it as a fully identified orthogonal map.
- Controls on the same held-out BGE codebook are: (1) BGE self-space source,
  (2) unaligned MiniLM source, and (3) Procrustes-aligned MiniLM source.

## Capsule benchmark

- Candidate set `M=256`; role loads `K={16,32,48}`; weights are drawn
  `U(0.5,1.0)`. Four capsule compositions are sampled per replicate/load from
  `capsule_seed = 10030019 + 13007*r`, and the same choices/weights are
  reused across controls and anchor conditions.
- Capsule dimension 384, role namespace seed 2026. Every source is encoded
  through the repo's actual NTP byte frame and decoded from that frame.
- Primary grid uses g4 precision for all three source controls, three anchor
  counts, three loads, and 50 replicates. At anchor count 512 and K=32, also
  run f16 and i4 for all three source controls. The g4 result at this cell is
  shared with the primary grid, not rerun.
- Primary endpoint: paired change in refine8 branch Top-1 for aligned
  MiniLM→BGE minus unaligned MiniLM→BGE at 512 anchors, K=32, g4. Bootstrap
  10,000 percentile resamples of 50 replicate means (four capsules averaged
  inside each replicate), seed `20261231`. CI lower bound >0 supports a
  positive alignment effect for this protocol; >+5 pp is the preregistered
  material-effect threshold. CI crossing 0 is inconclusive.
- Secondary engineering criterion: compare aligned cross-model g4 with BGE
  self-space g4 at the same cell. A lower CI bound above −5 pp is treated as
  non-inferior within a 5 pp tolerance; report estimate and CI regardless.
- Secondary diagnostics: one-branch cosine retrieval before superposition,
  alignment cosine, f16/i4/g4 at the primary cell, other anchor/load cells,
  frame sizes, and these transparent identity/wire baselines:
  - shared-codebook direct IDs: 2 bytes/role plus a 16-byte header; exact by
    construction when codebook order and role order are shared;
  - raw UTF-8 text plus one uint8 weight/role and the same header; exact
    identity by construction, with receiver-side lookup;
  - direct fp16 mapped sender vector plus uint8 weight per role and header;
    receiver independently nearest-neighbor decodes each vector against its
    BGE codebook. This isolates superposition/quantization loss from alignment.
- Report bytes as actual wire counts. The per-packet comparisons exclude
  offline setup: each orthogonal map has 384×384 float32 values (589,824
  bytes if serialized), and the paired anchor pool is a one-time calibration
  resource. State this amortization assumption prominently.

## Interpretation limits

This is an owner-run, one-corpus, two-encoder experiment. Replicates use
overlapping candidate subsets from one fixed 7,600-row pool, so uncertainty
is conditional on that pool, not across datasets or model pairs. The receiver
has a BGE codebook for the same held-out candidates; direct IDs are therefore
an exact, smaller baseline for this identity-retrieval task. A successful
alignment/capsule result would show bounded cross-model vector retrieval, not
an advantage over IDs, arbitrary thought transfer, or agent task success.
AG News lists its license as unknown; no source texts or vectors are to be
committed.
