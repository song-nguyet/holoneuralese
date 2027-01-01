# HoloNeuralese: scientific legitimacy, evidence, and repair plan

**Bilingual audit (English / Tiếng Việt) · 2026-12-31**

This is an evidence audit of the repository and the experiments linked from
[HoloNeuralese Science Lab](https://github.com/song-nguyet/holoneuralese-science).
It separates mathematical correctness, software behavior, benchmark evidence,
and claims about real-world utility. A passing unit test is evidence that a
specific implementation behavior holds; it is not independent scientific
replication.

## Verdict / Kết luận

**English.** HoloNeuralese is a real, executable research-software project.
Its unitary Fourier binding has a valid narrow algebraic property: for a role
whose Fourier coefficients all have unit magnitude (with the real-signal DC
and Nyquist constraints), circular binding is norm preserving and unbinding
recovers the input up to floating-point error. The repository also contains
working implementations and repeatable synthetic measurements. That is not
“fake.”

Some public language has run ahead of the evidence. The results do not
establish general machine-to-machine “telepathy,” general safety monitoring,
formal Byzantine tolerance, general steganography defense, or space
qualification. They establish a structured vector-symbolic encoding with
specific measured behaviors under specified synthetic and sentence-embedding
conditions. README disclosure of limits is a strength; the remaining job is
to make every headline match those limits. The repository reports **zero
independent external reproductions**, so the empirical claims remain
owner-run until outside groups reproduce them.

**Tiếng Việt.** HoloNeuralese là một dự án phần mềm nghiên cứu có mã chạy
được, không phải sản phẩm bịa ra. Phép bind Fourier đơn nguyên có tính chất
đại số hẹp nhưng hợp lệ: với role có mọi hệ số Fourier độ lớn bằng 1 (đồng
thời thỏa điều kiện DC/Nyquist của tín hiệu thực), bind bảo toàn chuẩn và
unbind khôi phục đầu vào đến sai số số thực dấu phẩy động. Repo cũng có các
triển khai và phép đo tổng hợp có thể chạy lại. Vì vậy gọi toàn bộ repo là
“phét” là không đúng.

Tuy nhiên, một số cách quảng bá rộng hơn bằng chứng. Kết quả hiện tại chưa
chứng minh “thần giao cách cảm” tổng quát giữa mô hình, giám sát an toàn tổng
quát, chống Byzantine theo định lý, chống steganography tổng quát hay khả
năng đạt chuẩn không gian. Bằng chứng hiện ủng hộ một giao thức vector-symbolic
có cấu trúc với hành vi đo được trong các điều kiện synthetic và một số bộ
embedding câu cụ thể. README đã công khai giới hạn — đó là điểm tốt; bước kế
tiếp là làm cho tiêu đề và claim khớp hoàn toàn với giới hạn ấy. Repo hiện
ghi nhận **0 tái lập độc lập bên ngoài**, nên các kết quả thực nghiệm vẫn là
kết quả do nhóm chủ repo chạy cho đến khi bên ngoài tái lập.

## Claim-by-claim audit / Rà soát từng claim

| Claim / Tuyên bố | Evidence / Bằng chứng | Status / Đánh giá |
|---|---|---|
| Exact unitary inversion / Nghịch đảo đơn nguyên chính xác | Algebra follows from unit-modulus Fourier spectrum; tests measure ~1e−15 relative error for tested vectors. | **Supported narrowly / Được hỗ trợ trong miền hẹp.** State the exact role constraints and float64 scope. |
| 48-way capacity and 96.53% Top‑1 / 48 nhánh, 96,53% Top‑1 | Repository synthetic codebook benchmark; new 100-cell sweep: at d/K≈32, float64/8/4-bit means ~99.5%; at d/K≈8 only ~42.5%. | **Condition-dependent / Phụ thuộc điều kiện.** Never present one capacity number without d, codebook size, distribution, precision, decoder, seeds and trial count. |
| Cross-model alignment / Căn chỉnh xuyên mô hình | Sentence embedding experiments report strong MiniLM→BGE results at many anchors. README has multiple anchor-count figures and older synthetic figures. | **Promising but bounded / Có triển vọng nhưng có giới hạn.** Reconcile 400-vs-1,500 anchor figures and keep synthetic/real tables separate. This is embedding alignment, not demonstrated latent-state exchange between arbitrary LLMs. |
| “5,594× faster” resonator / “Nhanh hơn 5.594 lần” | 178.8 iterations vs 1,000,000 exhaustive candidates. | **Not a wall-clock speedup / Không phải tăng tốc thời gian thực đã chứng minh.** Report operation counts and wall-clock against optimized baselines, same hardware and stopping criterion. |
| Surgical redaction / Xóa nhánh nguy hiểm | Exact known-vector subtraction works in controlled algebraic tests. Blind subtraction can damage benign branches; reconstruction-excluding works in tested setup but requires authoritative codebook. | **Prototype, not safety guarantee / Nguyên mẫu, không phải bảo đảm an toàn.** No natural-language intent detector or adversarial deployment validation. |
| Spectral firewall / Tường lửa phổ | Narrowband spike suppression measured; spread-spectrum probes bypass detection and preserve payload. | **Narrowband-only / Chỉ narrowband.** Calling it a general steganography firewall is false under the tested threat model. |
| Byzantine-resilient swarm / Đồng thuận chống Byzantine | Fixed synthetic poisoning tests and a Krum-inspired/MAD heuristic. | **Empirical heuristic, no general theorem / Heuristic thực nghiệm, chưa có định lý tổng quát.** Arbitrary Byzantine tolerance is not established. |
| Keyed cipher / Mã hóa khóa chung | HMAC detects edits when correctly verified; README discloses shared-key, nonce and non-AEAD limits. | **Integrity is not confidentiality / Toàn vẹn không đồng nghĩa bí mật.** Do not call it zero-knowledge or a replacement for standard AEAD. CRC32 on bare NTP capsules is not authentication. |
| Rust FFT 298 μs / FFT Rust 298 μs | Repo's own Stage-4 same-VM measurement reports 355–375 μs vs NumPy ~146 μs. | **Historical benchmark, not current speed claim / Số đo cũ, không chứng minh nhanh hơn hiện tại.** Keep the zero-dependency value proposition; refresh benchmark matrix. |
| Space resilience / Bền với môi trường vũ trụ | 9,000 synthetic channel transmissions; robust winsorization recovers sparse impulse/burst cases. | **Useful simulated channel result, not space qualification / Có ích trong mô phỏng, không phải chứng nhận không gian.** No RF link budget, orbital channel, radiation hardware or flight telemetry. |

## What the new experiments establish / Thí nghiệm mới thực sự xác lập gì

1. The 100-cell factorial shows a strong load × precision interaction. For
   synthetic unitary codebooks, 4-bit retrieval stayed near float at d/K≈32,
   while 2-bit and high load degraded sharply. This falsifies a universal
   dimension-only capacity rule.
2. Role ablation confirms the exact algebraic advantage (self-inverse error
   ~1e−15 vs ~1 for Gaussian roles) but finds little or no Top‑1 advantage at
   easier loads. Exact inversion and downstream utility are separate claims.
3. Space-channel Monte Carlo found that missing coordinates are less damaging
   than strong diffuse or burst noise at high K. At K=48, AWGN 0 dB yielded
   74.0% Top‑1, −10 dB 13.1%, and burst interference 49.5%.
4. The MAD winsorizer improved K=48 sparse-impulse Top‑1 from 52.1% to 96.2%
   and burst Top‑1 from 49.6% to 91.5%; it did not improve AWGN. This is a
   concrete, opt-in receiver contribution with a falsifiable scope.
5. Same-role valid-codeword injection can override an unauthenticated capsule.
   Authenticate before decode; do not infer that the experiment defeats the
   keyed MAC.
6. The receiver winsorizer's operating envelope is narrower than the first
   probe suggests: at K=48, a 64-coordinate burst at 12× capsule coordinate
   RMS improves only 15.1%→63.1% with 4σ clipping (residual relative vector
   error remains >1). This is a measured counterexample to “burst-safe.”
7. A longer paired run (1,000 transmissions/cell) confirms large impulse and
   short-burst gains with bootstrap CIs, no AWGN gain, and only 64.34% Top‑1
   for K=48 under 64-sample bursts. The filter helps, but recovery is still
   not reliable for that high-load case.
8. The resonator recovers the exact target in 87.5% of 40 single-triple trials
   at 20-item factor codebooks, falling to 82.5% with 1 or 3 half-weight
   distractor triples. Its confidence flag did not mark a nonexistent triple
   as confident in these 240 trials, but it can select a real lower-weight
   distractor instead of the intended target. This is a limit, not validation
   of general compositional reasoning.
9. Ten boundary probes found scale-dependent false confidence: unnormalized
   random vectors were “confident” 100/100 times with scores >1, while
   unit-norm versions were 0/100. The resonator now normalizes input and
   codebook rows; scale-invariance tests pass and random false confidence is
   0/100 at both scales in the rerun. This fixes a concrete bug, not broader
   confidence calibration on real tasks.
10. The Unicode feature stress test used 8 script groups, 5 seeds and 1,000
    synthetic role-coded strings per seed/script. The prior ASCII cleaner
    erased all value text in six non-Latin groups, leaving one unique vector
    per 1,000-item codebook and 1/128 deterministic Top-1 due to `argmax` tie
    order. NFKC plus Unicode letter/number/mark retention produced 1,000
    unique vectors and 100% exact retrieval in these identity probes; the
    English ASCII control stayed at 100%. A 24-item Vietnamese tone-mark
    probe rose from 8 to 24 distinct vectors. This establishes orthographic
    preservation for these fixtures only, not semantic understanding,
    translation, or cross-language alignment.

All of these are owner-run synthetic experiments. The JSONL artifacts,
seeds and scripts are in Science Lab; the channel helper and tests are in
this repository. The confidence intervals in small-cell sweeps are descriptive
and should not be mistaken for independent replication.

## Required repair plan / Kế hoạch cải thiện bắt buộc

### P0 — Claim hygiene and reproducibility

- Replace “telepathy” and broad “safety/firewall/Byzantine” headlines with
  “structured vector-symbolic communication” and explicit operating scope.
- Make one canonical benchmark table with dataset/codebook, d, K, d/K,
  quantizer, candidate count, train/test separation, seeds, repeats, hardware,
  and confidence interval. Remove stale duplicates and reconcile anchor counts.
- For every speedup, publish wall-clock, baseline implementation, hardware,
  warm-up, repetitions and variance; distinguish iteration reduction from
  runtime speedup.
- Add CI assertions for known negative findings: spread-spectrum bypass,
  blind-redaction collateral damage, role-injection attack without MAC, and
  the unitary-vs-Gaussian inversion distinction.

### P1 — Security and safety boundaries

- Keep bare capsules explicitly unauthenticated. MCP tools still accept bare
  NTP URIs, so callers must authenticate/decrypt at the transport boundary
  before tool dispatch. `AEADTransport` now provides an optional AES-GCM
  envelope plus a thread-safe in-process `ReplayWindow`. Applications still
  need unique nonce management and durable/distributed replay state because
  AEAD alone does not reject replays and the helper does not persist state.
- Add threat-model tests that tamper with each field, reorder/replay messages,
  mismatch keys, truncate frames, and inject branches. Specify whether MAC
  verification occurs before any semantic decode.
- Reframe redaction as codebook- and monitor-dependent filtering. Evaluate
  false positives, false negatives, benign collateral damage and adaptive
  attacks on held-out concepts; do not describe it as autonomous intent safety.
- Treat the spectral firewall as narrowband anomaly mitigation. A separate
  structural projection or authenticated schema is needed for spread-spectrum
  payloads; report what information that projection destroys.

### P2 — External scientific validation

- A first analysis-locked learned-embedding probe is complete on one pinned
  MiniLM checkpoint and the STS-B test split; at its boundary the g4−i4
  refine8 estimate was +1.80 pp [95% CI −2.32,+5.99], while a shared-codebook
  direct-ID baseline used fewer bytes and was exact by construction
  ([report](learned_embedding_precision_frontier_stsb.md)). Expand to multiple
  model pairs/languages and stronger matched-rate baselines before making a
  broad application claim.
- A preregistered AG News test-split follow-up with the same MiniLM checkpoint
  estimated +4.09 pp at K=48 [95% CI −0.20,+8.45]; this is also inconclusive,
  and the lower bound misses the +2 pp materiality rule
  ([report](learned_embedding_precision_frontier_agnews.md)). The two datasets
  provide domain variation, not model-family generality or outside replication.
- A preregistered MiniLM→BGE capsule-transfer study on the same AG News text
  pool found that 512 paired anchors improved g4 K=32 Top-1 over unaligned
  MiniLM by +7.27 pp [95% CI +6.52,+8.02], clearing its +5 pp threshold. But
  the aligned capsule reached only 9.28% Top-1 versus 99.67% for BGE self-space
  and 100% for direct fp16 vectors; it fails a registered −5 pp non-inferiority
  criterion by a wide margin ([report](cross_model_capsule_transfer_agnews.md)).
  Individual-vector Procrustes success therefore did not preserve reliable
  multi-role superposition in this setting.
- A prospective geometry-aware follow-up added E5-small-v2 and SST-2 movie-
  review text. At the registered SST-2→E5 cell, whitened Procrustes scored
  5.03% versus 9.13% for centered orthogonal Procrustes; paired change
  −4.09 pp [95% CI −4.94,−3.25], opposite the registered +5 pp benefit claim.
  Whitening also reduced direct fp16-vector Top-1 despite a higher mean paired
  cosine. AG News→BGE and AG News→E5 secondary comparisons had the same
  direction. This rejects the tested covariance-whitening repair and does not
  establish that all nonlinear or learned maps fail
  ([bilingual report](geometry_aware_cross_model_ood.md),
  [preregistration](geometry_aware_cross_model_ood_preregistration.md)).
- A subsequent registered experiment moved the centered Procrustes transform
  to the receiver codebook while keeping MiniLM capsules native. On SST-2→E5,
  512 anchors, K=32, reverse-codebook Top-1 was 7.94%, below centered-forward
  at 9.13%; paired change −1.188 pp [95% CI −2.141,−0.250]. Reverse mapping
  exceeded unaligned transfer by +5.172 pp, but stayed 78.891 pp below E5
  self-space. This rejects that tested placement as an improvement over the
  forward map; it does not rule out other receiver-side or learned methods
  ([report](reverse_codebook_transfer.md),
  [preregistration](reverse_codebook_transfer_preregistration.md)).
- A registered CCA subspace sweep on SST-2→E5 failed its fixed r=128 primary:
  6.92% versus 9.13% for centered-forward Procrustes; paired change −2.203 pp
  [95% CI −3.141,−1.234]. A fixed r=32 secondary rank reached 16.41% and was
  +7.281 pp above the baseline at this cell; it also had positive point
  estimates in all 18 pool/anchor/load cells. The rank sweep was not adjusted
  for multiplicity and r=32 needs a separate confirmatory run. Higher ranks
  declined sharply, and even r=32 remained far below receiver self-space
  ([bilingual report](canonical_cca_subspace_transfer.md),
  [preregistration and numerical amendment](canonical_cca_subspace_transfer_preregistration.md)).
- A prospective fixed-rank r=32 CCA replication on the unseen BANKING77 test
  pool reached 80.16% Top-1 versus 33.02% for centered-forward Procrustes on
  MiniLM→E5 at 512 anchors/K=32/g4; paired gain +47.141 pp [95% CI
  +45.062,+49.188]. It met the registered −5 pp non-inferiority margin against
  E5 self-space (−0.359 pp [−4.406,+3.719]). MiniLM→BGE also gained +48.500 pp
  over the centered baseline, while remaining 14.391 pp below BGE self-space.
  This confirms the low-rank method on a new fixed banking-query pool but is
  still owner-run identity retrieval, not independent replication, intent
  classification, or general hidden-state interoperability
  ([bilingual report](canonical_cca_r32_banking77_replication.md),
  [preregistration](canonical_cca_r32_banking77_replication_preregistration.md)).
- Invite an outside group to run the scripts without author-provided caches;
  record environment, exact artifact hashes and deviations.
- Test the receiver winsorizer on real channel traces and diverse synthetic
  tails. Compare raw, MAD clipping, robust regression and standard FEC under
  matched bandwidth/latency budgets. Report clean-signal distortion as well
  as recovery.
- A synthetic codebook-clustered precision study now includes an analysis-locked
  50-seed × 4-capsule follow-up. At K=128 its paired g4−i4 refine8 gain was
  +6.86 pp [95% CI +3.09,+10.64] in the synthetic unitary-codebook protocol
  ([report](independent_codebook_precision_frontier_50x4.md)). Subsequent
  learned-embedding precision probes on STS-B and AG News returned K=48 point
  estimates of +1.80 and +4.09 pp, respectively; both CIs cross zero. A
  separate cross-model capsule transfer showed a material alignment gain but
  only 9.28% Top-1 at its primary cell versus 99.67% for BGE self-space. The
  synthetic gain remains unconfirmed as a general learned-codebook effect;
  all findings stay owner-run and bounded to their stated codebooks and
  protocols.

### P3 — Product/API correctness

- Export `winsorize_channel_impulses` as an explicit optional receiver helper
  with its threshold in robust-sigma units; keep raw decode available for
  controls. This is an opt-in coordinate filter, not a channel profile.
- Add a versioned channel-profile interface only after calibration data exists.
  Do not hard-code a universal “safe K” from the current synthetic table.
- Keep benchmark scripts executable from a clean install and CI-check their
  schema/output shape. CI now rebuilds the bounded core benchmark artifact
  and validates its top-level schema.

### Implementation status

The README, paper, bilingual explainer, interactive demo, package metadata,
MCP tool descriptions, and benchmark figure now use scoped claims. Default
text preprocessing now preserves Unicode letters, numbers, and marks after
NFKC normalization; that improves script representation but does not supply
multilingual semantics. The
resonator API labels its score as a reconstruction cosine rather than a
probability. The package exposes the optional receiver winsorizer and an
optional AES-256-GCM envelope with an in-process replay-window helper. These changes improve claim and interface
clarity; they do not create independent scientific replication, real RF
validation, or an AI-agent task win. Those remain open external evaluations.

## Bottom line / Kết luận ngắn

**English:** Real math and real code; some valid narrow empirical results;
not yet independently validated science, and several broad product claims
remain unsupported. The honest path is to narrow the claims, preserve negative
results, harden authentication, and replicate on real tasks and external
hardware.

**Tiếng Việt:** Có toán học thật và mã chạy thật; có một số kết quả thực
nghiệm hẹp hợp lệ; chưa phải khoa học đã được tái lập độc lập, và một số claim
sản phẩm rộng chưa có bằng chứng. Hướng đúng là thu hẹp claim, giữ nguyên kết
quả âm, bắt buộc xác thực đúng chỗ, rồi tái lập trên tác vụ thực và phần cứng
bên ngoài.

**Anchor-poisoning follow-up / Thử nghiệm anchor bị đầu độc:** In 16 synthetic
cells, residual trimming improved held-out cosine when anchor count exceeded
dimension: at d=64, 128 anchors, and 20% corrupted pairs, cosine rose 0.815→0.957;
at 30% poison, 0.723→0.893. With only d anchors, the full-rank constraint
prevents dropping observations and trimming gives no gain. Top‑1 saturated in
many cells, so cosine is the more informative diagnostic. This is a candidate
robust-fit method, not validation on real model pairs. / Trong 16 ô synthetic,
cắt theo residual tăng cosine held-out khi số anchor lớn hơn số chiều: d=64,
128 anchor, 20% cặp bị làm bẩn, cosine tăng 0,815→0,957; 30% tăng
0,723→0,893. Khi chỉ có đúng d anchor, yêu cầu full-rank không cho phép bỏ
điểm nên trimming không cải thiện. Top‑1 bão hòa ở nhiều ô, vì vậy cosine
hữu ích hơn để nhìn ra suy giảm. Đây là hướng ước lượng bền vững cần kiểm tra
thêm, chưa phải xác nhận trên cặp mô hình thật.

**Ten boundary probes and repaired confidence scale / Mười phép thử biên và
sửa scale confidence:** The 4,000-trial battery found that a non-composite
random input at norm ≈√d was marked confident 100/100 times with score >1;
the same direction at unit norm was 0/100. The factorizer now normalizes the
composite and codebook rows. After the fix, both scales gave 0/100 false
confidence and the score was scale-invariant; regression tests cover this.
Other probes found 35% Top‑1 when one branch had half the amplitude of 15
interferers, 64% with a 0.99-cosine near-duplicate candidate, and a 48/52
target/decoy split for equal-weight same-role collisions. / Bộ 4.000 lượt
phát hiện đầu vào ngẫu nhiên không phải composite, norm xấp xỉ √d, bị báo
confident 100/100 lần với score >1; cùng hướng ở norm 1 thì 0/100. Factorizer
đã chuẩn hóa composite và các hàng codebook. Sau sửa, cả hai scale đều 0/100
false-confidence và score bất biến theo scale; đã có regression test. Các
probe khác ghi nhận Top‑1 35% khi một nhánh chỉ có nửa biên độ so với 15 nhánh
nhiễu, 64% với ứng viên gần trùng cosine 0,99, và tỷ lệ target/decoy 48/52
khi hai giá trị cùng role cùng trọng số.

**Long confidence run / Chạy dài confidence:** 10,002 calls after the fix
measured null false confidence at 2/1,667 (0.12%) for scales 1e−4 and 1,
and 0/1,667 at 1e4; true-composite confidence/exact recovery was 80.4–82.7%
at d=64. Scores are clamped to [-1,1], but threshold 0.5 is not perfect even
in this synthetic setting. / 10.002 lần gọi sau sửa đo false-confidence của
null là 2/1.667 (0,12%) ở scale 1e−4 và 1, và 0/1.667 ở 1e4; confidence/tìm
đúng composite đạt 80,4–82,7% tại d=64. Score đã chặn trong [-1,1], nhưng
ngưỡng 0,5 vẫn chưa hoàn hảo ngay trong thiết lập synthetic này.

**Resonator follow-up / Thử nghiệm bổ sung resonator:** At d=512 and 20-item
factor codebooks, exact target recovery was 87.5% for a single triple and
82.5% with one or three half-weight distractors (40 trials/cell). The
confidence gate did not accept a nonexistent triple in this small synthetic
sample, but it sometimes returned a real distractor rather than the intended
full-weight target. / Với d=512, codebook 20 phần tử cho mỗi nhân tố, tìm đúng
triple đích đạt 87,5% khi đứng riêng và 82,5% khi có một hoặc ba triple nhiễu
nửa trọng số (40 lượt/ô). Cổng confidence không chấp nhận triple không tồn
tại trong mẫu synthetic nhỏ này, nhưng đôi lúc trả về triple nhiễu có thật
thay vì triple đích đủ trọng số.

**Additional receiver limit / Giới hạn bổ sung của bộ lọc:** A follow-up
54-cell study shows the 4σ winsorizer is effective for short strong bursts but
not long ones at high load: at K=48, 64 coordinates × 12× coordinate RMS gives
15.1% raw Top‑1 and 63.1% after clipping, with residual relative vector error
still above 1.0. The helper must remain opt-in and its docs must not imply
general burst protection. / Thí nghiệm 54 ô cho thấy lọc 4σ xử lý tốt burst
mạnh ngắn nhưng không đủ cho burst dài khi tải cao: K=48, 64 tọa độ × 12 lần
RMS mỗi tọa độ chỉ tăng Top‑1 từ 15,1% lên 63,1%, sai số vector dư vẫn >1,0.
Hàm phải tiếp tục là tùy chọn; tài liệu không được mô tả nó như biện pháp
chống burst tổng quát.
