# Decoder v2 synthesis: joint residual decoding, counting bound, robustness, and confidence

**Owner-run synthesis · 2026-12-30**

**English.** This report consolidates the decoder, receiver, wire-precision,
and alignment changes made after the 2026-12-31 scientific-legitimacy audit,
with pointers to the scripts and raw JSONL results. All numbers below are
owner-run synthetic experiments with fixed seeds; there are still zero
independent external reproductions. They do not establish general latent-state
telepathy, real-LLM capacity, or safety guarantees.

**Tiếng Việt.** Báo cáo này tổng hợp các cải tiến decoder, receiver, độ chính
xác wire và căn chỉnh sau đợt audit 2026-12-31, kèm script và kết quả JSONL.
Mọi con số đều là thí nghiệm synthetic do nhóm chủ repo chạy với seed cố định;
vẫn chưa có tái lập độc lập bên ngoài. Các kết quả không chứng minh trao đổi
hidden-state tổng quát, capacity trên LLM thật hay bảo đảm an toàn.

## 1. What changed

| Area | New capability | Where |
|---|---|---|
| Joint decoding | `decode_all_residual(_ranked/_checked/_report)`, `decode_capsule_joint`; greedy cross-talk cancellation, optional `refine_passes` block-coordinate LS refinement and `restarts` multi-start | `src/holoneuralese/unitary_hrr.py` |
| Reconstruction / redaction | `reconstruct_from_decoded(..., joint=True, refine_passes, restarts, fit_amplitudes=False)`; `surgical_redact` drops the role from `manifest_roles`; `redact_roles_codebook` batch-removes multiple roles in one joint fit | `src/holoneuralese/integrity.py`, `unitary_hrr.py` |
| Confidence | per-role |cosine| gate (`min_cosine`), global `explained_energy_fraction`, `globally_consistent` (`energy_tolerance`) | `unitary_hrr.py`, MCP `holo_decode_all`, CLI `decode-all` |
| Robust receiver | MAD 4-sigma winsorization + joint decode (`decode_capsule_robust`, MCP `winsorize_sigma`) | `channel_robust.py`, `mcp_server.py` |
| Wire precision | uniform `i4`/`i8`, Gaussian Lloyd-Max `g4`, 3-bit Gaussian `g3`, raw/zlib binary frames (`encode_ntp_bytes`/`decode_ntp_bytes`), MCP/CLI `bits="g4"/"g3"` | `capsule.py`, `mcp_server.py`, `cli.py` |
| Episodic memory | vector index cache (`PRAGMA data_version`), joint role recall + auto refine, JSONL/records export-import, delete, session filter, CLI/MCP tools | `episodic_memory.py`, `mcp_server.py`, `cli.py` |
| Resonator | batched C sub-block evaluation (bit-identical), retry schedule `retry_on_failure` | `unitary_hrr.py` |
| Alignment | robust trimmed Procrustes (`fit(..., robust=True)`) | `procrustes_bridge.py` |
| Rust core | half-size real FFT (`rfft_real`/`irfft_real`), bind/unbind ~1.5x faster | `rust/src/lib.rs` |
| Shared-codebook speed | `JointCodebookDecoder` spectral/role cache; batched final scoring; top-1/checked skip full ranked lists; 1.36-2.54x faster with 0 mismatches | `unitary_hrr.py`, `docs/joint_decoder_prepared.md` |
| Flagship diversity receiver | `combine_diverse_capsules` / `decode_capsule_diverse`: repeated g3 frames with per-copy winsorization + mean/median; fewer bytes than f16 with large AWGN/burst gains | `channel_robust.py`, `docs/g3_diversity_receiver.md` |
| Fit reuse | Report and redaction reuse final-pick LS fit/amplitudes; report 1.10-1.24x, batch redaction 1.22x faster with identical outputs | `unitary_hrr.py`, `docs/report_fit_reuse.md` |
| Incremental Gram | Refinement updates only changed Gram rows/columns + rhs: 1.15x/1.33x at K=112/128, exact same concepts/cosines | `unitary_hrr.py`, `docs/incremental_refine_gram.md` |
| Erasure FEC | Systematic RS(k,m) GF(256) shards for NTP1 frames; at matched ~1.28 KB, rs_8_8 p=.30 success 0.9743 vs repetition×2 0.9100 | `fec.py`, `docs/ntp_erasure_fec.md` |

## 2. Claim-by-claim evidence

Each row links a claim to its benchmark script, raw artifact, and the honest
limit. Confidence intervals, when reported in the scripts, are bootstrap
percentile intervals over trials/codebooks and are coarse at 2-6 trials.

### 2.1 Joint decoding beats single-role decoding at load

`benchmarks/decoder_capacity_frontier.py` -> `decoder_capacity_frontier_results.jsonl`
(d=1024, M=256, weights U(0.5,1), fp16 URI round-trip, 6 trials/cell):

| K | d/K | single | greedy joint | refine8 | refine8 + 4 restarts |
|---|---|---|---|---|---|
| 32 | 32.0 | 0.974 | 1.000 | 1.000 | 1.000 |
| 64 | 16.0 | 0.839 | 1.000 | 1.000 | 1.000 |
| 96 | 10.67 | 0.639 | 0.998 | 1.000 | 1.000 |
| 128 | 8.0 | 0.495 | 0.497 | 0.863 [0.655, 1.000] | 0.905 [0.715, 1.000] |

d=4096/M=512 (2 trials): single 0.854/0.740/0.650 vs greedy 1.000 and
refine8 1.000 at K=192/256/320 (d/K down to 12.8). Correlated rank-64
codebook at d=1024/K=64: single 0.763-0.809 vs joint greedy 1.000
(5 trials/cell). Runtime in the same frontier JSONL (this Android VM): at
d=1024 K=32-128, greedy joint is 31-95 ms/capsule vs 53-140 ms for K
independent single-role calls, refine8 costs 40-328 ms, and 4 restarts add
~3-5x on top; timings are device-dependent.

### 2.2 Counting-bound frontier

`benchmarks/decoder_counting_bound.py` -> `decoder_counting_bound_results.jsonl`;
extended in `docs/decoder_counting_bound.md`; larger codebooks in
`benchmarks/counting_bound_codebook_scaling.py` ->
`counting_bound_codebook_scaling_results.jsonl`.

- Ratio `K*log2(M)/d <= 0.875`: refine8 = 1.000 in every measured cell
  (M=256/512 at d=1024; M=1024/4096 at d=1024/2048).
- Boundary ratio ~1.0: single/greedy fall to ~0.45-0.61; refine8 lifts means
  to ~0.70-1.00 with high per-trial variance; d=1024/M=4096/K=85 was 0.824
  (4 trials). Restarts recovered 0.888/0.893 mean in the d=512/d=2048 cells.
- Beyond the bound (ratio 1.125): greedy 0.330/0.422, refine8 0.359/0.591.
- Precision at ratio 0.875 (d=1024, M=256, K=112): f16/i8/i4 all refine8 1.000
  (greedy 0.854/0.771/0.765).

The bound is a heuristic counting argument, not a theorem, because branch
weights are continuous positive amplitudes carrying extra side information.

### 2.3 Weight-skew robustness

`benchmarks/weight_skew_robustness.py` -> `weight_skew_robustness_results.jsonl`
(d=1024, M=256, 4 trials/cell, unit-unitary codebook):

- `one_dominant` (weight 10 on role_0, 0.2 elsewhere): single-role collapses to
  0.023-0.047; greedy 0.867-1.000; refine8 **1.000** at K=32/64/96.
- `loguniform` (10^U(-2,0)): single 0.292-0.430; greedy 0.521-0.930;
  refine8 **1.000** in all three K cells.
- Across all 15 cells (5 weight modes x 3 K), refine8 = 1.000. The global
  least-squares amplitude refit makes refinement amplitude-aware; single-role
  cosine normalisation is amplitude-blind.

### 2.4 Text-derived Bochner codebook

`benchmarks/text_codebook_capacity.py` -> `text_codebook_capacity_results.jsonl`
(128 distinct 3-word concepts, BochnerUnitaryEncoder(dim=1024) +
lightweight_text_embedding; off-diagonal mean |cos| 0.2345, max 0.858;
5 trials/cell):

| K | single | greedy | refine8 |
|---|---|---|---|
| 16 | 1.000 | 1.000 | 1.000 |
| 32 | 0.988 | 1.000 | 1.000 |
| 48 | 0.867 | 1.000 | 1.000 |
| 64 | 0.784 | 1.000 | 1.000 |
| 96 | 0.585 | 0.981 | 1.000 |

Caveat: hashed word/character features on synthetic word triples, not learned
LLM embeddings; bag-of-words permutations collide (motivated sorted triples).

### 2.5 Space-link synthetic channels

`benchmarks/space_joint_receiver.py` -> `space_joint_receiver_results.jsonl`
(d=1024, codebook 128, K=16/48, 50 trials/cell):

| K=48 scenario | single raw | winsor4 + single | winsor4 + joint greedy | winsor4 + joint refine8 |
|---|---|---|---|---|
| clean | 0.970 | 0.970 | 1.000 | 1.000 |
| AWGN 0 dB | 0.728 | 0.728 | 0.845 | 0.889 [0.868, 0.909] |
| AWGN -10 dB | **0.142** | 0.142 | 0.079 | 0.076 |
| cosmic impulse | 0.543 | 0.967 | 1.000 | 1.000 |
| 16-sample burst | 0.490 | 0.916 | 1.000 | 1.000 |
| 20% block fade | 0.932 | 0.934 | 1.000 | 1.000 |

Winsorization does nothing for AWGN; joint decoding is **worse** than
single-role at -10 dB (0.079 vs 0.142) and degrades under bursts without the
denoiser (0.392 at K=48). Synthetic controlled channels only.

**Energy-gated low-SNR fallback.** `decode_capsule_robust(...,
energy_fallback_margin=m)` optionally falls back to independent single-role
decoding when the joint solution's `explained_energy_fraction` is below
`min(1, K*log2(max(2,M))/dim + m)`. In
`benchmarks/adaptive_energy_receiver.py` -> `adaptive_energy_receiver_results.jsonl`
(calibration M=128/K=16,48; held-out validation M=128,256/K=16,48; AWGN
-10..+4 dB plus clean/impulse/burst/fade; 15 trials/cell), calibration
selected m=0.15; validation AWGN mean Top-1 went from 0.6150 joint / 0.6283
single to 0.6481 adaptive and overall from 0.7550 / 0.7515 to 0.7760, with
non-AWGN controls 1.0000 and zero fallback. Margins 0.10-0.12 were slightly
better on held-out validation and avoided false fallback at M=256/K=48 AWGN
0 dB. This is a heuristic selection rule (restores single-role baseline, not
FEC); it is exposed via `decode_capsule_robust`, CLI
`decode-all --energy-fallback-margin`, and MCP `holo_decode_all`
`energy_fallback_margin` through the shared helper
`decode_roles_with_energy_fallback`. Details and limits:
`docs/adaptive_energy_receiver.md`.

### 2.6 Global explained-energy confidence

`benchmarks/global_energy_confidence.py` -> `global_energy_confidence_results.jsonl`
(d=1024, M=256, refine8; K=32..128 four trials each + 4 random-noise capsules):

| group | trials | explained_energy_fraction | globally_consistent (>=0.99) |
|---|---|---|---|
| perfect decodes | 13 | min 1.000 | all true |
| imperfect decodes (K=128) | 3 | max 0.879 | all false, 0 accepted roles |
| random noise | 4 | max 0.281 | all false, 0 accepted roles |

The 0.99 tolerance is a heuristic, not a calibrated probability; tested only in
this seeded synthetic setting.

Channel caveat: `benchmarks/channel_energy_confidence.py` ->
`channel_energy_confidence_results.jsonl` (d=1024, codebook 128, K=48, 20
trials/cell, winsor4 + refine8): clean 20/20 consistent at 0.99; AWGN 0 dB
accuracy 0.908 but energy 0.495-0.563 and 0/20 consistent at 0.99/0.65;
cosmic impulse and 16-sample burst accuracy 1.000 but energy 0.913-0.990 /
0.744-0.835 so **0/20 consistent at 0.99** while a lower 0.65 threshold
accepts 20/20 of each and still rejects AWGN/noise (random noise energy
0.321-0.377). Thus the default 0.99 energy gate is a clean-capsule exactness
check, not a channel-quality gate; a lower threshold is an uncalibrated
heuristic.

### 2.7 Compact wire precision

`benchmarks/quantized_capsule.py`, `benchmarks/capsule_binary_wire.py`,
`benchmarks/gauss4_quantization.py` (+ matching JSONL files):

- d=1024 i4 binary frame: 716-1147 B, zlib-i4 578-675 B; JSON branch list
  606-2459 B; URI-i4 778-907 chars (K=16/32/64, roles included).
- Gaussian Lloyd-Max `g4` (scale = std) halves i4 MSE on capsule vectors
  (d=1024, M=256, K=112: cosine 0.9952 vs 0.9896, MSE 5.9e-4 vs 1.29e-3;
  greedy Top-1 0.797 vs 0.741; refine8 1.000 both). At K=128 boundary,
  refine8 mean 0.807 (g4) vs 0.781 (i4) vs 0.897 (f16), high variance.
- Gaussian 3-bit `g3` (`benchmarks/gauss3_quantization.py` ->
  `gauss3_quantization_results.jsonl`, d=1024/M=256, paired 4/6 trials):
  384 B payload vs 512 B for i4/g4 (128 B smaller raw frame; URI ~4-14%
  smaller), cosine 0.9828/MSE 2.14e-3 at K=112 vs i4 0.9898/1.29e-3 and g4
  0.9952/6.05e-4. Refine8 is 1.000 at K=112 for all formats, but greedy g3
  falls to 0.683 (i4 0.871, g4 0.897); at K=128 refine8 g3 0.704 vs g4 0.744,
  i4 0.626, f16 0.910. Bandwidth-first option, not a free precision gain:
  `docs/gauss3_quantization.md`. Independent 12-codebook follow-up
  (`benchmarks/g3_independent_codebooks.py` ->
  `g3_independent_codebooks_results.jsonl`, 2 capsules/cell, paired codebook
  bootstraps): K=112 refine8 1.0000 all formats, greedy g3−g4 −5.25 pp
  [−11.31, −0.19]; K=128 refine8 g3 0.7751 vs g4 0.8604 (−8.53 pp
  [−16.24, −0.23]) and i4 0.8158 (−4.07 pp, CI includes 0). Details:
  `docs/g3_independent_codebooks.md`.

### 2.8 Episodic memory

- Index cache (`benchmarks/episodic_index_cache.py`): 1000 episodes recall
  ~59-83 ms -> 1.2-2.6 ms (30-50x, same top-k ids; external append visible).
- Joint role recall (`benchmarks/memory_joint_role_decode.py`): K=32 plain
  unbind 0.80 -> joint 1.00 (15 seeded trials, 10-candidate pool); auto
  refine at high load (`manifest_roles*log2(codebook) > dim/2`), pinned K=96
  case where greedy mis-picks and auto-refine recovers.
- JSONL/records export-import, delete, session filter, CLI memory commands.
- Repeated role-recall path: target-only `rank_roles` ranking plus a bounded
  per-store Bochner text-feature cache (`text_cache_size`, default 1024);
  `benchmarks/memory_recall_cache.py` -> `memory_recall_cache_results.jsonl`
  measured 1.44-4.13x warm speedup vs the old path with identical results
  (2 fixed-seed trials/cell, 3 warm repeats, owner-run Android/Termux). Details:
  `docs/memory_recall_cache.md`.

### 2.9 Resonator and Procrustes

- Batched C sub-blocks: bit-identical triple/steps/similarity, M=512
  d=1024 31.35 s -> 10.36 s (3.0x); `retry_on_failure` 2.0*std pass raised
  M=256 seeded composite recovery 11/12 -> 12/12
  (`resonator_batched_retry_results.jsonl`).
- Robust trimmed Procrustes (`robust_procrustes_bridge_results.jsonl`):
  d=64 poison 20% cosine 0.810 -> 0.957, poison 30% 0.719 -> 0.901; clean
  anchors lose ~0.6-1.1 cosine points. Synthetic only.

### 2.10 Rust real FFT

`cargo run --release --bin holo-bench` at d=2048: bind+unbind 355-375 us ->
236-240 us (3 runs) after switching to N/2 complex FFT with Hermitian
half-spectrum; self-inverse cosine 1.000000000000. NumPy on the same VM is
still faster (~146 us/op); Python FFI agrees with NumPy to < 2e-15.

### 2.11 Shared-codebook prepared decoder and vectorized scoring

`benchmarks/joint_decoder_prepared.py` -> `joint_decoder_prepared_results.jsonl`
(d=1024/M=256, K=16/48/128; d=2048/M=512, K=96; refine 0/8; 2 fixed-seed
trials/cell, 2 timed calls/variant, rotated order): new capsule top-1/checked
methods are 1.36-2.05x faster than the legacy implementation and a reused
warm `JointCodebookDecoder` is 1.42-2.54x faster on top-1/checked, with 0
top-1/order mismatches across all candidates and max cosine difference
1.33e-15. Prepared construction + cold-call costs are reported separately
(about 16-63 ms at d=1024; payback ~2-3 calls depending on cell). Timings are
device/load-dependent owner-run synthetic measurements. Details:
`docs/joint_decoder_prepared.md`.

### 2.12 Batch multi-role codebook redaction

`benchmarks/batch_codebook_redaction.py` ->
`batch_codebook_redaction_results.jsonl` (clean d=1024/M=256, 2 fixed-seed
trials/cell, refine_passes=8): `redact_roles_codebook` full-cleans K=48/96/112
capsules 33.4x/43.1x/36.9x faster than sequential single-role redaction, with
zero wrong concepts, residual energy ~1e-18 for both, and max final psi
difference ~2.8e-15; partial 24-of-96 removal is 18.4x faster with unchanged
remaining-role Top-1 1.0000. Random-noise refusal gate: 10/10 refused. MCP
`holo_redact_codebook` exposes batch mode via `roles` (mutually exclusive with
`role`). Details and limits: `docs/batch_codebook_redaction.md`.

### 2.13 Flagship g3 repetition-diversity receiver

`benchmarks/g3_diversity_receiver.py` ->
`g3_diversity_receiver_results.jsonl` (d=1024, M=128, K=16/48, 20 trials/cell,
per-copy 4-sigma winsorize, refine8): send a g3-quantized capsule over r
independent channel uses, combine copies coordinate-wise (mean/median), then
decode. At K=48, g3×2 mean uses 2430 B vs f16 2855 B (0.85x, 6 vs 16
bits/coord) and raises Top-1: AWGN 0 dB 0.9135→0.9990, AWGN -6 dB
0.2260→0.4115, AWGN -10 dB 0.0604→0.1406, 64-sample burst 0.6594→0.9823
(paired 95% CIs exclude zero); g3×3 median reaches 1.0000 on 64-sample burst
but costs 3645 B (1.28x f16). At K=16, g3×2 uses 1406 B vs f16 2343 B and
raises AWGN -10 dB 0.3375→0.7094; g3×3 median uses 2109 B (0.90x) and reaches
0.7375. Latency/channel uses scale with r and copies must see independent
channel draws; owner-run synthetic only (details/limits:
`docs/g3_diversity_receiver.md`). Stress-test envelope
(`benchmarks/g3_diversity_envelope.py` -> `g3_diversity_envelope_results.jsonl`,
15 trials/cell): x3 median reaches 0.8361/0.6611 at 128/256-sample bursts vs
f16 0.2056/0.0486, but correlated AWGN rho=0.9/1.0 makes x2 mean 0.8458/0.8639
vs f16 0.8958/0.8889 (−5.0/−2.5 pp), and identical coherent bursts collapse
x2/x3 to g3×1 (0.7056). MCP `holo_decode_all` exposes the diversity path via
`ntp_uris` (mutually exclusive with `ntp_uri`), `diversity_method` mean/median,
and `winsorize_each_sigma`. Lossless zlib frames (`encode_diversity_frames` /
`decode_diversity_frames`, `benchmarks/g3_diversity_wire.py` ->
`g3_diversity_wire_results.jsonl`) lower wire bytes further: at K=16/48/112,
g3×2 is 0.53×/0.59×/0.68× one f16-zlib frame and g3×3 is 0.79×/0.89×/1.02×
(K=48: 1274/1911 B vs 2151 B); decoded vectors match raw g3 exactly. Details:
`docs/g3_diversity_envelope.md`, `docs/g3_diversity_wire.md`.

### 2.14 Weight-preserving reconstruction tradeoff

`benchmarks/weight_preserving_reconstruction.py` ->
`weight_preserving_reconstruction_results.jsonl` (d=512/M=64/K=16, 10
trials/mode; stego same as stage-1 probe, d=1024/M=200/K=32): default
unit-weight rebuild cosine 0.906 on positive-unequal weights and −0.148 on
signed weights; `fit_amplitudes=True` restores both to 1.000 (residual
~1e-9). However fitted amplitudes project ~17-19% of the spread-spectrum
payload and raise probe bit match from 0.0 (no residual) to ~0.83-0.86, so the
option stays opt-in and default sanitization behavior is unchanged. MCP
`holo_reconstruct` and CLI `holoneuralese reconstruct` expose the option (plus
`roles` subset, semantic-rff, and output `bits`). Details:
`docs/weight_preserving_reconstruction.md`.

### 2.15 Shared fit reuse in report/redaction

`benchmarks/report_fit_reuse.py` -> `report_fit_reuse_results.jsonl`
(d=1024/M=256, 2 fixed-seed trials × 3 timed calls/cell): reusing the
spectral decoder's final-pick LS fit makes `decode_all_residual_report`
1.10-1.24x faster across K=48/96/112 and refine 0/8, with identical decoded
mappings and max energy difference <1e-15; batch redaction (K=96, 24 targets,
refine8) is 1.22x faster with identical psi/roles/energy. Details/limits:
`docs/report_fit_reuse.md`.

### 2.16 Incremental refinement Gram update

`benchmarks/incremental_refine_gram.py` ->
`incremental_refine_gram_results.jsonl` (d=1024/M=256, refine8, 3 fixed-seed
trials × 2 timed calls/cell): updating only changed Gram rows/columns and rhs
in the refinement loop gives **1.15x** at K=112 and **1.33x** at K=128 with
identical concepts and max cosine diff 0.0; K=48/96 are within timing noise
(0.97x/1.01x). Details/limits: `docs/incremental_refine_gram.md`.

### 2.17 Early-stop restarts at K=128 boundary

`benchmarks/restart_early_stop.py` -> `restart_early_stop_results.jsonl`
(d=1024/M=256/K=128, refine8, fp16 round-trip, 12 fixed-seed trials): once an
improving random start reaches the near-exact threshold the restart loop stops
early. Mean Top-1 rose 0.8262 (R=0) → 0.8685 (R=4) → 0.9154 (R=8) → 0.9434
(R=16); R=16 mean time fell 1296.2 → 958.3 ms (1.35x) with identical
concepts/cosines (max diff 0.0); R≤4 savings were timing noise. Details:
`docs/restart_early_stop.md`.

### 2.18 Reed-Solomon erasure FEC for NTP1 frames

`benchmarks/ntp_erasure_fec.py` -> `ntp_erasure_fec_results.jsonl` (d=1024
M=128, compressed g3 frames 544 B at K=16 and 637 B at K=48; independent
packet erasures p=.05-.40): systematic RS(k,m) GF(256) shards. At K=48,
rs_8_8 (1280 B payload, 16 slots, tolerate 8 erasures) reaches success
0.9985/0.9743/0.8577 at p=.20/.30/.40 vs repetition×2 (1274 B) 0.9600/0.9100/
0.8400 and repetition×3 (1911 B) 0.9920/0.9730/0.9360; rs_16_16 at same
1280 B reaches 0.99997/0.9948/0.9080 with 32 slots. Real NTP FEC roundtrips
were exact for 20/20 random erasure patterns per config. Self-describing
`NTF1` packets add 19 B/shard (packet CRC + original-data CRC, with `ignore_corrupt=True` skipping CRC-failed packets as erasures); at K=48
framed rs_8_8 is 1584 B and rs_16_16 1888 B vs rep3 1911 B, with per-packet
CRC/index/metadata validation and reconstructed-data CRC rejecting
cross-message mixing (`benchmarks/ntp_fec_packets.py` ->
`ntp_fec_packets_results.jsonl`). CLI `fec-split`/`fec-join` and MCP
`holo_fec_split`/`holo_fec_join` expose the codec with exact-frame
URI/binary normalization (`normalize_ntp_bytes`, `ntp_bytes_to_uri`).
Payload bytes omit headers; independent erasure model only. Details:
`docs/ntp_erasure_fec.md`.

### 2.19 Alternating-polarity g3 diversity for common-mode noise

`benchmarks/polarity_diversity.py` -> `polarity_diversity_results.jsonl`
(d=1024/M=128/K=48, 15 trials/cell, refine8, per-copy 4-sigma winsorization):
encoding odd copies with `polarity=-1` adds `"pol": -1` to NTP1 metadata and
the decoder applies the sign back, so aligned copies carry alternating-sign
common noise. Against correlated AWGN at SNR 0 dB with copy-noise rho=0.9/1.0,
g3×2 mean rises from 0.8778/0.8472 to 1.0000/1.0000 (+12.22/+15.28 pp); at SNR
-6 dB rho=0.9/1.0 from 0.1972/0.2264 to 1.0000/1.0000 (+80.28/+77.36 pp);
identical coherent 64-sample bursts from 0.8375 to 1.0000 (+16.25 pp).
Negative-frame overhead is ~6.5–8.7 B per compressed g3 frame (x2 total still
~0.60× f16-zlib). An anti-correlated-pair control degrades 1.0000->0.8833
(-11.67 pp), so polarity is channel-matched, not universal; `pol` metadata is
unauthenticated (CRC32 only). CLI `diversity-frames` + repeated `--uri`
`decode-all` and MCP `holo_diversity_frames` + `holo_decode_all(ntp_uris)`
expose this path. Owner-run synthetic, not independent
replication. Details: `docs/polarity_diversity.md`.

### 2.30 Polarity-balanced combiner and auto interaction

Mixed-polarity copies (`pol` metadata `[+,-,...]` aligned to the same vector)
break gap-based `auto`/median when common-mode noise dominates; with explicit
`polarities`, `combine_diverse_capsules(..., method="polarity_mean")` uses
balanced weights `1/(2*n_plus)`, `1/(2*n_minus)` to cancel common mode exactly
(CLI/MCP extract `pol` and reject `auto` on mixed polarities).
`benchmarks/polarity_auto_comparison.py` ->
`polarity_auto_comparison_results.jsonl` (d=1024/M=128/K=48, 10 trials/cell):
at SNR 0 dB/rho=1.0, x3 polarity_mean 1.0000 vs auto/median 0.8750 (+12.5 pp);
at -6 dB/rho=1.0, 1.0000 vs auto 0.2354 (+76.46 pp); x2 mean alt already
cancels common mode exactly. Owner-run synthetic; not RF data or independent
replication. Details: `docs/polarity_auto_comparison.md`.

### 2.20 GF(256) FEC matmul and systematic fast path

`benchmarks/fec_speed.py` -> `fec_speed_results.jsonl` (four `(k,m,shard)`
configs, warm generator-matrix cache, exact equality assertions): replacing
the row-oriented GF(256) matmul with inner-dimension broadcasting gives
**2.03–5.84×** dense matmul speedup at 16/32/64-square shapes (8×4
encode-shape 0.87×, decode-shape 1.19×). A systematic all-data-shards fast
path decodes in **0.031–0.190 ms** (8–23× faster than mixed recovery on the
same payload); mixed data+parity decode is 0.72–3.63 ms per 4–8 KB on the
test host. A bounded `lru_cache(128)` caches read-only selected-inverse
matrices; its timing effect was small in this benchmark. Microbenchmark on
one host, not independent replication. Details: `docs/fec_speed.md`.

### 2.21 Grouped `NTG1` FEC packets

`FecShardSet.packetize_grouped(G)` packs G contiguous shards per `NTG1`
packet (20 B framing/packet vs 19 B/shard for `NTF1`); `decode_fec_packets`
accepts both formats. `benchmarks/ntp_fec_grouped.py` ->
`ntp_fec_grouped_results.jsonl` (K in {16,48}, 20 full-tolerance packet-loss
patterns/cell): K=48 grouped bytes at G=4 are 1360/1440 B for
`rs_8_8`/`rs_16_16` vs 1584/1888 B `NTF1` (0.71–0.75× rep3; 20/20 recovery
per cell). Tradeoff: one lost grouped packet erases up to G shards; at p=.20
rs_8_8 G=4 success is 0.9728 vs 0.9985 for 16 individual packets. CLI
`fec-split --shards-per-packet` and MCP `holo_fec_split(shards_per_packet)`
expose grouped packets. Synthetic independent packet-loss model only.
Details: `docs/ntp_fec_grouped.md`.

### 2.22 Authenticated AEAD + FEC pipeline

`src/holoneuralese/secure_fec.py` composes `AEADTransport` (AES-256-GCM) with
RS FEC: seal NTP1 frame -> shard UTF-8 envelope -> reconstruct any >= k shards
-> authenticate/decrypt before NTP decode. `benchmarks/secure_fec_pipeline.py`
-> `secure_fec_pipeline_results.jsonl` (d=1024/M=128, compressed g3, K in
{16,48}, rs_8_4/rs_8_8/rs_16_8, 20 erasure patterns/cell): AEAD envelope
expands frames ~1.43–1.45× (K=48 637→911 B); secure individual packets are
1.29–1.36× plain FEC; grouped G=4 secure bytes are 0.75–0.81× rep3 for
rs_8_4/rs_16_8 (rs_8_8 ~1.0×). All 20/20 individual and grouped erasure
patterns recovered exact capsule/metadata; forged valid-FEC tampered
ciphertexts and wrong key/context were rejected. Sequenced variants
(`*_sequenced` with `ReplayWindow`) authenticate sequence numbers, reject
replays/out-of-window sequences, and failed AEAD does not consume window
state; sequenced envelope adds 3 B for one-digit sequences (787→790 B K=16;
911→914 B K=48). `SqliteReplayWindow` persists/serializes replay state across
restarts and local instances sharing a SQLite file. `PersistentSqliteReplayWindow`
(cached WAL connection, subclass of `ReplayWindow`) improves fresh accepts
from ~4.98 ms/op to ~0.73 ms/op and replay rejection from ~0.293 ms/op to
~0.0197 ms/op (~6.9× combined: 3.42→0.496 ms/op) on the same benchmark run;
accepted by the sequenced AEAD/FEC APIs. Owner-run
synthetic; nonce uniqueness, tamper-evident/durable storage, and distributed
replay state remain caller-owned. Details: `docs/secure_fec_pipeline.md`,
`docs/persistent_replay_window.md`.

### 2.23 Strict NTP1 metadata schema

`capsule._validate_metadata` now rejects unknown metadata keys (allowlist
`d,s,r,q,sc,pol`), rejects `sc` on float `f16`/`f32` frames, and validates
`pol in {-1,1}`. Metadata JSON parsing uses `object_pairs_hook` to reject
duplicate object keys and `parse_constant` to reject non-standard
`NaN`/`Infinity`, making decode deterministic across JSON implementations.
Tests cover extra/hidden metadata keys, duplicate keys, non-finite constants
and stray float scale fields; all normal f16/i4/i8/g4/g3/polarity frames still
round-trip. This is structural validation, not sender authentication; role
names and vector bytes remain unauthenticated on bare capsules.

### 2.24 Hybrid auto diversity combiner

`combine_diverse_capsules(..., method="auto", auto_gap_factor=8.0)` and
`decode_capsule_diverse` select mean except at coordinates whose largest
inter-copy gap exceeds 8× the global median gap, where they use median; CLI
`decode-all` and MCP `holo_decode_all` expose the same option.
`benchmarks/auto_diversity_combiner.py` ->
`auto_diversity_combiner_results.jsonl` (d=1024/M=128/K=48, 3 g3 copies, 15
trials/cell, 8 cells): auto matches the better fixed mean/median on 7/8 cells
(one -0.28 pp L=64 burst difference), preserving mean's +9.03/+14.86 pp at
AWGN -10/-6 dB and median's +20.42/+25.56 pp at L=256/128 bursts; coherent
overlap remains 0.8542 for all combiners. Owner-run synthetic, emitted bytes
unchanged; heuristic gap factor not tuned per cell. Details:
`docs/auto_diversity_combiner.md`.

### 2.25 Binary AEAD envelopes for secure FEC transport

`AEADTransport.seal_bytes_binary` / `open_bytes_binary` (`NTAB`, 17 B header +
16 B GCM tag) and `seal_sequenced_binary` / `open_sequenced_binary` (`NTAS`,
25 B header) use domain-separated AAD and fail closed on magic/version/tag/
key/AAD errors; secure_fec accepts `binary_envelope=True` and auto-detects
binary/URI and base/sequenced envelopes, with CLI `--binary-envelope`.
`benchmarks/secure_fec_binary_envelope.py` ->
`secure_fec_binary_envelope_results.jsonl` (d=1024/M=128, K=16/48,
rs_8_4/rs_8_8/rs_16_8, G=4): binary envelopes are 73.3–73.6% of URI envelopes
(K=48 911→670 B), secure NTF1 bytes are 19–23% smaller, grouped binary bytes
0.56–0.76× rep3; 20/20 erasure/tamper patterns passed per cell. Owner-run
synthetic; key/nonce/replay policy unchanged and required. Details:
`docs/binary_aead_envelope.md`.

### 2.26 Text-feature embedding cache

`semantic_rff.lightweight_text_embedding` uses a bounded `lru_cache(1024)` for
inputs up to 16,384 characters (read-only cached arrays, writable caller
copies; longer inputs bypass), and `BochnerUnitaryEncoder.encode_text` caches
complete default unitary vectors in a bounded 512-entry LRU keyed by
encoder parameters and text (custom embeddings bypass).
`benchmarks/text_embedding_cache.py` -> `text_embedding_cache_results.jsonl`:
64 fixed texts, 20 warm repeats: `lightweight_text_embedding` 0.258→0.00105
ms/call (~245×), `encode_text` 0.402→0.00221 ms/call (~182×); cache hits
1,280, misses 64 for each; `clear_text_embedding_caches()` resets both.
Owner-run synthetic microbenchmark; no semantic/format change. Details:
`docs/text_embedding_cache.md`.

### 2.27 Burst-loss FEC study and erasure probability helpers

`fec.erasure_recovery_probability(k, m, p)` computes exact independent-erasure
recovery probability and `fec.burst_loss_success_probability(packets,
tolerance, p, L)` computes exact two-state Gilbert-Elliott burst loss by
dynamic programming; both are exported top-level.
`benchmarks/ntp_fec_burst_loss.py` -> `ntp_fec_burst_loss_results.jsonl`
evaluates exact burst probabilities (K=16/48, rs_8_8/rs_16_16, G=1/2/4/8,
p=.1/.2, L=1/4/8): independent binomial overstates bursty reliability (K=48
rs_16_16 p=.2,L=8: G=1 0.8957 vs 1.0000 independent), and grouping trades
resilience for bytes (p=.1,L=4: G=1 0.9889/1888 B vs G=8 0.9286/1360 B).
Owner-run synthetic exact calculation, not RF traces or independent
replication. Details: `docs/ntp_fec_burst_loss.md`.

### 2.28 Centered orthogonal Procrustes bridge option

`ProcrustesHeterogeneousBridge.fit(..., center=True)` fits the rotation on
padded/normalized anchors after subtracting source/target bus means and stores
means for `sender_to_bus`; robust trimming refits means/rotation per kept set.
`benchmarks/procrustes_centering.py` ->
`procrustes_centering_results.jsonl` (d=64, 128 anchors, 256 held-out pairs,
5 seeds, noise 0.03, shift 0/0.5/1/2): centered vs uncentered held-out cosine
0.9624 vs 0.9629 (-0.05 pp) at shift 0, 0.9050 vs 0.7007 (+20.43 pp) at 0.5,
0.8983 vs 0.8123 (+8.60 pp) at 1.0, 0.9442 vs 0.9287 (+1.55 pp) at 2.0.
Synthetic only; not raw-embedding protocol or independent replication.
Details: `docs/procrustes_centering.md`.

### 2.29 Structural projection audit metrics

`integrity.reconstruct_with_audit(...)` wraps `reconstruct_from_decoded` and
reports original/rebuilt/residual energy, residual and rebuilt energy
fractions, cosine with rebuilt, max absolute residual, and roles; CLI
`reconstruct` and MCP `holo_reconstruct` return the four scalar metrics while
keeping prior fields. `benchmarks/structural_projection_audit.py` ->
`structural_projection_audit_results.jsonl` (d=1024/K=32/M=200, 10 trials/
cell, additive probe amps 0/.02/.05/.1/.2): clean residual 0; probe residual
energy fractions 0.000408/0.002518/0.010033/0.038087 while Top-1 stays 1.0
and bit match rate is 0.0. Owner-run synthetic, not a general steganography
guarantee. Details: `docs/structural_projection_audit.md`.

## 3. What is still not established

1. **No real learned-embedding decoder study.** The text codebook uses hashed
   word/character features; a learned-embedding study needs pinned real model
   vectors and a pinned data source.
2. **No independent replication.** All results are owner-run with fixed seeds.
3. **Counting-bound cells are synthetic and near-boundary variance is high**;
   the bound is heuristic for this weighted superposition model.
4. **Confidence gates are heuristics.** `min_cosine` and `energy_tolerance` are
   thresholds, not calibrated probabilities; they were not validated across
   channels or real tasks.
5. **No noisy-channel guarantee.** Joint decoding helps sparse impulse/burst
   channels after winsorization, helps AWGN 0 dB, and hurts at AWGN -10 dB.
6. **Wire quantization near the boundary**: i4/g4 lose accuracy vs f16 at
   K=128 (ratio 1.0); refine8 recovers at ratio <= 0.875.

## 4. Reproduction commands

```sh
PYTHONPATH=src python benchmarks/decoder_capacity_frontier.py
PYTHONPATH=src python benchmarks/decoder_counting_bound.py
PYTHONPATH=src python benchmarks/counting_bound_codebook_scaling.py
PYTHONPATH=src python benchmarks/weight_skew_robustness.py
PYTHONPATH=src python benchmarks/text_codebook_capacity.py
PYTHONPATH=src python benchmarks/space_joint_receiver.py
PYTHONPATH=src python benchmarks/adaptive_energy_receiver.py
PYTHONPATH=src python benchmarks/g3_diversity_receiver.py
PYTHONPATH=src python benchmarks/g3_diversity_envelope.py
PYTHONPATH=src python benchmarks/g3_diversity_wire.py
PYTHONPATH=src python benchmarks/weight_preserving_reconstruction.py
PYTHONPATH=src python benchmarks/report_fit_reuse.py
PYTHONPATH=src python benchmarks/incremental_refine_gram.py
PYTHONPATH=src python benchmarks/global_energy_confidence.py
PYTHONPATH=src python benchmarks/quantized_capsule.py
PYTHONPATH=src python benchmarks/capsule_binary_wire.py
PYTHONPATH=src python benchmarks/gauss4_quantization.py
PYTHONPATH=src python benchmarks/gauss3_quantization.py
PYTHONPATH=src python benchmarks/g3_independent_codebooks.py
PYTHONPATH=src python benchmarks/memory_joint_role_decode.py
PYTHONPATH=src python benchmarks/episodic_index_cache.py
PYTHONPATH=src python benchmarks/resonator_batched_retry.py
PYTHONPATH=src python benchmarks/robust_procrustes_bridge.py
PYTHONPATH=src python benchmarks/joint_decoder_prepared.py
PYTHONPATH=src python benchmarks/memory_recall_cache.py
PYTHONPATH=src python benchmarks/batch_codebook_redaction.py
PYTHONPATH=src python benchmarks/restart_early_stop.py
PYTHONPATH=src python benchmarks/ntp_erasure_fec.py
PYTHONPATH=src python benchmarks/ntp_fec_packets.py
(cd rust && cargo test --release && cargo run --release --bin holo-bench)
```
