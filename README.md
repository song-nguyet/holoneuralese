# HoloNeuralese — Vector exchange between AI models

> 📖 **[HoloNeuralese Explained — full scientific explainer (EN/VI) / Giải thích khoa học đầy đủ song ngữ Anh–Việt](https://song-nguyet.github.io/holoneuralese/explained.html)**


> **Zenodo DOI:** [`10.5281/zenodo.25467742`](https://doi.org/10.5281/zenodo.25467742) (record version `2.0.0`; archived from the archive-only patch release `v2.0.1`).

<p align="center">
  <a href="https://github.com/song-nguyet/holoneuralese/actions"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/holoneuralese/ci.yml?branch=main&label=Python%20%2B%20Rust%20CI" alt="CI Status" /></a>
  <a href="https://song-nguyet.github.io/holoneuralese/"><img src="https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-34d399" alt="Live Studio" /></a>
  <a href="https://github.com/song-nguyet/holoneuralese/releases/latest"><img src="https://img.shields.io/github/v/release/song-nguyet/holoneuralese?label=Release&color=10b981" alt="Latest release" /></a>
  <img src="https://img.shields.io/badge/MCP%20Server-8%20Tools%20%2B%20SQLite%20Memory-38bdf8" alt="MCP Server" />
  <img src="https://img.shields.io/badge/Rust%20FFT-298%20%C2%B5s-fbbf24" alt="Rust Accelerator" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="assets/holoneuralese_benchmark.png" alt="HoloNeuralese Empirical Benchmarks" width="100%" />
</p>

<p align="center">
  <b>Give AI Agents Compositional Telepathy — Without Losing Human Oversight.</b><br/>
  <a href="https://song-nguyet.github.io/holoneuralese/"><b>Launch the in-browser vector demo</b></a> •
  <a href="#giải-thích-chi-tiết-bằng-tiếng-việt"><b>🇻🇳 Đọc Bản Giải Thích Tiếng Việt Đầy Đủ</b></a>
</p>

> **Part of the 13-repository Post-Language AI ecosystem (`@song-nguyet`) — [Unified Hub & Live 3D Observatory](https://song-nguyet.github.io/).**
> Sibling repos: [`neuralese-stego-sspj`](https://github.com/song-nguyet/neuralese-stego-sspj) · [`axiom-latentshark`](https://github.com/song-nguyet/axiom-latentshark) · [`sheaf-neuralese`](https://github.com/song-nguyet/sheaf-neuralese) · [`neuralese-sdk`](https://github.com/song-nguyet/neuralese-sdk) · [`neuralese-pocket-lab`](https://github.com/song-nguyet/neuralese-pocket-lab) · [`universal-cognitive-bus`](https://github.com/song-nguyet/universal-cognitive-bus) · [`jko-neuralese`](https://github.com/song-nguyet/jko-neuralese) — full 13-repo table at the hub.
> **Reproducible experiments:** [HoloNeuralese Science Lab](https://github.com/song-nguyet/holoneuralese-science) — capacity, quantization, role-algebra ablations, adversarial probes, scripts and raw results.
> **Scientific legitimacy audit (EN/VI):** [claims, evidence, limitations, and repair plan](docs/scientific_legitimacy_audit.md).
> **📋 Evidence status (Baseline 2026):** claim IDs, seeds, artifacts and limits live in the [claims ledger](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/CLAIMS.md); rerun instructions in [REPRO.md](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/REPRO.md). **External independent reproductions: 0** (2026-12-16). This repository is empirical measurement for **C09** — anchor fits, not held-out generalization.

---

## What's New in `v2.0.0` — Universal Heterogeneous Unitary Torus Bus & Compiled Paper PDF

1. **Universal Heterogeneous Unitary Torus Bus (`src/holoneuralese/heterogeneous_torus_bus.py`):**
   - Connects heterogeneous LLM dimensions (`Qwen2.5`, `SmolLM2`, `Llama-3`) onto a shared Unitary Fourier Torus via SVD Stiefel Semi-Isometries with Byzantine-resilient Riemannian Weiszfeld consensus (`12/12` tests OK).
2. **Compiled Conference LaTeX Paper PDF (`HoloNeuralese_Paper_v2.0.pdf`) & Python Wheel/SDist** attached automatically via Tectonic CI + `CITATION.cff`.
   - Download the paper and packages from the [v2.0.0 release](https://github.com/song-nguyet/holoneuralese/releases/tag/v2.0.0).

---

## v1.0.0 Release Notes — Byzantine-Resilient Riemannian Swarm Consensus & Shared-Key `ntp1-keyed://`

1. **Byzantine-Resilient Geodesic Swarm Consensus on $\mathbb{T}^{(d-2)/2}$ (`src/holoneuralese/swarm_consensus.py`):**
   - Projects incoming multi-agent capsules onto the exact Unitary Fourier Torus (instantly neutralizing $100\times$ norm-amplification hijacks), applies Multi-Krum / MAD intrinsic geodesic fencing on $\mathbb{T}^M$ (`100%` poisoned agent isolation up to $f < K/2$), and solves the **Riemannian Weiszfeld Geometric Median** via iterative $\operatorname{Log}_\mu / \operatorname{Exp}_\mu$ maps on $U(1)^M$ (`> 0.985` true consensus cosine vs. `< 0.25` naive Euclidean average, `< 1e-13` self-inverse unitarity error).
2. **Shared-Key Authenticated Unitary Phase Masking (`SharedKeyUnitaryCipher`, `ntp1-keyed://v1...`; legacy aliases `ZeroTrustUnitaryCipher` and `ntp1-zk://`):**
   - Derives a per-nonce pseudorandom unitary mask $K_{\text{sec}} \in \mathcal{U}(d)$ via `SHAKE-256` from a pre-shared symmetric secret, applies circular phase masking $c = K_{\text{sec}} \circledast \psi$, and authenticates the payload with a 128-bit truncated `HMAC-SHA256` tag. This is **symmetric authenticated keyed transport** with exact authorized unmasking (`< 1e-13` in $O(d \log d)$); it is **not** a zero-knowledge proof, asymmetric key exchange, or forward-secret AEAD. Security assumes a high-entropy pre-shared secret and unique nonces—reusing a nonce reveals relative plaintexts (`c1 ⊛ c2† = ψ1 ⊛ ψ2†`).

---

## 1. What Problem Does HoloNeuralese Solve? (English)

Today's multi-agent AI workflows face an architectural dilemma:
- **Discrete Text Chat (`JSON / Markdown CoT`):** Human-readable and model-agnostic, **but** suffers from severe token bloat (~17 bits/token) and forces premature greedy commitment to a single hypothesis.
- **Raw Continuous Neuralese (`COCONUT / LatentMAS / KV-Cache`):** High-bandwidth superposition, **but** acts as an unreadable black box, breaks across heterogeneous model families, cannot have individual sub-thoughts edited without full re-inference, and is vulnerable to covert steganography.

**HoloNeuralese** introduces a third paradigm—**Structured Unitary Holographic Neuralese**—encoding multi-branch continuous reasoning on the **Unitary Fourier Torus** ($\mathbb{T}^{d/2}$):

$$\psi = \sum_{k=1}^{K} \alpha_k \, \big(R_k \circledast V_k\big), \qquad u \circledast v = \mathcal{F}^{-1}\!\big(\mathcal{F}(u) \odot \mathcal{F}(v)\big), \qquad \big|\mathcal{F}(R_k)_\omega\big| \equiv 1 \;\;\forall \omega$$

### Five Core Scientific & Engineering Pillars

1. **Exact Noiseless Unitary Inversion (`< 1e-14` Self-Error):**
   Classic Gaussian Holographic Reduced Representations (Plate 1995) suffer from self-inversion noise because $|\mathcal{F}(r)_\omega| \ne 1$. By constraining role vectors strictly to unit Fourier magnitudes with conjugate symmetry (DC and Nyquist $\in \{-1, +1\}$), circular convolution becomes an **exact orthogonal isometry**:
   $$R_k^\dagger \circledast (R_k \circledast V_k) = \mathcal{F}^{-1}\!\big(\overline{\mathcal{F}(R_k)} \odot \mathcal{F}(R_k) \odot \mathcal{F}(V_k)\big) \equiv V_k$$
   A single `1024-D` capsule (`ntp1://...`) holds **$K = 48$ simultaneous reasoning branches at `96.53%` Top-1 retrieval accuracy**.
2. **Structured Branch Inspection & Redaction:**
   A monitor can unbind a role in $O(d \log d)$ time and subtract a known unsafe branch. The `0.000` unsafe cosine / `0.999` benign cosine result is a controlled known-vector demonstration; blind subtraction can damage benign branches. The stronger blind result uses reconstruction from an authoritative codebook (see Stage 3 measurements below).
3. **Hierarchical ISTA Resonator Factorization (`5,594x` Speedup):**
   When an agent transmits a 3-way composed thought $\psi = \text{Actor} \circledast \text{Action} \circledast \text{Target}$ over $100 \times 100 \times 100 = 1{,}000{,}000$ combinatorial possibilities, our sub-codebook **ISTA Soft-Thresholding Fourier Resonator** recovers the exact triple in **`178.8` iterations on average** instead of $10^6$ brute-force checks.
4. **Zero-Training Cross-Model Telepathy (`< 10 ms`):**
   Given $M$ shared public anchor concepts embedded by Model A ($d_A$) and Model B ($d_B$), closed-form **Riemannian Orthogonal Procrustes SVD** ($W^* = UV^\top$ from $A_{\text{pad}}^\top B_{\text{pad}} = U \Sigma V^\top$) aligns heterogeneous spaces isometrically with **0 gradient steps** (`92.8%–100.0%` held-out cosine on synthetic anchors; **real embeddings**: MiniLM→BGE-small 384d Top-1 94.0% at 1,500 anchors/2,000 words, asymmetric 384↔768 only 65–76% — anchors ≳3–4× dimension required, issue #3).
5. **Phase-Preserving Spectral Firewall + Ready-to-Use MCP Server + Native Rust FFT (`298 µs`):**
   Winsorizes anomalous **narrowband** Fourier carrier spikes (`PAPR` reduced from `27.1 dB` $\to$ `8.2 dB`) while keeping complex phases intact (`99.0%` benign survival). **Limit (measured 2026-12-27, issue #3): spread-spectrum steganography bypasses this firewall** — 32 embedded bits recover at 99.8–100% after sanitization with 0–2% detection at every tested amplitude, because spread-spectrum energy is statistically indistinguishable from a legitimate capsule (spectral flatness/PAPR/kurtosis overlap completely). Narrowband-carrier defense only, not a general steganography defense. Ships with a JSON-RPC 2.0 `stdio` **MCP Server** (`holoneuralese-mcp`) and a zero-dependency **Rust Radix-2 FFT Accelerator** (`3,349` 2048-D bind+unbind ops/sec).

---

## 2. Empirical Summary (`assets/benchmark_metrics.json`)

| Capability / Benchmark | Metric | Verified Result |
| :--- | :--- | :---: |
| **Unitary Self-Inversion Precision** ($d=1024$) | $\max_i |(R^\dagger \circledast (R \circledast x))_i - x_i|$ | **`< 1.0e-14`** (`cos = 1.000000000000`) |
| **Dense Superposition Capacity** ($d=1024, |V|=256$) | Top-1 Retrieval at $K=32$ / $K=48$ branches | **`99.69%` / `96.53%`** |
| **3-Way Resonator Factorization** ($100^3 = 10^6$ states) | Avg. Iterations / Speedup vs. Brute Force | **`178.8 iters` (`5,594x` faster)** |
| **Cross-Model Procrustes Alignment** ($128\text{D} \to 256\text{D}$) | Held-out Cosine Similarity ($0$ training steps) | **`92.75%` (noisy) / `100.0%` (noiseless)** |
| **Surgical Unsafe Concept Erasure** | Unsafe Branch Cosine $\to$ Benign Branch Cosine | **`0.689 → 0.000`** (Benign: **`0.999`**) |
| **Phase-Preserving Spectral Firewall** | Stego PAPR Suppression / Post-Firewall Benign Cosine | **`27.1 dB → 8.2 dB` / `98.97%`** |
| **Native Rust Radix-2 FFT Core** ($d=2048$) | `bind + unbind` Roundtrip Latency | **`298.56 µs` (`3,349 ops/sec`)** |

---

## 3. Quickstart & MCP Integration (Claude Code / OpenCode / Cursor / Gemini CLI)

```bash
git clone https://github.com/song-nguyet/holoneuralese.git
cd holoneuralese
pip install -e ".[viz]"

# Run full interactive terminal demo
holoneuralese demo

# Run all 22 mathematical & MCP JSON-RPC unit tests
python -m unittest discover -s tests -v

# Build & benchmark zero-dependency Rust Radix-2 FFT engine
cd rust && cargo test --release && cargo run --release
```

### Add to Your AI Coding Agent (`mcpServers` JSON)
```json
{
  "mcpServers": {
    "holoneuralese": {
      "command": "holoneuralese-mcp",
      "args": []
    }
  }
}
```
Exposes **8 live MCP tools (`v0.2.0`)**:
- `holo_compose_capsule`, `holo_query_branch`, `holo_surgical_redact` *(now supporting `semantic_rff=true` fuzzy Bochner Random Fourier Feature semantics & paraphrase-resilient thought redaction!)*
- `holo_firewall_audit`, `holo_resonator_demo`
- **Persistent Zero-Token Episodic Memory Bus (`SQLite WAL`):** `holo_memory_commit`, `holo_memory_recall`, and `holo_memory_merge` — share compressed reasoning states across sessions without bloating the LLM context window!
- **Zero-Overhead Rust C-ABI FFI (`native_accel.py`):** Python `fast_bind` / `fast_unbind` automatically loads compiled `libholoneuralese_rs` via `ctypes`.

---

## Security Limit: bare capsules have no branch integrity (measured 2026-12-27, issue #3)

Anyone who knows a role vector can flip that branch to an arbitrary value
with alpha ~= 1.0 (one branch-weight unit). Integrity requires the
shared-key cipher layer (`ntp1-keyed://`); never trust a bare capsule from
an untrusted sender. Pinned by `tests/test_branch_integrity_limit.py`.

**Stage-1 fix (roadmap issue #8, `integrity.py`):** `seal_capsule()` adds
HMAC-SHA256 tags (16 B capsule + 16 B/branch + 16 B nonce; 544 B at K=32,
seal/verify ~0.68 ms) — the alpha ~= 1.0 flip and any psi edit fail
`verify_capsule()`, and per-branch tags bind each role to its exact sealed
value. Against spread-spectrum steganography, detection is infeasible, so
`reconstruct_from_decoded()` projects psi onto the valid branch subspace at
the receiving boundary: measured bit recovery 0–6.7% (firewall alone:
99.5–100%) with Top-1 retrieval preserved (99.4–100%). Coordinate
quantization alone (int8/int4) does **not** erase the payload. Numbers:
`benchmarks/stage1_integrity.py`, gate pinned by `tests/test_stage1_integrity.py`.

## Giải Thích Chi Tiết Bằng Tiếng Việt

### 1. Ý tưởng Đột phá của HoloNeuralese
Trong các hệ thống đa tác tử (Multi-Agent AI), nếu các Agent nói chuyện bằng văn bản/JSON thì cực kỳ tốn token và chậm; nhưng nếu truyền thẳng vector ẩn thô (**Neuralese**) thì con người hoàn toàn không đọc được, không sửa được ý nghĩ lỗi bên trong, và hai mô hình khác hãng không thể nói chuyện với nhau.

**HoloNeuralese** biến mỗi vector suy nghĩ liên tục thành một **Bản ghi Toàn ảnh Pha Đơn nguyên Fourier (`ntp1://...`)**:
1. **Nghịch đảo Đơn nguyên Tuyệt đối (`unitary_hrr.py`):** Mỗi vai trò ngữ nghĩa (`goal`, `hypothesis_1`, `risk_flag`...) được sinh trên mặt xuyến Fourier có biên độ tần số bằng đúng $1$. Nhờ đó phép trói buộc $R \circledast V$ bảo toàn chuẩn Euclid 100% và giải trói $R^\dagger \circledast (R \circledast V) = V$ không hề sinh nhiễu tự thân (sai số `< 1e-14`), cho phép gói **48 nhánh suy nghĩ song song vào duy nhất 1 vector `1024` chiều**.
2. **Phẫu thuật Cắt bỏ Ý nghĩ Nguy hiểm (`surgical_redact`):** Khi phát hiện trong gói tin vector có chứa nhánh ý định xấu (ví dụ `bypass_sandbox` hay `exfiltrate_env_keys`), hệ thống trừ đại số trực tiếp thành phần $R_{\text{risk}} \circledast V_{\text{unsafe}}$ ngay trên không gian số thực — xóa nhánh độc hại về **`0.000`** mà không cần dịch sang chữ, thậm chí làm giảm nhiễu giao thoa giúp các nhánh suy nghĩ hợp pháp còn lại rõ nét lên **`0.999`**.
3. **Mạng Cộng hưởng Phân rã Tổ hợp `ISTA Resonator`:** Giải bài toán tìm tổ hợp 3 nhân tố `Chủ thể ⊛ Hành động ⊛ Mục tiêu` giữa **1.000.000 khả năng ($100^3$)** chỉ bằng trung bình `178.8` bước lặp ma trận trong miền tần số RFFT (nhanh gấp **`5.594 lần`** dò vét cạn).
4. **Thần giao cách cảm Xuyên Mô hình Không cần Huấn luyện (`procrustes_bridge.py`):** Chỉ cần nhúng một bộ từ neo chung qua 2 mô hình có số chiều khác nhau ($128\text{D}$ và $256\text{D}$), nghiệm đóng trực giao **Procrustes SVD** tìm ngay ma trận xoay bảo toàn góc chỉ trong `< 10 ms` với **0 bước train**.
5. **Tường lửa phổ có giới hạn & MCP Server (`stego_firewall.py`, `mcp_server.py`):** Giảm sóng mang giấu tin narrowband (PAPR `27.1 dB` xuống `8.2 dB`, cosine mẫu lành `98.97%`); không chặn được spread-spectrum. Đây là biện pháp narrowband, không phải tường lửa steganography tổng quát. Đi kèm `holoneuralese-mcp` để cắm ngay vào **Claude Code, OpenCode, Cursor, Gemini CLI** và lõi tăng tốc **Rust Radix-2 FFT** (`298 µs`/vòng).

### 2. Sơ đồ Thư mục Mã nguồn
- `src/holoneuralese/unitary_hrr.py` — Đại số toàn ảnh Fourier đơn nguyên, phẫu thuật vector & mạng cộng hưởng ISTA Resonator.
- `src/holoneuralese/procrustes_bridge.py` — Cầu nối trực giao Procrustes SVD giữa các không gian ẩn khác chiều.
- `src/holoneuralese/stego_firewall.py` — Tường lửa kiểm định độ phẳng phổ Wiener & cắt đỉnh giữ pha PAPR.
- `src/holoneuralese/capsule.py` — Bộ mã hóa nén `zlib + fp16 + CRC32` sang chuẩn URI `ntp1://...`.
- `src/holoneuralese/mcp_server.py` — Máy chủ giao thức MCP JSON-RPC 2.0 chuẩn `stdio` cho các AI Agent.
- `rust/src/lib.rs` — Nhân tăng tốc Cooley–Tukey Radix-2 FFT viết bằng Rust thuần 0 thư viện ngoài.
- `docs/index.html` — Web Studio tương tác trực tiếp trên GitHub Pages (https://song-nguyet.github.io/holoneuralese/).

## License
MIT License — see [LICENSE](LICENSE).

---

## Bandwidth, honestly (measured 2026-12-27, issue #3)

A capsule beats JSON text only in compact binary form at large K
(int4, d=1024, K=32: 512 bytes vs ~780 bytes JSON, ~99.7% retrieval).
The `ntp1://` URI form (~2,699 chars for 2 branches) is far larger than
JSON. Quote the binary form, not the URI, for bandwidth claims.

## Stage-2 real sentence cross-model (measured 2026-12-27, issue #8)

1,500 real sentences (STS-B train, deduped, seed 20261227), held-out 300,
10 splits, nearest neighbor over the full 1,500-sentence codebook.
Script: `benchmarks/stage2_sentence_cross_model.py`.

MiniLM-L6-v2 (384d) -> bge-small-en-v1.5 (384d), orthogonal Procrustes:

| anchors | Top-1 | Top-5 | cosine |
|---|---|---|---|
| 100 | 0.447 | 0.857 | 0.356 |
| 200 | 0.828 | 0.993 | 0.460 |
| 400 | 0.940 | 1.000 | 0.543 |
| 600 | 0.957 | 1.000 | 0.576 |
| 800 | 0.965 | 1.000 | 0.597 |

Asymmetric MiniLM (384d) -> bge-base-en-v1.5 (768d):

| method | anchors | Top-1 | Top-5 | cosine |
|---|---|---|---|---|
| Procrustes | 400 | 0.837 | 0.992 | 0.475 |
| Procrustes | 800 | 0.922 | 1.000 | 0.523 |
| Procrustes | 1200 | 0.921 | 0.999 | 0.543 |
| Whitened Procrustes | 800 | 0.871 | 0.989 | 0.724 |
| Whitened Procrustes | 1200 | 0.921 | 0.997 | 0.761 |
| Ridge (lambda=10) | 1200 | 0.693 | 0.940 | 0.774 |
| Reverse 768->384 Procrustes | 1200 | 0.838 | 0.971 | 0.561 |

Hypothesis "+10 Top-1 points from whitening/ridge" **failed**: whitening
matches Procrustes Top-1 at 1,200 anchors (0.921) with higher cosine
(0.761 vs 0.543) but collapses at 400 anchors (0.154); ridge is worse on
Top-1 despite the highest cosine. Sentence-level asymmetric transfer is
far stronger than the earlier word-level 65-76% (92.2% at 800 anchors).

## Stage-3 downstream vs equal-byte JSON (measured 2026-12-27, issue #8)

Agent A (MiniLM) hands agent B (bge-small, different family) a batch of K
real AG News sentences (2,000 sampled, seed 20261227; 800 anchors, 700
centroid-train, 500 test). Capsule: Procrustes to B space, projection
384->1024, unitary bind, int4 = **512 bytes/batch**. Baseline: JSON array of
rarity-chosen keywords, <=512 bytes/batch, embedded by B itself. B routes
each sentence to 1 of 4 topics and identifies it in the 500-sentence
codebook. Script: `benchmarks/stage3_downstream.py`.

| K | capsule route | JSON route | capsule id | JSON id |
|---|---|---|---|---|
| 1 | 0.800 | **0.850** (178 B full text) | 1.000 | 1.000 |
| 8 | 0.734 | **0.772** | 0.922 | **0.975** |
| 16 | **0.720** | 0.652 | 0.708 | **0.845** |
| 32 | **0.597** | 0.496 | 0.386 | **0.594** |

**Gate verdict: partial.** The capsule wins topic routing at K>=16 at equal
bytes, but loses exact identification at every K and loses the
single-sentence case outright (full text is smaller than the capsule).
Positioning narrowed accordingly: this is a structured vector protocol for
batch state/routing, not general-purpose telepathy replacing text.

**Blind redaction (monitor knows the role, not the target vector):**
subtracting the full decoded branch estimate blocks the bad branch
(98–99.5%) but destroys benign branches (id 0.926->0.022 at K=8) because
the estimate carries cross-talk. Reconstruct-excluding (decode benign
branches, snap to codebook, rebuild without the bad branch) blocks
99–100% with benign id preserved (0.926->0.926, 0.717->0.716,
0.397->0.385) — but requires an authoritative codebook at the boundary.

## Stage-4 scale & performance (measured 2026-12-27, issue #8)

Machine: Muse VM, 4 CPU, ~8 GB RAM. Script: `benchmarks/stage4_scale_perf.py`,
seed 20261227.

**4a. Capacity rule at scale** (codebook 512, 10 trials; harder than the
200-codebook of the original sweep):

| d | K | d/K | Top-1 |
|---|---|---|---|
| 1024 | 48 | 21.3 | 0.923 |
| 4096 | 128 | 32.0 | 0.993 |
| 4096 | 192 | 21.3 | 0.938 |
| 4096 | 256 | 16.0 | 0.822 |
| 8192 | 256 | 32.0 | 0.994 |
| 8192 | 384 | 21.3 | 0.930 |

The K≈d/21 rule holds at d=4096/8192 within noise (~93% at codebook 512,
~99% at d/K=32); degradation stays graceful, no cliff.

**4b. Rust FFT re-measured.** `cargo run --release --bin holo-bench`
(rustup minimal, cargo 1.101.0, this VM, 2026-12-27): bind+unbind at d=2048
= **355–375 µs/op** over 3 runs, self-inverse cosine 1.000000000000 — same
order as the claimed 298.56 µs, slower on this shared VM. Honest comparison:
NumPy on the same VM does the same roundtrip in **146 µs/op** (pocketfft,
multithreaded), i.e. the Rust core is currently *slower* than NumPy here;
its value is zero-dependency embedding, not speed on this machine.

**4c. Procrustes fit time** (d=1024, real MiniLM/BGE anchors projected):
full SVD 1.2–1.9 s on this VM (not ~30 s as feared); randomized SVD
rank 256 fits in **0.51–0.60 s** with Top-1 within 0.4 points of full
(0.938 vs 0.942 at 1,500 anchors). Gate <1 s met by randomized SVD.

## Correlated-codebook capacity stress test (2026-12-29)

`benchmarks/semantic_correlation_capacity.py` tests whether the random-codebook
capacity curve transfers to a deliberately correlated concept bank. Each code
is a normalized sum of a rank-64 shared Gaussian semantic component and
isotropic Gaussian residual, with residual multiplier 0, 0.25, 0.5, or 1.
We measured d=1024/4096, 256 candidates, 20 independent trials per cell, and
unquantized superpositions. The script prints per-cell mean Top-1, trial SD,
and a normal-approximation 95% interval.

At d=1024 and K=64 (d/K=16), Top-1 ranged from **83.7%** (no residual) to
**88.0%** (residual 0.5); at K=32 (d/K=32), all four conditions were
**≥99.5%**. At d=4096 and K=128 (d/K=32), accuracy was **98.7–99.6%**;
K=85 was **99.9–100%**. This supports a conservative load region near
d/K=32 for this synthetic rank-64 family, and shows that d/K≈21 is not a
universal threshold when loading rises to d/K=16. It does not establish
capacity for natural language embeddings: the generator is synthetic, code
vectors are normalized but not Fourier-unitary, and quantization/noise was not
tested. Treat this as a stress test and a hypothesis for a real-embedding
follow-up, not a replacement for the AG News downstream result.

## Stage-5 falsification probes (2026-12-30)

`benchmarks/stage5_falsification.py` adds two orthogonal probes over a fixed
256-item unitary codebook at d=1024, 30 trials/cell. First, global symmetric
scalar quantization sweeps 8/4/2 bits at K=16/21/32. At K=16 and 21, 8-bit
and 4-bit preserve Top-1 at 100% in this seeded synthetic setting; 2-bit
falls to 92.5% and 88.7%, respectively. At K=32, Top-1 is 99.7% at 8-bit,
99.0% at 4-bit, and 74.9% at 2-bit. Raw rows and confidence intervals are
saved in `benchmarks/stage5_falsification_results.jsonl`. The result supports
coarse compression only at these loads and this codebook; it does not
validate the separate 512-byte int4 batch transport, which needs its own
end-to-end rate-distortion sweep.

Second, an attacker injects a valid codeword under the victim's known public
role. With K=32, amplitude 0.5 did not flip any of 30 trials, amplitude 1.0
flipped 60%, and amplitude 2.0 flipped 100%; K=16 flipped 46.7% at amplitude
1 and reached 100% at amplitude 2. This demonstrates a concrete failure mode for an unauthenticated
raw capsule: role knowledge plus same-role injection can overwrite retrieval.
It does not break the keyed capsule MAC; integrity verification must happen
before decode, and this experiment does not model MAC keys or transport.

## Role algebra ablation (2026-12-31)

`benchmarks/role_algebra_ablation.py` compares Fourier-unitary roles with
unit-L2 Gaussian roles under identical circular binding, symbol codebooks,
loads, and Top-1 decoder (30 trials/cell). At d=1024, K=32, unitary roles
have relative self-inverse L2 error `5.8e-16`; Gaussian roles are about `1.01`.
Yet retrieval is 99.90% vs 99.69%, a small difference at this operating
point. At d=256, K=16, retrieval is 92.9% vs 90.2%, while the self-inverse
gap remains about 1e-15 vs 1.01. At d=256, K=8, both reach 100% Top-1 despite
the Gaussian inverse error near 0.99. This supports the narrow algebraic claim
(unitary roles remove self-inversion distortion) but does not establish a
general downstream accuracy advantage; under low interference the ordinary
Gaussian baseline often retrieves equally well. Results are saved in
`benchmarks/role_algebra_ablation_results.jsonl`.

## 100-cell load × precision factorial (2026-12-31)

`benchmarks/experiment_100_factorial.py` runs 100 configurations: five
dimensions (128–2048), five nominal d/K loads (8–64), and four precision
levels (float64, 8, 4, 2 bits), with five independently generated codebooks
per cell (500 trial runs total, codebook size 512). Output is retained in
`benchmarks/experiment_100_factorial_results.jsonl`. This is an exploratory
synthetic sweep; the five-trial normal intervals are coarse and not a
publication-grade uncertainty estimate.

The sharpest result is that precision and load interact. Averaged over the
five dimensions, float64/8-bit/4-bit Top-1 is about 99.5% at d/K≈32 and 100%
at d/K≈48–64, but only about 42.5% at d/K≈8. Two-bit quantization falls to
about 73.1% at d/K≈32 and 16.0% at d/K≈8. Thus “capacity” cannot be stated as
a dimension-only rule: the tested retrieval threshold depends strongly on
load and quantizer. This synthetic sweep does not establish real-embedding
capacity or wire-protocol accuracy; the 512-byte batch format needs a separate
end-to-end measurement.

## Space-link channel Monte Carlo (2026-12-31)

`benchmarks/space_channel_monte_carlo.py` evaluates 9,000 independent
transmissions at d=1024, codebook size 128, with K=16 and K=48 (500 trials per
scenario/load). Models include AWGN from 20 to −10 dB, 10% coordinate erasure,
1–4 impulsive coordinate errors, a 16-sample interference burst, and 20%
coordinate block fade. Full per-trial output and 95% intervals are in
`benchmarks/space_channel_monte_carlo_results.jsonl`.

At K=16, clean/10%-erasure/20%-fade accuracy is 100%; AWGN 0 dB is 99.85%;
but −10 dB falls to 44.3%, and severe impulsive/burst cases to 94.8%/96.3%.
At K=48, clean is 97.0%, AWGN 0 dB is 74.0%, −10 dB is 13.1%, and the
impulse/burst cases are 52.3%/49.5%. The system is robust to missing
coordinates at these loads, while high-load performance collapses under
strong additive noise and bursts. This rejects any blanket “space resilient”
claim. The channels are synthetic coordinate-domain stressors, not an RF
link budget or radiation test; no spacecraft telemetry, coding/modulation,
antenna, orbital geometry, or hardware radiation data were used.

## Measured receiver contribution: MAD impulse winsorization (2026-12-31)

The follow-up probe `benchmarks/space_robust_receiver_probe.py` tested a
median/MAD coordinate winsorizer at 4/6/8 robust standard deviations against
raw decoding (300 paired trials per condition). The public helper
`holoneuralese.channel_robust.winsorize_channel_impulses()` implements this receiver-side
operation. At K=48, 4σ clipping raised Top-1 from **52.1% to 96.2%** for sparse
impulses and from **49.6% to 91.5%** for the 16-sample burst. Clean retrieval
stayed 97.0%; AWGN 0 dB was unchanged at about 73.8%. At K=16, both sparse
impulse and burst cases reached 100% from 95.2% and 96.0%, respectively.

This is a specific sparse-outlier mitigation, not a general denoiser: it did
not help diffuse AWGN. The threshold can clip legitimate signal coordinates
for heavy-tailed capsule distributions. The feature is opt-in; validate the
operating distribution before using it. Probe script/results:
`benchmarks/space_robust_receiver_probe.py` and
`benchmarks/space_robust_receiver_probe_results.jsonl`.

## Receiver operating-envelope falsification (2026-12-31)

`benchmarks/space_burst_operating_envelope.py` follows up with 54 cells
(K=16/48, burst lengths 1/16/64, amplitudes 0/4/12× capsule coordinate RMS,
raw/4σ/6σ clipping; 30 independent transmissions per cell). The 4σ filter
helps sharply for a 16-coordinate, 12×RMS burst at K=48 (Top‑1 50.3%→90.8%),
but **does not make long bursts safe**: for 64 coordinates at 12×RMS, it only
raises Top‑1 15.1%→63.1%; 6σ reaches 39.1%. K=16 under the same long burst
improves 50.2%→98.3% with 4σ. Therefore the correction is load- and burst-
geometry-dependent. The relative residual error remains >1.0 for the 64-sample
strong burst even after clipping, which exposes the remaining damage.
Artifacts: `benchmarks/space_burst_operating_envelope.py` and
`benchmarks/space_burst_operating_envelope_results.jsonl`.

## Long paired receiver validation (2026-12-31)

To reduce uncertainty, `benchmarks/space_receiver_longrun.py` ran 1,000 paired
trials for each K=16/48 × five channel cases (10,000 transmissions; 640,000
branch decodes). Raw and 4σ-filtered receivers saw the exact same draw;
bootstrap intervals are over paired trial-level Top‑1 differences.

At K=48, 4σ clipping changed Top‑1 from 53.43% to 96.50% for sparse impulses
(paired gain +43.07 points; 95% bootstrap CI +42.01 to +44.11), and from
49.47% to 91.57% for 16-sample bursts (+42.10 points; CI +41.68 to +42.52).
For 64-sample bursts, it improved 15.98% to 64.34% (+48.36 points; CI +47.92
to +48.81), still far below reliable decoding. AWGN 0 dB was unchanged at
73.80% (paired CI includes zero); clean Top‑1 also did not change. At K=16,
64-sample bursts rose from 49.46% to 99.17%, showing that the same filter's
outcome depends on branch load. These 1,000-trial results supersede the
30-trial point estimates above; they remain synthetic channel evidence.
Raw per-trial data: `benchmarks/space_receiver_longrun_results.jsonl`.

## Alignment anchor-poisoning ablation (2026-12-31)

`benchmarks/alignment_anchor_poisoning.py` tests orthogonal Procrustes under
corrupted training correspondences (16 cells, 20 independently seeded trials
per cell, 256 held-out pairs/trial, 3% embedding noise). At d=64 with 128
anchors (2×dimension) and 20% poisoned pairs, iterative 25% residual trimming
raises held-out mean cosine from **0.815 to 0.957**; both methods still get
100% Top‑1 on this easy synthetic retrieval set. At 30% poison, cosine is
0.723→0.893. At d=128 with 256 anchors and 30% poison, it is 0.685→0.848.
With only d anchors, trimming cannot discard points while retaining a
full-rank fit, and its result matches ordinary Procrustes. This is evidence
for a robust-estimation hypothesis, not a real-model or adversarial guarantee;
the Top‑1 metric saturates and cosine reveals the damage. Results:
`benchmarks/alignment_anchor_poisoning_results.jsonl`.

## Resonator compositional-interference test (2026-12-31)

`benchmarks/resonator_compositional_interference.py` tested whether the
3-way factorizer returns an actually transmitted triple when a capsule is a
superposition of one full-weight target and 1 or 3 half-weight distractor
triples (d=512, 40 trials/cell). For 10-item factor codebooks, exact-target
recovery was 100% with no distractor, 95.0% with one, and 92.5% with three;
for 20-item codebooks it was 87.5%, 82.5%, and 82.5%. The checked API's
confidence gate produced no confident nonexistent triple in these 240 trials,
but “confident” does not mean the highest-weight target: with 20-item
codebooks and distractors, any-real-triple recovery was 90–92.5% while exact
target recovery was 82.5%. This is limited synthetic evidence; it rejects a
blanket exact-factorization claim at larger codebooks or multi-triple load.
Artifacts: `benchmarks/resonator_compositional_interference.py` and
`benchmarks/resonator_compositional_interference_results.jsonl`.

## Ten boundary experiments + resonator confidence fix (2026-12-31)

`benchmarks/ten_boundary_experiments.py` runs 40 controlled cells / 4,000
trials across branch weight, candidate-set size, near-duplicate symbols,
namespace mismatch, same-role collision, signed overlap, missing branches,
floating-point summation order, branch load, and resonator confidence under
random inputs. Selected results: target retrieval fell to 35% when one branch
had half the amplitude of the other 15; near-duplicate cosine 0.99 reduced
Top‑1 to 64%; equal-weight same-role collisions split target/decoy about
48/52; and load sweep Top‑1 fell from 99.2% at K=16 to 35.0% at K=64. Wrong
namespace did not retrieve the target, and summation-order relative error was
about `3e-16`.

**A real bug was found and fixed:** before normalization, a random non-composite
vector with norm around `sqrt(d)` was marked confident in 100/100 trials and
reported “similarity” >1. The same random direction at unit norm was never
confident. `resonator_factorize_3way()` now normalizes the input and each
codebook row, making the score scale-invariant and cosine-bounded; regression
tests cover `1e-8…1e8` scale changes, random input, and no mutation. After the
fix, both unit-norm and `sqrt(d)` random vectors had 0/100 false-confidence
calls for codebooks of size 10 and 20. This fixes a measurable confidence
calibration flaw; it does not prove the confidence threshold is calibrated on
real data. Data: `benchmarks/ten_boundary_experiments_results.jsonl`.

## Resonator confidence long run (2026-12-31)

One billion full API calls is beyond this environment: a 1,000-call pilot took
6.7 s at d=64, implying about 77 days for one billion calls before analysis.
We ran **10,002 real API calls** instead: 5,001 random non-composites and
5,001 exact composites over scales `1e-4`, `1`, and `1e4` (d=64, six
items/codebook, 1,667 calls per cell). At threshold 0.5, null confidence was
2/1,667 (0.12%) at the first two scales and 0/1,667 at the third; true
composite confidence/exact recovery was 80.4–82.7%. The scale fix works, but
the current threshold still has nonzero false positives and misses about
17–20% of these small-d true composites. Scores are clamped to [-1,1] against
floating-point overshoot. This small-d calibration does not transfer
automatically to larger codebooks/dimensions. Script/results:
`benchmarks/resonator_confidence_10k.py` and
`benchmarks/resonator_confidence_10k_results.jsonl`.

## Resonator confidence long run (2026-12-31)

One billion full API calls is beyond this environment: a 1,000-call pilot took
6.7 s at d=64, implying about 77 days for one billion calls before analysis.
We ran **10,002 real API calls** instead: 5,001 random non-composites and
5,001 exact composites over scales `1e-4`, `1`, and `1e4` (d=64, six
items/codebook, 1,667 calls per cell). At threshold 0.5, null confidence was
2/1,667 (0.12%) at the first two scales and 0/1,667 at the third; true
composite confidence/exact recovery was 80.4–82.7%. The scale fix works, but
the current threshold still has nonzero false positives and misses about
17–20% of these small-d true composites. Scores are clamped to [-1,1] against
floating-point overshoot. This small-d calibration does not transfer
automatically to larger codebooks/dimensions. Script/results:
`benchmarks/resonator_confidence_10k.py` and
`benchmarks/resonator_confidence_10k_results.jsonl`.
