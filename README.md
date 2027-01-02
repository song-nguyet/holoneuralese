# HoloNeuralese — Structured vector-symbolic communication experiments

> 📖 **[HoloNeuralese Explained — full scientific explainer (EN/VI) / Giải thích khoa học đầy đủ song ngữ Anh–Việt](https://song-nguyet.github.io/holoneuralese/explained.html)**


> **Zenodo DOI:** [`10.5281/zenodo.25467742`](https://doi.org/10.5281/zenodo.25467742) (record version `2.0.0`; archived from the archive-only patch release `v2.0.1`).

<p align="center">
  <a href="https://github.com/song-nguyet/holoneuralese/actions"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/holoneuralese/ci.yml?branch=main&label=Python%20%2B%20Rust%20CI" alt="CI Status" /></a>
  <a href="https://song-nguyet.github.io/holoneuralese/"><img src="https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-34d399" alt="Live Studio" /></a>
  <a href="https://github.com/song-nguyet/holoneuralese/releases/latest"><img src="https://img.shields.io/github/v/release/song-nguyet/holoneuralese?label=Release&color=10b981" alt="Latest release" /></a>
  <img src="https://img.shields.io/badge/MCP%20Server-21%20Tools%20%2B%20SQLite%20Memory-38bdf8" alt="MCP Server" />
  <img src="https://img.shields.io/badge/Rust%20FFT-zero--dependency-fbbf24" alt="Zero-dependency Rust FFT" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="assets/holoneuralese_benchmark.png" alt="HoloNeuralese Empirical Benchmarks" width="100%" />
</p>

<p align="center">
  <b>A structured vector-symbolic communication experiment for multi-agent systems.</b><br/>
  <a href="https://song-nguyet.github.io/holoneuralese/"><b>Launch the in-browser vector demo</b></a> •
  <a href="#giải-thích-chi-tiết-bằng-tiếng-việt"><b>🇻🇳 Đọc Bản Giải Thích Tiếng Việt Đầy Đủ</b></a>
</p>

> **Part of the 13-repository Post-Language AI ecosystem (`@song-nguyet`) — [Unified Hub & Live 3D Observatory](https://song-nguyet.github.io/).**
> Sibling repos: [`neuralese-stego-sspj`](https://github.com/song-nguyet/neuralese-stego-sspj) · [`axiom-latentshark`](https://github.com/song-nguyet/axiom-latentshark) · [`sheaf-neuralese`](https://github.com/song-nguyet/sheaf-neuralese) · [`neuralese-sdk`](https://github.com/song-nguyet/neuralese-sdk) · [`neuralese-pocket-lab`](https://github.com/song-nguyet/neuralese-pocket-lab) · [`universal-cognitive-bus`](https://github.com/song-nguyet/universal-cognitive-bus) · [`jko-neuralese`](https://github.com/song-nguyet/jko-neuralese) — full 13-repo table at the hub.
> **Reproducible experiments:** [HoloNeuralese Science Lab](https://github.com/song-nguyet/holoneuralese-science) — capacity, quantization, role-algebra ablations, adversarial probes, scripts and raw results.
> **Reverse-codebook transfer study (protocol locked 2026-12-31):** [preregistration](docs/reverse_codebook_transfer_preregistration.md); keeps MiniLM capsules native and maps BGE/E5 candidate codebooks back with paired-anchor Procrustes.
> **Scientific legitimacy audit (EN/VI):** [claims, evidence, limitations, and repair plan](docs/scientific_legitimacy_audit.md).
> **Decoder v2 synthesis (EN/VI):** [joint decoding, counting-bound, weight-skew, channel and confidence studies](docs/decoder_v2_report.md).
> **Evidence scope:** 0 independent external reproductions recorded. Results include algebraic tests, owner-run synthetic benchmarks, bounded MiniLM→BGE sentence-vector alignment, two learned-codebook precision probes on one pinned MiniLM model, and preregistered capsule-transfer studies. In the AG News transfer study, alignment improved over unaligned MiniLM but reached only 9.28% Top-1 versus 99.67% for BGE self-space. In the SST-2→E5 geometry follow-up, whitening reduced Top-1 by 4.09 pp versus centered Procrustes (5.03% versus 9.13%). These results do not demonstrate general latent-state communication between arbitrary LLMs or a safety guarantee. See the [bilingual scientific audit](docs/scientific_legitimacy_audit.md) and [raw experiments](https://github.com/song-nguyet/holoneuralese-science).
> **Reverse-codebook result:** on preregistered SST-2/E5 at 512 anchors and K=32, mapping the receiver codebook back into MiniLM scored 7.94% Top-1 versus 9.13% for centered forward mapping (paired change −1.188 pp, 95% CI −2.141 to −0.250). It beat unaligned transfer but remained far below E5 self-space (86.83%); see the [bilingual report](docs/reverse_codebook_transfer.md) and [protocol](docs/reverse_codebook_transfer_preregistration.md).
> **CCA rank study:** the registered r=128 primary scored 6.92% versus 9.13% for centered Procrustes (−2.203 pp, 95% CI −3.141 to −1.234). The preregistered descriptive r=32 sweep scored 16.41% (+7.281 pp); it needs confirmatory replication. See the [bilingual report](docs/canonical_cca_subspace_transfer.md), [protocol and numerical amendment](docs/canonical_cca_subspace_transfer_preregistration.md), and [aggregate rows](https://github.com/song-nguyet/holoneuralese-science/blob/main/benchmarks/canonical_cca_subspace_transfer_results.jsonl).
> **CCA r=32 Banking77 confirmation:** on the unseen Banking77 pool, E5 primary Top-1 was 80.16% versus 33.02% for centered Procrustes (+47.141 pp, 95% CI +45.062 to +49.188); it also met the registered −5 pp non-inferiority margin against E5 self-space. BGE reproduced the gain but stayed below BGE self-space. See the [bilingual report](docs/canonical_cca_r32_banking77_replication.md).
> **CCA domain-portability result:** the Banking77-fitted r=32 adapter gained +1.922 pp over centered Procrustes on preregistered SST-2/E5/K=32 (95% CI +1.172 to +2.688), below the +5 pp materiality threshold, and remained 83.938 pp below E5 self-space. Its Banking77 in-domain gain was +47.141 pp. This indicates a strongly domain-dependent effect in these settings. See the [bilingual report](docs/cca_banking77_domain_portability.md) and [frozen protocol](docs/cca_banking77_domain_portability_preregistration.md).
> **Balanced multi-domain CCA result:** on held-out SST-2/E5/K=32, a 256+256 Banking77/AG-News anchor mix scored 7.078% and beat the mean of the two single-source CCA fits by +1.352 pp (95% CI +0.641 to +2.102), below the +5 pp materiality threshold. It did not clearly beat AG-News-only CCA and stayed 78.734 pp below E5 self-space. See the [bilingual report](docs/cca_balanced_multidomain_lodo.md) and [locked protocol](docs/cca_balanced_multidomain_lodo_preregistration.md).
> **Real-embedding anchor-corruption result:** with 102/512 Banking77 pairs deliberately mismatched, CCA r=32 scored 38.734% at K=32 versus 25.125% for centered Procrustes (+13.609 pp, 95% CI +11.312 to +15.922; 48/50 replicates). CCA fell 42.516 pp from clean anchors and was 44.094 pp below E5 self-space. At 205 mismatches, the CCA advantage was +1.094 pp with a CI including zero. See the [bilingual report](docs/cca_real_anchor_corruption.md) and [locked protocol](docs/cca_real_anchor_corruption_preregistration.md).
> **CCA shrinkage-sensitivity result:** on Banking77/E5/K=32, rho=.001 scored 55.719% versus 80.938% at the registered rho=.05 reference (−25.219 pp, 95% CI −27.641 to −22.766). At rho=1.0 the change was +4.031 pp, with CI +1.828 to +6.219 extending beyond the registered ±5 pp equivalence band. The planned stability rule failed; the five-rho score range was 31.016 pp. See the [bilingual report](docs/cca_shrinkage_sensitivity.md) and [locked protocol](docs/cca_shrinkage_sensitivity_preregistration.md).
> **CCA anchor-budget result:** at the preregistered Banking77/E5/K=32/256-anchor primary cell, CCA r=32 reached 62.469% codebook-ID Top-1 versus 26.000% for centered-forward Procrustes (+36.469 pp, paired 95% CI +33.562 to +39.391; 50/50 replicates), passing the registered +5 pp material-gain threshold. At 256 anchors it remained 18.781 pp below the 512-anchor CCA reference. Out-of-domain gains were only +0.609…+2.141 pp on SST-2 and +1.000…+2.906 pp on AG News, with low absolute retrieval. This is not task accuracy or general LLM interoperability. See the [bilingual report](docs/cca_anchor_budget.md), [locked protocol](docs/cca_anchor_budget_preregistration.md), and [aggregate measurements](benchmarks/cca_anchor_budget_results.jsonl).

---

## Historical `v2.0.0` release notes — heterogeneous torus bus & compiled paper

1. **Universal Heterogeneous Unitary Torus Bus (`src/holoneuralese/heterogeneous_torus_bus.py`):**
   - Implements dimension adapters and a phase-torus outlier heuristic. The code does not establish interoperability between those named LLMs or a general Byzantine-resilience guarantee; see the audit below.
2. **Compiled Conference LaTeX Paper PDF (`HoloNeuralese_Paper_v2.0.pdf`) & Python Wheel/SDist** attached automatically via Tectonic CI + `CITATION.cff`.
   - Download the paper and packages from the [v2.0.0 release](https://github.com/song-nguyet/holoneuralese/releases/tag/v2.0.0).

---

## Historical v1.0.0 subsystem — torus outlier heuristic & shared-key transport

1. **Geodesic swarm outlier heuristic on $\mathbb{T}^{(d-2)/2}$ (`src/holoneuralese/swarm_consensus.py`):**
   - Projects vectors onto the unitary torus, then uses a Krum-inspired distance/MAD filter and Weiszfeld-style update. Selected synthetic tests cover particular norm and phase attacks. This is not a general Byzantine-tolerance theorem or guarantee.
2. **Shared-Key Authenticated Unitary Phase Masking (`SharedKeyUnitaryCipher`, `ntp1-keyed://v1...`; legacy aliases `ZeroTrustUnitaryCipher` and `ntp1-zk://`):**
   - Derives a per-nonce pseudorandom unitary mask $K_{\text{sec}} \in \mathcal{U}(d)$ via `SHAKE-256` from a pre-shared symmetric secret, applies circular phase masking $c = K_{\text{sec}} \circledast \psi$, and authenticates the payload with a 128-bit truncated `HMAC-SHA256` tag. This is **symmetric authenticated keyed transport** with exact authorized unmasking (`< 1e-13` in $O(d \log d)$); it is **not** a zero-knowledge proof, asymmetric key exchange, or forward-secret AEAD. Security assumes a high-entropy pre-shared secret and unique nonces—reusing a nonce reveals relative plaintexts (`c1 ⊛ c2† = ψ1 ⊛ ψ2†`).

---

## 1. What Problem Does HoloNeuralese Solve? (English)

One research question for multi-agent systems is whether a structured vector representation can help with selected batch-routing or state-transfer tasks. Text is readable and broadly interoperable; latent-vector interfaces depend on model and deployment compatibility. This repository measures a narrower role-value encoding and compares it with text on a limited downstream task.

**HoloNeuralese** is an experimental structured vector-symbolic representation that encodes multiple role-value branches on a unitary Fourier manifold. The code demonstrates algebraic binding/unbinding and measures retrieval under specified codebooks; it does not establish general-purpose exchange of model thoughts.

$$\psi = \sum_{k=1}^{K} \alpha_k \, \big(R_k \circledast V_k\big), \qquad u \circledast v = \mathcal{F}^{-1}\!\big(\mathcal{F}(u) \odot \mathcal{F}(v)\big), \qquad \big|\mathcal{F}(R_k)_\omega\big| \equiv 1 \;\;\forall \omega$$

### Five Core Scientific & Engineering Pillars

1. **Unitary self-inversion (float64 roundtrip error `< 1e-14`):**
   Classic Gaussian Holographic Reduced Representations (Plate 1995) suffer from self-inversion noise because $|\mathcal{F}(r)_\omega| \ne 1$. By constraining role vectors strictly to unit Fourier magnitudes with conjugate symmetry (DC and Nyquist $\in \{-1, +1\}$), circular convolution becomes an **exact orthogonal isometry**:
   $$R_k^\dagger \circledast (R_k \circledast V_k) = \mathcal{F}^{-1}\!\big(\overline{\mathcal{F}(R_k)} \odot \mathcal{F}(R_k) \odot \mathcal{F}(V_k)\big) \equiv V_k$$
   A synthetic `d=1024`, 256-candidate benchmark reports `96.53%` Top-1 at `K=48`; accuracy changes with load, codebook, precision, and candidate distribution. The factorial sweep and downstream tests are below.
2. **Structured Branch Inspection & Redaction:**
   A monitor can unbind a role in $O(d \log d)$ time and subtract a known unsafe branch. The `0.000` unsafe cosine / `0.999` benign cosine result is a controlled known-vector demonstration; blind subtraction can damage benign branches. The stronger blind result uses reconstruction from an authoritative codebook (see Stage 3 measurements below).
3. **3-way resonator (synthetic benchmark):** The earlier `100³` benchmark reported `178.8` iterations against one million exhaustive candidates. This is a candidate-count/iteration comparison, not a measured wall-clock speedup. In a separate `d=512`, 20-item study with triple interference, exact-target recovery was `82.5%`; the result depends on codebook and load.
4. **Anchor-based sentence-embedding alignment (no gradient training):**
   Given paired anchors, orthogonal Procrustes fits a map with zero gradient steps. On the documented STS-B sentence study, MiniLM-L6-v2→bge-small-en-v1.5 reached `94.0%` Top-1 with 400 anchors on held-out sentences. This demonstrates retrieval in that benchmark, not arbitrary LLM hidden-state exchange.
5. **Narrowband spectral mitigation + MCP server + Rust FFT:**
   Winsorizes anomalous **narrowband** Fourier carrier spikes (`PAPR` reduced from `27.1 dB` $\to$ `8.2 dB`) while keeping complex phases intact (`99.0%` benign survival). In the tested spread-spectrum probes, 32 embedded bits remained recoverable at 99.8–100% after sanitization and measured detection was 0–2%; the tested feature distributions overlapped. This is a narrowband mitigation, not a general steganography defense. The repo also includes a JSON-RPC 2.0 `stdio` MCP server and a zero-dependency Rust Radix-2 FFT. The earlier `298.56 µs` result is hardware-specific; Stage 4 measured `355–375 µs` on another VM, slower than NumPy there.

---

## 2. Canonical empirical summary

These are owner-run measurements. See the linked scripts and raw artifacts for
sampling details. Confidence intervals are not available for every legacy
headline; do not interpret these as independent replications.

| Study | Data and separation | Settings | Observed result | Limit |
| :--- | :--- | :--- | :--- | :--- |
| Unitary self-inversion | Algebraic identity; float64 implementation | $d=1024$ | Max absolute roundtrip error `< 1e-14` | Single bound role; does not establish superposition retrieval |
| Superposition retrieval | Synthetic fixed codebooks; 30 branch draws/load; seed 2026 | $d=1024$, 256 candidates, float64 | Top-1 `99.69%` at $K=32$; `96.53%` at $K=48$ | No independent codebook interval for this legacy headline |
| Resonator | Synthetic one-triple draws; 12 trials/codebook size; seed 2026 | $d=1536$, 100 items/factor | Mean `219.25` iterations; `91.7%` exact at $M=100$ | Iteration count is not wall-clock speed; small trial count |
| Synthetic Procrustes | 320 generated pairs; 80 held-out pairs | $128\to256$ dimensions; 220 anchors | Mean held-out cosine `92.75%` | Synthetic aligned spaces, not real model embeddings |
| Sentence embedding alignment | STS-B; 1,500 sentences, 300 held-out, 10 splits | MiniLM-L6-v2→bge-small-en-v1.5; 400 anchors | Top-1 `94.0%` | Sentence-embedding retrieval, not arbitrary LLM hidden-state exchange |
| Equal-byte AG News routing | 2,000 examples; 800 anchors, 700 centroid-train, 500 test | 512-byte capsule vs 512-byte JSON | At $K=16/32$, routing `0.720/0.597` vs JSON `0.652/0.496`; exact ID `0.708/0.386` vs JSON `0.845/0.594` | Partial result; routing gain, identification loss; no real-agent study |
| Known-vector subtraction | Controlled target supplied to operation | Two-branch demo, $d=1024$ | Target cosine `0.689\to0.000`; benign `0.999` | Not intent detection; blind subtraction can damage benign branches |
| Narrowband spectral mitigation | Controlled carrier plus separate spread-spectrum probes | $d=1024$ | PAPR `27.1\to8.2` dB; benign cosine `0.9897`; spread-spectrum recovery `99.8–100%` after sanitization | Narrowband-specific; tested detection was `0–2%` |
| Rust FFT | Muse VM, 4 CPU, ~8 GB RAM | $d=2048$, bind+unbind | `355–375 µs/op`; NumPy `146 µs/op` | Host-specific; Rust is not faster in this measurement |
| Unicode text-feature stress | 8 scripts, 5 seeded codebooks/script, 1,000 synthetic role-coded strings/seed, 128 queries | $d_{emb}=128$; old ASCII cleaner vs NFKC Unicode cleaner | Six non-Latin groups: ASCII baseline `1/1000` unique vectors and `0.781%` Top-1; Unicode candidate `1000/1000` and `100%`. Vietnamese tone probe `8/24→24/24` distinct vectors. | Orthographic/hash preservation only; not semantic or cross-language retrieval |

---

## 3. Quickstart & MCP Integration (Claude Code / OpenCode / Cursor / Gemini CLI)

```bash
git clone https://github.com/song-nguyet/holoneuralese.git
cd holoneuralese
pip install -e ".[viz]"

# Run full interactive terminal demo
holoneuralese demo

# Compose / decode capsules from the shell (URI or raw binary file)
holoneuralese compose --branch goal=ship_ft --branch risk=timeout_bug --dim 256
holoneuralese decode-all --uri "ntp1://..." --concepts ship_ft,timeout_bug,other
holoneuralese compose --branch a=alpha --branch b=beta --dim 128 --bits 4 --out cap.ntp --out-format binary
holoneuralese decode-all --file cap.ntp --concepts alpha,beta --winsorize 4.0
holoneuralese inspect --file cap.ntp
holoneuralese convert --uri "ntp1://..." --out cap.ntp --out-format binary-zlib --bits g4
holoneuralese reconstruct --uri "ntp1://..." --concepts alpha,beta,gamma --refine 8 --fit-amplitudes
holoneuralese fec-split --uri "ntp1://..." --k 8 --m 8 --bits g3 --out-dir fec_packets
holoneuralese fec-join --packet fec_packets/shard_000.ntf1 --packet fec_packets/shard_001.ntf1 \
  --packet fec_packets/shard_002.ntf1 --packet fec_packets/shard_003.ntf1 \
  --packet fec_packets/shard_004.ntf1 --packet fec_packets/shard_005.ntf1 \
  --packet fec_packets/shard_006.ntf1 --packet fec_packets/shard_007.ntf1 \
  --ignore-corrupt --out recovered.ntp --out-format binary-zlib
holoneuralese diversity-frames --uri "ntp1://..." --copies 4 --alternate-polarity --out-dir copies
holoneuralese decode-all --uri "ntp1://copy0..." --uri "ntp1://copy1..." --concepts alpha,beta,gamma
holoneuralese secure-fec-split --uri "ntp1://..." --key-file key.bin --k 8 --m 8 --bits g3 --sequence 7 --out-dir sec_packets
holoneuralese secure-fec-join --key-file key.bin --packet sec_packets/shard_000.ntf1 ... --replay-db replay.sqlite --out recovered.uri
holoneuralese fec-inspect --packet fec_packets/shard_000.ntf1 --packet fec_packets/shard_003.ntf1 --ignore-corrupt
holoneuralese fec-plan --uri "ntp1://..." --bits g3 --k 8 --m 8 --mean-packet-loss 0.1 --mean-burst-length 4 --max-packet-bytes 400

# Episodic memory CLI (export/import JSONL, filtered recall)
holoneuralese memory-export --db mem.sqlite --out episodes.jsonl
holoneuralese memory-import --db mem2.sqlite --in episodes.jsonl
holoneuralese memory-recall --db mem2.sqlite --query "jwt timeout" --top-k 3 --session-id s1
holoneuralese memory-delete --db mem2.sqlite --episode-id 1
holoneuralese memory-list --db mem2.sqlite --session-id s1 --limit 10
holoneuralese memory-stats --db mem2.sqlite

# Run all 212 mathematical & MCP JSON-RPC unit tests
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
Exposes **21 live MCP tools (`v2.1.0`)**:
- `holo_compose_capsule`, `holo_query_branch`, `holo_surgical_redact`, `holo_redact_codebook` *(single `role` or batch `roles`; experimental semantic-RFF option; codebook-guided redaction requires an authoritative codebook; redaction quality depends on codebook and target distribution and is not a safety guarantee)*, `holo_reconstruct` *(structural codebook projection; optional weight-preserving `fit_amplitudes` tradeoff documented in `docs/weight_preserving_reconstruction.md`)*
- `holo_firewall_audit`, `holo_decode_all` (joint residual decoding of every role; optional `ntp_uris` + `diversity_method` mean/median repetition-diversity path and `energy_fallback_margin`), `holo_resonator_demo`
- **Repetition / polarity diversity:** `holo_diversity_frames` *(encode an NTP URI as 1–64 `ntp1://` diversity copies, optional `alternate_polarity` for common-mode cancellation; pass `ntp_uris` to `holo_decode_all`)*
- **Reed-Solomon erasure FEC:** `holo_fec_split` *(base64 `NTF1` packets, 19 B framing/shard; CRC32 only, not authentication)*, `holo_fec_join` *(reconstruct any `>= k` valid packets; `ignore_corrupt` skips CRC-failed packets as erasures; mixed-message metadata and reconstructed-data CRC still fail)*, `holo_fec_inspect` *(metadata/format/available-missing shards/corrupt-count inspection without reconstruction)*, and `holo_fec_plan` *(compare group sizes by framed bytes and exact independent/burst-loss success probabilities; no auto winner)*
- **Persistent SQLite episodic memory bus:** `holo_memory_commit`, `holo_memory_recall`, `holo_memory_merge`, `holo_memory_export`, `holo_memory_import`, `holo_memory_delete`, `holo_memory_list` *(metadata listing with session filter/limit/offset)*, and `holo_memory_stats` *(episode/session counts and timestamp bounds)* — store/retrieve/backup/delete/list/inspect compressed records across sessions (validated, idempotent JSON records, max 200 per call); semantic usefulness depends on the stored representation and recall query.
- **Optional Rust C-ABI FFI (`native_accel.py`):** Python `fast_bind` / `fast_unbind` can load a compiled `libholoneuralese_rs` via `ctypes`; performance depends on the host and may be slower than NumPy.

---

## Security Limit: bare capsules have no branch integrity (measured 2026-12-27, issue #3)

A bare `ntp1://` capsule uses CRC32 for accidental-corruption detection; it has
no sender authentication. Anyone who knows a role vector can edit a branch.
For integrity, verify the shared-key HMAC envelope (`seal_capsule()` or the
keyed transport) before semantic decoding. The keyed construction is custom
symmetric authentication, not standard AEAD; for confidentiality and replay
protection across untrusted networks, wrap transport in a standard AEAD and
manage unique nonces. Never trust a bare capsule from an untrusted sender. Pinned by `tests/test_branch_integrity_limit.py`.

Bare NTP1 frames also enforce a strict metadata schema: only `d`, `s`, `r`,
`q`, `sc` (quantized formats only) and `pol` (`-1`/`1`) are accepted; unknown
metadata keys and stray float-precision scale fields raise `ValueError`. JSON
parsing rejects duplicate object keys and non-standard `NaN`/`Infinity`
constants. This removes silent extra-JSON metadata as an
accidental/free-form channel, but it is **not** authentication and does not
prevent covert data encoded in role names or vector values.

### Optional standard AEAD envelope

The source package includes `AEADTransport`, an optional AES-256-GCM wrapper
for serialized `ntp1://` URIs. Install the current checkout with
`python -m pip install '.[aead]'`. The published PyPI release must be updated
before this extra is available from that release.
It authenticates and encrypts payload bytes and binds caller-supplied
associated data; it does **not** provide replay rejection by itself.
Use unique 96-bit nonces per key. For replay protection, include a message
sequence in associated data and enforce a receiver-side replay window. The
package provides a thread-safe in-process `ReplayWindow` for bounded
reordering and a SQLite-backed `SqliteReplayWindow` (`PersistentSqliteReplayWindow`
keeps a cached WAL connection: ~2.0k combined ops/s vs ~292 ops/s per-call
SQLite and ~641k ops/s in-memory on the owner host) that persists state across
restarts and serializes decisions across instances sharing a local database;
protect the database file and coordinate state yourself across machines. See
the [`AESGCM` API documentation](https://cryptography.io/en/stable/hazmat/primitives/aead/).

```python
from holoneuralese import AEADTransport, ReplayWindow

transport = AEADTransport(key_32_random_bytes)
window = ReplayWindow()
envelope = transport.seal_sequenced(uri.encode(), sequence=42, associated_data=b"session-42")
payload, sequence = transport.open_sequenced(envelope, window, associated_data=b"session-42")
received_uri = payload.decode("utf-8")
```

MCP tools still accept bare capsule URIs; a network integration must open the
AEAD envelope before passing the capsule to an MCP tool.

**Stage-1 fix (roadmap issue #8, `integrity.py`):** `seal_capsule()` adds
HMAC-SHA256 tags (16 B capsule + 16 B/branch + 16 B nonce; 544 B at K=32,
seal/verify ~0.68 ms) — the alpha ~= 1.0 flip and any psi edit fail
`verify_capsule()`, and per-branch tags bind each role to its exact sealed
value. In the tested spread-spectrum setup, measured detection was low and
sanitization alone preserved most payload bits. `reconstruct_from_decoded()`
projects psi onto the valid branch subspace at the receiving boundary:
measured bit recovery 0–6.7% (spectral sanitization alone:
99.5–100%) with Top-1 retrieval preserved (99.4–100%). Coordinate
quantization alone (int8/int4) does **not** erase the payload. Numbers:
`benchmarks/stage1_integrity.py`, gate pinned by `tests/test_stage1_integrity.py`.

## Giải Thích Chi Tiết Bằng Tiếng Việt

### 1. HoloNeuralese là gì
Đây là một thử nghiệm biểu diễn vector-symbolic cho các hệ đa tác tử. Văn bản có thể đọc và dùng giữa nhiều hệ thống; vector ẩn phụ thuộc giao diện và model cụ thể. Repo đo một cách mã hóa các nhánh role-value và một số tác vụ retrieval, chưa chứng minh thay thế văn bản hay trao đổi hidden-state giữa các model bất kỳ.

**HoloNeuralese** là một biểu diễn vector-symbolic thử nghiệm cho các nhánh role-value có cấu trúc. Phép toán cốt lõi có tính đẳng cự dưới điều kiện phổ nêu trên; khả năng truy xuất chồng chập phụ thuộc tải, codebook, lượng tử hóa và bộ giải.
1. **Nghịch đảo đơn nguyên (`unitary_hrr.py`):** Với role có mọi hệ số Fourier độ lớn bằng $1$, bind bảo toàn chuẩn và unbind khôi phục giá trị đơn lẻ đến sai số dấu phẩy động. Benchmark tổng hợp cũ tại d=1024, vocab=256 ghi nhận Top-1 `99.69%` ở K=32 và `96.53%` ở K=48; đây là kết quả theo điều kiện benchmark, không phải dung lượng đảm bảo cho vector suy nghĩ nói chung.
2. **Redaction nhánh có điều kiện (`surgical_redact`):** Phép trừ đại số có thể xóa một vector nguy hiểm đã biết trong thử nghiệm kiểm soát. Nhận diện ý định xấu không tự động được giải quyết; phép trừ mù có thể làm hỏng nhánh lành. Phương án tái dựng cần codebook có thẩm quyền và chưa phải bảo đảm an toàn.
3. **Resonator 3 nhân tố:** Benchmark cũ với $100^3$ tổ hợp báo trung bình `178.8` vòng lặp, không phải tăng tốc wall-clock. Một thử nghiệm riêng tại d=512, codebook 20 phần tử, có triple nhiễu, tìm đúng triple đích trong `82.5%` lượt.
4. **Căn chỉnh embedding câu bằng anchor (`procrustes_bridge.py`):** Procrustes fit từ các cặp anchor, không dùng gradient. Trên STS-B với MiniLM-L6-v2→bge-small-en-v1.5, Top-1 held-out đạt `94.0%` ở 400 anchors; đây không chứng minh trao đổi hidden-state tổng quát giữa LLM.
5. **Giảm carrier narrowband & MCP Server (`stego_firewall.py`, `mcp_server.py`):** Giảm sóng mang hẹp trong một số phép đo (PAPR `27.1 dB` xuống `8.2 dB`, cosine mẫu lành `98.97%`); các probe spread-spectrum đã thử vẫn khôi phục payload. Đây không phải bộ chặn steganography tổng quát. MCP server có thể cấu hình với các client hỗ trợ MCP; lõi Rust Radix-2 FFT không phụ thuộc thư viện ngoài. Số đo latency phụ thuộc máy; Stage 4 ghi nhận Rust chậm hơn NumPy trên VM đã đo.

### 2. Sơ đồ Thư mục Mã nguồn
- `src/holoneuralese/unitary_hrr.py` — Đại số toàn ảnh Fourier đơn nguyên, phẫu thuật vector & mạng cộng hưởng ISTA Resonator.
- `src/holoneuralese/procrustes_bridge.py` — Cầu nối trực giao Procrustes SVD giữa các không gian ẩn khác chiều.
- `src/holoneuralese/stego_firewall.py` — Bộ phát hiện và giảm carrier narrowband theo đặc trưng phổ/PAPR; không phải bộ chặn steganography tổng quát.
- `src/holoneuralese/capsule.py` — Bộ mã hóa nén `zlib + fp16 + CRC32` sang chuẩn URI `ntp1://...`.
- `src/holoneuralese/mcp_server.py` — Máy chủ giao thức MCP JSON-RPC 2.0 chuẩn `stdio` cho các AI Agent.
- `rust/src/lib.rs` — Nhân tăng tốc Cooley–Tukey Radix-2 FFT viết bằng Rust thuần 0 thư viện ngoài.
- `docs/index.html` — Web Studio tương tác trực tiếp trên GitHub Pages (https://song-nguyet.github.io/holoneuralese/).

## License
MIT License — see [LICENSE](LICENSE).

---

## Bandwidth, honestly (measured 2026-12-27, issue #3; compact codec added 2026-12-29)

A capsule beats JSON text only in compact binary form at large K
(int4, d=1024, K=32: 512 bytes vs ~780 bytes JSON, ~99.7% retrieval).
The default `ntp1://` float16 URI form (~2,699 chars for 2 branches) is far
larger than JSON. Since 2026-12-29 `encode_ntp_uri(capsule, bits=4|8)` emits a
compact symmetric quantized wire form (`q: "i4"|"i8"` + `sc` scale in the
metadata), shrinking the d=1024/K=16 URI from ~2,729 to ~765 chars (i4) and
~1,509 chars (i8) at cosine 0.989/1.000 against the float16 capsule
(`benchmarks/quantized_capsule.py`). Base64URI overhead still applies; for
true binary transport use `encode_ntp_bytes()` / `decode_ntp_bytes()` (raw
NTP1 frame bytes, or zlib-compressed with `compress=True`), which removes the
Base64 expansion. Quote raw bytes for bandwidth claims; see the binary wire
section below for sizes including role metadata.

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

**Update 2027-02-05 — real-input FFT in Rust.** The Rust crate now implements
`rfft_real` / `irfft_real` via the half-size complex FFT (Hermitian
half-spectrum) and uses it for `bind`, `unbind`, and `unitary_vector`.
`cargo run --release --bin holo-bench` at d=2048 now measures **236–240 µs/op**
for bind+unbind over 3 runs (was 355–375), self-inverse cosine 1.000000000000,
with roundtrip error < 1e-13 and direct-DFT bin checks in cargo tests. NumPy
remains faster on this VM (~146 µs/op); Python FFI outputs agree with NumPy to
< 2e-15. Zero-dependency value unchanged.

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
floating-point overshoot. `similarity` is normalized reconstruction cosine;
`confident` only means it meets `confidence_threshold` (default 0.5), not that
the triple has a calibrated probability of being correct. The checked API
returns the threshold and this semantics tag explicitly. This small-d
calibration does not transfer automatically to larger codebooks/dimensions. Script/results:
`benchmarks/resonator_confidence_10k.py` and
`benchmarks/resonator_confidence_10k_results.jsonl`.

## Joint residual decoding for full capsules (2026-12-29)

Single-role `decode_against_codebook` unbinds one role and ranks it; at higher
load the other `K-1` branches are interference and Top-1 drops (0.81 at
d=1024, K=64, M=256; 0.61 at K=96). `HolographicThoughtCapsule.
decode_all_residual(roles, names, codebook)` decodes all manifest roles jointly:
it orders roles by initial confidence, decodes each against the running
residual, subtracts the re-bound chosen branch (`R_role (*) cb[j]`), and
continues; it then reports each role's cosine against its extraction with all
*other* decoded branches cancelled. `decode_all_residual_checked(...,
min_cosine=...)` adds a per-role |cosine| gate and is exposed as the
`holo_decode_all` MCP tool (9 tools total).

Measured on seeded unit-unitary codebooks and fp16 `ntp1://` round-trips
(`benchmarks/joint_residual_decode.py`, 5 trials/cell):

| d | K | M | single Top-1 | joint Top-1 | single ms | joint ms |
|---|---|---|---|---|---|---|
| 1024 | 32 | 256 | 0.975 | 1.000 | 10 | 37 |
| 1024 | 48 | 256 | 0.908 | 1.000 | 15 | 49 |
| 1024 | 64 | 256 | 0.809 | 1.000 | 19 | 62 |
| 1024 | 96 | 256 | 0.610 | 0.998 | 29 | 91 |
| 4096 | 128 | 512 | 0.966 | 1.000 | 380 | 1006 |
| 4096 | 192 | 512 | 0.864 | 1.000 | 566 | 1514 |

The joint decoder costs roughly 3-6x one single-role decode at these loads
(K×M×F work instead of one FFT + M×d matmul). It assumes the decoded values
live in the supplied codebook and that roles are distinct (duplicates raise);
when a branch's value is absent, subtraction removes the nearest codebook
entry instead. Negative weights are supported (ranking uses |cosine|; the
reported cosine keeps the sign). Results:
`benchmarks/joint_residual_decode_results.jsonl`.

`reconstruct_from_decoded()` now defaults to this joint decoder when the
manifest has more than one role (`joint=False` restores the legacy independent
decode). On d=1024/K=64/M=256 reconstruction Top-1 rises from 0.854 (legacy)
to 1.000 (joint); at K=32 both are 1.000. The stage-1 spread-spectrum erasure
gate still passes, and the reported cosine is the residual-adjusted cosine.
Script/results: `benchmarks/joint_reconstruct.py`,
`benchmarks/joint_reconstruct_results.jsonl`.

`reconstruct_from_decoded(..., fit_amplitudes=True)` optionally fits branch
amplitudes jointly by least squares and writes those weights. In a synthetic
study (d=512, M=64, K=16, 10 trials/mode), signed-weight reconstruction cosine
rose from **−0.148** (default unit-weight rebuild) to **1.000** with fitted
amplitudes; positive-unequal rose 0.906→1.000; unit weights were unchanged.
The tradeoff is honest: amplitude fitting projects ~17–19% of an additive
spread-spectrum payload into the rebuilt branch subspace and raises probe bit
match to ~0.83–0.86 in the Stage-1 probe, so it remains **opt-in** and the
default structural projection is unchanged. Details/limits:
[`weight-preserving reconstruction`](docs/weight_preserving_reconstruction.md);
raw rows: `benchmarks/weight_preserving_reconstruction_results.jsonl`.

`surgical_redact()` now removes the redacted role from `manifest_roles` (the
branch is gone from `psi`), so a re-encoded capsule and the MCP
`holo_surgical_redact` `remaining_roles` no longer list a dead role.

`HolographicThoughtCapsule.redact_role_codebook(role, names, codebook,
min_cosine=0.5, refine_passes=8, restarts=0, min_explained_energy=None)`
decodes the role jointly against a codebook, refuses when |cosine| <
`min_cosine` (or when the optional global fit gate is set and the fitted
branches explain less than `min_explained_energy` of `||psi||^2`), subtracts
the selected branch and returns `{role, concept, cosine,
explained_energy_fraction, removed_energy_fraction, remaining_roles}`. MCP
`holo_redact_codebook` exposes this codebook-guided mode (`candidate_concepts`,
optional `refine_passes`/`min_cosine`/`min_explained_energy`/`semantic_rff`);
`holo_decode_all` also accepts `semantic_rff`, so semantic-RFF capsules can be
composed, decoded and redacted with one codebook helper.
`holo_surgical_redact` keeps its known `specific_concept` requirement. It
requires an authoritative codebook and is neither intent detection nor a
safety guarantee.

Redaction now subtracts the branch with its **jointly least-squares-fitted
amplitude** (`surgical_redact(..., known_amplitude=...)`), not the raw
`unbind(role, psi) . v` projection that picks up cross-talk from the other
K-1 branches. Sequential-cleanup study (d=1024, M=256, refine_passes=8,
2 fixed-seed trials/cell): at K=96/112 legacy projection completed 36.5/96
and 32.0/112 steps then refused with mean residual 0.605/0.692, while joint
least squares removed all K roles with residual ~1e-18 and 20/20 random-noise
capsules still refused. Full table and limits:
[`codebook redaction cleanup`](docs/codebook_redaction_cleanup.md);
raw rows: `benchmarks/codebook_redaction_cleanup_results.jsonl`.

Held-out semantic probe (Bochner hashed-feature encoder, 16-item codebook,
3 exact / 10 paraphrase / 6 unrelated texts): with default `min_cosine=0.5`
all 10 paraphrases were accepted even though they were not codebook rows,
leaving a mean 0.325 (max 0.511) of target vector energy in `psi` while the
role was dropped from the manifest; unrelated texts were refused 6/6. The
optional `min_explained_energy=0.99` gate refused 10/10 paraphrases and
accepted 3/3 exact controls in both K=1 and K=8 capsules (background Top-1
1.0000 after accepted redactions). This is a synthetic hashed-feature study,
not learned-embedding semantics or a safety guarantee; the energy gate can
also refuse intended approximate matches and noisy capsules. Full tables and
limits: [`held-out semantic redaction`](docs/redaction_heldout_semantic.md);
raw rows: `benchmarks/redaction_heldout_semantic_results.jsonl`.

`redact_roles_codebook(roles_to_redact, names, codebook, ...)` removes several
target roles with one joint decode and one global LS fit, subtracting the
selected components simultaneously after validating every target gate before
mutation. On clean synthetic capsules (`d=1024`, `M=256`, 2 fixed-seed
trials/cell, `refine_passes=8`), full cleanup of K=48/96/112 roles was
**33.4x/43.1x/36.9x** faster than sequential single-role redaction with
identical residual (~1e-18), zero wrong concepts, and max final `psi`
difference ~1e-15; removing 24 of 96 roles was **18.4x** faster with
remaining-role Top-1 1.0000. Random-noise capsules refused 10/10. This is an
owner-run synthetic timing/equivalence study, not a noisy-channel safety
guarantee; MCP `holo_redact_codebook` exposes the batch path via a `roles`
array (mutually exclusive with `role`). Details and limits:
[`batch codebook redaction`](docs/batch_codebook_redaction.md); raw rows:
`benchmarks/batch_codebook_redaction_results.jsonl`.

**Fit reuse in report/redaction (2026-12-31).** The spectral decoder now
returns its final-pick LS fit for `decode_all_residual_report`,
`redact_role_codebook`, and `redact_roles_codebook`, avoiding a second
FFT+Gram refit. In fixed-seed d=1024/M=256 cells, report calls were
1.10-1.24x faster across K=48/96/112 and refine 0/8 with decoded mappings
identical and energy difference <1e-15; batch redaction (K=96, 24 targets,
refine8) was 1.22x faster with identical final psi/roles. Owner-run
synthetic timings, not independent replication. Details:
[`report fit reuse`](docs/report_fit_reuse.md); raw rows:
`benchmarks/report_fit_reuse_results.jsonl`.

**Incremental refinement Gram update (2026-12-31).** Refinement now updates
only changed rows/columns of the Parseval Gram and rhs instead of rebuilding
the full K×K matrix each pass. At d=1024/M=256/refine8, K=112 and K=128 were
1.15x/1.33x faster with identical concepts and max cosine diff 0.0; K=48/96
were within timing noise (0.97x/1.01x). Owner-run synthetic timings, not
independent replication. Details:
[`incremental refine Gram`](docs/incremental_refine_gram.md); raw rows:
`benchmarks/incremental_refine_gram_results.jsonl`.

## Decoder capacity frontier: greedy -> block-coordinate refinement -> multi-start (2026-12-30)

`decode_all_residual(..., refine_passes=N, restarts=R)` adds two opt-in stages
on top of the greedy joint decoder:

1. **Block-coordinate refinement** (`refine_passes > 0`): fit all K chosen
   branch amplitudes globally by least squares (`G a = c` with the K x K Gram
   matrix computed via Parseval in the RFFT domain, ridge 1e-9), then for each
   role re-decode it from `psi` with the other K-1 fitted branches removed,
   refit, and repeat until no pick changes or the pass budget is spent.
2. **Multi-start** (`restarts > 0`): run R extra deterministic random
   role-order greedy+refined starts and keep the solution with the highest
   explained energy `c^T a`. This is a heuristic selection, not a global
   optimality guarantee. If the first start already explains psi to within
   1e-6 relative energy (clean, well-determined capsules), the extra starts
   are skipped since they cannot improve the fit; restarts then cost nothing
   on easy capsules and only run near the boundary or under noise.

Both default to 0 (old greedy behavior). `holo_decode_all` MCP tool accepts
`refine_passes` and `restarts`. Measured `benchmarks/decoder_capacity_frontier.py`
(owner-run synthetic, fixed seeds; per-capsule branch Top-1 mean over 6 trials
for d=1024 and 2 trials for d=4096; bootstrap 95% CIs are in the JSONL and are
coarse at 2-6 trials):

d=1024, M=256, weights U(0.5,1), fp16 URI round-trip (6 trials):

| K | d/K | single | greedy | refine8 | refine8 + 4 restarts |
|---|---|---|---|---|---|
| 32 | 32.0 | 0.974 | 1.000 | 1.000 | 1.000 |
| 64 | 16.0 | 0.839 | 1.000 | 1.000 | 1.000 |
| 96 | 10.67 | 0.639 | 0.998 | 1.000 | 1.000 |
| 128 | 8.0 | 0.495 | 0.497 | **0.863** [0.655, 1.000] | **0.905** [0.715, 1.000] |

d=4096, M=512 (2 trials):

| K | d/K | single | greedy | refine8 |
|---|---|---|---|---|
| 192 | 21.33 | 0.854 | 1.000 | 1.000 |
| 256 | 16.0 | 0.740 | 1.000 | 1.000 |
| 320 | 12.8 | 0.650 | 1.000 | 1.000 |

Correlated codebook (d=1024, M=256, K=64, rank-64 shared component + noise,
5 trials; greedy already 1.000 for residuals 0/0.5/1.0, single-role
0.763/0.806/0.809).

Reading the result honestly: the earlier Stage-4/Stage-5 capacity points were
measured with single-role decoding; joint greedy decoding sustains 1.000 Top-1
to much higher load (d/K=12.8 on this d=4096 cell and d/K=16 on the correlated
family), so the K≈d/21 rule is decoder-specific rather than intrinsic to the
unitary codebook. At d=1024/K=128 the greedy pass collapses to ~0.5; refinement
recovers ~0.86 mean Top-1 but with large trial variance (one trial at 0.375 in
the 6-trial set), and restarts add ~4 points on average at ~4x the refinement
cost. `refine_passes` at K=128 costs ~3.5x greedy per capsule in the same
benchmark (328 ms vs 95 ms; timings on this Android VM). All cells are
synthetic seeded experiments, not independent replications, and the reported
cosine is a reconstruction similarity, not a probability. Results:
`benchmarks/decoder_capacity_frontier_results.jsonl`.

**Early-stop restarts at the counting boundary (2026-12-31).** During the
`restarts=R` random-start loop, the decoder now stops as soon as an improving
start reaches the near-exact energy threshold. On the fixed K=128 / d=1024 /
M=256 fp16 set (12 trials, refine8), mean Top-1 rose 0.8262 (R=0) → 0.8685
(R=4) → 0.9154 (R=8) → **0.9434** (R=16); early stop cut R=16 time from
1296.2 to 958.3 ms (**1.35x**) with identical concepts/cosines and max cosine
diff 0.0. R≤4 savings were within timing noise. Owner-run synthetic timings
on one Android/Termux VM, not independent replication. Details:
[`restart early stop`](docs/restart_early_stop.md); raw rows:
`benchmarks/restart_early_stop_results.jsonl`.

## Reusable shared-codebook decoder and vectorized scoring (2026-12-30)

`JointCodebookDecoder(names, codebook, dim=None, namespace_seed=2026,
role_cache_size=1024)` precomputes the codebook RFFT/norms and keeps a bounded
per-role RFFT cache for repeated decoding of many capsules against one
codebook. It offers `decode` / `decode_ranked` / `decode_checked` and
`decode_many`; the capsule methods now also batch initial role-order and final
other-branches-cancelled scoring, and the top-1/checked paths no longer build
full ranked tuple lists. In a fixed-seed clean float64 study (`d=1024/M=256`,
`K=16/48/128`; `d=2048/M=512`, `K=96`; `refine_passes=0/8`; 2 trials/cell,
2 timed calls/variant), there were 0 top-1/order mismatches vs the old
implementation and max absolute cosine difference 1.33e-15. New capsule
top-1/checked calls were 1.36-2.05x faster; a reused warm prepared decoder was
1.42-2.54x faster (construction + first-cold-call costs are reported
separately; payback in ~2-3 calls in these cells). These are owner-run
synthetic timings on one Android/Termux VM, not independent replication. Full
tables and limits: [`joint decoder prepared`](docs/joint_decoder_prepared.md);
raw rows: `benchmarks/joint_decoder_prepared_results.jsonl`.

## Compact quantized capsule wire format (2026-12-29)

`encode_ntp_uri(capsule, bits=8)` and `bits=4` write symmetric per-vector
quantization with the scale stored in `meta["sc"]`; `decode_ntp_uri()` handles
`i4`/`i8` automatically (CRC32 still checks accidental corruption only — this
is not authentication). Nibbles are two's-complement and low-nibble-first.
`holo_compose_capsule` MCP tool and CLI `compose --bits` accept `4`, `8`, or
`"g4"` (Lloyd-Max Gaussian 4-bit; see the g4 section below). Measured with
unit-unitary codebooks (d=1024, M=256, 5 trials/cell, joint Top-1 after
round-trip):

| K | precision | URI chars | cosine | joint Top-1 |
|---|---|---|---|---|
| 16 | f16 | 2729 | 1.000 | 1.000 |
| 16 | i8 | 1509 | 1.000 | 1.000 |
| 16 | i4 | 765 | 0.989 | 1.000 |
| 64 | f16 | 2884 | 1.000 | 1.000 |
| 64 | i8 | 1638 | 1.000 | 1.000 |
| 64 | i4 | 909 | 0.990 | 1.000 |

Coordinate error is at most half a step (`sc/2`); with all-zero capsules
`sc = 0`. Results: `benchmarks/quantized_capsule_results.jsonl`.

## Batched + retrying resonator (2026-12-29)

The 3-way resonator now evaluates all C sub-blocks of one B sub-block as a
single batched BLAS matmul per step. The per-pair arithmetic and the block scan
order are unchanged, so the returned triple, `steps` count and similarity are
bit-identical to the previous sequential loop; only wall time changes. Measured
at d=1024, one clean composite per size (`benchmarks/resonator_batched_retry.py`,
baseline is the previous loop kept in the script):

| M | baseline sec | batched sec | speedup | identical result |
|---|---|---|---|---|
| 60 | 0.07 | 0.04 | 1.7x | yes |
| 128 | 0.56 | 0.28 | 2.0x | yes |
| 256 | 3.95 | 1.47 | 2.7x | yes |
| 512 | 31.35 | 10.36 | 3.0x | yes |

`resonator_factorize_3way(..., retry_on_failure=True)` (default) runs the
primary 1.35*std threshold schedule and, only if it fails to reach
`convergence_tol`, a deterministic second pass at 2.0*std. On 12 seeded
composites at M=256/d=1024 this raised exact-triple recovery from 11/12 to
12/12; the rescue case went from 4,056 to 6,602 counted iterations (2.86 s to
4.59 s on this VM). `retry_on_failure=False` restores single-pass behavior.
The similarity remains a reconstruction cosine, not a probability. Results:
`benchmarks/resonator_batched_retry_results.jsonl`.

## Robust (trimmed) Procrustes bridge (2026-12-29)

`ProcrustesHeterogeneousBridge.fit(..., robust=True)` iteratively drops the
`trim_fraction` (default 0.25) of anchors with the largest residual and refits,
keeping at least `min(n, d_bus)` anchors. This ports the trimmed-Procrustes
result from `benchmarks/alignment_anchor_poisoning.py` into the library.
Synthetic orthogonal ground truth, d in {64,128}, 2*d anchors, noise 0.03,
256 held-out pairs, 10 trials/cell (`benchmarks/robust_procrustes_bridge.py`):

| d | poison | plain cosine | robust cosine | inlier fraction |
|---|---|---|---|---|
| 64 | 0.0 | 0.9632 | 0.9573 | 0.75 |
| 64 | 0.2 | 0.8098 | 0.9574 | 0.75 |
| 64 | 0.3 | 0.7187 | 0.9011 | 0.75 |
| 128 | 0.0 | 0.9281 | 0.9170 | 0.75 |
| 128 | 0.2 | 0.7824 | 0.9158 | 0.75 |
| 128 | 0.3 | 0.6877 | 0.8459 | 0.75 |

Trimming costs ~0.6-1.1 cosine points on clean anchors and gains 13-18 points
at 20-30% poison in this synthetic setup. It is not a guarantee against
adversarial poison consistent with a competing map, and not a substitute for
real-model validation. Results: `benchmarks/robust_procrustes_bridge_results.jsonl`.

## Weighted Procrustes bridge (2027-01-01)

`ProcrustesHeterogeneousBridge.fit(..., sample_weight=w)` adds optional
positive finite per-anchor weights (weighted cross-covariance, weighted means
when `center=True`, weighted alignment cosine, and kept weights during
`robust=True` refits). Uniform weights reproduce the unweighted fit. On the
same synthetic orthogonal setup with oracle weights (`0.05` for corrupted
anchors, `1.0` clean), weighted held-out cosine rose from `0.8240`/`0.7257`
to `0.9587`/`0.9541` at d=64 and from `0.7848`/`0.6915` to
`0.9198`/`0.9105` at d=128 for 20%/30% poison, matching plain on clean
anchors. **Caveat:** the benchmark assumes corrupted anchors are known; no
automatic poison detector or real-model validation is provided. See
[docs/weighted_procrustes_bridge.md](docs/weighted_procrustes_bridge.md) and
`benchmarks/weighted_procrustes_bridge_results.jsonl`.

## CCA bridge library API (2027-01-01)

`CCAHeterogeneousBridge.fit(anchors_sender, anchors_receiver, d_bus=None, *,
rank=None, shrinkage=0.05, sample_weight=None, robust=False,
trim_fraction=0.25, trim_iters=4)` exposes the rank-truncated regularized
canonical-correlation map used by the CCA transfer studies. It
pads/normalizes anchors like the Procrustes bridge, ridge-regularizes both
covariances, keeps the leading canonical directions, and maps sender and
receiver through `sender_to_bus` / `receiver_to_bus` into one normalized
canonical bus. Uniform weights reproduce the unweighted fit; zero-variance
anchors and invalid rank/shrinkage/weights/trim parameters raise `ValueError`.
On a synthetic shared-latent design with receiver nuisance (`d ∈ {48,64}`,
64–256 anchors, rank 16, 10 trials/cell), CCA cosine was `0.858–0.997` versus
`0.351–0.519` for centered Procrustes. With `robust=True`, synthetic 20–30%
receiver-anchor poison gains `+23.8–26.8` cosine points over plain CCA while
clean anchors lose `2.8–3.5` points; see
[docs/robust_cca_bridge.md](docs/robust_cca_bridge.md). **Caveat:** the scenario
is synthetic; existing real-embedding CCA results are rank- and
domain-dependent. See [docs/cca_bridge.md](docs/cca_bridge.md),
`benchmarks/cca_bridge_results.jsonl` and
`benchmarks/robust_cca_bridge_results.jsonl`.

## Episodic recall scoring + vector index cache (2026-12-29)

`EpisodicMemoryStore.recall_semantic()` builds an in-memory index: a float32
matrix of every valid stored vector (4*dim bytes/episode) plus parsed metadata,
keyed by SQLite's O(1) `PRAGMA data_version` on a persistent read connection.
Any commit from this or another store instance changes `data_version`, so the
next recall rebuilds the index; `commit_episode()` also drops the instance
cache. `index_cache=False` disables the cache (same code path, no reuse). The
on-disk schema is unchanged, and the scoring query still omits the large
`ntp_uri` column (URIs fetched only for top-k). Persistent connections are
closed by `store.close()` (also called from `__del__`). MCP memory tools reuse
one store per DB path so the cache survives across tool calls.

Measured on 1,000 seeded episodes, d=1024 (`benchmarks/episodic_index_cache.py`,
same top-k ids and `external_append_visible=True`):

| mode | recall time |
|---|---|
| `index_cache=False` | ~59-83 ms |
| `index_cache=True` (warm) | ~1.2-2.6 ms |

That is a ~30-50x speedup on this Android VM; the exact timing varies between
runs. Scoring is done in float32 (fp16 values are exactly representable in
float32); this can shift a 4-decimal score by at most a rounding unit compared
with the float64 path. Malformed rows are still skipped identically. Results:
`benchmarks/episodic_index_cache_results.jsonl`.

**Role decoding inside recall (2026-12-31).** When `role_to_unbind` is given,
`recall_semantic` now uses the union of the stored branch concepts
(`role_dict` values, encoded by the same Bochner encoder) and the candidate
pool as a codebook and calls `decode_all_residual_ranked`, cancelling
cross-talk from the other manifest branches before ranking the candidates.
An unknown role falls back to plain `read_branch` cosine ranking. Measured by
`benchmarks/memory_joint_role_decode.py` on 32-branch synthetic episodes
(15 seeded trials, 10-candidate pool): plain unbind Top-1 0.80 -> **joint
recall Top-1 1.00**; at K=8/16 both were 1.00/1.00 in that seed set. When the
manifest load is high (`manifest_roles * log2(codebook) > dim/2`), recall now
automatically passes `refine_passes=8` to the joint decoder (override with an
explicit `refine_passes` argument, also accepted by `holo_memory_recall`).
In an exploratory 6-trial K=96 text-pool check, greedy role decoding scored
0.833 vs refine8 1.000; a pinned seed in `tests/test_memory_highload_refine.py`
shows greedy picking a wrong concept and auto-refine recovering it. Results:
`benchmarks/memory_joint_role_decode_results.jsonl`.

**Repeated role-recall speed and text cache (2026-12-30).**
`decode_all_residual_ranked(..., rank_roles=[...])` (and
`JointCodebookDecoder.decode_ranked`) now returns only requested roles'
candidate lists while still jointly decoding all roles; recall uses this for
the target role. `EpisodicMemoryStore(..., text_cache_size=1024)` keeps a
bounded thread-safe LRU of read-only Bochner text-feature vectors, reused by
commits, queries and role-decoding codebooks (set `0` to disable, `close()`
clears it; default ~8 MB at d=1024). On fixed-seed synthetic repeated recalls
(d=1024, 2 trials/cell, 3 warm repeats), the warm path was 1.44-4.13x faster
than the old full-ranked/no-persistent-cache path with identical results
(first recall changes little because it fills the cache). Owner-run
Android/Termux timings, not independent replication. Details:
[`memory recall cache`](docs/memory_recall_cache.md); raw rows:
`benchmarks/memory_recall_cache_results.jsonl`.

`recall_semantic(..., session_id=...)` and MCP `holo_memory_recall` accept an
optional `session_id` filter applied before top-k (returns only episodes from
that session). CLI equivalents: `holoneuralese memory-export / memory-import /
memory-recall` (see Quickstart).

**Backup/transfer (2026-12-31).** `EpisodicMemoryStore.export_jsonl(path,
episode_ids=None)` writes JSON Lines records (`session_id`, `topic`,
`ntp_uri`, `roles`, `created_at`); `import_jsonl(path)` validates each line
(decodable `ntp1://` capsule, matching dim, role map, limits), skips invalid
lines and existing `(session_id, topic, ntp_uri)` rows (idempotent re-import),
recomputes topic vectors with the store encoder, preserves `created_at`, and
invalidates the index cache. Returns `{imported, skipped_invalid,
skipped_duplicate}`. A concurrent writer/reader smoke test lives in
`tests/test_memory_concurrency.py`.

The joint-refine loop was also vectorized (batched `irfft` + one BLAS
matmul per pass instead of K per-role matvecs); same picks/accuracy in tests,
~1.2-1.3x faster refinement under identical A/B conditions on this VM.

## Global explained-energy confidence (2026-12-31)

`HolographicThoughtCapsule.explained_energy_fraction(roles, names, codebook,
chosen)` refits least-squares amplitudes of the chosen branches and returns
`clip(c^T a / ||psi||^2, 0, 1)`; `decode_all_residual_report(...)` combines
`decode_all_residual_checked` with that fraction and a `globally_consistent`
boolean (fraction >= `energy_tolerance`, default 0.99). Measured by
`benchmarks/global_energy_confidence.py` (d=1024, M=256, `refine_passes=8`,
4 trials/cell at K in 32/64/96/128 plus 4 random-noise capsules with K=32):

| group | trials | explained_energy_fraction | globally_consistent |
|---|---|---|---|
| perfect decodes (top-1 = 1.0) | 13 | min 1.000 | all true |
| imperfect decodes (K=128) | 3 | max 0.879 | all false; 0 accepted roles |
| random noise capsules | 4 | max 0.281 | all false; 0 accepted roles |

So the global fraction cleanly separated complete, partial, and noise
solutions in this seeded synthetic set, while the per-role cosine gate also
rejected every imperfect/noise role here (cosine median ~0.14-0.21 vs 1.00
for converged solutions). The 0.99 tolerance is a heuristic, not a calibrated
probability, and was not tested on real embeddings or noisy channels.
`holo_decode_all` MCP returns `explained_energy_fraction` and
`globally_consistent` and accepts an optional `energy_tolerance` (validated
in (0, 1], default 0.99). `EpisodicMemoryStore.import_jsonl` additionally
rejects records whose role map does not match the capsule manifest. Results:
`benchmarks/global_energy_confidence_results.jsonl`.

**Channel caveat (2027-02-07).** `benchmarks/channel_energy_confidence.py`
(d=1024, codebook N=128, K=48, 20 trials/cell, 4-sigma winsorize + refine8)
shows the 0.99 tolerance is a *clean-capsule exactness check*, not an
accuracy or channel-quality gate:

| channel | mean Top-1 | energy fraction range | consistent @0.99 | consistent @0.65 |
|---|---|---|---|---|
| clean | 1.000 | 1.000-1.000 | 20/20 | 20/20 |
| AWGN 0 dB | 0.908 | 0.495-0.563 | 0/20 | 0/20 |
| cosmic impulse | 1.000 | 0.913-0.990 | **0/20** | **20/20** |
| 16-sample burst | 1.000 | 0.744-0.835 | **0/20** | **20/20** |
| random noise | 0.000 | 0.321-0.377 | 0/20 | 0/20 |

Winsorization-induced residual distortion keeps even 100%-correct impulse and
burst decodes below the 0.99 energy tolerance. A lower heuristic tolerance
(0.65) accepted those 40/40 clean-accuracy decodes and rejected the AWGN and
noise capsules in this seeded set, but the threshold is uncalibrated and not a
guarantee. Results: `benchmarks/channel_energy_confidence_results.jsonl`.

## Text-derived Bochner codebook capacity (2027-01-02)

`benchmarks/text_codebook_capacity.py` checks whether the joint decoder's
advantage survives a correlated codebook produced by the shipped semantic
pipeline: 128 distinct 3-word concepts (sorted-word combinations to avoid
bag-of-words permutation duplicates) encoded with `BochnerUnitaryEncoder`
(dim=1024) + `lightweight_text_embedding`. Codebook rows have mean
off-diagonal |cosine| 0.2345 (max 0.858, p95 0.4038), unlike random unitary
codebooks. d=1024, M=128, weights 1.0, fp16 URI round-trip, 5 trials/cell,
per-capsule branch Top-1:

| K | single | greedy | refine8 |
|---|---|---|---|
| 16 | 1.000 | 1.000 | 1.000 |
| 32 | 0.988 | 1.000 | 1.000 |
| 48 | 0.867 | 1.000 | 1.000 |
| 64 | 0.784 | 1.000 | 1.000 |
| 96 | 0.585 | 0.981 | 1.000 |

The joint residual decoder removes the single-role crosstalk degradation on
this text-derived correlated codebook as well (at K=96: 0.585 -> 0.981 greedy
-> 1.000 with refine8). Caveat: these are hashed word/character features on
synthetic word triples, not real LLM hidden states; bag-of-words order
permutations collide (which motivated sorted triples). Results:
`benchmarks/text_codebook_capacity_results.jsonl`. Deterministic seed
fuzz/property tests for the wire codecs and unitary algebra are in
`tests/test_fuzz_capsule_and_algebra.py`.

## Weight-skew robustness (2027-02-03)

Single-role decoding compares a normalised extraction cosine, so heavy
branches dominate the interference regardless of the decoded branch's weight.
`benchmarks/weight_skew_robustness.py` (d=1024, M=256, unit-unitary codebook,
fp16 round-trip, 4 seeded trials/cell) tested five weight regimes:
`equal` (all 1.0), `uniform` U(0.5,1), `loguniform` 10^U(-2,0),
`one_dominant` (10.0 on role_0, 0.2 on all others), and `decay` (~1.0 down to
0.05). Per-capsule branch Top-1:

| K | mode | single | greedy | refine8 |
|---|---|---|---|---|
| 32 | uniform | 0.977 | 1.000 | 1.000 |
| 32 | loguniform | 0.430 | 0.930 | **1.000** |
| 32 | one_dominant | 0.047 | 1.000 | **1.000** |
| 32 | decay | 0.539 | 1.000 | **1.000** |
| 64 | loguniform | 0.371 | 0.758 | **1.000** |
| 64 | one_dominant | 0.023 | 1.000 | **1.000** |
| 64 | decay | 0.445 | 0.938 | **1.000** |
| 96 | equal | 0.669 | 0.992 | **1.000** |
| 96 | loguniform | 0.292 | 0.521 | **1.000** |
| 96 | one_dominant | 0.034 | 0.867 | **1.000** |
| 96 | decay | 0.367 | 0.771 | **1.000** |

refine8 recovered **1.000 in all 15 cells** (3 K x 5 modes), while greedy
degrades sharply under extreme skew (0.521 at K=96 loguniform) and single-role
collapses (0.023-0.047 under one-dominant). The global least-squares amplitude
refit is what makes refinement amplitude-aware; greedy amplitudes are estimated
in decode order and remain biased by dominant branches. This is a synthetic
unit-unitary setting (no noise, 4 trials/cell), not a real-embedding test.
Results: `benchmarks/weight_skew_robustness_results.jsonl`; regression pinned by
`tests/test_weight_skew.py`.

## Gaussian Lloyd-Max g4 wire precision (2027-02-06)

`encode_ntp_uri(..., bits="g4")` and `encode_ntp_bytes(..., bits="g4")` store
16-level Lloyd-Max Gaussian levels (scale = vector std, unsigned 4-bit
indices, `meta["q"]="g4"`, `meta["sc"]=std`) at the same 0.5 byte/coordinate
payload as uniform i4, with a distinct `q` tag so old i4 frames keep their
decoder. `decode_ntp_uri/-bytes` accept it automatically. Measured with
`benchmarks/gauss4_quantization.py` (d=1024, M=256, paired trials, capsule
vectors are approximately Gaussian):

| K (ratio) | format | mean cosine | mean MSE | greedy Top-1 | refine8 Top-1 |
|---|---|---|---|---|---|
| 112 (0.875) | f16 | 1.00000 | 0 | 0.817 | 1.000 |
| 112 (0.875) | i8 | 0.99997 | 3.8e-6 | 0.837 | 1.000 |
| 112 (0.875) | i4 | 0.98963 | 1.29e-3 | 0.741 | 1.000 |
| 112 (0.875) | g4 | **0.99517** | **5.91e-4** | **0.797** | 1.000 |
| 128 (1.0) | f16 | 1.00000 | 0 | 0.550 | 0.897 |
| 128 (1.0) | i8 | 0.99997 | 4.6e-6 | 0.547 | 0.891 |
| 128 (1.0) | i4 | 0.98955 | 1.58e-3 | 0.482 | 0.781 |
| 128 (1.0) | g4 | 0.99521 | 7.19e-4 | 0.494 | 0.807 |

g4 roughly halves i4 quantization MSE and raises greedy Top-1 at ratio 0.875
(+5.6 points) while refine8 is 1.000 in both formats there. Near the counting
boundary (K=128) i4/g4 trail f16 (0.781/0.807 vs 0.897) with large per-trial
variance (4-6 trials/cell); g4 helps on average but does not eliminate the
boundary degradation. Results: `benchmarks/gauss4_quantization_results.jsonl`;
pinned by `tests/test_capsule_quantized.py`.

### Gaussian 3-bit `g3` wire option (2026-12-30)

`encode_ntp_uri/-bytes(..., bits="g3")`, CLI `--bits g3`, and MCP
`holo_compose_capsule` support an 8-level Lloyd-Max Gaussian quantizer packed
3 indices per 24 bits (0.375 byte/coord, `meta["q"]="g3"`, `meta["sc"]=std`).
At `d=1024` the vector payload is 384 B vs 512 B for `i4`/`g4` (128 B less
raw frame; URI `ntp1://` is ~4-14% smaller than i4/g4 depending on metadata).
Paired synthetic study (`benchmarks/gauss3_quantization.py`, d=1024, M=256):
at K=112 (ratio 0.875) g3 cosine 0.9828 / MSE 2.14e-3 (i4 0.9898 / 1.29e-3,
g4 0.9952 / 6.05e-4), greedy Top-1 drops to 0.683 (i4 0.871, g4 0.897) while
refine8 is 1.000 for all formats; at K=128 refine8 is 0.704 (g4 0.744,
i4 0.626, f16 0.910) with high per-trial variance. g3 is a bandwidth-first
option requiring refinement; it is not a free precision gain. A 12-codebook
independent-seed follow-up (2 capsules/cell; paired codebook bootstraps)
confirms the tradeoff: K=112 refine8 is 1.0000 for all formats while greedy g3
trails g4 by 5.25 pp [−11.31, −0.19]; at K=128 refine8 g3 is 0.7751 vs g4
0.8604 (paired −8.53 pp [−16.24, −0.23]) and i4 0.8158 (−4.07 pp, CI includes
0), while g3 frames are still 128 B smaller than g4/i4. Full tables and
limits: [`g3 quantization`](docs/gauss3_quantization.md),
[`g3 independent codebooks`](docs/g3_independent_codebooks.md); raw rows:
`benchmarks/gauss3_quantization_results.jsonl`,
`benchmarks/g3_independent_codebooks_results.jsonl`.

## Independent-codebook precision frontier (2026-12-30)

The 12-codebook pilot is followed by a protocol-locked 50-codebook run, both
using paired f16/i4/g4 round-trips at d=1024, M=256 and K=112/128/144/160.
The 50×4 run varies both codebook seeds and capsule draws and bootstraps 50
codebook-group means. Refine8 Top-1 (f16/i4/g4) is 1.000/1.000/1.000 at K=112;
0.864/0.755/0.824 at K=128; 0.387/0.357/0.364 at K=144; and 0.271/0.255/0.264
at K=160. The pre-registered K=128 g4−i4 contrast is **+6.86 pp [95% CI
+3.09,+10.64]**, exceeding the protocol's +2 pp materiality threshold. At
K=144 the CI includes zero; at K=160 the positive gain is under 1 pp. g4
transmit cosine is about 0.995 versus i4's 0.990 at nearly identical byte
size. This is a synthetic owner-run result, not learned-embedding evidence or
external replication. Full 50×4 analysis and artifact:
[`50-codebook precision frontier`](docs/independent_codebook_precision_frontier_50x4.md),
`benchmarks/precision_frontier_50x4_results.jsonl`. The original pilot remains
documented at [`independent-codebook pilot`](docs/independent_codebook_precision_frontier.md);
the frozen decision rule is in
[`precision-frontier protocol`](docs/precision_frontier_preregistration.md).

## Learned-embedding precision probe (2026-12-30)

`benchmarks/export_minilm_stsb_test_embeddings.py` exported 2,552 × 384
sentence vectors from a pinned MiniLM ONNX checkpoint and the pinned STS-B
test split via the Android ONNX Runtime AAR/C++ runner. The benchmark used no
STS-B score labels. At its analysis-locked K=48 boundary, g4−i4 refine8 Top-1
was +1.80 pp [95% CI −2.32,+5.99], inconclusive and below the +2 pp materiality
threshold; the +6.86 pp synthetic boundary effect did not transfer to this
pool. A shared-codebook ID baseline uses 112 bytes at K=48 versus a 538-byte
g4 frame and is exact by construction. Full table, UTF-8 baseline, checksums
and limits: [`learned embedding report`](docs/learned_embedding_precision_frontier_stsb.md);
raw aggregates: `benchmarks/learned_embedding_precision_frontier_stsb_results.jsonl`.

A second, analysis-locked dataset-domain follow-up used the full AG News test
split with the same pinned MiniLM encoder. At K=48, g4−i4 refine8 Top-1 was
+4.09 pp [95% CI −0.20,+8.45], still inconclusive and below the materiality
rule. This does not settle whether g4 has a real learned-codebook benefit.
The direct-ID baseline remains 112 bytes versus 537.5 bytes for g4. Full
results, checksums and limits:
[`AG News follow-up`](docs/learned_embedding_precision_frontier_agnews.md);
raw rows: `benchmarks/learned_embedding_precision_frontier_agnews_results.jsonl`.

## Cross-model capsule transfer (2026-12-30)

A preregistered MiniLM-sender→BGE-receiver experiment fitted orthogonal
Procrustes maps on disjoint paired anchors, then tested actual NTP capsule
round-trips against the BGE codebook. At 512 anchors and K=32, alignment
improved g4 Top-1 over unaligned MiniLM by **+7.27 pp [95% CI +6.52,+8.02]**,
clearing the registered +5 pp material threshold. Yet aligned capsule Top-1
was only **9.28%**, versus **99.67%** for BGE self-space and **100%** for
individual fp16 vectors. The cross-model result fails the registered −5 pp
non-inferiority margin by a wide amount. The practical finding is that
individual vector alignment did not preserve the geometry needed for reliable
multi-role superposition.

At this load the capsule is 441.65 bytes; the exact shared-codebook ID
baseline is 80 bytes and raw text is 7,671 bytes on average. A direct fp16
vector batch uses 24,624 bytes and retrieves each aligned value correctly.
These baselines expose a rate/accuracy tradeoff, not an efficiency win for
the capsule on this known-codebook identity task.

Full bilingual protocol/results, anchor-rank table, byte/setup accounting,
and exploratory Gram-geometry diagnostic:
[`cross-model capsule transfer`](docs/cross_model_capsule_transfer_agnews.md);
preregistration:
[`protocol`](docs/cross_model_capsule_transfer_agnews_preregistration.md);
raw aggregate rows:
`benchmarks/cross_model_capsule_transfer_agnews_results.jsonl`.

## Geometry-aware cross-model capsule transfer (2026-12-31)

The registered MiniLM→E5 test on the held-out SST-2 sentence pool asked whether covariance whitening repairs cross-model superposition. At 512 anchors/K=32/g4, whitened Procrustes scored **5.03% Top-1** versus **9.13%** for centered orthogonal Procrustes; the paired difference was **−4.09 pp [95% CI −4.94,−3.25]**. This reverses the preregistered +5 pp improvement hypothesis. Whitening also reduced isolated fp16-vector identity Top-1 from 99.80% to 93.39%, despite raising mean paired cosine from 0.7799 to 0.8484.

The same direction appeared in the AG News secondary pairs: whitening was 3.19 pp below centered Procrustes for BGE and 5.16 pp below for E5. E5 self-space reached 86.83% on the primary cell, far above the cross-model conditions. Results are owner-run and conditional on fixed English text pools; this falsifies this shrinkage-whitening repair under the tested protocol, not every possible learned map.

Full bilingual analysis, pinned revisions, numerical amendment and reproduction steps: [`geometry-aware report`](docs/geometry_aware_cross_model_ood.md); frozen protocol: [`preregistration`](docs/geometry_aware_cross_model_ood_preregistration.md); code and aggregate rows: `benchmarks/geometry_aware_cross_model_ood.py` and `benchmarks/geometry_aware_cross_model_ood_results.jsonl`.

## Reverse-codebook capsule transfer (2026-12-31)

The registered MiniLM→E5 SST-2 test kept sender capsule vectors in MiniLM space and mapped only the receiver codebook backward using the transpose of the centered anchor Procrustes rotation. At 512 anchors/K=32/g4, reverse-codebook Top-1 was **7.94%**, below centered forward Procrustes at **9.13%**. The paired change was **−1.188 pp [95% CI −2.141, −0.250]**, so the reverse placement did not improve on the forward baseline. It did outperform unaligned MiniLM by **5.172 pp [4.391, 5.906]**, but remained **78.891 pp** below E5 self-space. This rejects the tested reverse-map placement as a better transfer method under this protocol, not all receiver-side or learned adaptations.

Full bilingual report, pinned inputs, wire accounting and reproduction: [`reverse-codebook report`](docs/reverse_codebook_transfer.md); frozen protocol: [`preregistration`](docs/reverse_codebook_transfer_preregistration.md); runner and aggregate-only JSONL: `benchmarks/reverse_codebook_cross_model_transfer.py` and `benchmarks/reverse_codebook_cross_model_transfer_results.jsonl`.

## Rank-truncated paired CCA transfer (2026-12-31)

The registered SST-2/E5 r=128 primary scored **6.92%** versus **9.13%** for centered-forward Procrustes, a paired **−2.203 pp [95% CI −3.141, −1.234]**. It failed the registered improvement claim and remained 79.906 pp below E5 self-space. The fixed rank sweep found r=32 at **16.41%**, **+7.281 pp [6.062, 8.547]** versus centered forward; r=32 also improved the point estimate in all 18 pool × anchor × load cells, but this unadjusted secondary sweep is not a confirmatory result. It needs a separately preregistered replication.

Full bilingual report, rank analysis, protocol amendment and reproduction: [`CCA report`](docs/canonical_cca_subspace_transfer.md) and [`preregistration`](docs/canonical_cca_subspace_transfer_preregistration.md). Runner: `benchmarks/canonical_cca_subspace_transfer.py`; aggregate JSONL: [Science Lab artifact](https://github.com/song-nguyet/holoneuralese-science/blob/main/benchmarks/canonical_cca_subspace_transfer_results.jsonl).

## Confirmatory CCA r=32 transfer on BANKING77 (2027-01-01)

On the registered MiniLM→E5 cell at 512 anchors/K=32/g4, CCA r=32 scored **80.16%**, versus **33.02%** for centered-forward Procrustes: paired gain **+47.141 pp [95% CI +45.062, +49.188]**, positive in all 50 replicates. CCA also met the registered E5 self-space non-inferiority margin: **−0.359 pp [−4.406, +3.719]**. The secondary MiniLM→BGE gain was **+48.500 pp [46.500, 50.562]**, but BGE self-space remained 14.391 pp higher. This is a new-domain, owner-run identity-retrieval result; it is not independent external replication or intent-classification evidence.

Full bilingual report and source hashes: [`BANKING77 CCA report`](docs/canonical_cca_r32_banking77_replication.md); frozen protocol: [`preregistration`](docs/canonical_cca_r32_banking77_replication_preregistration.md); runner and aggregate artifact are in the [Science Lab](https://github.com/song-nguyet/holoneuralese-science/tree/main/benchmarks).

## Banking77-trained CCA domain portability (protocol locked 2027-01-01)

The experiment fitted rank-32 CCA and centered-forward Procrustes using only 512 paired Banking77 anchors per replicate, froze both maps, and evaluated candidate codebooks on Banking77, SST-2 and AG News. At the primary SST-2/E5/K=32/g4 endpoint, CCA scored **3.938%** versus **2.016%** for centered-forward, a paired **+1.922 pp [95% CI +1.172, +2.688]** across 50 replicates. The gain is directionally positive but below the registered +5 pp materiality threshold; CCA was **83.938 pp below E5 self-space**, failing the secondary −5 pp non-inferiority criterion. In-domain Banking77/E5 gain was **+47.141 pp**, showing the large effect did not transfer at the same scale. SST-2 had appeared in earlier studies, and this remains owner-run identity-retrieval evidence. See the [bilingual result report](docs/cca_banking77_domain_portability.md), [frozen protocol](docs/cca_banking77_domain_portability_preregistration.md), and the [raw aggregate artifact](https://github.com/song-nguyet/holoneuralese-science/blob/main/benchmarks/cca_banking77_train_domain_portability_results.jsonl).

## Balanced multi-domain CCA leave-one-domain-out test (protocol locked 2027-01-02)

This leave-one-domain-out study held one of Banking77, SST-2 or AG News entirely out of map fitting. It compared rank-32 CCA fitted on 256 paired anchors from each of the two other domains with separate 512-anchor fits from either source. On the primary SST-2/E5/K=32 endpoint, balanced CCA scored **7.078%** and exceeded the mean of the two single-source CCA fits by **+1.352 pp [95% CI +0.641, +2.102]**, positive but below the registered +5 pp materiality threshold. It scored 0.438 pp below AG-News-only CCA, with a CI crossing zero, and remained **78.734 pp below E5 self-space**. Balanced CCA beat balanced Procrustes by **+3.734 pp [2.891, 4.547]**. Gains were larger at K=16 and smaller at K=48. See the [bilingual result report](docs/cca_balanced_multidomain_lodo.md), [locked protocol](docs/cca_balanced_multidomain_lodo_preregistration.md), and aggregate rows in the [Science Lab](https://github.com/song-nguyet/holoneuralese-science/blob/main/benchmarks/cca_balanced_multidomain_lodo_results.jsonl).

## Real-embedding CCA anchor-corruption test (protocol locked 2027-01-02)

This preregistered stress test fit CCA r=32 and centered Procrustes at five Banking77 anchor-corruption levels: 0, 26, 51, 102 or 205 mismatched E5 partners among 512 anchors. It evaluated fixed candidate pools from Banking77, SST-2 and AG News. At the primary 20%-corruption Banking77/E5/K=32/g4 endpoint, CCA scored **38.734%** versus **25.125%** for centered-forward, paired gain **+13.609 pp [95% CI +11.312, +15.922]**, positive in 48/50 replicates and above the +5 pp materiality rule. CCA fell **42.516 pp** versus its clean-anchor score and remained **44.094 pp below E5 self-space**. At 40% corruption, CCA's +1.094 pp advantage had a CI including zero. This supports a relative advantage through 20% under this controlled derangement, with substantial absolute degradation. See the [bilingual report](docs/cca_real_anchor_corruption.md), [locked protocol](docs/cca_real_anchor_corruption_preregistration.md), and the [aggregate Science Lab artifact](https://github.com/song-nguyet/holoneuralese-science/blob/main/benchmarks/cca_real_anchor_corruption_results.jsonl).

## CCA covariance-shrinkage sensitivity (protocol locked 2027-01-02)

This sensitivity study fit rank-32 CCA on the same 512 Banking77 anchors at five frozen covariance-shrinkage coefficients (`rho = 0.001, 0.01, 0.05, 0.25, 1.0`) and applied each map to shared candidates from Banking77, SST-2 and AG News. The primary ±5 pp equivalence rule failed: at Banking77/E5/K=32, rho=.001 scored **55.719%** versus **80.938%** at rho=.05 (−25.219 pp [95% CI −27.641, −22.766]); rho=1.0 changed the point estimate by **+4.031 pp** [1.828, 6.219], with its CI extending past +5 pp. The full five-rho range was **31.016 pp** on Banking77. All five settings still beat centered Procrustes on that pool at K=32. See the [bilingual result report](docs/cca_shrinkage_sensitivity.md), [locked protocol](docs/cca_shrinkage_sensitivity_preregistration.md), and [Science Lab JSONL](https://github.com/song-nguyet/holoneuralese-science/blob/main/benchmarks/cca_shrinkage_sensitivity_results.jsonl).

## CCA paired-anchor budget (protocol locked 2027-01-02)

The next preregistered sample-complexity study fits rank-32 CCA with 64, 128, 256, 512 and 1,024 nested Banking77 anchor pairs. Candidate IDs are fixed across anchor counts and evaluated on Banking77, SST-2 and AG News. The primary endpoint is CCA minus centered-forward Procrustes at Banking77/E5/K=32 with 256 anchors; the material-gain threshold is +5 pp. See the [bilingual protocol](docs/cca_anchor_budget_preregistration.md); outcomes are not yet computed.

## Space-link receiver: MAD winsorization + joint residual decode (2026-12-30)

`decode_capsule_robust(capsule, names, codebook, roles=None, sigma_limit=4.0)`
applies existing MAD winsorization to `psi` and then `decode_all_residual`.
`holo_decode_all` MCP accepts `winsorize_sigma` for the same pipeline.
`benchmarks/space_joint_receiver.py` repeats the synthetic channel models at
d=1024, codebook N=128, 50 independent seeded trials/cell (branch Top-1 mean;
bootstrap 95% CIs and timings in the JSONL):

| K | scenario | single raw | winsor4 + single | winsor4 + joint greedy | winsor4 + joint refine8 |
|---|---|---|---|---|---|
| 48 | clean | 0.970 | 0.970 | 1.000 | 1.000 |
| 48 | AWGN 0 dB | 0.728 | 0.728 | 0.845 | **0.889** [0.868, 0.909] |
| 48 | AWGN -10 dB | **0.142** | 0.142 | 0.079 | 0.076 |
| 48 | cosmic impulse | 0.543 | 0.967 | **1.000** | 1.000 |
| 48 | 16-sample burst | 0.490 | 0.916 | **1.000** | 1.000 |
| 48 | 20% block fade | 0.932 | 0.934 | **1.000** | 1.000 |
| 16 | AWGN 0 dB | 0.998 | 0.998 | 1.000 | 1.000 |
| 16 | cosmic impulse | 0.958 | 1.000 | 1.000 | 1.000 |
| 16 | 16-sample burst | 0.971 | 0.999 | 1.000 | 1.000 |
| 16 | AWGN -10 dB | **0.420** | 0.420 | 0.320 | 0.316 |

Reading honestly: winsorized joint decoding reaches 1.000 in 50/50 trials for
the sparse impulse and 16-sample burst at both loads, and improves clean,
fade, and AWGN-0 dB cells (+11.6 points over single-role at K=48 AWGN 0 dB;
refinement adds another +4.3 points there and costs ~2x). Winsorization does
nothing for AWGN and the joint decoder is **worse** than single-role decoding
under extreme diffuse noise (-10 dB: 0.079 vs 0.142 at K=48; 0.320 vs 0.420
at K=16), because greedy cancellation compounds errors when the matched-filter
SNR is far below 1. Un-denoised joint decode also degrades under bursts
(0.392 at K=48) — the denoiser is essential for outliers. Both are synthetic
controlled channels, not RF/spacecraft data. Results:
`benchmarks/space_joint_receiver_results.jsonl`.

**Energy-gated low-SNR fallback (2026-12-30).**
`decode_capsule_robust(..., energy_fallback_margin=m)` optionally compares the
joint decode's `explained_energy_fraction` with
`min(1, K*log2(max(2,M))/dim + m)` and falls back to independent single-role
decoding on the same winsorized vector when below; default `None` preserves
the old behavior. In a calibration/validation synthetic study
(`d=1024`, M=128/256, K=16/48, AWGN -10..+4 dB plus clean/impulse/burst/fade,
15 trials/cell; calibration selected m=0.15), held-out validation AWGN mean
Top-1 rose from **0.6150** (joint refine8) / **0.6283** (single) to **0.6481**
and overall from 0.7550/0.7515 to **0.7760**, while non-AWGN controls stayed
1.0000 with 0 fallback. Margins 0.10-0.12 were marginally better on held-out
validation and avoided false fallback at M=256/K=48 AWGN 0 dB; the gate only
restores the single-role baseline at low SNR and is not FEC or a universal
receiver guarantee. Full tables/limits:
[`adaptive energy receiver`](docs/adaptive_energy_receiver.md); raw rows:
`benchmarks/adaptive_energy_receiver_results.jsonl`. The same optional gate is
available through CLI `decode-all --energy-fallback-margin M` and MCP
`holo_decode_all` `energy_fallback_margin` (0-1), with
`used_single_role_fallback` in responses; default `None` preserves old
behavior.

### Flagship: g3 repetition-diversity receiver (2026-12-31)

`combine_diverse_capsules(capsules, method="mean"|"median",
winsorize_each_sigma=...)` and `decode_capsule_diverse(...)` form a
repetition-diversity receiver: send a g3 capsule over r independent channel
uses, winsorize each copy, combine coordinate-wise, then joint-decode with
refine8. Because 3-bit g3 is far smaller than f16, two g3 frames can use fewer
wire bytes than one f16 frame **and** be much more robust. Measured
(`benchmarks/g3_diversity_receiver.py`, d=1024, M=128, 20 trials/cell):
at K=48, g3×2 mean uses 2430 B vs f16 2855 B (0.85×, 6 vs 16 bits/coord) and
raises Top-1 from f16 0.9135→**0.9990** (AWGN 0 dB), 0.2260→**0.4115**
(AWGN -6 dB), 0.0604→**0.1406** (AWGN -10 dB), and 0.6594→**0.9823**
(64-sample burst); paired 95% CIs exclude zero. At K=16, g3×2 uses 1406 B vs
f16 2343 B (0.60×) and raises AWGN -10 dB from 0.3375→**0.7094**; g3×3
median uses 2109 B (0.90×) and reaches 0.7375. Clean/impulse/16-burst/fade
cells saturate at 1.0. Tradeoff: r=2/3 costs 2/3 channel uses (latency/slots),
assumes independent channel draws per copy, and g3×3 at K=48 is 3645 B
(1.28× f16). A stress-test envelope (`benchmarks/g3_diversity_envelope.py`,
15 trials/cell) shows x3 median still reaches 0.8361/0.6611 Top-1 at 128/256-
sample bursts while f16 collapses to 0.2056/0.0486; it also exposes the
failure modes: at copy-noise correlation rho=0.9/1.0 x2 mean drops to
0.8458/0.8639 versus f16 0.8958/0.8889 (−5.0/−2.5 pp), and identical coherent
bursts reduce x2/x3 exactly to g3×1 (0.7056). Owner-run synthetic studies, not
RF data, FEC comparison or independent replication. Losslessly zlib-compressed
frames shrink wire cost further without shared-header assumptions
(`encode_diversity_frames` / `decode_diversity_frames`): g3×2 is 0.53–0.68× one
f16-zlib frame and g3×3 is 0.79×/0.89×/1.02× at K=16/48/112 (K=48 values:
x2 1274 B, x3 1911 B vs f16-zlib 2151 B). Full tables/CIs and limits:
[`g3 diversity receiver`](docs/g3_diversity_receiver.md),
[`g3 diversity envelope`](docs/g3_diversity_envelope.md),
[`g3 diversity wire`](docs/g3_diversity_wire.md); raw rows:
`benchmarks/g3_diversity_receiver_results.jsonl`,
`benchmarks/g3_diversity_envelope_results.jsonl`,
`benchmarks/g3_diversity_wire_results.jsonl`. MCP `holo_decode_all` exposes
the receiver path via `ntp_uris` + `diversity_method` (mutually exclusive with
single `ntp_uri`) and `winsorize_each_sigma`. Alternating-polarity frames
(`encode_diversity_frames(..., alternate_polarity=True)`, metadata `"pol": -1`
applied back at decode) cancel common-mode correlated noise: at K=48, SNR 0 dB
with copy-noise rho=0.9/1.0, g3×2 mean improves from 0.8778/0.8472 to
**1.0000/1.0000** (15 trials/cell), and at SNR -6 dB rho=0.9/1.0 from
0.1972/0.2264 to **1.0000/1.0000**; coherent identical bursts improve
0.8375→1.0000. Cost is ~6.5–8.7 B per compressed g3 frame; anti-correlated
noise degrades (negative control 1.0000→0.8833), so it is channel-matched.
Details/limits: [`polarity diversity`](docs/polarity_diversity.md); raw rows:
`benchmarks/polarity_diversity_results.jsonl`. CLI `diversity-frames`
(+ repeated `--uri` in `decode-all`) and MCP `holo_diversity_frames` expose
the alternating-polarity URI path (frames carry `pol` metadata and decode
aligned; pass returned `ntp_uris` to `holo_decode_all`). For mixed-polarity
copies use `diversity_method="polarity_mean"` (balanced weights from `pol`;
CLI/MCP reject `auto` on mixed polarities because gap-based median/auto can
pick the corrupted majority at common-mode coordinates): x3 `[+,-,+]` reaches
1.0000 vs auto 0.8750 at 0 dB/rho=1.0 and 0.2354 at -6 dB/rho=1.0 (+76.46 pp).
A hybrid
`diversity_method="auto"` combiner (`auto_gap_factor=8`) selects median only
at coordinates with an outlier inter-copy gap else mean: across 8 synthetic
cells (15 trials/cell) it matched the better fixed mean/median on 7 cells
(one -0.28 pp L=64 burst difference), preserving mean's +9.0/+14.9 pp at
AWGN -10/-6 dB and median's +20.4/+25.6 pp at L=256/128 bursts; coherent
overlap remains unrecoverable (0.8542). Details:
[`auto diversity combiner`](docs/auto_diversity_combiner.md); raw rows:
`benchmarks/auto_diversity_combiner_results.jsonl`.

**Reed-Solomon packet-erasure FEC (2027-01-01).** `encode_fec_shards`,
`FecShardSet.decode`, `encode_ntp_fec_shards`, and `decode_ntp_fec_shards`
protect NTP1 frame bytes against whole-packet erasures over GF(256) (`k` data
+ `m` parity shards, any `k` recover). On compressed g3 frames (K=48, 637 B,
independent erasures `p`): at p=0.30, `rs_8_8` (1280 B, 16 slots) succeeds
0.9743 and `rs_16_16` (same 1280 B, 32 slots) 0.9948 vs repetition×2 (1274 B)
0.9100 and repetition×3 (1911 B) 0.9730; all configs recovered exact NTP
capsules for 20/20 random erasure patterns. Self-describing `NTF1` packet
framing adds 19 B/shard (packet CRC + original-data CRC): at K=48 framed
rs_8_8 is 1584 B (0.83× rep3) and rs_16_16 1888 B (0.99× rep3), with
per-packet CRC/index/metadata validation, reconstructed-data CRC check
against cross-message mixing, and 20/20 erasure-pattern roundtrips plus 20/20
mixed erasure+corrupted-packet patterns with `ignore_corrupt=True` (CRC-failed
packets skipped within the same loss budget). Also exposed via CLI
(`fec-split`/`fec-join`, `--ignore-corrupt`) and MCP (`holo_fec_split` /
`holo_fec_join`, base64 packets); frame<->URI conversion preserves exact
quantization bytes (`normalize_ntp_bytes`, `ntp_bytes_to_uri`). GF(256)
matmul inner-dimension broadcasting speeds dense matmul 2.0–5.8× at
16/32/64-square shapes (8×4 encode-shape 0.87×, decode-shape 1.19×), and an
all-data-shards systematic fast path decodes in 0.031–0.190 ms (8–23× faster
than mixed recovery on the same payload); mixed decode 0.72–3.63 ms per
4–8 KB on one host (`benchmarks/fec_speed.py` ->
`fec_speed_results.jsonl`, [`FEC speed`](docs/fec_speed.md)). Grouped
`NTG1` packets (`FecShardSet.packetize_grouped(G)`, 20 B per packet carrying
G contiguous shards) cut K=48 framed bytes to 1360/1440 B for
`rs_8_8`/`rs_16_16` at G=4 (0.71–0.75× rep3, 14–24% below `NTF1`) with
packet-level loss tolerance `floor(m/G)`; 20/20 random full-tolerance packet
erasure patterns recovered per cell (12 cells). Coarser grouping reduces
packets and success probability under the same per-packet loss probability
(p=.20: rs_8_8 G=4 0.9728 vs 0.9985 for 16 single packets). Grouped
packets are exposed via CLI `fec-split --shards-per-packet G` (writes
`group_XXX.ntg1`) and MCP `holo_fec_split` (`shards_per_packet`); `fec-join`
/ `holo_fec_join` auto-detect `NTG1` and `--ignore-corrupt`/`ignore_corrupt`
skips CRC-failed groups. Details:
[`grouped FEC packets`](docs/ntp_fec_grouped.md), raw rows:
`benchmarks/ntp_fec_grouped_results.jsonl`. A burst-loss follow-up
(`benchmarks/ntp_fec_burst_loss.py` -> `ntp_fec_burst_loss_results.jsonl`,
exact Gilbert-Elliott two-state packet loss via
`burst_loss_success_probability`) shows independent binomial probabilities
overstate bursty-link reliability and grouping trades resilience for bytes:
K=48 `rs_16_16` p=.1/L=4 G=1 0.9889 (1888 B) vs G=8 0.9286 (1360 B);
p=.2/L=8 G=1 0.8957 vs G=8 0.8264. Also adds public
`erasure_recovery_probability(k, m, p)` and
`burst_loss_success_probability(packets, tolerance, p, L)` helpers
([`burst-loss FEC`](docs/ntp_fec_burst_loss.md)). Payload
bytes below exclude headers; independent erasure model only; owner-run
synthetic, not independent replication. Details:
[`NTP erasure FEC`](docs/ntp_erasure_fec.md); raw rows:
`benchmarks/ntp_erasure_fec_results.jsonl`,
`benchmarks/ntp_fec_packets_results.jsonl`,
`benchmarks/fec_speed_results.jsonl`,
`benchmarks/ntp_fec_grouped_results.jsonl`,
`benchmarks/ntp_fec_burst_loss_results.jsonl`.

**Authenticated FEC pipeline (2027-01-01).** `encode_secure_fec_shards` /
`decode_secure_fec_shards` and `encode_secure_ntp_fec_packets` /
`decode_secure_ntp_fec_packets` seal the compressed NTP1 frame with
`AEADTransport` AES-256-GCM before RS sharding, then verify/decrypt the
reconstructed envelope **before** NTP decode. Wrong key/context and forged
valid-FEC tampered ciphertexts raise `authentication failed`. Wire cost:
AEAD envelope expands the g3 frame ~1.43–1.45× (K=48 637 B → 911 B envelope);
secure individual packets are 1.29–1.36× plain FEC, grouped at G=4 remain
0.75–0.81× rep3 for `rs_8_4`/`rs_16_8` (`rs_8_8` ~1.0×). All 20/20
individual and grouped erasure patterns recovered exact capsule/metadata and
forged encryption was rejected per cell (`benchmarks/secure_fec_pipeline.py`
-> `secure_fec_pipeline_results.jsonl`,
[`secure FEC pipeline`](docs/secure_fec_pipeline.md)). Sequenced
replay-protected wrappers (`encode/decode_secure_*_sequenced` with
`ReplayWindow`) authenticate sequence numbers, reject replays/old sequences,
and failed auth does not consume window state; sequenced envelope adds 3 B at
one-digit sequences (787→790 B K=16, 911→914 B K=48). Requires the optional
`[aead]` extra; nonces must be unique per key and replay-window state is
process-local (not durable); owner-run synthetic, not independent replication.
CLI `secure-fec-split` / `secure-fec-join` expose key-file (32 B) splitting,
grouped packets, associated data, and sequenced replay-protected joining with
`--replay-db` (SQLite `SqliteReplayWindow`); unlike MCP, no key material is
passed as JSON arguments. Undecodable NTP payloads do not consume sequenced
replay state. Optional binary AEAD envelopes (`seal_bytes_binary`,
`seal_sequenced_binary`, `--binary-envelope`) cut envelope bytes to 73.3–73.6%
of URI envelopes (K=48 911→670 B) and secure packets 19–23% smaller with
domain-separated AAD and auto-detected decode; 20/20 erasure/tamper tests pass
([`binary AEAD envelope`](docs/binary_aead_envelope.md)).

## Binary NTP1 wire API (2026-12-30)

`encode_ntp_bytes(capsule, bits=4|8, compress=False|True)` returns the raw
NTP1 frame (magic `NTP1`, metadata JSON, quantized/float vector, CRC32) with
no Base64URL envelope; `decode_ntp_bytes(data)` accepts raw frames and
zlib-compressed frames (auto-detected; a zlib stream cannot start with `NTP1`)
and verifies CRC/structure. `encode_ntp_uri`/`decode_ntp_uri` now share the
same `_encode_frame`/`_decode_frame` code path. Measured with
`benchmarks/capsule_binary_wire.py` (d=1024, M=256, roles named role0..roleK-1,
concept labels included in the JSON baseline):

| K | JSON branches (bytes) | URI f16 (chars) | URI i4 (chars) | binary f16 (B) | binary i8 (B) | binary i4 (B) | binary i4 zlib (B) |
|---|---|---|---|---|---|---|---|
| 16 | 606 | 2742 | 783 | 2227 | 1228 | 716 | **582** |
| 32 | 1225 | 2789 | 778 | 2371 | 1373 | 859 | **578** |
| 64 | 2459 | 2903 | 907 | 2659 | 1660 | 1147 | **675** |

Reading honestly: i4 binary is 2.3-3.1x smaller than f16 binary across these
K (2227 -> 716 B at K=16, 2659 -> 1147 B at K=64), and zlib-i4 is
below the JSON baseline for all three K in this setup (e.g. 578 vs 1225 B at
K=32), while the uncompressed i4 frame is smaller than JSON only from K=32
here (716 > 606 at K=16 because the frame still carries role metadata). The
frame header and role metadata add 204/347/635 B beyond the 512 B d=1024 i4
payload at K=16/32/64 respectively (the role list grows with K); the older
"512 bytes vs ~780 bytes JSON" figure did not include role metadata.
CRC32 is accidental-corruption detection, not authentication. Results:
`benchmarks/capsule_binary_wire_results.jsonl`.

`reconstruct_from_decoded()` now forwards `refine_passes` / `restarts` to the
joint decoder, so high-load reconstruction can use the same refinement measured
in the capacity frontier section. On the pinned seeded unit case at
d=1024/K=128/M=256 reconstruction Top-1 is 0.477 with legacy single-role,
0.570 with greedy joint, and 1.000 with `joint=True, refine_passes=8`.

## Counting-bound study for the refined decoder (2026-12-31)

`docs/decoder_counting_bound.md` asks where the refined joint decoder breaks
relative to the counting heuristic `K * log2(M) <= d` (M^K codebook assignments
vs d coordinates). `counting_capacity_bound(dim, codebook_size)` returns
`floor(dim / log2(M))` as an explicitly heuristic guide. Protocol:
synthetic unit-unitary codebooks, weights U(0.5,1), fp16/i8/i4 round-trip,
per-capsule branch Top-1; full tables, CIs, per-trial values and limitations
in the doc and `benchmarks/decoder_counting_bound_results.jsonl`
(script `benchmarks/decoder_counting_bound.py`).

Key observations (2-5 trials/cell, bootstrap 95% CIs coarse):

- Below the bound (ratio ≤ 0.875): refine8 reached mean Top-1 **1.000** in all
  six cells below the bound here (M=256 K=64/96/112 and M=512 K=57/85/99),
  while single-role fell to ~0.60–0.63 and greedy to ~0.86–0.93 near ratio
  0.875.
- At the boundary (ratio ≈ 1.0): greedy/single fall to ~0.45–0.61; refine8
  lifts means to ~0.70–1.00 with large variance (d=512 K=64: 0.697
  [0.488,0.906], +4 restarts 0.888 [0.663,1.000]; d=2048 K=256: refine8 0.875
  [0.625,1.000], +4 restarts 0.893 [0.679,1.000]; d=4096 K=448: refine8 1.000
  in 2 trials).
- Beyond the bound (ratio 1.125): greedy 0.330/0.422, refine8 0.359/0.591 — a
  clear collapse.
- Precision cell at ratio 0.875 (d=1024, M=256, K=112): f16 / i8 / i4 capsules
  all give refine8 **1.000** (greedy 0.854 / 0.771 / 0.765), so wire
  compression is not the limiting factor there.

Caveats: the counting bound is not a theorem here because weights are
continuous positive amplitudes (extra side information); results are synthetic
and near-boundary cells are high variance; refinement costs ~1.3-4.1x greedy
wall-clock here and restarts add ~3.6-5.8x on top (per-decoder ms_per_trial in
the JSONL; device-dependent). The earlier K≈d/21 rule was measured with
single-role decoding and is decoder-specific. A follow-up with larger
codebooks (M=1024/4096, d=1024/2048, 4 trials/cell) confirmed refine8 = 1.000
at ratio ~0.875 in all three cells and 1.000 at the ratio ~1.0 boundary in
two of three cells (one cell 0.824) — see the doc and
`benchmarks/counting_bound_codebook_scaling_results.jsonl`.
