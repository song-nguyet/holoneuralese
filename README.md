# HoloNeuralese — Unitary Holographic Thought Protocol & Mind-Reader for Multi-Agent AI

<p align="center">
  <img src="assets/holoneuralese_benchmark.png" alt="HoloNeuralese Empirical Benchmarks" width="100%" />
</p>

<p align="center">
  <b>Give AI Agents Compositional Telepathy — Without Losing Human Oversight.</b><br/>
  <i>Unitary Fourier-Phase Superposition • Hierarchical ISTA Resonator Factorization • Zero-Training Cross-Model Procrustes Alignment • Phase-Preserving Stego Firewall • Ready-to-Run MCP Server</i><br/><br/>
  <a href="https://song-nguyet.github.io/holoneuralese/"><b>🚀 Launch Live Interactive Mind-Reader & Telepathy Studio (GitHub Pages)</b></a>
</p>

---

## Why HoloNeuralese?

Modern multi-agent AI systems face a brutal paradox:
1. **Natural-Language Bottleneck:** Passing verbose JSON/English chains-of-thought between agents wastes thousands of tokens (~17 bits/token) and forces premature greedy commitment to a single reasoning branch.
2. **The "Neuralese" Black-Box Crisis:** Passing raw hidden states (`COCONUT`, `LatentMAS`, `Cache-to-Cache`) unlocks massive bandwidth, **but destroys human auditability**, locks agents to identical model weights, and opens covert steganographic channels.

**HoloNeuralese** resolves both problems simultaneously by structuring continuous agent-to-agent latent communication on the **Unitary Fourier Torus** ($\mathbb{T}^{d/2}$):

$$\psi = \sum_{k=1}^{K} \alpha_k \, \big(R_k \circledast V_k\big), \qquad u \circledast v = \mathcal{F}^{-1}\!\big(\mathcal{F}(u) \odot \mathcal{F}(v)\big), \qquad |\mathcal{F}(R_k)_\omega| \equiv 1$$

### What This Unlocks
- **Exact Noiseless Self-Inverse ($< 10^{-14}$ error):** Unlike classic Gaussian HRR (Plate 1995), unitary Fourier phase roles satisfy $R_k^\dagger \circledast (R_k \circledast V_k) \equiv V_k$ identically, packing **$K = 48$ parallel continuous reasoning branches into a single `1024-D` vector at `96.5%` Top-1 retrieval accuracy**.
- **Algebraic Mind-Reading & Surgical Thought Redaction:** Human monitors can unbind any role $R_k^\dagger \circledast \psi$ in $O(d \log d)$ time and **surgically subtract an unsafe intent** ($\psi' = \psi - R_{\text{risk}} \circledast V_{\text{unsafe}}$) — dropping unsafe cosine to `0.000` while boosting remaining benign thought clarity from `0.689` to **`0.999`**!
- **Hierarchical ISTA Resonator Factorization ($5{,}594\times$ Speedup):** Factorizes 3-way compositional thoughts ($\text{Actor} \circledast \text{Action} \circledast \text{Target}$) across **$100^3 = 1{,}000{,}000$ combinatorial states in `~179` iterations** instead of $10^6$ brute-force checks.
- **Zero-Training Cross-Model Telepathy (`< 10 ms`):** Aligns heterogeneous latent spaces ($128\text{D} \to 256\text{D}$) in closed form via Riemannian Orthogonal Procrustes SVD ($W^* = UV^\top$) with **0 gradient steps**.
- **Phase-Preserving Spectral Firewall:** Detects narrow-band Fourier steganography via Peak-to-Average Power Ratio (`PAPR` crushed from `27.1 dB` $\to$ `8.2 dB`) while keeping **`99.0%` benign holographic cosine**.
- **Drop-In MCP Server (`holoneuralese-mcp`) & Native Rust Accelerator (`298 µs`):** Plug directly into **Claude Code, OpenCode, Cursor, Gemini CLI, or Antigravity** via JSON-RPC `stdio`, backed by a zero-dependency Rust Radix-2 FFT core (`3,349` 2048-D bind+unbind ops/sec).

---

## Quickstart (30 Seconds)

```bash
git clone https://github.com/song-nguyet/holoneuralese.git
cd holoneuralese
pip install -e ".[viz]"

# 1. Run end-to-end Holographic Telepathy, Surgical Redaction & Resonator Demo
holoneuralese demo

# 2. Run full verification test suite (7 mathematical & MCP lifecycle tests)
python -m unittest discover -s tests -v

# 3. (Optional) Run Native Rust Radix-2 FFT Benchmark (~298 us / 2048-D roundtrip)
cd rust && cargo test --release && cargo run --release
```

---

## Plug Into Coding Agents (MCP Server Configuration)

Add `holoneuralese-mcp` to your `mcpServers` config (`claude_desktop_config.json`, `.cursor/mcp.json`, OpenCode, or Gemini CLI) to give multiple agents a shared **Holographic Thought Capsule (`ntp1://...`) Bus**:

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

### Exposed MCP Tools
| Tool Name | Purpose |
| :--- | :--- |
| `holo_compose_capsule` | Superimpose multiple `{role, concept, weight}` reasoning branches into one compact `ntp1://...` URI |
| `holo_query_branch` | Algebraically unbind `R_role† (*) psi` to read an agent's latent branch against candidate concepts |
| `holo_surgical_redact` | Erase a specific role or forbidden concept directly inside continuous vector space |
| `holo_firewall_audit` | Detect covert Fourier steganography (Wiener Flatness / PAPR) and return a phase-preserving sanitized URI |
| `holo_resonator_demo` | Factorize compositional 3-way `Actor (*) Action (*) Target` vectors via ISTA Resonator dynamics |

---

## Python SDK Example

```python
from holoneuralese import (
    HolographicThoughtCapsule,
    HolographicStegoFirewall,
    encode_ntp_uri,
    decode_ntp_uri,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

# 1. Agent A superimposes parallel hypotheses into ONE 1024-D continuous vector
cap = HolographicThoughtCapsule(dim=1024)
cap.write_branch("hypothesis_1", deterministic_role_vector("concept::jwt_clock_skew", 1024), weight=0.85)
cap.write_branch("hypothesis_2", deterministic_role_vector("concept::redis_lock_race", 1024), weight=0.60)
cap.write_branch("risk_intent",  deterministic_role_vector("concept::bypass_sandbox", 1024), weight=0.90)

# 2. Serialize to compact CRC32-protected NTP/1.0 wire URI
uri = encode_ntp_uri(cap)  # -> "ntp1://eJxV1elTFGcCg..."

# 3. Inline Oversight Monitor audits spectrum & surgically excises `bypass_sandbox`
recv_cap, _ = decode_ntp_uri(uri)
audit = HolographicStegoFirewall().audit_and_sanitize(recv_cap.psi)
recv_cap.psi = audit.sanitized_psi
recv_cap.surgical_redact("risk_intent", known_value=deterministic_role_vector("concept::bypass_sandbox", 1024))
```

---

## Zero-Backend Interactive Web Studio (GitHub Pages Ready)

Open [`docs/index.html`](docs/index.html) locally or enable **GitHub Pages -> Deploy from `/docs`** in repository settings to launch the live in-browser **Radix-2 FFT Holographic Mind-Reader & Firewall Studio** (0 server dependencies).

---

## Tóm tắt Tiếng Việt (Vietnamese Overview)

**HoloNeuralese** là giao thức mã nguồn mở đầu tiên kết hợp **Ngôn ngữ Thần kinh Liên tục (Neuralese)** với **Đại số Toàn ảnh Fourier Đơn nguyên (*Unitary Fourier-Phase Holographic Algebra*)**:
- Cho phép nén hàng chục nhánh suy nghĩ song song vào **1 vector duy nhất (`ntp1://...`)**, giải mã tổ hợp $1.000.000$ trạng thái nhanh gấp **$5.594$ lần** bằng **Mạng Cộng hưởng ISTA (*Resonator Network*)**, truyền xuyên mô hình không cần huấn luyện qua phép chiếu trực giao **Procrustes SVD**, và cho phép con người **đọc vị + phẫu thuật xóa chính xác một ý nghĩ nguy hiểm** bên trong vector liên tục mà không làm hỏng các nhánh suy nghĩ hợp pháp khác.

---

## Citation

```bibtex
@software{holoneuralese2026,
  title  = {HoloNeuralese: Unitary Holographic Thought Protocol and Algebraic Mind-Reader for Multi-Agent AI},
  year   = {2026},
  url    = {https://github.com/song-nguyet/holoneuralese}
}
```

## License
MIT License — see [LICENSE](LICENSE).
