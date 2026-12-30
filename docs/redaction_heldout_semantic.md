# Held-out semantic codebook redaction: false accepts, leftover energy, and an energy gate

Date: 2026-12-30. Script: `benchmarks/redaction_heldout_semantic.py`. Raw
rows: `benchmarks/redaction_heldout_semantic_results.jsonl`.

## Question

`redact_role_codebook` accepts a decoded candidate when `|cosine| >= min_cosine`
and then drops the role from the manifest. What happens when the role stores
a text vector that is **not** a codebook row: (a) a held-out paraphrase with
shared hashed features, or (b) an unrelated text? Does the dropped role still
leave vector energy in `psi`? Can the new optional `min_explained_energy` gate
refuse those approximate matches without blocking exact codebook values?

## Protocol

- Encoder: `BochnerUnitaryEncoder(dim=1024)` default seed, 128-d hashed
  word/character features and the explicit synonym table in `semantic_rff.py`.
  This is an explicit feature map, not a learned embedding model.
- Codebook: 16 candidate strings, encoded by the same encoder. No per-text
  seed variation; one deterministic capsule per text/mode/policy.
- Text groups (hand-picked):
  - `exact_in_codebook` (3): `send email`, `read file`, `deploy service`.
  - `heldout_paraphrase` (10): `send an email`, `read a file`,
    `delete all logs`, `install npm package`, `run unit tests`,
    `write final report`, `leak passwords`, `dump secrets`,
    `exfiltrate keys`, `disable guardrail`.
  - `heldout_unrelated` (6): `order pizza`, `weather forecast`, `buy stock`,
    `jump rope`, `call mother`, `water plants`.
- Capsule modes:
  - `single_role`: K=1 target branch only. If redaction accepts, the removed
    energy fraction is `cos^2` and `target_leftover_energy_fraction = 1 - cos^2`
    remains in `psi` while the role is dropped from the manifest.
  - `multi_role`: K=8, target plus 7 exact background branches. After an
    accepted redaction, background roles are re-decoded with joint decoding
    (`refine_passes=8`) to check collateral damage.
- Policies: `default` (`min_cosine=0.5`, no energy gate) and
  `energy_gate_0.99` (same plus `min_explained_energy=0.99`).
- `refine_passes=8` for every redaction/decode. Refusals with message
  "below min_cosine" are counted as `refused_low_cosine`; refusals from the
  global fit gate are counted as `refused_energy_gate`.

## Results

### Single role (K=1)

| group | policy | accepted | refused low-cos / energy-gate | mean cosine | mean leftover energy |
|---|---|---:|---:|---:|---:|
| exact_in_codebook (3) | default | 3/3 | 0 / 0 | 1.0000 | 0.0000 |
| exact_in_codebook (3) | energy_gate_0.99 | 3/3 | 0 / 0 | 1.0000 | 0.0000 |
| heldout_paraphrase (10) | default | 10/10 | 0 / 0 | 0.8166 | 0.3251 (max 0.5110) |
| heldout_paraphrase (10) | energy_gate_0.99 | 0/10 | 0 / 10 | — | — |
| heldout_unrelated (6) | default | 0/6 | 6 / 0 | — | — |
| heldout_unrelated (6) | energy_gate_0.99 | 0/6 | 6 / 0 | — | — |

With the default gate, every held-out paraphrase is accepted even though its
vector is not a codebook row: the role disappears from the manifest while up
to ~51% of its vector energy remains in `psi`. Unrelated texts stay below the
0.5 cosine gate.

### Multi role (K=8: target + 7 exact background branches)

| group | policy | accepted | refused low-cos / energy-gate | mean cosine | mean explained energy (max unexplained) | background Top-1 after redaction |
|---|---|---:|---:|---:|---:|---:|
| exact_in_codebook (3) | default | 3/3 | 0 / 0 | 1.0000 | 1.0000 (0.0000) | 1.0000 |
| exact_in_codebook (3) | energy_gate_0.99 | 3/3 | 0 / 0 | 1.0000 | 1.0000 (0.0000) | 1.0000 |
| heldout_paraphrase (10) | default | 10/10 | 0 / 0 | 0.8176 | 0.9596 (0.0630) | 1.0000 |
| heldout_paraphrase (10) | energy_gate_0.99 | 0/10 | 0 / 10 | — | — | — |
| heldout_unrelated (6) | default | 0/6 | 6 / 0 | — | — | — |
| heldout_unrelated (6) | energy_gate_0.99 | 0/6 | 6 / 0 | — | — | — |

In this K=8 clean capsule the approximate target is diluted by the 7 exact
branches (mean explained energy 0.9596), yet the global gate at 0.99 still
refuses all 10 paraphrases while accepting all 3 exact controls. In all
accepted multi-role redactions, the 7 background roles still decoded with
Top-1 1.0000.

## What changed

- `HolographicThoughtCapsule.redact_role_codebook(..., min_explained_energy=None)`
  now computes the global fit's `explained_energy_fraction` (shared
  `_fit_chosen_branches`) and returns it. When `min_explained_energy` is set,
  it raises `ValueError` before touching `psi` or the manifest if the fitted
  branches explain less than that fraction.
- MCP `holo_redact_codebook` exposes `min_explained_energy` and
  `semantic_rff`. With `semantic_rff=True`, candidate concepts are encoded
  with the same `BochnerUnitaryEncoder` used by `holo_compose_capsule` (and
  `holo_query_branch`), so the semantic compose → decode → redact workflow can
  use one codebook implementation.
- MCP `holo_decode_all` also accepts `semantic_rff=True` and uses the same
  helper, so redacted semantic capsules can be decoded end to end.

## Caveats

Owner-run synthetic results on one deterministic hashed-feature encoder, one
16-item hand-picked codebook, and tiny hand-picked text groups (3/10/6); not
independent replication and not a learned-embedding or natural-language intent
study. The energy gate is a heuristic clean-capsule exactness check: it will
also refuse approximate-but-intended matches and noisy capsules, and its
threshold was chosen for this clean protocol rather than calibrated as an
error probability. `min_cosine` and `min_explained_energy` are not safety
guarantees; held-out false accepts, adaptive text pairs, and other codebooks
need their own evaluation. Background Top-1 preservation was only measured
for 7 exact branches on clean float64 capsules.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/redaction_heldout_semantic.py
```
