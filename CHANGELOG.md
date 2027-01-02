# Changelog

## 2.2.0 — pending release

### Added

- Joint role-value decoding with optional refinement and confidence diagnostics,
  plus codebook-guided single- and multi-role redaction.
- Compact NTP1 binary frames and additional quantization options, exposed through
  the CLI and MCP where applicable.
- SQLite memory listing, statistics, export, import, and deletion tools.
- Optional AES-GCM transport via the `aead` extra, with replay-window helpers.
  Plain NTP1 capsules are not authenticated; the legacy keyed format is not AEAD.
- Weighted orthogonal Procrustes and regularized, rank-truncated CCA alignment,
  with opt-in trimming. Results depend on the quality of paired anchors.

### Changed

- Hardened vector, wire, and MCP validation and Rust FFI input handling.
- Improved Rust FFT and decoder performance paths. Timing results depend on the
  workload and platform; see the [decoder report](docs/decoder_v2_report.md).
- Fixed overflow when uniformly scaling finite, positive anchor weights.
- Build artifacts use versioned paper filenames and SPDX license metadata.

These changes do not establish general cross-model interoperability, security
certification, or safety guarantees. The v2.0.0 Zenodo DOI remains historical.
