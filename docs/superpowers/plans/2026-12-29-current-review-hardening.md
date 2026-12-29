# Current-Main Review Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the remaining verified review fixes on top of current `origin/main` without overwriting upstream hardening already present.

**Architecture:** Keep upstream's new validation, SQLite index/cache, and MCP argument validation. Add only the remaining MCP protocol/schema/version corrections, metadata/doc consistency, pinned trusted publishing, and regression coverage for the upstream FFI/SQLite fixes.

**Tech Stack:** Python unittest/NumPy, JSON-RPC MCP server, SQLite, Rust lockfile, GitHub Actions YAML.

**Spec:** Verified findings from repository review, reconciled against `origin/main` at `6abc686`.

## Global Constraints

- Do not modify behavior already hardened upstream unless the remaining finding requires it.
- Preserve the newer 9-tool MCP surface and upstream scientific-claim wording.
- Keep all release metadata at `2.1.0` and update the README test count to the final suite total.
- Keep trusted publishing limited to release events and pin the third-party publish action.
- Add only tests that exercise public APIs or repository release contracts.

## Review Focus

- MCP `ping` must return an empty result and preserve request ID.
- The redaction schema must match runtime-required arguments.
- A `workflow_dispatch` run must not attempt a PyPI publish.
- FFI mismatch/non-vector inputs must raise `ValueError` before native calls.
- Episodic memory operations must not leave unclosed SQLite handles.

---

### Task 1: MCP protocol, schema, and server version

**Files:** `src/holoneuralese/mcp_server.py`, new `tests/test_review_regressions.py`.

- [ ] Add failing tests for `ping`, `specific_concept` required in schema, and `serverInfo.version` matching `holoneuralese.__version__`.
- [ ] Add the `ping` handler, add `specific_concept` to the schema's required fields, and update `serverInfo.version` to `2.1.0`.
- [ ] Run focused tests and full Python suite; commit.

### Task 2: Pin trusted PyPI publication

**Files:** `.github/workflows/publish-pypi.yml`, `tests/test_review_regressions.py`.

- [ ] Add a failing static/YAML contract test for `contents: read`, `id-token: write`, pinned `pypa/gh-action-pypi-publish` commit, `packages-dir: dist/`, and release-only publish condition.
- [ ] Pin the action and set `packages-dir: dist/` while keeping the upstream release-event guard.
- [ ] Validate workflow YAML, run focused and full tests; commit.

### Task 3: Regression coverage for upstream FFI and SQLite hardening

**Files:** `tests/test_review_regressions.py`.

- [ ] Add tests for unequal/non-vector FFI inputs and SQLite connection closure with `ResourceWarning` treated as a failure.
- [ ] Note in the ledger that these guard already-fixed upstream behavior; no production change needed.
- [ ] Run focused and full tests; commit.

### Task 4: Metadata and documentation consistency

**Files:** `src/holoneuralese/__init__.py` (only if needed), `src/holoneuralese/mcp_server.py` (already set in Task 1), `src/holoneuralese/cli.py` (verify), `rust/Cargo.toml`, `rust/Cargo.lock`, `README.md`, `tests/test_review_regressions.py`.

- [ ] Add a failing metadata test for package version `2.1.0`, MCP version, CLI banner, Rust package/lock version, README test count, and 9-tool/current-version README wording.
- [ ] Synchronize Rust package/lock and README; leave historical release/Zenodo references untouched.
- [ ] Run full Python suite with ResourceWarnings as errors, `cargo test --release --locked`, package build, and MCP stdio smoke; commit.

### Final verification

- [ ] Full Python suite, Rust locked test, package metadata build, MCP stdio smoke.
- [ ] Fresh reviewer pass on the branch and final status/diff report.
