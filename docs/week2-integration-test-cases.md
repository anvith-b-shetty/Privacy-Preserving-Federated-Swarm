# Week 2 Integration Test Cases

**Project:** Privacy-Preserving Federated Swarm Intelligence  
**Scope:** End-to-end integration test case catalog for encrypted weight transmission, ciphertext aggregation, encrypted vs. plaintext parity, and FHE-aware dashboard observability.  
**Version:** 1.0 (Week 2 Baseline)

---

## 1. Objectives & Prerequisites

Week 2 introduces Fully Homomorphic Encryption (FHE via TenSEAL) into the federated training loop. These integration test cases define verifiable pass/fail criteria across module boundaries:

- `clients/` ↔ `privacy/` ↔ `server/`: encrypted model-weight transport and key separation.
- `server/` ↔ `privacy/`: ciphertext-only weighted aggregation without server-side decryption.
- `clients/` + `server/` + `privacy/` + `security/` → `dashboard/`: FHE telemetry schema validation, structured log correlation, fault visibility, and zero raw-data / key exposure.

**Preconditions for Cryptographic Execution (Days 2–4):**
- TenSEAL (`tenseal`) installed in the active environment.
- Shared CKKS/BFV encryption context policy configured with public context on the server and secret key retained off-server.
- Real or fixture-based federated server and client modules available.

---

## 2. Suite A — Encrypted Weight Transmission (`INT-TX-*`)

*Active in [`tests/integration/test_encrypted_transmission.py`](../tests/integration/test_encrypted_transmission.py) (uses real TenSEAL CKKS automatically when installed, otherwise transport-envelope fixture)*

| ID | Title | Modules | Inputs | Steps | Expected Output / Pass Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|
| **INT-TX-01** | Valid serialized ciphertext envelope | `clients`, `privacy`, `server` | Synthetic weight vector, public/secret context | Encrypt weights on client → serialize bytes → transmit over HTTP/transport → deserialize on server | Payload deserializes cleanly with matching metadata (`client_id`, `round`, `sample_count`, `scheme`) and HTTP `200` ACK | P0 | **Active** |
| **INT-TX-02** | No plaintext weights or secret keys on the wire | `clients`, `privacy`, `server` | Outbound serialized request payload | Inspect HTTP body & JSON envelope recursively for `raw_data`, `gradients`, `secret_key`, `private_key`, or plaintext float arrays | Zero forbidden keys; weight field contains opaque ciphertext bytes only | P0 | **Active** |
| **INT-TX-03** | Corrupted or truncated ciphertext rejected | `privacy`, `server` | Truncated / bit-flipped ciphertext bytes | Submit malformed ciphertext to server update endpoint | Rejected with `4xx` / validation error; emits `invalid_payload` security event; round state unaffected | P1 | **Active** |
| **INT-TX-04** | Wrong encryption context / key mismatch rejected | `privacy`, `server` | Ciphertext encrypted with mismatched context | Submit ciphertext from foreign context to aggregator | Server rejects update safely without crashing or polluting aggregated buffer | P1 | **Active** |
| **INT-TX-05** | Transmission timeout & retry handling | `clients`, `server` | Simulated network delay / `ReadTimeout` | Client uploads encrypted payload under tight timeout | Client handles timeout cleanly, logs `WARNING`, and server tracks node status accurately | P1 | **Active** |
| **INT-TX-06** | Encrypted payload size telemetry logged | `clients`, `privacy`, `dashboard` | Encrypted vs. plaintext update sizes | Record round telemetry after encrypted upload | `payload_size_mb` and `fhe_enabled=true` recorded and pass JSON Schema contract | P2 | **Active** |

---

## 3. Suite B — Ciphertext Aggregation (`INT-AGG-*`)

*Active in [`tests/integration/test_ciphertext_aggregation.py`](../tests/integration/test_ciphertext_aggregation.py) (uses real TenSEAL CKKS automatically when installed, otherwise blind masked-additive test fixture)*

| ID | Title | Modules | Inputs | Steps | Expected Output / Pass Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|
| **INT-AGG-01** | Server aggregates ciphertexts without secret key | `privacy`, `server` | 3+ encrypted client updates, public context only | Run weighted aggregation using server context stripped of secret key | Produces valid aggregated ciphertext without raising decryption errors or requesting secret key | P0 | **Active** |
| **INT-AGG-02** | Partial client participation with ciphertexts | `clients`, `privacy`, `server` | 5 registered clients, 3 submit encrypted updates | Execute aggregation round with 60% participation | Weights normalized across participating sample counts only; `participation_rate == 60.0` | P0 | **Active** |
| **INT-AGG-03** | Duplicate or stale round ciphertext ignored | `server`, `privacy` | Same client submits twice for round `r`, plus stale `r-1` | Ingest duplicate and stale updates before round close | Duplicate/stale updates do not double-weight or corrupt ciphertext sum | P1 | **Active** |
| **INT-AGG-04** | Mismatched weight vector length rejected | `server`, `privacy` | Encrypted vectors of differing dimensions | Aggregate valid vectors alongside mismatched vector | Bad vector rejected and logged as `invalid_payload`; valid round completes | P1 | **Active** |
| **INT-AGG-05** | Multi-round ciphertext aggregation stability | `clients`, `privacy`, `server` | 3 consecutive encrypted federated rounds | Encrypt → aggregate → decrypt (test harness only) → re-encrypt for next round | No `NaN`/`Inf` values, scale drift stays within tolerance across all 3 rounds | P0 | **Active** |
| **INT-AGG-06** | Aggregation timing & overhead captured | `server`, `privacy`, `dashboard` | Timed homomorphic aggregation step | Record round metrics with `encryption_overhead_sec` | `encryption_overhead_sec >= 0`, `fhe_scheme` populated, schema validates cleanly | P2 | **Active** |

---

## 4. Suite C — Encrypted vs. Plaintext Parity (`INT-CMP-*`)

*Active in [`tests/integration/test_encrypted_vs_plaintext.py`](../tests/integration/test_encrypted_vs_plaintext.py) with CLI report runner [`dashboard/compare_fhe_vs_plaintext.py`](../dashboard/compare_fhe_vs_plaintext.py)*

| ID | Title | Modules | Inputs | Steps | Expected Output / Pass Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|
| **INT-CMP-01** | Single-round weighted average parity | `privacy`, `server` | Identical synthetic weight vectors & sample counts | Run plaintext `fedavg_reference()` and encrypted FHE FedAvg; decrypt in test harness | Element-wise `MAE < 1e-3` and `max_abs_err < 1e-2` (configurable per CKKS scale) | P0 | **Active** |
| **INT-CMP-02** | Multi-round convergence metric parity | `clients`, `privacy`, `server` | Same seed, same non-IID splits, 3–5 rounds | Compare global accuracy & loss trajectories (plaintext vs. FHE) | Final accuracy difference within agreed tolerance (`<= 0.02`); both improve over rounds | P0 | **Active** |
| **INT-CMP-03** | Skewed non-IID sample-count weighting parity | `clients`, `privacy`, `server` | Imbalanced sample counts (Dirichlet non-IID) | Run plaintext and encrypted FedAvg with identical skewed weights | Encrypted result honors exact sample-count proportions within tolerance | P1 | **Active** |
| **INT-CMP-04** | Communication & runtime overhead ratio | `privacy`, `server`, `dashboard` | Plaintext vs. ciphertext byte sizes and durations | Compute ciphertext/plaintext size ratio and latency delta | Ratios are finite, positive, and accurately recorded for Week 4 benchmarking | P2 | **Active** |

---

## 5. Suite D — End-to-End Pipeline & Dashboard Integration (`INT-E2E-*`)

*Target execution: Active immediately in [`tests/integration/test_week2_e2e_integration.py`](../tests/integration/test_week2_e2e_integration.py)*

| ID | Title | Modules | Inputs | Steps | Expected Output / Pass Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|
| **INT-E2E-01** | FHE-enabled round snapshot round-trip | `dashboard`, `docs` contract | 3 rounds with `fhe_enabled=True`, `fhe_scheme="CKKS"`, overhead metrics | Record in `ClientMonitor` → `save_snapshot()` → `load_telemetry_from_file()` → `compute_kpis()` | Zero schema errors, zero privacy leaks, `kpis["fhe_enabled"] is True`, accurate deltas | P0 | **Active** |
| **INT-E2E-02** | Multi-module structured log correlation | `dashboard` logging | Logs across `clients`, `privacy`, `server`, `dashboard` for rounds 1–2 | Persist to JSONL → reload snapshot → filter by module, level, client, keyword | Deterministic filtering matches exact expected subsets; JSONL line count matches emitted entries | P1 | **Active** |
| **INT-E2E-03** | Mixed-node fault round (timeout + invalid payload) | `dashboard`, `security` contract | 4 clients: 2 healthy, 1 silent timeout, 1 `invalid_payload` flagged | Execute round checks & emit security event | `participation_rate == 50.0`, 1 timeout event + 1 `invalid_payload` event, bad client marked `is_flagged=True` | P0 | **Active** |
| **INT-E2E-04** | Concurrent client registration & heartbeats | `dashboard` monitoring | 8 worker threads registering clients, sending heartbeats, logging concurrently | Execute parallel updates against one `ClientMonitor` + `StructuredLogger` | All 8 clients intact, zero lost entries, valid JSONL file, schema-compliant snapshot | P1 | **Active** |
| **INT-E2E-05** | FHE telemetry over mocked FastAPI HTTP pipeline | `dashboard`, `httpx` | Snapshot with `fhe_enabled=True`, `fhe_scheme="CKKS"`, overhead metrics | Serve via `httpx.MockTransport` → call `load_telemetry_from_api()` | HTTP `200` parsed cleanly, FHE fields preserved intact, zero warnings | P0 | **Active** |
| **INT-E2E-06** | Streamlit dashboard renders active FHE state | `dashboard` UI (`AppTest`) | Temp telemetry file with `fhe_enabled=True` | Boot `dashboard/app.py` via `AppTest`, switch `source_mode` to `file` | Zero exceptions, displays `File (telemetry.json)` and **`FHE: Active`** badge | P0 | **Active** |

---

## 6. Traceability to Week 2 Roadmap

| Week 2 Milestone | Mapped Test Case IDs |
|---|---|
| Create integration test cases | This catalog + `tests/integration/test_week2_e2e_integration.py` (`INT-E2E-01`..`06` active; `INT-TX`/`AGG`/`CMP` queued) |
| Test encrypted weight transmission | `INT-TX-01` to `INT-TX-06` |
| Validate ciphertext aggregation | `INT-AGG-01` to `INT-AGG-06` |
| Compare encrypted and plaintext results | `INT-CMP-01` to `INT-CMP-04` |
| Configure CI/CD and cryptographic tests | Automate `pytest -m "not slow"` on PRs; wire TenSEAL markers |
| Prepare mid-project demonstration | Verified E2E FHE run + live dashboard evidence |
