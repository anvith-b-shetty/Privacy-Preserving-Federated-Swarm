# Testing Strategy

**Project:** Privacy-Preserving Federated Swarm Intelligence  
**Scope:** End-to-end verification strategy across federated training, edge simulation, privacy (FHE & DP), security (Byzantine fault tolerance), and monitoring/dashboard modules.  
**Version:** 1.0 (Week 1 Baseline)

---

## 1. Objectives

This strategy defines how the distributed federated learning system is verified from Week 1 through Week 4 to ensure:

1. **Functional Correctness** — Local training, FedAvg weight synchronization, client orchestration, and dashboard aggregation produce accurate, reproducible results.
2. **Privacy Guarantees** — Raw client datasets never leave edge nodes, Fully Homomorphic Encryption (FHE) enables valid ciphertext aggregation without server-side decryption, and Differential Privacy (DP) injects calibrated noise within target budgets.
3. **Security & Resilience** — Malicious or poisoned client updates are detected and excluded by Byzantine-fault-tolerant aggregation, and the system degrades gracefully when edge nodes drop out.
4. **Data Fragmentation Fidelity** — Non-IID data distribution accurately reflects skewed real-world client partitions (label imbalance and varying sample counts) without unintended overlap or leakage.
5. **Observability Integrity** — Monitoring logs, client heartbeats, and dashboard metrics accurately reflect backend state while enforcing zero raw-data exposure.

---

## 2. Scope & Module Ownership Matrix

| Module Path | Responsibility | Primary Test Focus |
|---|---|---|
| `clients/` | Simulated edge devices, local dataset loading, local training | Partition isolation, local training step, payload formatting, retry/dropout behavior |
| `server/` | Central coordinator, FedAvg aggregator, FastAPI service | Weighted averaging math, round state machine, API schemas, partial participation |
| `privacy/` | TenSEAL FHE encryption/decryption, DP noise, gradient compression | Ciphertext round-trip, homomorphic averaging tolerance, DP noise bounds, sparsification ratio |
| `security/` | Anomaly detection, Byzantine-fault-tolerant aggregation | Poisoned update detection, false-positive rate, quarantine/drop enforcement |
| `dashboard/` | Streamlit monitoring & admin interface, telemetry adapters | Data contract validation, KPI calculations, filter logic, offline/fallback rendering |
| `data/` *(planned)* | Dataset preparation & non-IID splitter | Determinism, class skew verification, no sample duplication across clients |
| `experiments/` *(planned)* | Benchmarks vs. centralized baseline | Metric consistency, timing capture, report generation |

---

## 3. Testing Levels (Test Pyramid)

| Level | Purpose | Target Coverage / Goal | Tooling | Execution Trigger |
|---|---|---|---|---|
| **Unit Tests** | Validate pure functions, math helpers, schemas, and parsers in isolation | ≥ 80% on core logic (`server`, `privacy`, `security`, `dashboard` adapters) | `pytest`, `pytest-cov` | Every commit / local dev |
| **Integration Tests** | Verify interactions between modules (client ↔ server, server ↔ FHE/DP, backend ↔ dashboard contract) | 100% of defined module interfaces & API endpoints | `pytest`, FastAPI `TestClient` / `httpx` | Pull requests & daily checks |
| **System / E2E Tests** | Run multi-node federated rounds inside Docker Compose network | Complete ≥ 3 training rounds with simulated dropouts and non-IID shards | `docker compose`, `pytest` markers | Weekly milestones |
| **Privacy & Security Tests** | Validate zero raw-data transmission, FHE numerical error bounds, DP privacy accounting, Byzantine attack blocking | Zero raw-data leakage; poisoned updates rejected | `pytest` + synthetic attack fixtures | Week 2–4 & reviews |
| **Performance & Benchmark Tests** | Measure communication payload size, encryption overhead, and convergence time vs. centralized baseline | Baseline report produced in Week 4 | Python timing / profiling scripts | Week 4 |

---

## 4. Module-by-Module Test Cases

### 4.1 Edge Clients (`clients/`)
- **TC-CL-01:** Client loads only its assigned local partition; raw features/labels are never serialized into outbound network payloads.
- **TC-CL-02:** Local training updates model weights and produces finite values (no `NaN` or `Inf`).
- **TC-CL-03:** Client respects round timeouts and recovers cleanly when the aggregator is temporarily unreachable.
- **TC-CL-04:** Outbound metadata (client ID, sample count, round ID, training duration, class distribution counts) matches the telemetry data contract.

### 4.2 Federated Server (`server/`)
- **TC-SV-01:** FedAvg produces exact sample-count-weighted averages matching a manual reference calculation on synthetic tensors.
- **TC-SV-02:** Aggregation handles partial client participation (e.g., 60–100% active nodes) without stalling or mis-weighting.
- **TC-SV-03:** Duplicate or stale round submissions from a client are rejected or safely ignored.
- **TC-SV-04:** FastAPI health and metrics endpoints return valid HTTP status codes and schema-compliant JSON payloads.

### 4.3 Privacy & Compression (`privacy/`) *(Week 2–3)*
- **TC-PR-01:** TenSEAL context initializes cleanly; secret key stays off the aggregator.
- **TC-PR-02:** Encrypted weight averaging matches plaintext FedAvg within an agreed numerical tolerance (e.g., `MAE < 1e-3`).
- **TC-PR-03:** Server-side aggregation executes strictly on ciphertexts without requiring decryption.
- **TC-PR-04:** Differential Privacy adds calibrated noise; tracked `(epsilon, delta)` budget increases monotonically and obeys configured clipping norm.
- **TC-PR-05:** Gradient quantization/sparsification reduces serialized payload size while keeping reconstruction error within tolerance.

### 4.4 Security & Byzantine Fault Tolerance (`security/`) *(Week 3)*
- **TC-SC-01:** Label-flipping, sign-flipping, and scaled Gaussian-noise updates are flagged as anomalous.
- **TC-SC-02:** Benign clients with highly non-IID data maintain an acceptably low false-positive rate.
- **TC-SC-03:** Flagged malicious updates are excluded from the aggregated global model and emit a structured `security_event`.

### 4.5 Dashboard & Telemetry (`dashboard/`)
- **TC-DB-01:** Telemetry loader accepts valid `training_round`, `client_status`, `security_event`, and `log_entry` payloads conforming to [`dashboard-data-contract.json`](./dashboard-data-contract.json).
- **TC-DB-02:** Malformed, missing, or partial payloads are handled gracefully with clear warnings rather than crashing the UI.
- **TC-DB-03:** Derived KPIs (participation rate, active node count, flagged actor count, accuracy delta) compute accurately for empty, single-round, and multi-round histories.
- **TC-DB-04:** Dashboard displays zero raw client samples, raw gradients, or secret keys under any mode.
- **TC-DB-05:** Offline/fallback mode clearly labels simulated data when live server telemetry is unavailable.

---

## 5. Non-IID Distribution & Communication Verification Plan

These checks directly prepare for Week 1 Day 4 integration testing:

1. **Partition Completeness & Disjointness** — Sum of samples across all clients equals the source dataset size with zero duplicate sample IDs.
2. **Non-IID Skew Validation** — Measure per-client label counts and class entropy (or Dirichlet concentration `alpha`) to confirm realistic heterogeneity rather than uniform IID splits.
3. **Sample Size Imbalance** — Confirm client sample counts match the configured distribution and edge cases (empty or tiny shards) are handled.
4. **Client–Server Communication** — Verify registration, heartbeat, round dispatch, weight upload, and acknowledgment flows across local and Docker Compose networks.
5. **Payload Privacy Inspection** — Assert outbound HTTP/RPC payloads contain only model weights/updates and aggregate metadata—never raw inputs or raw labels.
6. **Fault Handling** — Simulate delayed or dropped clients and confirm round progression and logging reflect timeouts accurately.

---

## 6. Test Data, Fixtures & Environments

- **Deterministic Seeds:** Fixed random seeds (`numpy`, `torch`, `random`) for reproducible unit and integration runs.
- **Synthetic Lightweight Datasets:** Small in-memory tensors (e.g., 10–100 samples, compact MLP) for fast unit/CI execution; real datasets reserved for E2E and benchmarking.
- **Mock Telemetry Fixtures:** Valid and intentionally malformed JSON payloads aligned to [`dashboard-data-contract.json`](./dashboard-data-contract.json) so dashboard tests run independently of live Docker containers.
- **Temporary Storage:** Use `pytest`'s `tmp_path` fixture for log and metric artifacts so tests never pollute the working tree.
- **Target Environments:**
  - *Local Development:* Python 3.11+ virtual environment with `requirements.txt`.
  - *Containerized Network:* Docker Compose multi-node simulation (Week 1–4).
  - *CI Pipeline:* Automated lint + unit + integration checks on PRs (established in Week 2).

---

## 7. Entry Criteria, Exit Criteria & Quality Gates

### Entry Criteria (before running a milestone test cycle)
- Target module interfaces and telemetry schema are documented and agreed upon.
- Dependencies in `requirements.txt` install cleanly in a fresh environment.
- Sample/synthetic test fixtures are available.

### Exit Criteria / Quality Gates
- **Week 1:** Test strategy & dashboard requirements finalized; test directory and dashboard scaffold created; client monitoring/logging active; non-IID distribution and client communication tests passing with report delivered.
- **Week 2 (Mid-Project Review):**
  - Edge-node network operational with localized non-IID data.
  - Baseline FedAvg syncing weights accurately.
  - Encrypted ciphertext aggregation mathematically validated.
  - CI/CD pipeline runs automated checks before merging cryptographic changes.
- **Week 3:** Compression, DP noise, and Byzantine detection tests passing; malicious updates demonstrably dropped and logged.
- **Week 4 (Final Project Review):**
  - FHE + DP verified inside the full training loop.
  - Byzantine fault tolerance verified against poisoned nodes.
  - Benchmark report (communication overhead, convergence time vs. centralized baseline) complete.
  - Administrative dashboard accurately visualizes accuracy, participation rates, and malicious actors.

---

## 8. Defect Severity & Triage

| Severity | Definition | Expected Response |
|---|---|---|
| **Critical (P0)** | Raw data leakage, cryptographic key exposure, broken FHE aggregation, or data loss | Block merge/release; fix immediately |
| **High (P1)** | FedAvg math error, Byzantine attack bypass, crashing server/client loop | Fix before milestone review |
| **Medium (P2)** | Incorrect dashboard KPI, flaky test, missing log metadata, poor timeout handling | Fix within the current sprint week |
| **Low (P3)** | Minor UI layout issue, typo, non-blocking warning | Track in backlog for polish |

---

## 9. Risk Matrix & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| High FHE runtime slows automated test suites | High | Medium | Use reduced parameter sets and tiny models for unit tests; gate full FHE benchmarks behind `@pytest.mark.slow` |
| Non-IID skew causes false positives in Byzantine detection | Medium | High | Include legitimate highly skewed clients in security test fixtures |
| Module schema drift breaks dashboard integration | Medium | Medium | Lock shared payload structure in [`dashboard-data-contract.json`](./dashboard-data-contract.json) and validate with contract tests |
| Flaky Docker networking in multi-node tests | Medium | Medium | Add health checks, explicit retry/backoff, and keep core logic tests decoupled from Docker |

---

## 10. Traceability to Project Roadmap

| Project Week | Plan Deliverable | Corresponding Verification |
|---|---|---|
| **Week 1** | Docker Compose edge network, non-IID distribution, baseline FedAvg | `TC-CL-*`, `TC-SV-*`, Section 5 checks, Week 1 testing report |
| **Week 2** | TenSEAL FHE integration, encrypted aggregation, CI/CD pipelines | `TC-PR-01` to `TC-PR-03`, automated PR test gate |
| **Week 3** | Quantization/sparsification, DP noise, Byzantine-fault-tolerant aggregation | `TC-PR-04`, `TC-PR-05`, `TC-SC-*` |
| **Week 4** | Benchmarking, administrative dashboard, documentation | `TC-DB-*`, E2E system test, benchmark report verification |
