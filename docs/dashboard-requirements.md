# Dashboard Requirements Specification

**Project:** Privacy-Preserving Federated Swarm Intelligence  
**Technology:** Streamlit (frontend) consuming FastAPI / structured telemetry outputs  
**Version:** 1.0 (Week 1 Baseline)

---

## 1. Purpose & Design Principles

The administrative dashboard provides real-time and post-run observability into federated training across simulated edge devices. It enables operators and reviewers to inspect model convergence, edge-node health, non-IID data fragmentation, cryptographic/privacy status, and detected malicious activity from a single interface.

### Core Principle: Zero-Knowledge Observability
- The dashboard **only** consumes aggregate metrics, operational metadata, anonymized client statistics, and security event flags.
- It **must never** fetch, store, or display raw client data, raw sample inputs, unencrypted local gradients, or private cryptographic keys.

---

## 2. Target Views & Information Architecture

```mermaid
flowchart LR
    C["Edge Clients\n(metadata & heartbeats)"] --> S["Federated Server\n(FastAPI + FedAvg)"]
    P["Privacy Module\n(FHE & DP metrics)"] --> S
    B["Security Module\n(Byzantine alerts)"] --> S
    S --> T["Telemetry API /\nJSONL Logs"]
    T --> D["Streamlit Dashboard"]
    subgraph D["Dashboard Views"]
        V1["1. Overview & KPIs"]
        V2["2. Training Progress"]
        V3["3. Edge Nodes & Data Skew"]
        V4["4. Privacy & Security"]
        V5["5. Logs & Reports"]
    end
```

### Planned Navigation Layout
1. **Sidebar (Global Controls)**
   - Data source indicator (`Live API` / `Local Telemetry File` / `Sample Mode`)
   - Run / experiment selector
   - Auto-refresh toggle & interval selector
   - Round range and client status filters
2. **Overview & KPIs** — High-level system health cards and latest round summary.
3. **Training Progress** — Global accuracy and loss curves over rounds, plus centralized baseline comparison (Week 4).
4. **Edge Nodes & Non-IID Distribution** — Node status table, participation rates, heartbeat freshness, and aggregate class-count heatmap/histogram per node.
5. **Privacy & Security** — FHE encryption status & latency, DP privacy budget (`ε`, `δ`), compression ratio, anomaly scores, and flagged/dropped malicious actors.
6. **Logs & Reports** — Filterable structured event log viewer and CSV/JSON export controls.

---

## 3. Functional Requirements

### 3.1 Overview & KPI Summary
- **FR-01:** Display top-level KPI cards for: Global Model Accuracy, Global Loss, Current Round, Active / Total Edge Nodes, Node Participation Rate (%), and Detected Malicious Actors.
- **FR-02:** Display clear mode badges for active system capabilities (e.g., `FedAvg`, `FHE: On/Off`, `DP: On/Off`, `BFT: On/Off`).
- **FR-03:** Show delta indicators (change vs. previous round) for accuracy, loss, and participation rate.

### 3.2 Global Model Training Progress
- **FR-04:** Plot global model accuracy and loss across federated rounds.
- **FR-05:** Support overlaying centralized baseline accuracy/loss curves when available (for Week 4 convergence comparison).
- **FR-06:** Show per-round execution time and communication payload size when reported by the backend.

### 3.3 Edge-Node Participation & Non-IID Monitoring
- **FR-07:** Display a searchable, sortable table of edge clients showing: Client ID, Status (`online`, `training`, `idle`, `timeout`, `quarantined`, `offline`), Last Heartbeat, Local Sample Count, Rounds Participated, and Flagged Status.
- **FR-08:** Visualize participation rate per round (participating clients ÷ total registered clients) and highlight dropped/timed-out rounds.
- **FR-09:** Visualize aggregate non-IID data distribution across nodes using per-client class-count metadata (e.g., stacked bar chart or heatmap) without showing raw records.

### 3.4 Privacy & Cryptographic Telemetry *(Week 2–3)*
- **FR-10:** Display FHE operational status (enabled/disabled, scheme name such as CKKS, ciphertext aggregation confirmation flag) without exposing secret keys.
- **FR-11:** Display encryption, aggregation, and communication overhead timings per round.
- **FR-12:** Display Differential Privacy parameters (`epsilon`, `delta`, noise multiplier, clipping norm) and cumulative privacy budget usage, plus gradient compression/sparsification ratio when enabled.

### 3.5 Security & Malicious Actor Detection *(Week 3–4)*
- **FR-13:** Display a table of detected security events and malicious actors including Event ID, Timestamp, Round, Client ID, Event Type, Severity, Action Taken (`flagged`, `dropped`, `quarantined`), and short reason.
- **FR-14:** Visualize anomaly scores or rejected update counts across rounds to make poisoning attempts immediately visible.

### 3.6 Structured Logs & Export
- **FR-15:** Provide a filterable log viewer supporting filters by log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`), module (`clients`, `server`, `privacy`, `security`, `dashboard`), client ID, round number, and keyword search.
- **FR-16:** Allow downloading filtered metrics, client status snapshots, security events, and logs as CSV or JSON for reporting and benchmarking.

---

## 4. Non-Functional Requirements

| ID | Category | Requirement |
|---|---|---|
| **NFR-01** | Privacy | Never receive, persist, or render raw client datasets, raw gradients, or secret cryptographic keys. |
| **NFR-02** | Resilience | Gracefully handle unreachable API endpoints, missing fields, or empty telemetry files with clear user warnings and optional sample-data fallback. |
| **NFR-03** | Performance | Render up to 100 rounds and 500 simulated client entries within < 2 seconds on standard laptop hardware. |
| **NFR-04** | Usability | Clean, readable charts with clear units, legends, timestamps (ISO 8601 / local display), and color-accessible status indicators. |
| **NFR-05** | Modularity | Keep data fetching/validation separate from Streamlit UI components so backend endpoints can evolve without rewriting views. |
| **NFR-06** | Schema Stability | Validate all incoming payloads against [`dashboard-data-contract.json`](./dashboard-data-contract.json). |
| **NFR-07** | Portability | Run locally via `streamlit run` and integrate cleanly into Docker Compose for full-stack demos. |
| **NFR-08** | Testability | Core data loaders, metric calculators, and filter functions must be testable via `pytest` without starting a browser. |

---

## 5. Telemetry Inputs & Outputs

### Inputs (Consumed by Dashboard)
All payloads are defined formally in [`dashboard-data-contract.json`](./dashboard-data-contract.json):

| Payload | Source Module | Key Fields |
|---|---|---|
| `training_round` | `server/`, `privacy/` | `round`, `timestamp`, `global_accuracy`, `global_loss`, `active_clients`, `total_clients`, `participation_rate`, `round_duration_sec`, `fhe_enabled`, `dp_epsilon`, `payload_size_mb`, `centralized_baseline_accuracy` |
| `client_status` | `clients/`, `server/` | `client_id`, `status`, `last_heartbeat`, `sample_count`, `class_distribution`, `rounds_participated`, `anomaly_score`, `is_flagged` |
| `security_event` | `security/` | `event_id`, `timestamp`, `round`, `client_id`, `event_type`, `severity`, `action_taken`, `details` |
| `log_entry` | All modules | `timestamp`, `level`, `module`, `round`, `client_id`, `message` |

### Planned FastAPI Read Endpoints (for Integration)
| Endpoint | Description |
|---|---|
| `GET /health` | Service liveness and active feature flags (`fhe`, `dp`, `bft`) |
| `GET /metrics/rounds` | List of `training_round` records (optional `?from_round=&to_round=`) |
| `GET /clients` | Latest `client_status` list (optional `?status=`) |
| `GET /security/events` | List of `security_event` records (optional `?severity=&round=`) |
| `GET /logs` | Paginated `log_entry` stream (optional `?level=&module=&client_id=`) |

*Fallback:* During early development or offline demos, the dashboard may read equivalent JSON/JSONL files from a configured local telemetry directory.

### Outputs (Produced by Dashboard)
- Interactive visual views (KPIs, accuracy/loss curves, participation charts, non-IID class distribution, security event timeline, log table).
- Warning/alert banners for stale heartbeats, offline backend, high dropout rate, or detected malicious actors.
- Exported CSV/JSON snapshot reports for weekly testing reviews and Week 4 final benchmarking.

---

## 6. Acceptance Criteria

1. Opening the dashboard with a valid telemetry snapshot renders all KPI cards and charts without errors.
2. Opening the dashboard when the backend server is offline shows a clear status banner and falls back safely instead of raising an unhandled traceback.
3. Filtering logs by level, module, or client ID updates the table deterministically and exports only the matching records.
4. Client participation rate always equals `active_clients / total_clients * 100` (with safe `0.0%` handling when `total_clients == 0`).
5. Malicious/flagged clients are visually distinguished in both the client table and the security events view.
6. Non-IID distribution view aggregates class counts per client without displaying any raw sample values.

---

## 7. Phased Rollout Roadmap

| Week | Dashboard Deliverables |
|---|---|
| **Week 1** | Requirements & data contract (this spec), Streamlit scaffold, client monitoring & structured logging integration, Week 1 snapshot reporting |
| **Week 2** | Live FastAPI polling integration, FHE status & encryption overhead indicators |
| **Week 3** | DP privacy budget visualizations, gradient compression metrics, Byzantine anomaly & malicious-actor views |
| **Week 4** | Centralized baseline comparison charts, communication/convergence benchmark panel, polished final administrative dashboard |
