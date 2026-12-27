"""Reusable helpers for non-IID dataset distribution and communication integration tests."""

from __future__ import annotations

import json
import math
from typing import Any, Callable

import httpx
import numpy as np

FORBIDDEN_PRIVACY_KEYS = {
    "raw_data",
    "raw_samples",
    "raw_features",
    "raw_labels",
    "features",
    "labels",
    "secret_key",
    "private_key",
    "gradients",
}


def create_synthetic_non_iid_partitions(
    *,
    num_samples: int = 500,
    num_classes: int = 5,
    num_clients: int = 5,
    alpha: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, list[int]], dict[str, dict[str, int]]]:
    """Partition synthetic labels across clients using a Dirichlet distribution.

    Lower ``alpha`` produces sharper non-IID skew; higher ``alpha`` approaches IID.

    Returns:
        labels: 1D integer array of ground-truth class labels (length ``num_samples``).
        partitions: Mapping of ``client_id`` -> sorted list of assigned sample indices.
        class_distributions: Mapping of ``client_id`` -> metadata-only ``{label: count}`` dict.
    """
    if num_samples <= 0 or num_classes <= 0 or num_clients <= 0:
        raise ValueError("num_samples, num_classes, and num_clients must be > 0.")
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be > 0.")

    rng = np.random.default_rng(seed)
    labels = np.array([idx % num_classes for idx in range(num_samples)], dtype=int)
    rng.shuffle(labels)

    client_ids = [f"client-{idx:02d}" for idx in range(1, num_clients + 1)]
    partitions: dict[str, list[int]] = {cid: [] for cid in client_ids}

    for cls in range(num_classes):
        cls_indices = np.where(labels == cls)[0].copy()
        rng.shuffle(cls_indices)

        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        raw_counts = proportions * len(cls_indices)
        counts = np.floor(raw_counts).astype(int)
        remainder = len(cls_indices) - int(counts.sum())
        if remainder > 0:
            order = np.argsort(-(raw_counts - counts))
            for idx in order[:remainder]:
                counts[idx] += 1

        cursor = 0
        for cid, count in zip(client_ids, counts):
            if count > 0:
                partitions[cid].extend(cls_indices[cursor : cursor + count].tolist())
                cursor += int(count)

    class_distributions: dict[str, dict[str, int]] = {}
    for cid in client_ids:
        partitions[cid].sort()
        counts_map: dict[str, int] = {}
        for sample_idx in partitions[cid]:
            key = str(int(labels[sample_idx]))
            counts_map[key] = counts_map.get(key, 0) + 1
        class_distributions[cid] = dict(sorted(counts_map.items(), key=lambda kv: int(kv[0])))

    return labels, partitions, class_distributions


def check_partition_invariants(total_samples: int, partitions: dict[str, list[int]]) -> list[str]:
    """Verify partitions are disjoint, complete, and strictly within index bounds."""
    errors: list[str] = []
    seen: set[int] = set()
    duplicates = 0
    out_of_bounds = 0

    for cid, indices in partitions.items():
        for idx in indices:
            if idx < 0 or idx >= total_samples:
                out_of_bounds += 1
            if idx in seen:
                duplicates += 1
            seen.add(idx)

    if out_of_bounds:
        errors.append(f"Found {out_of_bounds} out-of-bounds sample index/indices.")
    if duplicates:
        errors.append(f"Found {duplicates} duplicate sample index/indices across clients.")
    if len(seen) != total_samples:
        errors.append(f"Expected {total_samples} unique assigned samples, got {len(seen)}.")
    return errors


def compute_label_entropy(class_distribution: dict[str, int], num_classes: int) -> float:
    """Compute normalized Shannon entropy in [0, 1] for a client's label counts."""
    total = sum(class_distribution.values())
    if total <= 0 or num_classes <= 1:
        return 0.0
    entropy = 0.0
    for count in class_distribution.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log(p)
    return entropy / math.log(num_classes)


def inspect_payload_privacy(payload: Any, path: str = "<root>") -> list[str]:
    """Recursively inspect a payload and report any forbidden privacy-sensitive keys."""
    violations: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_path = f"{path}.{key}"
            if str(key).lower() in FORBIDDEN_PRIVACY_KEYS:
                violations.append(key_path)
            violations.extend(inspect_payload_privacy(value, key_path))
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            violations.extend(inspect_payload_privacy(item, f"{path}[{idx}]"))
    return violations


def fedavg_reference(
    client_weights: list[np.ndarray],
    sample_counts: list[int],
) -> np.ndarray:
    """Compute exact sample-count-weighted Federated Averaging reference array."""
    if not client_weights or len(client_weights) != len(sample_counts):
        raise ValueError("client_weights and sample_counts must be non-empty and equal length.")
    total = sum(sample_counts)
    if total <= 0:
        raise ValueError("Total sample count must be > 0.")
    weighted = sum((count / total) * np.asarray(w, dtype=float) for w, count in zip(client_weights, sample_counts))
    return np.asarray(weighted, dtype=float)


def build_mock_api_transport(
    snapshot: dict[str, Any],
    *,
    error_paths: dict[str, int] | None = None,
    timeout_paths: set[str] | None = None,
    override_payloads: dict[str, Any] | None = None,
) -> httpx.MockTransport:
    """Build an ``httpx.MockTransport`` serving the planned FastAPI telemetry routes."""
    errors = error_paths or {}
    timeouts = timeout_paths or set()
    overrides = override_payloads or {}

    routes: dict[str, Any] = {
        "/health": {"status": "ok", "fhe": False, "dp": False, "bft": True},
        "/metrics/rounds": snapshot.get("training_rounds", []),
        "/clients": snapshot.get("clients", []),
        "/security/events": snapshot.get("security_events", []),
        "/logs": snapshot.get("logs", []),
    }
    routes.update(overrides)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in timeouts:
            raise httpx.ReadTimeout(f"Simulated timeout on {path}", request=request)
        if path in errors:
            return httpx.Response(status_code=errors[path], json={"detail": "simulated error"})
        if path not in routes:
            return httpx.Response(status_code=404, json={"detail": f"Unknown route: {path}"})
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            content=json.dumps(routes[path]),
        )

    return httpx.MockTransport(handler)


def make_mock_httpx_client_factory(transport: httpx.MockTransport) -> Callable[..., httpx.Client]:
    """Return a drop-in ``httpx.Client`` factory bound to the supplied MockTransport."""
    real_client_cls = httpx.Client

    def factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client_cls(*args, **kwargs)

    return factory
