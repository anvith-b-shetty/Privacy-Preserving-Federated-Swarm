"""Ciphertext aggregation test helper for Week 2 integration tests (`INT-AGG-*`).

Uses real TenSEAL CKKS homomorphic operations when ``tenseal`` is installed.
Otherwise, uses a deterministic keyed additive-mask test fixture where the server
performs weighted aggregation strictly on opaque masked vectors without holding
the secret mask key or seeing plaintext weights.

Note: the fallback fixture is strictly for aggregation protocol testing and is
NOT production cryptography.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from dashboard.monitoring import ClientMonitor
from tests.integration.fhe_transport import (
    TENSEAL_AVAILABLE,
    scan_wire_payload_for_leaks,
)


@dataclass(frozen=True)
class AggregationContext:
    """Represents either a full client context (with secret) or public-only server context."""

    context_id: str
    scheme: str
    backend: str
    has_secret: bool
    _public_ctx: Any = None
    _secret_ctx: Any = None
    _mask_key: bytes = b""

    def public_only(self) -> "AggregationContext":
        """Return a stripped context safe to hand to the central aggregator."""
        return AggregationContext(
            context_id=self.context_id,
            scheme=self.scheme,
            backend=self.backend,
            has_secret=False,
            _public_ctx=self._public_ctx,
            _secret_ctx=None,
            _mask_key=b"",
        )


def create_aggregation_context(
    context_id: str = "ctx-ckks-agg",
    scheme: str = "CKKS",
) -> AggregationContext:
    """Create a TenSEAL CKKS context if available, else a masked-vector test fixture."""
    if TENSEAL_AVAILABLE and scheme.upper() == "CKKS":
        import tenseal as ts  # type: ignore[import-not-found]

        secret_ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60],
        )
        secret_ctx.generate_galois_keys()
        secret_ctx.global_scale = 2**40
        public_ctx = secret_ctx.copy()
        public_ctx.make_context_public()
        return AggregationContext(
            context_id=context_id,
            scheme="CKKS",
            backend="tenseal",
            has_secret=True,
            _public_ctx=public_ctx,
            _secret_ctx=secret_ctx,
        )

    key = hashlib.sha256(f"agg-fixture-secret::{context_id}".encode("utf-8")).digest()
    return AggregationContext(
        context_id=context_id,
        scheme=scheme.upper(),
        backend="masked_additive_fixture",
        has_secret=True,
        _mask_key=key,
    )


def _derive_mask_vector(mask_key: bytes, nonce_hex: str, dimension: int) -> np.ndarray:
    """Deterministically generate a pseudo-random floating-point mask vector."""
    needed = dimension * 8
    buf = bytearray()
    counter = 0
    nonce_bytes = bytes.fromhex(nonce_hex)
    while len(buf) < needed:
        block = hmac.new(mask_key, nonce_bytes + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        buf.extend(block)
        counter += 1
    raw_u64 = np.frombuffer(bytes(buf[:needed]), dtype=np.uint64)
    # Map deterministically into [-50.0, 50.0] so plaintext values are obscured cleanly.
    return ((raw_u64 / np.float64(2**64)) - 0.5) * 100.0


def encrypt_for_aggregation(
    ctx: AggregationContext,
    weights: np.ndarray,
    *,
    client_id: str,
    round_num: int,
    sample_count: int,
) -> dict[str, Any]:
    """Encrypt a client weight vector into a serialized envelope for aggregation."""
    if not ctx.has_secret:
        raise PermissionError("Client encryption requires a secret-bearing context.")
    arr = np.asarray(weights, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Weights must be non-empty finite numbers.")
    if sample_count <= 0:
        raise ValueError("sample_count must be > 0.")

    if ctx.backend == "tenseal":
        import tenseal as ts  # type: ignore[import-not-found]

        enc = ts.ckks_vector(ctx._secret_ctx, arr.tolist())
        raw_bytes = enc.serialize()
        nonce_hex = ""
    else:
        nonce_hex = secrets.token_hex(16)
        mask = _derive_mask_vector(ctx._mask_key, nonce_hex, arr.size)
        masked = arr + mask
        raw_bytes = masked.astype(np.float64).tobytes()

    return {
        "client_id": client_id,
        "round": int(round_num),
        "sample_count": int(sample_count),
        "scheme": ctx.scheme,
        "context_id": ctx.context_id,
        "backend": ctx.backend,
        "dimension": int(arr.size),
        "nonce": nonce_hex,
        "ciphertext_b64": base64.b64encode(raw_bytes).decode("ascii"),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "plaintext_bytes": int(arr.size * 8),
        "encrypted_bytes": int(len(raw_bytes)),
    }


def decrypt_aggregated_envelope(
    secret_ctx: AggregationContext,
    aggregated_envelope: dict[str, Any],
) -> np.ndarray:
    """Decrypt an aggregated ciphertext envelope (test-harness only; requires secret)."""
    if not secret_ctx.has_secret:
        raise PermissionError("Decryption requires a secret-bearing context.")

    raw_bytes = base64.b64decode(aggregated_envelope["ciphertext_b64"], validate=True)
    if secret_ctx.backend == "tenseal":
        import tenseal as ts  # type: ignore[import-not-found]

        enc = ts.ckks_vector_from(secret_ctx._secret_ctx, raw_bytes)
        return np.asarray(enc.decrypt(), dtype=np.float64)

    dim = int(aggregated_envelope["dimension"])
    masked_sum = np.frombuffer(raw_bytes, dtype=np.float64).copy()
    mask_sum = np.zeros(dim, dtype=np.float64)
    for term in aggregated_envelope["mask_terms"]:
        mask_sum += float(term["weight"]) * _derive_mask_vector(
            secret_ctx._mask_key, str(term["nonce"]), dim
        )
    return masked_sum - mask_sum


class CiphertextAggregator:
    """Aggregates encrypted client updates using a public-only context."""

    def __init__(
        self,
        public_ctx: AggregationContext,
        *,
        target_round: int,
        registered_clients: int,
        monitor: ClientMonitor | None = None,
    ) -> None:
        if public_ctx.has_secret:
            raise ValueError("Server aggregator must receive a public-only context without a secret key.")
        if registered_clients <= 0:
            raise ValueError("registered_clients must be > 0.")

        self.public_ctx = public_ctx
        self.target_round = int(target_round)
        self.registered_clients = int(registered_clients)
        self.monitor = monitor
        self._expected_dim: int | None = None
        self._accepted: dict[str, dict[str, Any]] = {}
        self.rejected: list[dict[str, Any]] = []

    def _reject(self, client_id: str, round_num: int, event_type: str, reason: str) -> tuple[bool, str]:
        self.rejected.append({"client_id": client_id, "round": round_num, "event_type": event_type, "reason": reason})
        if self.monitor is not None:
            severity = "medium" if event_type == "stale_update" else "high"
            self.monitor.record_security_event(
                round_num=max(0, round_num),
                client_id=client_id,
                event_type=event_type,
                severity=severity,
                action_taken="dropped",
                details=reason,
                timestamp=datetime.now(timezone.utc),
            )
        return False, reason

    def submit(self, envelope: dict[str, Any]) -> tuple[bool, str]:
        """Validate and queue a single encrypted client update for aggregation."""
        if not isinstance(envelope, dict):
            return self._reject("unknown", self.target_round, "invalid_payload", "Update must be a JSON object.")

        client_id = str(envelope.get("client_id", "unknown"))
        round_num = int(envelope.get("round", -1))

        leaks = scan_wire_payload_for_leaks(envelope)
        if leaks:
            return self._reject(client_id, round_num, "invalid_payload", f"Forbidden key(s): {', '.join(leaks)}")

        if envelope.get("context_id") != self.public_ctx.context_id:
            return self._reject(client_id, round_num, "invalid_payload", "Encryption context mismatch.")

        if envelope.get("scheme") != self.public_ctx.scheme:
            return self._reject(client_id, round_num, "invalid_payload", "Encryption scheme mismatch.")

        if round_num != self.target_round:
            return self._reject(
                client_id,
                round_num,
                "stale_update",
                f"Expected round {self.target_round}, received round {round_num}.",
            )

        if client_id in self._accepted:
            return self._reject(
                client_id,
                round_num,
                "stale_update",
                f"Duplicate update from {client_id} for round {round_num}.",
            )

        sample_count = int(envelope.get("sample_count", 0))
        dim = int(envelope.get("dimension", 0))
        if sample_count <= 0 or dim <= 0:
            return self._reject(client_id, round_num, "invalid_payload", "Invalid sample_count or dimension.")

        if self._expected_dim is not None and dim != self._expected_dim:
            return self._reject(
                client_id,
                round_num,
                "invalid_payload",
                f"Dimension mismatch: expected {self._expected_dim}, got {dim}.",
            )

        try:
            raw_bytes = base64.b64decode(envelope["ciphertext_b64"], validate=True)
        except Exception:
            return self._reject(client_id, round_num, "invalid_payload", "Invalid base64 ciphertext.")

        if hashlib.sha256(raw_bytes).hexdigest() != envelope.get("sha256"):
            return self._reject(client_id, round_num, "invalid_payload", "SHA-256 integrity mismatch.")

        if self.public_ctx.backend == "masked_additive_fixture" and len(raw_bytes) != dim * 8:
            return self._reject(client_id, round_num, "invalid_payload", "Ciphertext byte length does not match dimension.")

        if self._expected_dim is None:
            self._expected_dim = dim

        self._accepted[client_id] = {
            "sample_count": sample_count,
            "dimension": dim,
            "nonce": str(envelope.get("nonce", "")),
            "raw_bytes": raw_bytes,
            "encrypted_bytes": int(envelope.get("encrypted_bytes", len(raw_bytes))),
        }
        return True, "accepted"

    def aggregate(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Perform blind sample-count-weighted aggregation over accepted ciphertexts."""
        if not self._accepted:
            raise RuntimeError("No valid encrypted updates available to aggregate.")

        start = time.perf_counter()
        total_samples = sum(item["sample_count"] for item in self._accepted.values())
        active_clients = len(self._accepted)
        dim = self._expected_dim or 0

        if self.public_ctx.backend == "tenseal":
            import tenseal as ts  # type: ignore[import-not-found]

            acc_vec = None
            for item in self._accepted.values():
                weight = item["sample_count"] / total_samples
                ct = ts.ckks_vector_from(self.public_ctx._public_ctx, item["raw_bytes"])
                scaled = ct * weight
                acc_vec = scaled if acc_vec is None else (acc_vec + scaled)
            agg_bytes = acc_vec.serialize()
            mask_terms: list[dict[str, Any]] = []
        else:
            agg_vec = np.zeros(dim, dtype=np.float64)
            mask_terms = []
            for item in self._accepted.values():
                weight = item["sample_count"] / total_samples
                vec = np.frombuffer(item["raw_bytes"], dtype=np.float64)
                agg_vec += weight * vec
                mask_terms.append({"nonce": item["nonce"], "weight": weight})
            agg_bytes = agg_vec.astype(np.float64).tobytes()

        elapsed = round(time.perf_counter() - start, 6)
        total_enc_bytes = sum(item["encrypted_bytes"] for item in self._accepted.values())

        aggregated_envelope: dict[str, Any] = {
            "round": self.target_round,
            "scheme": self.public_ctx.scheme,
            "context_id": self.public_ctx.context_id,
            "backend": self.public_ctx.backend,
            "dimension": dim,
            "mask_terms": mask_terms,
            "ciphertext_b64": base64.b64encode(agg_bytes).decode("ascii"),
            "sha256": hashlib.sha256(agg_bytes).hexdigest(),
        }
        summary: dict[str, Any] = {
            "round": self.target_round,
            "active_clients": active_clients,
            "total_clients": self.registered_clients,
            "total_samples": total_samples,
            "participation_rate": round((active_clients / self.registered_clients) * 100.0, 2),
            "rejected_clients_count": len(self.rejected),
            "payload_size_mb": round(total_enc_bytes / (1024 * 1024), 6),
            "encryption_overhead_sec": elapsed,
            "fhe_enabled": True,
            "fhe_scheme": self.public_ctx.scheme,
        }
        return aggregated_envelope, summary
