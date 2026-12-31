"""Encrypted weight transmission test helpers for Week 2 integration tests.

Uses real TenSEAL CKKS encryption when ``tenseal`` is installed. Otherwise, falls
back to a deterministic, opaque transport-envelope test fixture so serialization,
wire-privacy, corruption, context-mismatch, timeout/retry, and telemetry tests
execute cleanly prior to TenSEAL installation.

Note: the fallback fixture is strictly for transport-layer testing and is NOT
production cryptography.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib.util
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np

from dashboard.monitoring import ClientMonitor, StructuredLogger

TENSEAL_AVAILABLE = importlib.util.find_spec("tenseal") is not None

FORBIDDEN_WIRE_KEYS = {
    "raw_data",
    "raw_samples",
    "raw_features",
    "raw_labels",
    "features",
    "labels",
    "plaintext",
    "plaintext_weights",
    "weights",
    "gradients",
    "secret_key",
    "private_key",
}

REQUIRED_ENVELOPE_FIELDS = (
    "client_id",
    "round",
    "sample_count",
    "scheme",
    "context_id",
    "backend",
    "ciphertext_b64",
    "sha256",
    "plaintext_bytes",
    "encrypted_bytes",
)


@dataclass(frozen=True)
class EncryptionContextBundle:
    """Separates public context metadata (shareable) from secret material (client-only)."""

    context_id: str
    scheme: str
    backend: str
    _public_ctx: Any = None
    _secret_ctx: Any = None
    _test_pad_key: bytes = b""

    def public_summary(self) -> dict[str, str]:
        """Return non-sensitive metadata safe to share with the aggregator."""
        return {
            "context_id": self.context_id,
            "scheme": self.scheme,
            "backend": self.backend,
        }


def create_test_context(context_id: str = "ctx-ckks-week2", scheme: str = "CKKS") -> EncryptionContextBundle:
    """Create a TenSEAL CKKS context if available, else a transport-test fixture."""
    if TENSEAL_AVAILABLE and scheme.upper() == "CKKS":
        import tenseal as ts  # type: ignore[import-not-found]

        secret_ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=4096,
            coeff_mod_bit_sizes=[40, 20, 40],
        )
        secret_ctx.generate_galois_keys()
        secret_ctx.global_scale = 2**20
        public_ctx = secret_ctx.copy()
        public_ctx.make_context_public()
        return EncryptionContextBundle(
            context_id=context_id,
            scheme="CKKS",
            backend="tenseal",
            _public_ctx=public_ctx,
            _secret_ctx=secret_ctx,
        )

    pad_key = hashlib.sha256(f"test-fixture::{context_id}".encode("utf-8")).digest()
    return EncryptionContextBundle(
        context_id=context_id,
        scheme=scheme.upper(),
        backend="test_envelope",
        _test_pad_key=pad_key,
    )


def _mask_bytes_for_test_envelope(data: bytes, key: bytes, nonce: bytes) -> bytes:
    """Deterministic keystream masking strictly for transport-fixture obfuscation."""
    out = bytearray(len(data))
    counter = 0
    pos = 0
    while pos < len(data):
        block = hmac.new(key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        chunk_len = min(len(block), len(data) - pos)
        for i in range(chunk_len):
            out[pos + i] = data[pos + i] ^ block[i]
        pos += chunk_len
        counter += 1
    return bytes(out)


def encrypt_weight_envelope(
    ctx: EncryptionContextBundle,
    weights: np.ndarray,
    *,
    client_id: str,
    round_num: int,
    sample_count: int,
) -> tuple[dict[str, Any], float]:
    """Serialize weights into an encrypted upload envelope and return ``(envelope, elapsed_sec)``."""
    arr = np.asarray(weights, dtype=np.float64).ravel()
    plaintext_bytes = arr.tobytes()

    start = time.perf_counter()
    if ctx.backend == "tenseal":
        import tenseal as ts  # type: ignore[import-not-found]

        enc = ts.ckks_vector(ctx._secret_ctx, arr.tolist())
        raw_ciphertext = enc.serialize()
    else:
        nonce = secrets.token_bytes(16)
        masked = _mask_bytes_for_test_envelope(plaintext_bytes, ctx._test_pad_key, nonce)
        # Pad envelope to emulate ciphertext expansion overhead realistically.
        header = b"ENCFL1" + ctx.context_id.encode("utf-8")[:16].ljust(16, b"\x00") + nonce
        expansion = hashlib.sha512(nonce + masked).digest() * 4
        raw_ciphertext = header + masked + expansion
    elapsed = time.perf_counter() - start

    envelope: dict[str, Any] = {
        "client_id": client_id,
        "round": int(round_num),
        "sample_count": int(sample_count),
        "scheme": ctx.scheme,
        "context_id": ctx.context_id,
        "backend": ctx.backend,
        "ciphertext_b64": base64.b64encode(raw_ciphertext).decode("ascii"),
        "sha256": hashlib.sha256(raw_ciphertext).hexdigest(),
        "plaintext_bytes": len(plaintext_bytes),
        "encrypted_bytes": len(raw_ciphertext),
    }
    return envelope, round(elapsed, 6)


def scan_wire_payload_for_leaks(payload: Any, path: str = "<root>") -> list[str]:
    """Recursively detect forbidden plaintext/key fields in an outbound HTTP payload."""
    violations: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_path = f"{path}.{key}"
            if str(key).lower() in FORBIDDEN_WIRE_KEYS:
                violations.append(key_path)
            violations.extend(scan_wire_payload_for_leaks(value, key_path))
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            violations.extend(scan_wire_payload_for_leaks(item, f"{path}[{idx}]"))
    return violations


def validate_encrypted_envelope(
    envelope: Any,
    server_ctx: EncryptionContextBundle,
) -> tuple[bool, int, str]:
    """Validate an uploaded encrypted envelope server-side without a secret key.

    Returns ``(is_valid, http_status_code, reason)``.
    """
    if not isinstance(envelope, dict):
        return False, 400, "Payload must be a JSON object."

    leaks = scan_wire_payload_for_leaks(envelope)
    if leaks:
        return False, 403, f"Forbidden plaintext/key field(s) on wire: {', '.join(leaks)}"

    missing = [field for field in REQUIRED_ENVELOPE_FIELDS if field not in envelope]
    if missing:
        return False, 422, f"Missing required field(s): {', '.join(missing)}"

    if envelope["context_id"] != server_ctx.context_id:
        return (
            False,
            403,
            f"Context mismatch: got '{envelope['context_id']}', expected '{server_ctx.context_id}'.",
        )

    if envelope["scheme"] != server_ctx.scheme:
        return False, 400, f"Scheme mismatch: got '{envelope['scheme']}', expected '{server_ctx.scheme}'."

    try:
        raw_bytes = base64.b64decode(envelope["ciphertext_b64"], validate=True)
    except Exception:
        return False, 400, "Ciphertext is not valid base64."

    if not raw_bytes:
        return False, 400, "Ciphertext payload is empty."

    actual_hash = hashlib.sha256(raw_bytes).hexdigest()
    if actual_hash != envelope["sha256"]:
        return False, 400, "Ciphertext integrity check (SHA-256) failed."

    if server_ctx.backend == "tenseal" and envelope["backend"] == "tenseal":
        try:
            import tenseal as ts  # type: ignore[import-not-found]

            ts.lazy_ckks_vector_from(raw_bytes)
        except Exception as exc:
            return False, 400, f"Invalid TenSEAL ciphertext: {exc}"
    elif not raw_bytes.startswith(b"ENCFL1") or len(raw_bytes) <= 38:
        return False, 400, "Invalid encrypted envelope header or truncated payload."

    return True, 200, "accepted"


class MockEncryptedUploadServer:
    """In-memory mock server receiving ``POST /updates/encrypted`` over ``httpx.MockTransport``."""

    def __init__(
        self,
        server_ctx: EncryptionContextBundle,
        monitor: ClientMonitor | None = None,
        *,
        fail_first_n_timeouts: int = 0,
    ) -> None:
        self.server_ctx = server_ctx
        self.monitor = monitor
        self.fail_first_n_timeouts = fail_first_n_timeouts
        self.attempts = 0
        self.accepted_updates: list[dict[str, Any]] = []
        self.rejected_updates: list[dict[str, Any]] = []
        self.last_raw_request_body: bytes = b""

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.attempts += 1
            self.last_raw_request_body = request.content

            if request.url.path != "/updates/encrypted" or request.method != "POST":
                return httpx.Response(404, json={"detail": "Not found"})

            if self.attempts <= self.fail_first_n_timeouts:
                raise httpx.ReadTimeout(
                    f"Simulated upload timeout on attempt {self.attempts}",
                    request=request,
                )

            try:
                payload = json.loads(request.content.decode("utf-8"))
            except Exception:
                return httpx.Response(400, json={"status": "rejected", "reason": "Malformed JSON body."})

            valid, status_code, reason = validate_encrypted_envelope(payload, self.server_ctx)
            if not valid:
                self.rejected_updates.append({"status_code": status_code, "reason": reason})
                if self.monitor is not None and isinstance(payload, dict):
                    cid = str(payload.get("client_id", "unknown"))
                    rnd = int(payload.get("round", 0))
                    self.monitor.record_security_event(
                        round_num=rnd,
                        client_id=cid,
                        event_type="invalid_payload",
                        severity="high",
                        action_taken="dropped",
                        details=reason,
                        timestamp=datetime.now(timezone.utc),
                    )
                return httpx.Response(status_code, json={"status": "rejected", "reason": reason})

            self.accepted_updates.append(
                {
                    "client_id": payload["client_id"],
                    "round": payload["round"],
                    "sample_count": payload["sample_count"],
                    "encrypted_bytes": payload["encrypted_bytes"],
                    "plaintext_bytes": payload["plaintext_bytes"],
                }
            )
            return httpx.Response(
                200,
                json={
                    "status": "accepted",
                    "client_id": payload["client_id"],
                    "round": payload["round"],
                    "context_id": payload["context_id"],
                },
            )

        return httpx.MockTransport(handler)


def transmit_encrypted_update(
    url: str,
    envelope: dict[str, Any],
    transport: httpx.MockTransport,
    *,
    logger: StructuredLogger | None = None,
    monitor: ClientMonitor | None = None,
    max_retries: int = 2,
    timeout_sec: float = 1.0,
) -> tuple[bool, int, dict[str, Any]]:
    """Transmit an encrypted envelope with bounded retry on timeouts and 503 responses."""
    last_error = ""
    cid = str(envelope.get("client_id", "unknown"))
    rnd = int(envelope.get("round", 0))

    with httpx.Client(transport=transport, timeout=timeout_sec) as client:
        for attempt in range(1, max_retries + 2):
            try:
                response = client.post(url, json=envelope)
            except httpx.ReadTimeout as exc:
                last_error = str(exc)
                if logger:
                    logger.warning(
                        "clients",
                        f"Encrypted upload timeout on attempt {attempt} for {cid}: {exc}",
                        round_num=rnd,
                        client_id=cid,
                    )
                if attempt <= max_retries:
                    continue
                if monitor:
                    monitor.record_security_event(
                        round_num=rnd,
                        client_id=cid,
                        event_type="client_timeout",
                        severity="medium",
                        action_taken="logged",
                        details=f"Encrypted upload timed out after {attempt} attempts.",
                    )
                return False, 0, {"status": "timeout", "reason": last_error}

            body = response.json()
            if response.status_code == 503 and attempt <= max_retries:
                if logger:
                    logger.warning(
                        "clients",
                        f"Server 503 on attempt {attempt} for {cid}; retrying.",
                        round_num=rnd,
                        client_id=cid,
                    )
                continue

            if response.status_code == 200 and logger:
                logger.info(
                    "privacy",
                    f"Encrypted weight upload accepted for {cid} (round={rnd}, bytes={envelope.get('encrypted_bytes')}).",
                    round_num=rnd,
                    client_id=cid,
                )
            return response.status_code == 200, response.status_code, body

    return False, 0, {"status": "failed", "reason": last_error}
