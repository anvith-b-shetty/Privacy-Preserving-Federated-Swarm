import pytest
import torch

pytest.importorskip("privacy.fhe_prototype")
pytest.importorskip("privacy.quantization")

from privacy.fhe_prototype import create_bfv_context, create_public_context
from server.encrypted_aggregation import encrypted_fedavg


@pytest.fixture(scope="module")
def fhe_contexts():
    secret = create_bfv_context()
    public = create_public_context(secret)
    return public, secret


def test_encrypted_weighted_fedavg_matches_expected(fhe_contexts):
    public, secret = fhe_contexts

    clients = [
        {"weight": torch.tensor([1.25, -2.5])},
        {"weight": torch.tensor([-0.5, 1.0])},
    ]

    result = encrypted_fedavg(clients, [3, 1], public, secret)

    expected = torch.tensor([0.8125, -1.625])

    assert torch.allclose(result["weight"], expected, atol=0.0001)


def test_encrypted_fedavg_matches_plaintext_fedavg(fhe_contexts):
    public, secret = fhe_contexts

    clients = [
        {"weight": torch.tensor([2.0, 4.0])},
        {"weight": torch.tensor([6.0, 8.0])},
        {"weight": torch.tensor([10.0, 12.0])},
    ]
    counts = [2, 3, 5]

    result = encrypted_fedavg(clients, counts, public, secret, max_abs_weight=12.0)

    expected = sum(
        update["weight"] * count
        for update, count in zip(clients, counts)
    ) / sum(counts)

    assert torch.allclose(result["weight"], expected, atol=0.0002)


def test_rejects_empty_client_updates(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="No client updates"):
        encrypted_fedavg([], [], public, secret)


def test_rejects_sample_count_length_mismatch(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="must match"):
        encrypted_fedavg(
            [{"weight": torch.tensor([1.0])}],
            [1, 2],
            public,
            secret,
        )


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_rejects_invalid_sample_counts(fhe_contexts, count):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="positive integers"):
        encrypted_fedavg(
            [{"weight": torch.tensor([1.0])}],
            [count],
            public,
            secret,
        )


def test_rejects_empty_parameter_dictionary(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="non-empty dictionaries"):
        encrypted_fedavg([{}], [1], public, secret)


def test_rejects_mismatched_parameter_keys(fhe_contexts):
    public, secret = fhe_contexts

    clients = [
        {"weight": torch.tensor([1.0])},
        {"bias": torch.tensor([2.0])},
    ]

    with pytest.raises(ValueError, match="identical model parameters"):
        encrypted_fedavg(clients, [1, 1], public, secret)


def test_rejects_integer_parameters(fhe_contexts):
    public, secret = fhe_contexts

    clients = [{"counter": torch.tensor([1, 2], dtype=torch.int64)}]

    with pytest.raises(TypeError, match="floating point"):
        encrypted_fedavg(clients, [1], public, secret)


@pytest.mark.parametrize(
    "bad_value",
    [
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
    ],
)
def test_rejects_non_finite_parameters(fhe_contexts, bad_value):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="NaN or infinity"):
        encrypted_fedavg([{"weight": bad_value}], [1], public, secret)


def test_rejects_weights_above_configured_limit(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="exceeds max_abs_weight"):
        encrypted_fedavg(
            [{"weight": torch.tensor([11.0])}],
            [1],
            public,
            secret,
        )


def test_rejects_unsafe_bfv_range(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="Unsafe BFV configuration"):
        encrypted_fedavg(
            [{"weight": torch.tensor([1.0])}],
            [1],
            public,
            secret,
            scale=10000,
            max_abs_weight=100,
        )


@pytest.mark.parametrize("scale", [0, -1, True, 1.5])
def test_rejects_invalid_scale(fhe_contexts, scale):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="Scale must be"):
        encrypted_fedavg(
            [{"weight": torch.tensor([1.0])}],
            [1],
            public,
            secret,
            scale=scale,
        )


def test_rejects_invalid_plaintext_modulus(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="Plaintext modulus"):
        encrypted_fedavg(
            [{"weight": torch.tensor([1.0])}],
            [1],
            public,
            secret,
            plain_modulus=2,
        )


def test_rejects_invalid_max_abs_weight(fhe_contexts):
    public, secret = fhe_contexts

    with pytest.raises(ValueError, match="Maximum absolute weight"):
        encrypted_fedavg(
            [{"weight": torch.tensor([1.0])}],
            [1],
            public,
            secret,
            max_abs_weight=float("inf"),
        )
