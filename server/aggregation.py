import math
from typing import Any


def _validate_parameter(value: Any, key: str, inside_list: bool = False) -> None:
    """Validate scalar and recursively nested numeric parameter values."""

    if isinstance(value, bool):
        if inside_list:
            raise ValueError(f"Invalid list parameter: {key}")
        raise ValueError(f"Invalid numeric parameter: {key}")

    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite parameter value: {key}")
        return

    if isinstance(value, list) and value:
        for item in value:
            _validate_parameter(item, key, inside_list=True)
        return

    if inside_list:
        raise ValueError(f"Invalid list parameter: {key}")

    raise ValueError(f"Unsupported parameter format: {key}")


def _weighted_average_values(
    values: list[Any],
    sample_counts: list[int],
    total_samples: int,
    key: str,
) -> Any:
    """Recursively calculate a sample-weighted average."""

    first_is_list = isinstance(values[0], list)

    if any(isinstance(value, list) != first_is_list for value in values):
        raise ValueError(f"Inconsistent parameter shapes: {key}")

    if not first_is_list:
        return sum(
            sample_count * value
            for sample_count, value in zip(sample_counts, values)
        ) / total_samples

    expected_length = len(values[0])

    if any(len(value) != expected_length for value in values):
        raise ValueError(f"Inconsistent parameter shapes: {key}")

    return [
        _weighted_average_values(
            [value[index] for value in values],
            sample_counts,
            total_samples,
            key,
        )
        for index in range(expected_length)
    ]


def federated_average(model_updates: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate client model parameters using sample-weighted FedAvg.

    Each update must contain:
        sample_count: positive integer
        parameters: dictionary of numeric scalars or nested numeric lists
    """

    if not model_updates:
        raise ValueError("At least one model update is required.")

    total_samples = 0
    sample_counts = []
    reference_keys = None

    for update in model_updates:
        sample_count = update.get("sample_count")
        parameters = update.get("parameters")

        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count <= 0
        ):
            raise ValueError("Sample count must be a positive integer.")

        if not isinstance(parameters, dict) or not parameters:
            raise ValueError("Model parameters must be a non-empty dictionary.")

        keys = set(parameters.keys())

        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError("All clients must submit identical parameter keys.")

        for key, value in parameters.items():
            _validate_parameter(value, key)

        sample_counts.append(sample_count)
        total_samples += sample_count

    aggregated = {}

    for key in reference_keys:
        values = [
            update["parameters"][key]
            for update in model_updates
        ]

        aggregated[key] = _weighted_average_values(
            values,
            sample_counts,
            total_samples,
            key,
        )

    return aggregated