import math
from typing import Any


def federated_average(model_updates: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate client model parameters using sample-weighted FedAvg.

    Each update must contain:
        sample_count: positive integer
        parameters: dictionary of numeric scalars or numeric lists
    """

    if not model_updates:
        raise ValueError("At least one model update is required.")

    total_samples = 0
    reference_keys = None
    aggregated = {}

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

        total_samples += sample_count

    for key in reference_keys:
        values = []

        for update in model_updates:
            value = update["parameters"][key]

            if isinstance(value, bool):
                raise ValueError(f"Invalid numeric parameter: {key}")

            if isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite parameter value: {key}")
                values.append(value)

            elif isinstance(value, list) and value:
                if not all(
                    isinstance(item, (int, float))
                    and not isinstance(item, bool)
                    for item in value
                ):
                    raise ValueError(f"Invalid list parameter: {key}")
                    
                if not all(math.isfinite(item) for item in value):
                    raise ValueError(f"Non-finite parameter value: {key}")
                    
                values.append(value)

            else:
                raise ValueError(f"Unsupported parameter format: {key}")

        is_list = isinstance(values[0], list)

        if any(isinstance(value, list) != is_list for value in values):
            raise ValueError(f"Inconsistent parameter shapes: {key}")

        if is_list:
            expected_length = len(values[0])

            if any(len(value) != expected_length for value in values):
                raise ValueError(f"Inconsistent parameter shapes: {key}")

            aggregated[key] = [
                sum(
                    update["sample_count"] * update["parameters"][key][index]
                    for update in model_updates
                ) / total_samples
                for index in range(expected_length)
            ]
        else:
            aggregated[key] = sum(
                update["sample_count"] * update["parameters"][key]
                for update in model_updates
            ) / total_samples

    return aggregated
