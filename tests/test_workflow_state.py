
import pytest

from server.workflow_state import WorkflowState


@pytest.fixture
def workflow():
    state = WorkflowState()
    state.register_client("client_1")
    state.register_client("client_2")
    return state


def test_register_client(workflow):
    assert len(workflow.clients) == 2


def test_duplicate_client_registration(workflow):
    with pytest.raises(ValueError):
        workflow.register_client("client_1")


def test_start_round(workflow):
    round_id = workflow.start_round()

    assert round_id == 1
    assert workflow.rounds[round_id].status.value == "running"


def test_record_client_update(workflow):
    round_id = workflow.start_round()

    workflow.record_client_update(
        round_id,
        "client_1",
        100,
        ("weight", "bias"),
    )

    assert "client_1" in workflow.rounds[round_id].updates


def test_unknown_client(workflow):
    round_id = workflow.start_round()

    with pytest.raises(ValueError):
        workflow.record_client_update(
            round_id,
            "unknown_client",
            100,
            ("weight",),
        )


def test_invalid_sample_count(workflow):
    round_id = workflow.start_round()

    with pytest.raises(ValueError):
        workflow.record_client_update(
            round_id,
            "client_1",
            0,
            ("weight",),
        )


def test_duplicate_update(workflow):
    round_id = workflow.start_round()

    workflow.record_client_update(
        round_id, "client_1", 100, ("weight",)
    )

    with pytest.raises(ValueError):
        workflow.record_client_update(
            round_id, "client_1", 100, ("weight",)
        )


def test_complete_round(workflow):
    round_id = workflow.start_round()

    workflow.record_client_update(
        round_id, "client_1", 100, ("weight",)
    )

    workflow.complete_round(round_id)

    summary = workflow.get_round_summary(round_id)

    assert summary["status"] == "completed"
    assert summary["sample_count"] == 100


def test_cannot_complete_empty_round(workflow):
    round_id = workflow.start_round()

    with pytest.raises(RuntimeError):
        workflow.complete_round(round_id)


def test_only_one_round_can_run(workflow):
    workflow.start_round()

    with pytest.raises(RuntimeError):
        workflow.start_round()


def test_record_model_update(workflow):
    round_id = workflow.start_round()

    parameters = {
        "weight": [[0.12, 0.25]],
        "bias": [0.05],
    }

    workflow.record_model_update(
        round_id=round_id,
        client_id="client_1",
        sample_count=100,
        parameters=parameters,
    )

    update = workflow.rounds[round_id].model_updates["client_1"]

    assert update.client_id == "client_1"
    assert update.round_id == round_id
    assert update.sample_count == 100
    assert update.parameters == parameters


def test_record_model_update_unknown_client(workflow):
    round_id = workflow.start_round()

    with pytest.raises(ValueError, match="Unknown client"):
        workflow.record_model_update(
            round_id, "unknown_client", 100, {"weight": [0.1]}
        )


def test_record_model_update_invalid_sample_count(workflow):
    round_id = workflow.start_round()

    with pytest.raises(ValueError, match="Sample count must be positive"):
        workflow.record_model_update(
            round_id, "client_1", 0, {"weight": [0.1]}
        )


def test_record_model_update_empty_parameters(workflow):
    round_id = workflow.start_round()

    with pytest.raises(ValueError, match="non-empty dictionary"):
        workflow.record_model_update(
            round_id, "client_1", 100, {}
        )


def test_duplicate_model_update(workflow):
    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id, "client_1", 100, {"weight": [0.1]}
    )

    with pytest.raises(ValueError, match="already submitted"):
        workflow.record_model_update(
            round_id, "client_1", 100, {"weight": [0.2]}
        )


def test_record_model_update_unknown_round(workflow):
    with pytest.raises(ValueError, match="Unknown round"):
        workflow.record_model_update(
            999, "client_1", 100, {"weight": [0.1]}
        )


def test_complete_round_with_model_update(workflow):
    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id, "client_1", 100, {"weight": [0.1]}
    )

    workflow.complete_round(round_id)

    assert workflow.rounds[round_id].status.value == "completed"


def test_aggregate_round_success(workflow):
    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id,
        "client_1",
        100,
        {"weight": [0.12, 0.25], "bias": [0.05]},
    )

    workflow.record_model_update(
        round_id,
        "client_2",
        150,
        {"weight": [0.18, 0.30], "bias": [0.08]},
    )

    workflow.complete_round(round_id)

    result = workflow.aggregate_round(round_id)

    assert result["weight"] == pytest.approx([0.156, 0.28])
    assert result["bias"] == pytest.approx([0.068])


def test_aggregate_round_stores_global_parameters(workflow):
    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id, "client_1", 100, {"weight": [0.2]}
    )

    workflow.complete_round(round_id)
    workflow.aggregate_round(round_id)

    assert workflow.rounds[round_id].aggregated_parameters == {
        "weight": [0.2]
    }


def test_aggregate_unknown_round(workflow):
    with pytest.raises(ValueError, match="Unknown round"):
        workflow.aggregate_round(999)


def test_aggregate_running_round(workflow):
    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id, "client_1", 100, {"weight": [0.2]}
    )

    with pytest.raises(RuntimeError, match="must be completed"):
        workflow.aggregate_round(round_id)


def test_aggregate_round_without_model_updates(workflow):
    round_id = workflow.start_round()

    workflow.record_client_update(
        round_id, "client_1", 100, ("weight",)
    )

    workflow.complete_round(round_id)

    with pytest.raises(RuntimeError, match="without model updates"):
        workflow.aggregate_round(round_id)


def test_prevent_duplicate_round_aggregation(workflow):
    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id, "client_1", 100, {"weight": [0.2]}
    )

    workflow.complete_round(round_id)
    workflow.aggregate_round(round_id)

    with pytest.raises(RuntimeError, match="already been aggregated"):
        workflow.aggregate_round(round_id)

def test_get_global_model_success():
    workflow = WorkflowState()
    workflow.register_client("client-1")

    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id=round_id,
        client_id="client-1",
        sample_count=100,
        parameters={
            "weight": [0.12, 0.25],
            "bias": [0.05],
        },
    )

    workflow.complete_round(round_id)
    workflow.aggregate_round(round_id)

    result = workflow.get_global_model(round_id, "client-1")

    assert result == {
        "weight": [0.12, 0.25],
        "bias": [0.05],
    }


def test_get_global_model_unknown_client():
    workflow = WorkflowState()

    round_id = workflow.start_round()

    with pytest.raises(ValueError, match="Unknown client"):
        workflow.get_global_model(round_id, "unknown-client")


def test_get_global_model_unknown_round():
    workflow = WorkflowState()
    workflow.register_client("client-1")

    with pytest.raises(ValueError, match="Unknown round"):
        workflow.get_global_model(999, "client-1")


def test_get_global_model_before_aggregation():
    workflow = WorkflowState()
    workflow.register_client("client-1")

    round_id = workflow.start_round()

    with pytest.raises(RuntimeError, match="Global model is not available"):
        workflow.get_global_model(round_id, "client-1")


def test_get_global_model_returns_independent_copy():
    workflow = WorkflowState()
    workflow.register_client("client-1")

    round_id = workflow.start_round()

    workflow.record_model_update(
        round_id=round_id,
        client_id="client-1",
        sample_count=100,
        parameters={"weight": [0.12, 0.25]},
    )

    workflow.complete_round(round_id)
    workflow.aggregate_round(round_id)

    result = workflow.get_global_model(round_id, "client-1")
    result["weight"][0] = 999

    stored = workflow.get_global_model(round_id, "client-1")

    assert stored["weight"] == [0.12, 0.25]