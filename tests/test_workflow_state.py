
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
