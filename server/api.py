
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from server.workflow_state import WorkflowState


app = FastAPI(
    title="Privacy-Preserving Federated Swarm Intelligence",
    version="0.4.0",
    description="Communication API for federated edge clients and server.",
)

workflow = WorkflowState()


class ClientRegistrationRequest(BaseModel):
    client_id: str = Field(min_length=1, max_length=100)


class ClientUpdateRequest(BaseModel):
    client_id: str = Field(min_length=1, max_length=100)
    sample_count: int = Field(gt=0)
    parameter_keys: list[str] = Field(min_length=1)


class ModelUpdateRequest(BaseModel):
    client_id: str = Field(min_length=1, max_length=100)
    sample_count: int = Field(gt=0)
    parameters: dict[str, Any] = Field(min_length=1)


@app.get("/")
def root():
    return {
        "project": "Privacy-Preserving Federated Swarm Intelligence",
        "status": "running",
        "version": "0.4.0",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "federated-server",
    }


@app.post("/clients/register", status_code=201)
def register_client(request: ClientRegistrationRequest):
    try:
        workflow.register_client(request.client_id)
        return {
            "message": "Client registered successfully",
            "client_id": request.client_id,
        }
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))


@app.post("/rounds/start", status_code=201)
def start_round():
    try:
        round_id = workflow.start_round()
        return {
            "message": "Federated round started",
            "round_id": round_id,
            "status": "running",
        }
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


@app.post("/rounds/{round_id}/updates", status_code=201)
def submit_client_update(
    round_id: int,
    request: ClientUpdateRequest,
):
    try:
        workflow.record_client_update(
            round_id=round_id,
            client_id=request.client_id,
            sample_count=request.sample_count,
            parameter_keys=tuple(request.parameter_keys),
        )

        return {
            "message": "Client update metadata received",
            "round_id": round_id,
            "client_id": request.client_id,
            "sample_count": request.sample_count,
            "parameter_keys": request.parameter_keys,
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


@app.post("/rounds/{round_id}/model-updates", status_code=201)
def submit_model_update(
    round_id: int,
    request: ModelUpdateRequest,
):
    try:
        workflow.record_model_update(
            round_id=round_id,
            client_id=request.client_id,
            sample_count=request.sample_count,
            parameters=request.parameters,
        )

        return {
            "message": "Model update received successfully",
            "round_id": round_id,
            "client_id": request.client_id,
            "sample_count": request.sample_count,
            "parameter_keys": list(request.parameters.keys()),
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

@app.post("/rounds/{round_id}/aggregate")
def aggregate_round(round_id: int):
    try:
        aggregated_parameters = workflow.aggregate_round(round_id)

        return {
            "message": "Federated averaging completed successfully",
            "round_id": round_id,
            "aggregated_parameters": aggregated_parameters,
        }

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

@app.get("/rounds/{round_id}/global-model")
def get_global_model(round_id: int, client_id: str):
    try:
        parameters = workflow.get_global_model(
            round_id=round_id,
            client_id=client_id,
        )

        return {
            "message": "Global model retrieved successfully",
            "round_id": round_id,
            "client_id": client_id,
            "global_parameters": parameters,
        }

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

@app.post("/rounds/{round_id}/complete")
def complete_round(round_id: int):
    try:
        workflow.complete_round(round_id)

        return {
            "message": "Federated round completed successfully",
            "round_id": round_id,
            "status": "completed",
        }

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))


@app.get("/rounds/{round_id}")
def get_round(round_id: int):
    try:
        return workflow.get_round_summary(round_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))
