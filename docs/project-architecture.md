

\# Project Architecture



\## 1. Edge Clients

Simulated edge devices maintain local datasets and perform local model training.



\## 2. Federated Server

Coordinates clients and manages global model aggregation using FedAvg.



\## 3. Privacy Module

Handles Fully Homomorphic Encryption and Differential Privacy.



\## 4. Security Module

Handles malicious-client detection and Byzantine fault-tolerant aggregation.



\## 5. Dashboard

Displays training progress, model performance, client participation and security metrics.



\## 6. Integration

All modules communicate through defined interfaces and are tested as one distributed system.




## 7. Federated Averaging (FedAvg)

### 7.1 Aggregation Module

File: `server/aggregation.py`

The federated server implements sample-weighted Federated Averaging using the model parameters and sample counts submitted by participating clients.

The aggregation formula is:

W_global = (N1   W1 + N2   W2 + ... + Nn   Wn) / (N1 + N2 + ... + Nn)

### 7.2 Aggregation Workflow

1. Clients register with the federated server.
2. The server starts a federated round.
3. Clients submit model parameters and sample counts.
4. The server completes the round.
5. The aggregation module validates the submitted parameters.
6. FedAvg calculates the weighted global parameters.
7. The server returns the aggregated parameters.

### 7.3 Aggregation API

Endpoint: `POST /rounds/{round_id}/aggregate`

The endpoint triggers aggregation for a completed round containing model updates.

It prevents aggregation of incomplete rounds, rounds without model updates, and duplicate aggregation requests.

### 7.4 Docker Validation Example

Two simulated clients submitted:

| Parameter | Client 1 | Client 2 |
|---|---:|---:|
| Sample count | 100 | 150 |
| Weight | [0.12, 0.25] | [0.18, 0.30] |
| Bias | [0.05] | [0.08] |

The server returned:

- Weight: `[0.156, 0.28]`
- Bias: `[0.068]`

The implementation passed automated tests and was verified through the Docker-based API.

Note: Current aggregation operates on simulated numeric model parameters. Actual neural-network training and encrypted model updates have not yet been integrated.

## 8. Global Model Distribution

The federated server distributes aggregated global model parameters to registered edge clients after successful FedAvg aggregation.

### 8.1 Global Model Retrieval

The `get_global_model()` method in `server/workflow_state.py` retrieves the aggregated parameters for a specified federated round.

It verifies:
- The requesting client is registered.
- The requested round exists.
- Aggregation has been completed.

A deep copy of the global parameters is returned to prevent callers from modifying the server's stored model.

### 8.2 Global Model API

Endpoint: `GET /rounds/{round_id}/global-model`

Query parameter:
- `client_id`: Registered client requesting the global model.

The endpoint returns:
- Round ID
- Client ID
- Aggregated global model parameters

### 8.3 Validation and Testing

The implementation was verified through:
- Workflow unit tests.
- API endpoint tests.
- Unknown-client and unknown-round validation.
- Validation of model availability before aggregation.
- Multiple-client global model retrieval.
- Docker-based integration testing.

Two registered clients successfully retrieved identical global model parameters after aggregation.

### 8.4 Current Implementation Scope

Global model distribution currently transfers simulated numeric model parameters through the FastAPI server. Actual neural-network weight serialization and deployment to local PyTorch models remain future integration tasks.

## 9. Edge Client Global Model Retrieval

The edge client now supports retrieving the aggregated global model from the federated server.

### Implementation

- Added `get_global_model(round_id)` to `clients/edge_client.py`.
- The function sends a GET request to:
  `/rounds/{round_id}/global-model?client_id={CLIENT_ID}`
- Uses the existing `send_request()` function for server communication and response handling.
- Returns the global model response containing the round ID, client ID, and aggregated parameters.

### Testing

Three unit tests were added:
- Successful global model retrieval.
- Handling an unavailable global model.
- Handling connection failures.

Live Docker integration was also verified using two registered clients. Both clients submitted model updates, the server completed FedAvg aggregation, and the Python edge-client helper successfully retrieved the resulting global model.

### Scope

The current implementation retrieves simulated numeric model parameters. Actual PyTorch model-weight loading, local training, and encrypted model distribution remain future implementation tasks.
