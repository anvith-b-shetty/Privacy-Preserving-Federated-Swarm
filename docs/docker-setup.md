# Docker Environment Setup

## 1. Overview

The project uses Docker and Docker Compose to provide a containerized environment for the federated server. This setup helps maintain a consistent execution environment and simplifies deployment.

## 2. Components

- Python 3.11
- FastAPI
- Uvicorn
- Docker
- Docker Compose

## 3. Docker Image

The Dockerfile is located inside the docker directory.

It uses the Python 3.11 slim base image, installs the required API dependencies, and copies the server and shared modules into the container.

## 4. Build the Docker Image

```bash
docker compose build
```

## 5. Start the Federated Server

```bash
docker compose up -d
```

## 6. Check Container Status

```bash
docker compose ps
```

## 7. View Server Logs

```bash
docker compose logs --tail 30 federated-server
```

## 8. API Endpoints

- Root endpoint: http://localhost:8000/
- Health endpoint: http://localhost:8000/health
- Interactive API documentation: http://localhost:8000/docs

## 9. Health Monitoring

Docker Compose periodically checks the server health endpoint.

- Check interval: 15 seconds
- Timeout: 5 seconds
- Retry count: 3
- Start period: 10 seconds

## 10. Docker Networking

The federated server uses a Docker bridge network named federated-network. This network will support communication between the federated server and simulated edge clients.

## 11. Stop the Federated Server

```bash
docker compose down
```

## 12. Conclusion

The Docker environment provides a containerized foundation for the Privacy-Preserving Federated Swarm Intelligence project.

The FastAPI server was successfully built, started, and tested using Docker Compose. The root and health endpoints returned successful responses, and the container health status was verified.

## 13. Edge Client Integration

The project includes a Docker-based edge client that communicates with the federated server through the Docker bridge network.

### Edge Client Components

- `clients/edge_client.py`: Implements client-server HTTP communication.
- `docker/Client.Dockerfile`: Builds the edge-client container.
- `docker-compose.yml`: Defines the server and edge-client services.

### Communication Workflow

1. Edge client checks server health.
2. Edge client registers using its unique client ID.
3. Client requests a new federated training round.
4. Client submits update metadata, including sample count and parameter keys.
5. Client retrieves the round summary from the server.

### Docker Network Configuration

Both services communicate through the `federated-network` bridge network.

The edge client uses:

`http://federated-server:8000`

The server is configured to become healthy before the edge client starts.

### Running the Edge Client

Build the edge-client image:

```powershell
docker compose build edge-client
```

Start the server:

```powershell
docker compose up -d federated-server
```

Run the edge client:

```powershell
docker compose --profile client run --rm edge-client
```

View server logs:

```powershell
docker compose logs --tail 40 federated-server
```

### Automated Testing

Edge-client functionality is tested using `tests/test_edge_client.py`.

The tests cover:

- HTTP request handling.
- Client registration.
- Federated round creation.
- Client update metadata submission.
- Round summary retrieval.
- Round creation failure handling.

The complete project test suite contains 29 passing tests, including the round-completion tests documented in Section 14.

### Integration Scope

The current implementation establishes Docker-based client-server communication and submits federated update metadata. Actual model-weight transfer, local model training, encrypted updates and FedAvg aggregation are separate integration tasks.


## 14. Federated Round Completion

The federated server provides the following endpoint:

`POST /rounds/{round_id}/complete`

This endpoint marks a running federated round as completed after at least one client has submitted update metadata.

### Response and Error Handling

- HTTP 200: Round completed successfully.
- HTTP 404: The specified round does not exist.
- HTTP 409: The round cannot be completed, such as when it has no submitted updates.

The endpoint uses the existing `WorkflowState.complete_round()` method to update the round status and completion timestamp.

### Multi-Client Integration Validation

The integration workflow was tested using two registered edge clients:

| Client | Sample Count |
|---|---:|
| edge-client-1 | 100 |
| edge-client-2 | 150 |
| **Total** | **250** |

Both clients successfully submitted update metadata to the same federated round. The server returned a completed status after the completion request.

The final round summary confirmed:
- Round ID: 1
- Status: completed
- Submitted clients: 2
- Total sample count: 250

### Automated Test Results

The complete test suite was executed using:

`python -m pytest -v`

Result: **29 passed, 1 warning**.

The tests cover API endpoints, edge-client communication, workflow-state management, and round completion.

**Implementation scope:** This integration validates client registration, update metadata exchange, and round lifecycle management. Actual model-weight transfer, FedAvg aggregation, and encrypted model updates remain future implementation tasks.


