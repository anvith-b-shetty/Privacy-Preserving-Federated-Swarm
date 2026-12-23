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
