from fastapi import FastAPI

app = FastAPI(
    title="Privacy-Preserving Federated Swarm Intelligence",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "project": "Privacy-Preserving Federated Swarm Intelligence",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "federated-server",
    }
