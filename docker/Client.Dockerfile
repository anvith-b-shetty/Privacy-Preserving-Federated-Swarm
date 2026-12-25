FROM python:3.11-slim

WORKDIR /app

COPY clients ./clients

CMD ["python", "-m", "clients.edge_client"]
