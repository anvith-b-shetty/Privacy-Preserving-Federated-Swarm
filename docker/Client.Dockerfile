FROM python:3.11-slim

WORKDIR /app

# Install NumPy first
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 numpy

# Install CPU-only PyTorch
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 torch --index-url https://download.pytorch.org/whl/cpu

COPY clients ./clients
COPY shared ./shared

CMD ["python", "-m", "clients.edge_client"]
