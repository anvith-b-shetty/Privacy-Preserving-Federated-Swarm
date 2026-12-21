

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



