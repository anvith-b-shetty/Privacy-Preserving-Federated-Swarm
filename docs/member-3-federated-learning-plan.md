# Member 3 – Federated Learning & FedAvg Algorithm

## 1. Project Role

**Team Role:** Member 3 – Federated Learning & FedAvg Algorithm

**Project:** Privacy-Preserving Federated Swarm Intelligence

**Primary Responsibility:** Develop the federated learning aggregation module using the Federated Averaging (FedAvg) algorithm.

## 2. Objective

To implement a server-side aggregation mechanism that combines model updates received from multiple edge clients into a single global model without collecting their raw training data.

## 3. Key Responsibilities

1. Understand the fundamentals of Federated Learning.
2. Study and implement the FedAvg algorithm.
3. Receive local model updates from participating clients.
4. Perform weighted averaging based on the number of local training samples.
5. Generate and distribute the updated global model.
6. Coordinate with the edge-client developer to define compatible interfaces.
7. Integrate the aggregation module with privacy and security modules.
8. Write unit tests and evaluate aggregation correctness.

## 4. Technology Stack

- Python
- PyTorch
- NumPy
- Federated Averaging (FedAvg)
- Pytest

## 5. Proposed Module Structure

```text
server/
├── fedavg.py
├── aggregation.py
└── coordinator.py

tests/
└── test_fedavg.py
```

- **fedavg.py:** Implements the weighted averaging algorithm.
- **aggregation.py:** Validates and combines client model updates.
- **coordinator.py:** Coordinates federated training rounds and global model distribution.
- **test_fedavg.py:** Tests aggregation logic and expected outputs.

## 6. FedAvg Algorithm

FedAvg combines local model updates using a weighted average based on the number of training samples held by each client.

**Formula:**

\[
W_{global} = \sum_{k=1}^{K} \frac{n_k}{N} W_k
\]

Where:

- \(W_{global}\) = Updated global model parameters.
- \(W_k\) = Model parameters received from client k.
- \(n_k\) = Number of local training samples at client k.
- \(N\) = Total training samples across participating clients.
- \(K\) = Number of participating clients.

The aggregation is performed element-wise across corresponding model parameter tensors.

## 7. Four-Week Individual Development Plan

**Working Schedule:** Monday to Saturday (6 days per week).

### Week 1 – Research and Design
- Study Federated Learning concepts.
- Understand the FedAvg algorithm.
- Review the existing project architecture.
- Identify the interface required to receive client updates.
- Design the server-side aggregation workflow.

### Week 2 – FedAvg Implementation
- Create the FedAvg module.
- Implement weighted averaging.
- Handle updates from multiple clients.
- Add input and parameter validation.
- Write unit tests for aggregation.

### Week 3 – Server Coordination and Integration
- Develop the federated training coordinator.
- Integrate aggregation with client-side training.
- Implement global model update and distribution.
- Coordinate with privacy and security team members.
- Perform integration testing.

### Week 4 – Testing and Evaluation
- Test aggregation with multiple simulated clients.
- Evaluate global model performance.
- Check training accuracy and loss.
- Fix integration issues.
- Complete technical documentation.
- Prepare the final demonstration.

## 8. Expected Deliverables

1. Functional FedAvg implementation.
2. Server-side aggregation module.
3. Federated training coordinator.
4. Unit tests for aggregation.
5. Integration with edge clients.
6. Technical documentation and test results.

## 9. Expected Outcome

A working federated aggregation module that combines model updates from multiple clients using FedAvg while keeping raw client training data local.

## 10. Individual Contribution

My individual contribution focuses on the server-side federated learning component, including the implementation of the FedAvg algorithm, weighted model aggregation, coordination of federated training rounds, testing, and integration with other project modules.