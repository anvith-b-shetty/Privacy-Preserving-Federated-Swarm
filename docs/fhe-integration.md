# BFV Homomorphic Encryption Prototype

## Overview

Fully homomorphic encryption (FHE) allows arithmetic operations to be performed on ciphertext.  A client or aggregator can combine encrypted values without decrypting them first, and the party holding the secret key can later decrypt the result.

The project currently provides a local TenSEAL BFV demonstration in `privacy/fhe_prototype.py`.  It demonstrates encrypted integer-vector storage and element-wise addition.  This is a prototype for understanding the FHE data flow, not a production federated-learning or federated-encryption system.

## Why BFV?

The Brakerski-Fan-Vercauteren (BFV) scheme supports exact arithmetic on integers.  This makes it a suitable fit for the current demonstration, which encrypts small lists of model-weight values and performs element-wise addition.

The implementation does not perform floating-point model training or encrypted FedAvg.  Those capabilities are future work; a real model-parameter integration would also need a scaling or encoding strategy for the project's floating-point weights.

## Installation and Dependencies

The project dependency list includes `tenseal`.  Install project dependencies in an activated Python environment:

```powershell
python -m pip install -r requirements.txt
```

TenSEAL is imported as `tenseal as ts`.  The implementation and tests use the project's active Python environment and require no additional package for BFV encryption beyond TenSEAL.

## Implemented BFV Context and Key Creation

`create_bfv_context()` creates a TenSEAL context using:

- Scheme: `ts.SCHEME_TYPE.BFV`
- Default polynomial modulus degree: `4096`
- Default coefficient modulus bit sizes: `[36, 36, 37]`
- Default plaintext modulus: `1032193`

TenSEAL generates the context's key material.  The returned context is secret-bearing and therefore:

- Contains the public key for encryption.
- Contains the secret key for decryption.
- Is tested with `context.is_public()` returning `False`.

The polynomial modulus degree is restricted by the helper to `4096`, `8192`, or `16384`.  The helper also rejects an empty coefficient-modulus list and a plaintext modulus below `2`.

## Public-Only and Secret-Bearing Context Responsibilities

`create_public_context(secret_context)` copies the original context and calls `make_context_public()`.  This copy:

- Is intended for encryption.
- Reports `is_public() == True`.
- Does not contain the secret key.
- Cannot be used to decrypt a BFV vector.

The original `secret_context` is the only context passed to `decrypt_integer_vector()` for this prototype.  It retains the secret key and can be used for decryption.

These context responsibilities illustrate key separation, but they do not implement secure key distribution or key lifecycle management.

## Integer-Vector Encryption and Decryption

`encrypt_integer_vector(public_context, values)`:

- Rejects an empty sequence.
- Rejects values that are not Python integers.
- Rejects booleans, even though `bool` is a subclass of `int`.
- Creates a TenSEAL `BFVVector` from the supplied values.

`decrypt_integer_vector(encrypted, secret_context)`:

- Rejects a public-only context.
- Passes `secret_context.secret_key()` to TenSEAL decryption.
- Returns a plaintext Python `list[int]`.

## Homomorphic Addition Workflow

`add_encrypted_vectors(first, second)` performs element-wise BFV addition with `first + second`.  It checks the TenSEAL vector sizes and rejects mismatched vectors with `ValueError`.

The complete local workflow is:

1. Create a secret-bearing BFV context.
2. Copy it into a public-only context.
3. Encrypt two lists of integer weights.
4. Add the encrypted vectors without exposing plaintext in the addition operation.
5. Decrypt the sum with the secret-bearing context.

`demonstrate_bfv_addition()` implements this workflow.

## Example Input and Verified Output

The demonstration currently encrypts:

```text
Vector 1: [10, -3, 7, 2]
Vector 2: [4, 8, -5, 11]
```

Its verified decrypted output is:

```text
Decrypted sum: [14, 5, 2, 13]
Expected sum:  [14, 5, 2, 13]
```

The element-wise result is $10+4=14$, $-3+8=5$, $7-5=2$, and $2+11=13$.

## Running the Prototype

From the project root, run:

```powershell
.venv\Scripts\python.exe privacy\fhe_prototype.py
```

The script prints the two plaintext inputs, the decrypted sum, the calculated expected sum, and a prototype status message.

## Running the Unit Tests

The unit-test suite is in `tests/test_fhe_prototype.py` and uses Python's `unittest` module.

Run all nine tests with:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_fhe_prototype -v
```

The tests currently verify:

1. BFV context creation.
2. Public-context creation and secret-key removal.
3. Encryption and decryption of an integer vector.
4. Homomorphic addition of two encrypted vectors.
5. Equality between the decrypted result and the expected element-wise sum.
6. Empty-vector rejection.
7. Rejection of non-integer values.
8. Rejection of mismatched encrypted vector lengths.
9. Rejection of decryption through a public-only context.

## Current Limitations

The existing implementation has the following limitations:

- **Integer-only arithmetic:** BFV is demonstrated with integer vectors. It does not quantize or encrypt real-valued model parameters.
- **Small local vectors:** The prototype does not divide or batch large model parameter arrays.
- **Key distribution:** There is no protocol for distributing public keys to clients or retrieving/using secret keys.
- **Key management:** There is no secure key generation ceremony, storage, rotation, revocation, backup, or threshold secret-sharing design.
- **Network communication:** There are no client/server messages or encrypted payload serialization for remote execution.
- **No FedAvg integration:** The implementation does not read client models, compute weighted averages, or update a global model.
- **No authenticated encryption workflow:** TenSEAL homomorphic encryption is separate from authenticated transport and participant authentication.
- **No noise or parameter-budget management:** There is no federated aggregation-depth analysis or ciphertext parameter lifecycle.
- **Single-process demonstration:** Both encryption and decryption use local objects and contexts.

## Proposed Member 3 Federated-Aggregation Integration

The following items are future integration requirements for Member 3's federated aggregation module.  They are not currently implemented.

1. Define a model-parameter encoding format that converts real FedAvg weights to BFV-compatible integers and back.
2. Centralize or safely coordinate public and secret context creation according to an agreed trust model.
3. Generate public-key material once per appropriate aggregation round and distribute it to participating clients through an authenticated channel.
4. Add serialization/deserialization for encrypted vectors and contexts required by the network protocol.
5. Define vector layout and padding rules so every client sends the same-size parameter representation.
6. Replace the prototype's direct two-vector addition with a validated encrypted aggregation of all participating client updates.
7. Apply FedAvg sample-count weights without reintroducing plaintext model leakage.
8. Decrypt only the final aggregate at an authorized aggregator or through an agreed threshold/trust procedure.
9. Return the encoded aggregate to the FedAvg module in a format that can update the global model.
10. Add malicious-client checks, ciphertext validation, participant authorization, and Byzantine-resistant aggregation appropriate to the system design.
11. Define aggregation-round parameters, plaintext modulus, noise/headroom, maximum participants, and vector-size limits before production use.
12. Add integration tests that use multiple independent client vectors and compare the encrypted aggregate with the plain FedAvg reference result.

## Security Considerations

BFV provides homomorphic arithmetic for valid ciphertexts and configured parameters, but encryption alone does not secure a complete federated system.

Current prototype security boundaries include:

- The public-only context is safe for encryption in the demonstration but has no secret key.
- The secret-bearing context must remain restricted to the authorized decryption party.
- Context and ciphertext objects are stored only in local process memory.
- No remote transport, participant identity, authorization, replay protection, or integrity policy exists.
- A malicious participant could submit invalid values or ciphertexts; the prototype does not verify them.
- The prototype does not protect against information leakage through decryption of intermediate or final aggregates.
- Correct parameter selection, encoding, and decryption policies require broader cryptographic and system review.

Therefore, this prototype is not production-ready federated encryption.  It is suitable for demonstrating BFV integer-vector encryption and homomorphic addition only.
