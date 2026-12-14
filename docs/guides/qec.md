# Quantum error correction code generation and decoding

This example follows [`example.ipynb`](../../examples/qec/example.ipynb) to generate a quantum error-correction code remotely, display its circuit diagram, and decode the generated syndrome samples through MB Cloud.

## Notebook workflow

Open [`example.ipynb`](../../examples/qec/example.ipynb) and run its cells in order. The notebook:

1. Submits a encoding-generation job for `surface_code:rotated_memory_x` with distance 7, 7 rounds, the configured noise parameters, and 1095 shots.
2. Waits for the generation job to complete and downloads its ZIP archive. The archive includes `model.npz`, `model.dem`, `circuit.stim`, `circuit.svg`, `syndromes.npy`, `expected_observables.npy`, and metadata.
3. Displays the generated circuit diagram from `circuit.svg`.
4. Reads the generated decoder model, syndrome samples, and reference observables from the archive, then submits them with `MBCloudClient.decode()` for remote Relay decoding.
5. Waits for the decoding job and reports the converged shot count and logical failures among converged shots.

The generated `model.npz` follows the sparse matrix schema accepted by `MBCloudClient.decode()`. `syndromes.npy` contains the detector events, and `expected_observables.npy` provides the reference labels used to calculate logical failures. Both arrays are generated from the same circuit and noise parameters as the decoder model.

## Decode with Relay batch mode

The notebook uses the default per-syndrome `decode()` interface. To request Relay's `decode_batch()` interface, change its decoding call to:

```python
decoding_job = client.decode(
    model=model_npz,
    syndromes=syndromes,
    expected_observables=expected_observables,
    decoder_type="relay-bp",
    code_task="surface_code:rotated_memory_x",
    decode_batch=True,
)
```

`decoder_type` and `code_task` are required for every decode request. Currently,
`decoder_type` accepts only `"relay-bp"`; the server chooses an available CPU or
GPU worker. `code_task` identifies
the code family and task associated with the input data.
