# Weight Checker

The Weight Checker verifies that an RL weight update landed on every rank. It
hashes each model parameter with SHA-256, so a caller can save the original
digests, reset the weights, transfer them back, and confirm they match.

To also check generated outputs before and after an update, see
[Verifying a New Model Without a Trainer](README.md#verifying-a-new-model-without-a-trainer).

Enable it with `VLLM_SERVER_DEV_MODE=1`. All operations use
`POST /weight_checker`:

| Request | Response |
| --- | --- |
| `{"action": "checksum"}` | `{"checksums": {key: sha256_hex}}` |
| `{"action": "checksum", "canonical": true}` | `{"checksums": {key: sha256_hex}, "canonical": true}` |
| `{"action": "reset"}` | `{"status": "reset"}` |
| `{"action": "compare", "baseline": {key: sha256_hex}}` | `{"match": bool, "mismatches": [key]}` |
| `{"action": "compare", "baseline": {key: sha256_hex}, "canonical": true}` | `{"match": bool, "mismatches": [key], "canonical": true}` |
| `{"action": "snapshot"}` | `{"status": "snapshot"}` |
| `{"action": "compare_snapshot", "allow_quant_error": bool}` | `{"match": bool, "mismatches": [key], "details": {...}, "comparison_mode": "snapshot", "allow_quant_error": bool}` |

Keys have the form `dp{dp}:pp{pp}:pcp{pcp}:tp{tp}:{tensor_name}`, so each
shard is checked separately. All actions cover the target model's parameters,
which is what weight loading writes; `reset` zeroes them. Default `checksum`
and `compare` keep no server state, so the caller holds the baseline. Invalid
requests return HTTP 400.

## Low-precision weight checks

For quantized models (currently block-scaled FP8 linear and MoE layers with
FP32, E8M0, or DeepGEMM packed `int32` UE8M0 scales), two opt-in modes handle
representation and requantization differences:

- **Canonical dequantized checksums (`"canonical": true`)**: Keeps the
  stateless checksum map contract while streaming block-FP8 `(weight,
  weight_scale_inv)` pairs through their canonical BF16 dequantized values.
  Equivalent scale encodings (for example FP32 vs. E8M0 vs. packed `int32`
  UE8M0) produce identical digests; scale parameters are folded into their
  parent weight key.
- **Snapshot ULP comparison (`action="snapshot"` + `action="compare_snapshot"`)**:
  Captures a host `mmap`-backed reference snapshot on each worker (released
  automatically once `compare_snapshot` passes) and compares chunks in
  dequantized space. With `"allow_quant_error": true`, block-FP8 elements
  within the combined two-sided FP8 ULP bound pass while NaNs, corruption, and
  any difference on unquantized parameters still fail.

Unsupported packed quantization methods (such as NVFP4, MXFP4, Marlin-repacked
FP8, or TP-split block-FP8 MoE scales) raise `NotImplementedError` in canonical
and snapshot modes rather than silently comparing raw bytes.

## RL weight-update check

```bash
URL=http://localhost:8000

# 1. Stop serving, then save the original digests.
curl -X POST "$URL/pause?mode=abort"
curl -X POST $URL/weight_checker -H 'Content-Type: application/json' \
  -d '{"action":"checksum"}' > baseline.json

# 2. Zero the weights.
curl -X POST $URL/weight_checker -H 'Content-Type: application/json' \
  -d '{"action":"reset"}'

# 3. Transfer the original weights with start_weight_update and update_weights.

# 4. Finish with the baseline; expect "match": true and empty "mismatches".
curl -X POST $URL/finish_weight_update -H 'Content-Type: application/json' \
  -d "{\"baseline\":$(jq .checksums baseline.json)}"

curl -X POST $URL/resume
```

`POST /weight_checker` with `{"action": "compare", "baseline": ...}` runs the
same comparison without finishing an update.

With a trainer-side weight transfer engine, which finishes the update inside
`send_weights()`, bind the baseline to the HTTP client. `finish_weight_update`
then raises `RuntimeError` on a mismatch:

```python
from functools import partial

client = HTTPVLLMWeightSyncClient(URL)
client.finish_weight_update = partial(client.finish_weight_update, baseline=baseline)
trainer = WeightTransferTrainerFactory.trainer_init(init_info, client=client, source=source)
trainer.send_weights()
```

## Limitations

- Stay paused from `checksum` to `compare`: the weights are invalid between
  `reset` and the transfer, and EPLB moves experts while serving.
- A request covers the engines managed by the API server it reaches. With
  several API servers (for example `--data-parallel-external-lb`), send it to
  each one.
- Buffers, draft models and LoRA adapters are not checked.
- CPU backends that repack linear weights hide them from the checker.
- compressed-tensors online transforms are not supported: their Hadamard
  weights are normalized once per storage, so restored copies differ.
- MoE weights padded beyond the checkpoint shape (DeepEP hidden size, MXFP4)
  keep uninitialized padding, so `compare` reports them as mismatches.
- The engine must be awake: sleep levels 1 and 2 release the weight memory.
- `--offload-backend prefetch` is not supported: parameters point at staging
  buffers, not the offloaded weights.
- Hashing copies every weight to CPU, so keep it off latency-sensitive paths.
