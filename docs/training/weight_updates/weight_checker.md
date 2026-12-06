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
| `{"action": "reset"}` | `{"status": "reset"}` |
| `{"action": "compare", "baseline": {key: sha256_hex}}` | `{"match": bool, "mismatches": [key]}` |
| `{"action": "update_attempt_id"}` | `{"update_attempt_id": id}` |
| `{"action": "compare", "baseline": {key: sha256_hex}, "update_attempt_id": id}` | `{"match": bool, "mismatches": [key], "update_attempt_id": id}` |

Keys have the form `dp{dp}:pp{pp}:pcp{pcp}:tp{tp}:{tensor_name}`, so each
shard is checked separately. All actions cover the target model's parameters,
which is what weight loading writes. `reset` zeroes them. The caller holds the
baseline. Invalid requests return HTTP 400.

## Bind a verdict to a weight snapshot

Pause serving and wait for every target rank to finish updating. Fetch
`update_attempt_id`, then pass it with `compare` and the candidate's baseline.
The ID covers the workers managed by that API server. A changed or unavailable
snapshot returns HTTP 409. Tracked writes invalidate the previous ID even if
`weight_version` and the bytes stay the same. The legacy `compare` and
`finish_weight_update` checks provide content verdicts only.

The controller serializes writers and confirms transfer completion. When reusing
a saved passing verdict, re-read the ID from the same server and hold write
exclusion through release. The controller also tracks direct and custom writes
that bypass vLLM's update entry points.

The custom `update_weights_from_ipc` RPC leaves the ID unavailable, because
checkpoint-engine 0.4.2 can return normally after a final-bucket failure.
Sleep and discarding weights also leave the ID unavailable until a successful
tracked write. A draft-only update preserves target snapshot unavailability.
Snapshot IDs are unavailable with EPLB (including Elastic EP),
`ipc_cache`, and Engram with DP shared memory.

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
