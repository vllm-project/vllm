# Weight Checker

The Weight Checker verifies that an RL weight update landed on every rank. It
hashes each model parameter with SHA-256 by default, so a caller can save the original
digests, reset the weights, transfer them back, and confirm they match.

To also check generated outputs before and after an update, see
[Verifying a New Model Without a Trainer](README.md#verifying-a-new-model-without-a-trainer).

Enable it with `VLLM_SERVER_DEV_MODE=1`. All operations use
`POST /weight_checker`:

| Request | Response |
| --- | --- |
| `{"action": "checksum"}` | `{"checksums": {key: sha256_hex}}` |
| `{"action": "checksum", "model": "both"}` | `{"checksums": {"dp0:...": sha256_hex, "draft:dp0:...": sha256_hex}}` |
| `{"action": "reset"}` | `{"status": "reset"}` |
| `{"action": "compare", "baseline": {key: sha256_hex}}` | `{"match": bool, "mismatches": [key]}` |

All three actions accept `"model": "target"` (default), `"draft"`, or `"both"`.
Target keys use `dp{dp}:pp{pp}:pcp{pcp}:tp{tp}:{tensor_name}`, and draft keys
use a `draft:` prefix (`both` is the union of both maps). Under pipeline
parallelism, draft keys come from the last target stage.

Invalid requests (such as non-object payloads, an unknown `model`, or `compare`
without `baseline`) return HTTP 400. A `draft`/`both` request without a resident
draft, or a `draft`/`both` reset under PP > 1, without a backend supporting draft
updates, or with a drafter that has derived state, returns HTTP 409. Every worker
is checked before any weight changes, so a 409 leaves all weights untouched.

## GPU-native BLAKE3 checksums

Pass `"hash_algorithm": "blake3"` to use BLAKE3-256. Contiguous CUDA and ROCm
parameters are hashed on the GPU and only their 32-byte digests are copied to
the host. CPU and other backends use the same BLAKE3 format, including dtype,
shape, and logical tensor bytes. Non-contiguous parameters use the CPU path.

```bash
curl -X POST "$URL/weight_checker" -H 'Content-Type: application/json' \
  -d '{"action":"checksum","hash_algorithm":"blake3"}' > baseline.json

curl -X POST "$URL/weight_checker" -H 'Content-Type: application/json' \
  -d "{\"action\":\"compare\",\"hash_algorithm\":\"blake3\",\"baseline_hash_algorithm\":\"blake3\",\"baseline\":$(jq .checksums baseline.json)}"
```

The checksum response includes `hash_algorithm` when explicitly requested.
For `compare` or `/finish_weight_update`, pass `baseline_hash_algorithm` from
the saved response. An untagged baseline uses SHA-256. Mismatched algorithms
are rejected before comparing or finishing the update.

## Shared weights and reset scope

Drafters that borrow target weights (e.g. embeddings or LM head) expose those
parameters in checksums, and `reset` zeroes visible parameters in place across
aliases. Keep inference paused until all affected weights are restored:

| Reset selection | Weights cleared | Recovery |
| --- | --- | --- |
| `target` | All visible target weights (including shared) | Transfer target weights; draft aliases reflect restored values. |
| `draft` | All visible draft weights (including shared) | Transfer draft weights (include shared weights, or restore them via target update). |
| `both` | All visible target and draft weights | Finish target transfer first, then transfer draft-private weights. |

`draft_lm_head_quantization` copies are refreshed in place after target or draft
updates. Drafters with model-specific derived state (`refresh_derived_weights`)
that refreshes only after target updates reject `draft` and `both` resets with
HTTP 409.

## RL weight-update check

```bash
set -euo pipefail

URL=http://localhost:8000
MODEL=target  # Use "draft" or "both" for a resident drafter with PP=1.

# 1. Pause serving and save the original digests.
curl --fail-with-body -X POST "$URL/pause?mode=abort"
curl --fail-with-body -X POST "$URL/weight_checker" -H 'Content-Type: application/json' \
  -d "{\"action\":\"checksum\",\"model\":\"$MODEL\"}" > baseline.json

# 2. Zero the selected weights.
curl --fail-with-body -X POST "$URL/weight_checker" -H 'Content-Type: application/json' \
  -d "{\"action\":\"reset\",\"model\":\"$MODEL\"}"

# 3. Transfer the original weights (/start_weight_update or
#    /start_draft_weight_update -> /update_weights -> /finish_weight_update).
#    For "both", finish the target transfer before starting the draft transfer.

# 4. Resume only after a successful comparison.
if jq --arg model "$MODEL" '{action:"compare", model:$model, baseline:.checksums}' \
  baseline.json | curl --fail-with-body -X POST "$URL/weight_checker" \
  -H 'Content-Type: application/json' -d @- | jq -e '.match == true'; then
  curl --fail-with-body -X POST "$URL/resume"
else
  echo "Weight verification failed. Keep inference paused and restore the weights." >&2
  exit 1
fi
```

For a target-only update, you can also pass the saved target baseline directly
to `/finish_weight_update` (or bind `baseline` to
`HTTPVLLMWeightSyncClient.finish_weight_update` so `trainer.send_weights()`
raises `RuntimeError` on mismatch):

```bash
jq '{baseline: .checksums}' baseline.json | \
  curl --fail-with-body -X POST "$URL/finish_weight_update" \
    -H 'Content-Type: application/json' -d @- | jq -e '.match == true'
```

## Limitations

- Stay paused from `checksum` to `compare`: weights are invalid after `reset`,
  and EPLB moves experts while serving.
- A request covers only engines managed by the API server it reaches; under
  `--data-parallel-external-lb`, call each API server.
- Checksum covers model parameters and can miss ordinary buffers or LoRA
  adapters.
- Draft resets require `pipeline_parallel_size == 1` and a weight transfer
  backend supporting draft updates.
- CPU backends that repack linear weights hide them from the checker.
- compressed-tensors online transforms and MoE weights padded beyond checkpoint
  shape (DeepEP hidden size, MXFP4) can report mismatches.
- `--offload-backend prefetch` is not supported.
- SHA-256 and the BLAKE3 CPU fallback copy weight data to the host. Keep checksum
  requests outside latency-sensitive serving paths.
