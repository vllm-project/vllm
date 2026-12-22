# Cross-Encoder Output Reuse

Cross-Encoder output reuse lets an Encoder load image embeddings computed by
another Encoder from a shared Mooncake Store. Local cache misses read the Store
before encoding; newly computed outputs are published asynchronously. Both paths
use the existing `ECMooncakeConnector` P2P delivery to Prefill.

## Requirements

- A working [disaggregated Encoder](disagg_encoder.md) deployment using
  `ECMooncakeConnector`. See the [Mooncake integration example](../../tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh)
  for the base E/PD configuration.
- Encoder TP=1 and no dynamic LoRA.
- `--mm-processor-cache-gb` greater than zero to preserve content identifiers.
- Mooncake 0.3.12 or later with a running Store. RAM-only and SSD-offload
  deployments use the same embedding format. Configure offloading on the Store
  deployment, with the native restoration buffer sized for the workload.

Shared reuse supports images with contiguous 2D FP16, BF16 or FP32 encoder outputs.
Other modalities use normal encoding; non-contiguous outputs are not published.

## Usage

On each Encoder, add `cross_encoder_cache: true` to the existing producer
`--ec-transfer-config`, preserving its P2P settings:

```json
{
  "ec_connector": "ECMooncakeConnector",
  "ec_role": "ec_producer",
  "ec_connector_extra_config": {
    "cross_encoder_cache": true
  }
}
```

Prefill keeps its existing `ECMooncakeConnector` consumer configuration and does
not need a Store client.

Create a JSON file pointing to an existing Store. For an independently managed
RAM pool, use `standalone-store` with `global_segment_size` set to zero:

```json
{
  "metadata_server": "http://STORE_HOST:2379/metadata",
  "master_server_address": "STORE_HOST:50051",
  "protocol": "tcp",
  "device_name": "",
  "mode": "standalone-store",
  "global_segment_size": 0,
  "local_buffer_size": "4GB"
}
```

Replace the addresses with your Store endpoints and set the path on each Encoder
before starting vLLM:

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json
```

This connects to an existing Store; it does not start the storage services.
For Store setup and tenant configuration, see the
[Mooncake Store guide](mooncake_store_connector_usage.md#prerequisites).

## Configuration

These options belong in the producer's `ec_connector_extra_config`:

| Option | Default | Description |
| --- | --- | --- |
| `cross_encoder_cache` | `false` | Enable shared output reuse. |
| `embedding_cache_prefix` | `""` | Namespace prefix for shared embeddings. |
| `embedding_model_identity` | Configured model path | Override the model field in Store keys. Matching multimodal identifiers are still required. |
| `store_max_put_pool_bytes` | unset | Optional positive byte limit per Encoder on aligned shared-send-pool regions retained by PUT. Excess objects use the original-tensor PUT fallback without waiting for quota. |
| `store_max_pending_bytes` | `2147483648` (2 GiB) | Maximum retained tensor storage for pending publications per Encoder. Must be positive. |
| `store_max_pending_items` | unset (`None`) | Optional positive limit on pending publications per Encoder. Omitted or `null` means no item-count limit; the byte budget still applies. |
| `store_read_buffer_bytes` | `134217728` (128 MiB) | Registered CPU read capacity per Encoder. Must be positive. |

Reads start on demand for images selected by the core Scheduler's encoder
planning for the current step. Images beyond that step's token range, or excluded
by its encoder budget or cache capacity, do not start new Store reads or reserve
restoration capacity. The Store path does not perform a separate prefix selection.
The Scheduler synchronously queries the selected images in a batch before
reserving Encoder cache capacity. Lookup misses continue with the selected local
encoding in that scheduling pass. Only hits reserve
restoration capacity and are sent to the Worker for background GET. The Worker
does not repeat the query. Request arrival does not initiate speculative reads.

The query blocks the Scheduler thread until it returns. Its metadata-only Store
client is initialized lazily over TCP, with no registered payload buffer or GPU
selection, using the same Store configuration and tenant. Negative decisions are
request-scoped and cleared on completion or reset, not cached across requests.
The Store's read lease protects hits against normal eviction while valid;
expired leases or unavailable data still use the existing GET error/miss handling.
Publication still checks whether an immutable object already exists to avoid
redundant PUTs.

Encoders sharing outputs must use the same immutable weights, compatible
preprocessing and matching multimodal identifiers. Use the same configured model
path for automatic identifiers: `embedding_model_identity` alone does not enable
reuse across different paths. Change `embedding_cache_prefix` when replacing
weights in place or changing output-affecting settings. Caller-provided UUIDs
must consistently identify the same input; see [cached inputs](multimodal_inputs.md#cached-inputs).

The removed `store_prefetch`, `store_prefetch_buffer_bytes`, and
`store_prefetch_workers` options must be removed from existing configurations.
They are rejected at startup. Background demand GET and its cache reservations
remain enabled with `cross_encoder_cache`.

## Limitations

- Admitted images are read on background threads. Reuse skips Encoder computation,
  but not preprocessing, P2P delivery or the scheduler's Encoder budget reservation.
- Each admitted image uses its own GET through one registered
  Worker-owned CPU staging pool. Outputs are copied to independent tensors before their
  staging ranges are reused. Admission is bounded by `store_read_buffer_bytes`;
  an individual object larger than this capacity (including its 24-byte header)
  falls back to encoding.
  Staging memory is additional to the Store's `local_buffer_size` and is released
  on healthy shutdown. The first load includes allocation and
  registration costs.
- Publication is best-effort. A request can finish before its outputs reach the
  Store, so concurrent cold requests may still encode the same image.
- Publication budgets count each retained backing storage once across pending
  views. Its charge is released after the last view is safely reclaimed.
  Exceeding a budget skips the write. Store client buffers and the P2P pool
  consume additional memory.
- Cache misses and recoverable read errors fall back to encoding. Recoverable
  publication errors skip the write. Unexpected native errors or unconfirmed
  I/O completion or buffer release can fail the worker.
- Incompatible objects are rejected without replacement; they can trigger
  repeated fallback until evicted.
- An independent Store can retain embeddings across Encoder restarts. Capacity,
  eviction and resilience to Store failures depend on the Store deployment.
- The `protocol:v3` namespace isolates the compact embedding format from older
  cache objects. Encoders using different format versions do not share hits.

## Shared publication staging (candidate)

The producer can reuse its registered P2P staging slab for Store publication.
Model outputs remain in the ordinary Encoder cache. A staged copy is read by
both P2P and Store; the range is recycled only after both readers complete.
Each object has its own range lease: a slow PUT retains only selected object
ranges, so P2P-only siblings are recycled as soon as their sends finish.
Store registers the full slab once with its own engine and reuses a small
registered header table. Publication remains single-threaded and batches up to
128 objects per native call. It retains the existing pending-storage byte budget.

If staging space is unavailable, an object is too large, or Store cannot register
the slab, required P2P delivery continues through its existing fallback and Store
can publish the original tensor. This fallback still registers transient payloads.
Slow PUTs can retain staging ranges until their native readers complete.
Uncertain I/O completion retains the slab and prevents its reuse or shutdown
unregistration. GPU/RDMA performance of this candidate requires device validation.

To bound slow PUTs retaining the shared send pool, set
`"store_max_put_pool_bytes": 1073741824` in `ec_connector_extra_config`
(for example, at most 1 GiB of a 3 GiB pool). Unset preserves existing behavior.
Accounting includes queued and running PUTs and the allocator's aligned object
regions, not the entire registered slab. Safe completion releases the charge;
unconfirmed native I/O retains both the lease and its charge. Objects that do
not fit use the existing original-tensor PUT path after P2P, still subject to
`store_max_pending_bytes`. No quota wait is added to P2P or the main thread.
This limit does not reserve a contiguous P2P allocation, change Store capacity,
or bound original-tensor fallback registrations.
