# MooncakeConnector Compatibility Matrix

For [disaggregated prefilling](disagg_prefill.md), `MooncakeConnector` pushes KV from prefill (P) to decode (D) in [request (default) or layerwise mode](mooncake_connector_usage.md#mode-comparison). With [`MooncakePullConnector`](mooncake_connector_usage.md#pull-mode), D reads KV from P.

✅ Supported · 🟠 Partial support (see notes) · ❌ Not supported · ❔ Not yet validated

## Model Architecture × Capability

Heterogeneous configurations use different settings on P and D. The [transfer mode](#transfer-mode-compatibility) can impose additional limits.

| Model type | Basic P/D | Spec decode | Hetero TP | Hetero PP | [Prefix caching](automatic_prefix_caching.md) | Hetero block size |
| --- | --- | --- | --- | --- | --- | --- |
| Dense Transformers | ✅ | 🟠<sup>1</sup> | 🟠<sup>2</sup> | 🟠<sup>3</sup> | ✅ | ❌ |
| MLA | ✅ | 🟠<sup>1</sup> | 🟠<sup>2</sup> | 🟠<sup>3</sup> | ✅ | ❌ |
| Sparse MLA | ✅ | 🟠<sup>1</sup> | 🟠<sup>2</sup> | 🟠<sup>3</sup> | ✅ | ❌ |
| Hybrid attention and Gated DeltaNet (GDN) | ✅ | 🟠<sup>1</sup> | 🟠<sup>2</sup> | 🟠<sup>3</sup> | 🟠<sup>4</sup> | ❌ |
| Mamba2 | ❔ | ❔ | ❔ | ❔ | ❔ | ❌ |

<sup>1</sup> P must provide any [draft context KV](#speculative-decoding) that D needs. For GDN, also match the [recurrent state](#recurrent-state).

<sup>2</sup> One tensor parallel (TP) size must divide the other. To split or gather KV heads, the cache spec must expose the head dimension. MLA replicates KV across TP ranks. For GDN, use [request or pull](#recurrent-state).

<sup>3</sup> With different pipeline parallel (PP) sizes, each pair of stages transfers only the layers they share. Mooncake matches layers by name, including individually addressable layers in packed rows.

<sup>4</sup> With prefix caching, set [`mamba_checkpoint_backoff`](mooncake_connector_usage.md#kv_connector_extra_config) to the same value on P and D. Enable it to let D cache the recurrent state at the last prompt checkpoint.

## Transfer Mode Compatibility

| Feature | Request (push) | Layerwise (push) | Pull |
| --- | --- | --- | --- |
| Heterogeneous TP for GDN | 🟠<sup>2</sup> | ❌ | 🟠<sup>2</sup> |
| `kv_both` | ✅ | ❌ | ❔ |
| [Prefill context parallelism (PCP)](mooncake_connector_usage.md#prefill-context-parallelism-pcp) | 🟠<sup>5</sup> | 🟠<sup>5</sup> | ❔<sup>5</sup> |
| FULL CUDA graphs on P | Backend-dependent | ❌ | Backend-dependent |
| [HiSparse decoding](mooncake_connector_usage.md#hisparse-decoding-experimental) | 🟠<sup>6</sup> | ❌ | 🟠<sup>6</sup> |

<sup>5</sup> Push supports different PCP sizes with complete KV replicas and one output token on P. For pull, use PCP = 1 on D because the protocol does not distinguish readers by PCP rank.

<sup>6</sup> For HiSparse imports across different cache groups, use sparse MLA with PP = 1 and one kernel block per logical block on both sides.

For [layerwise transfer](mooncake_connector_usage.md#layerwise-limits), use eager execution or PIECEWISE CUDA graphs on P so the per-layer save hooks run. D can use FULL decode graphs.

## Configuration Notes

Set `--decode-context-parallel-size 1` on both sides.

### What must match between P and D

- Mooncake connector, transfer engine and `transfer_mode`. For pull, leave `transfer_mode` at its default. Upgrade P and D together when the handshake format changes.
- Target model, revision, model dtype and KV cache dtype. Mooncake compares the configured weights path or model ID and any explicit revision. It does not inspect the weights.
- Logical and kernel block sizes for each paired layer. At equal TP sizes, the page sizes must also match.
- [`kv_lease_duration`](mooncake_connector_usage.md#kv_connector_extra_config), if enabled.

### What can differ between P and D

- Number of KV cache blocks.
- Physical KV layout when both cache specs expose compatible views of each layer (e.g. `LBHNC` and `LBNHC`).
- TP, PP and PCP sizes, subject to the restrictions above.
- `layerwise_transfer_interval`, which only P uses.

### Speculative decoding

If D needs draft KV from P, match the drafting method, model, revision, auxiliary hidden state layers and draft KV cache dtype. Mooncake does not require a matching drafter on P when D's drafter only reads the target model's KV.

Request and pull transfers do not support extra draft KV layers on P. Layerwise transfer skips them.

On Qwen3.5, match `num_speculative_tokens` because it changes the GDN convolution state shape. In request and pull modes, leave `prefill_skip_draft_verification` disabled on P if D reserves Mamba scratch blocks.

### Recurrent state

For Qwen3.5 GDN, leave ReplaySSM disabled on both sides. vLLM rejects `--use-replayssm` with a KV connector for this model.

Request and pull shard the GDN convolution's Q, K and V channels independently and the recurrent state by value head. Layerwise transfer requires equal TP sizes for all recurrent and ring states.

Match the global shape and dtype of each state component. Request and pull require the same number of Mamba scratch blocks on both sides but do not check the count. Layerwise mode transfers only the running state, so the counts can differ.
