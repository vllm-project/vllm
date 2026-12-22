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
| Hybrid attention and Gated DeltaNet (GDN) | ✅ | 🟠<sup>1</sup> | ❌ | 🟠<sup>3</sup> | 🟠<sup>4</sup> | ❌ |
| Mamba2 | ❔ | ❔ | ❔ | ❔ | ❔ | ❌ |

<sup>1</sup> P must provide any [draft context KV](#speculative-decoding) that D needs. For GDN, also match the [recurrent state](#recurrent-state).

<sup>2</sup> One tensor parallel (TP) size must divide the other. Splitting or gathering KV heads requires head-major (`LBHNC`) layout and excludes padded KV pages and NVFP4 KV caches. MLA replicates KV across TP ranks.

<sup>3</sup> Pipeline parallel (PP) sizes can differ if Mooncake can match cache regions by layer across stages. Use equal PP sizes when a packed cache row hides the individual layers.

<sup>4</sup> With prefix caching, set [`mamba_checkpoint_backoff`](mooncake_connector_usage.md#kv_connector_extra_config) to the same value on P and D. Enable it to let D cache the recurrent state at the last prompt checkpoint.

## Transfer Mode Compatibility

| Feature | Request (push) | Layerwise (push) | Pull |
| --- | --- | --- | --- |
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

- Mooncake connector, transfer engine and `transfer_mode`. For pull, leave `transfer_mode` at its default.
- Target model, revision, model dtype and KV cache dtype. Mooncake does not check model identity.
- Logical block size, kernel block size and KV layout for each paired cache group.
- [`kv_lease_duration`](mooncake_connector_usage.md#kv_connector_extra_config), if enabled.

### What can differ between P and D

- Number of KV cache blocks.
- TP, PP and PCP sizes, subject to the restrictions above.
- `layerwise_transfer_interval`, which only P uses.

### Speculative decoding

If D needs projected draft context KV (e.g. DSpark), configure the same drafter on P. Mooncake checks that P can project the required KV but does not check the drafter's identity.

On Qwen3.5, match `num_speculative_tokens` because it changes the GDN convolution state shape. If D reserves one Mamba scratch block per draft token, leave `prefill_skip_draft_verification` disabled on P. Enabling it removes P's scratch blocks even at the same draft depth.

### Recurrent state

Use equal TP sizes for GDN. Layerwise transfer rejects unequal TP sizes for recurrent and ring states. Request and pull can silently copy the wrong GDN state shards.

Match each state component's shape, dtype and byte offset, and allocate the same number of Mamba scratch blocks on both sides. Request and pull can accept incompatible states when the padded page sizes match.
