# KV Identity

Engines that exchange KV cache blocks, through NIXL disaggregated prefill or a shared offloading tier, must compute the same KV bytes for the same token ids. The KV identity is one value per engine that says so: engines with equal identities compute the same KV for the same token ids, up to floating-point rounding order. This holds as long as the engines run the same vLLM and Transformers versions and the weights are what the identity records: see [Code](#code) and [Weights](#weights).

The identity covers the target model:

| Component | Content |
| - | - |
| `weights` | Digest of the checkpoint files the model was loaded from: each file's path in its checkpoint folder and its SHA-256 |
| `config` | Digest of the model, attention and KV cache configuration that changes the KV: the model's Hugging Face config after `hf_overrides`, the generation config, dtype, quantization, `max_model_len`, `cache_dtype`, `kv_cache_dtype_skip_layers`, the Mamba cache dtypes and the sparse-attention indexer dtypes, among others. It is taken at startup, before memory auto-fit lowers `max_model_len` |

Settings that change only placement or rounding order are not part of it, so engines may still differ in them: tensor parallel size, block size, KV cache layout, the attention backend and its kernel settings, compilation and CUDA graph settings, memory limits, the scheduler, and the speculative decoding configuration. Neither is `enable_mm_embeds`, which multimodal KV consumers turn on to accept embedding inputs. NIXL checks layout, block size and the draft model itself. The offloading tiers keep files apart by block size and canonical pages by format, so engines that share direct pages must use the same KV cache layout. Settings left on `auto`, such as `indexer_kv_dtype`, count as `auto`, even though engines on different hardware can resolve them to different values.

## Weights

For a model in the Hugging Face cache, the SHA-256 of each weight file is known from the cache layout, so identifying the weights costs nothing at startup. A local copy of the same files has the same identity.

Weights outside the Hugging Face cache are identified by their path, resolved commit and load format, which cannot tell two checkpoints at the same path apart; a branch such as `main` counts as the commit it resolved to. Pass `--kv-identity-hash-local-weights` to hash them instead. One worker hashes them in the background while the weights load, so the hash mostly reads what the load already brought into memory; startup waits only for whatever hashing outlasts the load. The `weights_source` component says which applies: `hf_cache`, `hashed`, `path`, or `dummy` for `--load-format dummy`.

Weights loaded by the Run:ai streamer, Tensorizer, ModelExpress and sharded-state loaders are always identified by path, and a Tensorizer checkpoint by the `tensorizer_uri` it was read from.

When `model`, `model_weights` or `tensorizer_uri` is a relative local path, the identity uses its absolute path from the launch directory and preserves symlink names.

## Code

The identity does not cover the code that computes the KV, so engines on different vLLM or Transformers versions can have equal identities. The `config` component covers the configuration that Transformers parses, but not the Transformers code that multimodal models run: their input processors and parts of some encoders. NixlConnector checks the vLLM version in its handshake as well, but not the Transformers version. The offloading tiers check neither: after an upgrade they keep serving the blocks stored before it, and P2P peers on different versions connect.

## Reading the identity

- `GET /kv_identity` returns the current identity and its components for each data-parallel rank, so a mismatch names its cause:

```json
{
  "0": {
    "kv_identity": "5c1e...",
    "components": {
      "weights": "9f2a...",
      "config": "77b0...",
      "weights_source": "hf_cache"
    }
  }
}
```

The `kv_identity` label of `vllm:cache_config_info` carries the identity the engine started with, and the engine logs the identity and its components whenever it changes.

Equal identities are necessary for a router to pair two engines, but not sufficient: NIXL pairs must also run the same vLLM version and match the other settings in [What must match between P and D](nixl_connector_compatibility.md#what-must-match-between-p-and-d).

## How the connectors use it

- **NixlConnector** adds the identity to its handshake compatibility hash, so engines with different identities refuse to pair. `"enforce_handshake_compat": false` in `kv_connector_extra_config` turns off the whole check, the identity included. See [What must match between P and D](nixl_connector_compatibility.md#what-must-match-between-p-and-d).
- **OffloadingConnector** adds the identity to the storage namespace of its secondary tiers and to the P2P peer fingerprint, so engines with different identities neither read each other's files nor connect as P2P peers.

The identity errs toward mismatching: configuration fields count unless known not to change the KV, so two engines whose KV is compatible can still have different identities. NIXL and P2P then refuse the connection, rather than only missing the cache.

## Weight changes

The identity follows weights changed at runtime. While the engine cannot identify its weights, the identity is `unknown-<random>`, which matches no other engine; `weights_source` is then `unknown`.

| Change | Identity |
| - | - |
| `reload_weights` from files, with no `weights_iterator` | Identified by the files, when they are in the Hugging Face cache or hashed with `--kv-identity-hash-local-weights` and every weight was reloaded; otherwise unknown |
| `reload_weights` with a `weights_iterator`, `reset_weights`, sleep level 2 | Unknown |
| A weight update, from `start_weight_update` to `finish_weight_update` | Unknown |
| `finish_weight_update` with a `weight_version`, or `update_weight_version` | The last files loaded and the version; `weights_source` is `weight_version` |
| Sleep level 1, draft model updates | Unchanged |

A weight version identifies the weights only as well as the caller assigns it: engines that loaded the same files and set the same version match, so use a version for exactly one set of weights. Setting a version while a weight update is incomplete does not change the identity.

With a KV connector, before publishing a new identity the engine resets the caches computed with the previous weights: the prefix cache, which preempts running requests, the connector's cache, and the encoder cache. If the reset fails, for example while requests wait for KV from a remote instance, the identity stays unknown until the next weight change or version. Then:

- NixlConnector advertises the new identity in its handshake, and instances check each other again before their next transfer.
- OffloadingConnector stores and looks up files under the new identity, and P2P peers reconnect and are checked again. While the identity is unknown, secondary tiers are neither read nor written.

Change weights while generation is paused, as in the RL weight-transfer API, so that no KV is computed while the weights change. Methods of a custom `--worker-extension-cls` that change weights are not detected: pause generation, change the weights, and set the weight version before resuming.

The identity assumes that LoRA adapters do not change under the same name and path, since cached KV is keyed by them.
