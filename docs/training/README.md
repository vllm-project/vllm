# Training and Reinforcement Learning (RL)

vLLM is widely used as the high-throughput rollout and teacher-scoring engine for post-training workflows including RLHF, GRPO, Online DPO, and on-policy distillation.

## Where vLLM Fits in the RL Loop

A reinforcement learning (RL) rollout collects model-generated completions or interactions for training. vLLM generates these rollouts using the current policy; an external training framework evaluates them and updates the policy.

```text
Training framework                          vLLM
------------------                          ----
Send prompts and sampling settings -------> Generate rollouts
Compute rewards, advantages, and loss <---- Return tokens and rollout artifacts
Optimize the policy
Synchronize updated policy weights ------> Load weights for subsequent generation
```

vLLM provides the inference side of this loop, not a complete RL training system. Policy optimization, backpropagation, environment and reward orchestration, and decisions about acceptable sample staleness belong to the training framework. vLLM can also run supported reward models for inference; it does not orchestrate the reward pipeline.

## Capabilities at a Glance

- **Rollout generation and teacher scoring**: Generate completions and expose [rollout artifacts](rollout_artifacts/README.md), including sampling masks, MoE routing information, and teacher logprobs.
- **Policy weight synchronization**: [Load updated trainer weights](weight_updates/README.md) into a running inference engine. The trainer, not vLLM, computes the gradient updates.
- **GPU memory handoff**: Use [Sleep Mode](../features/sleep_mode.md) to release most inference GPU memory between rollout and training phases in colocated deployments.
- **Generation coordination**: [Pause and resume generation](async_rl.md) around weight updates or integrate with an external asynchronous RL workflow. The framework remains responsible for scheduling training and managing sample staleness.

Availability and requirements vary by model, hardware, backend, and training framework; check the linked guides for each capability.

## Start Here

| Your goal | Starting point |
| --- | --- |
| Run GRPO or another supported online trainer | [TRL integration](trl.md), which links to the upstream training guides. The training framework runs optimization; vLLM generates completions. |
| Integrate a custom trainer | [Weight Updates](weight_updates/README.md) for backend selection and trainer/engine integration. |
| Share GPUs between training and rollout generation | [TRL colocate mode](trl.md#colocate-mode) and [Sleep Mode](../features/sleep_mode.md) for memory handoff and wake-up requirements. |
| Coordinate generation with asynchronous training | [Async Reinforcement Learning](async_rl.md) for pause/resume behavior, weight versions, and the async RLHF example. |

To test weight synchronization independently of a training algorithm, use the [HTTP NCCL example](../../examples/rl/rlhf_http_nccl.py). It requires three GPUs and demonstrates transferring weights and generating with them, not a complete GRPO training run.
## Required: `VLLM_SERVER_DEV_MODE=1` for the HTTP Server

`vllm serve` registers its RL control endpoints only when `VLLM_SERVER_DEV_MODE=1` is set. These include `/pause`, `/resume`, `/init_weight_transfer_engine`, `/start_weight_update`, `/update_weights`, `/finish_weight_update`, `/sleep`, `/wake_up`, and `/reset_prefix_cache`. Without it, these endpoints do not exist and return 404. RL training against a vLLM HTTP server therefore requires `VLLM_SERVER_DEV_MODE=1`. Using the `LLM` class in-process does not go through these endpoints and does not need it.

These endpoints have no authentication, and `--api-key` does not protect them. Keep the server reachable only from the trainer and other trusted hosts on a private network. See [Minimize Exposed Endpoints](../usage/security.md#1-minimize-exposed-endpoints).

## Quick Routing Guide (Task → Doc)

| What you want to do | Document | Key Flags / APIs |
| --- | --- | --- |
| Synchronize updated trainer weights into a running vLLM engine (IPC, NCCL, M2N, Sharded RDT, Sharded NIXL, ModelExpress) | [Weight Updates](weight_updates/README.md) | `--weight-transfer-config`, `VLLM_RELOAD_MODE` |
| Sync weights over HTTP without installing or importing vLLM in the trainer process | [Trainer Without Importing vLLM (HTTP-Only)](weight_updates/README.md#trainer-without-importing-vllm-http-only) | `VLLM_SERVER_DEV_MODE=1`, `/init_weight_transfer_engine`, `/update_weights` |
| Understand in-place weight reload vs. layerwise reload & online quantization (QeRL) | [Direct Weight Reload](weight_updates/direct_reload.md) / [Layerwise (Re)loading](weight_updates/layerwise.md) | `VLLM_RELOAD_MODE=auto\|direct\|layerwise` |
| Verify that a weight update landed identically on every rank | [Weight Checker](weight_updates/weight_checker.md) | SHA-256 parameter digest check |
| Export rollout artifacts to the trainer (MoE routing, sampling masks, teacher top-K logprobs) | [Rollout Artifacts](rollout_artifacts/README.md) | `--enable-return-routed-experts`, `prompt_logprob_token_ids` |
| Overlap rollout generation and training (async RL / one-off pipelining) | [Async Reinforcement Learning](async_rl.md) | `pause_generation`, `resume_generation`, `weight_version` |
| Recover crashed rollout replicas from a live peer & rebuild NCCL transfer groups | [Rollout Fault Tolerance](fault_tolerance.md) | `--load-format modelexpress`, `/update_weight_version`, `trainer_init` |
| Integrate vLLM with Hugging Face TRL | [Transformers Reinforcement Learning (TRL)](trl.md) | `use_vllm=True`, `vllm_mode` |

## Related Features Across vLLM

These capabilities live under `docs/features/` because they also serve general inference, but are frequently used in RL and post-training setups:

- **[Sleep Mode](../features/sleep_mode.md)**: Free GPU memory (weights and KV cache) between rollout and training phases in colocated RL.
- **[Peer-to-Peer Weight Loading](../features/peer_weight_loading.md)**: Pull post-processed GPU weight shards directly from a live serving peer over RDMA/NVLink (`--load-format modelexpress`) for fast replica scaling and crash recovery.
- **[Batch Invariance](../features/batch_invariance.md)**: Reduce train–inference numerical mismatch by making rollout outputs invariant to batching.
- **[Online Quantization](../features/quantization/online.md)**: Quantize full-precision trainer weights on the fly during [direct](weight_updates/direct_reload.md#online-quantization) or [layerwise](weight_updates/layerwise.md#layerwise-loading-with-online-quantization) reload.
- **[Hidden State Extraction](../features/speculative_decoding/extract_hidden_states.md)**: Export per-token hidden states via a connector for training speculative-decoding draft models (e.g., EAGLE).

## Open-Source RL Libraries Using vLLM

The following open-source RL libraries use vLLM for fast rollouts (sorted alphabetically and non-exhaustive):

- [Cosmos-RL](https://github.com/nvidia-cosmos/cosmos-rl)
- [ms-swift](https://github.com/modelscope/ms-swift/tree/main)
- [NeMo-RL](https://github.com/NVIDIA-NeMo/RL)
- [Open Instruct](https://github.com/allenai/open-instruct)
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)
- [PipelineRL](https://github.com/ServiceNow/PipelineRL)
- [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl)
- [SkyRL](https://github.com/NovaSky-AI/SkyRL)
- [TRL](https://github.com/huggingface/trl) (see [TRL integration guide](trl.md))
- [Unsloth](https://github.com/unslothai/unsloth)
- [verl](https://github.com/volcengine/verl)
