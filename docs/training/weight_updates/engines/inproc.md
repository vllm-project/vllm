# Inproc Engine

The `inproc` engine is for a trainer that runs the vLLM worker in its own process, such as one `LLM` per trainer rank with `distributed_executor_backend="external_launcher"`. The trainer hands its tensors to the worker by reference—nothing is exported or sent over a network.

## When to Use Inproc

- The trainer and the vLLM worker are the **same process** (`external_launcher`, or `uni` with `VLLM_ENABLE_V1_MULTIPROCESSING=0`). The engine raises at startup otherwise.
- With the worker in another process on the same GPU, use [IPC](ipc.md); on other GPUs, use [NCCL](nccl.md).

On CUDA, vLLM temporarily disables PyTorch's cuDNN SDPA backend during worker calls and restores the trainer's setting afterward. The setting is process-wide, so trainer threads running attention concurrently with the worker also see cuDNN SDPA disabled.

## How It Works

Every trainer rank drives its own `LLM` through `LLMWeightSyncClient`, so every rank is a sender. `send_weights()` calls `start_weight_update`, passes the source's `iter_full()` to `update_weights`, and calls `finish_weight_update`. The worker loads the tensors with `model.load_weights` as the iterator yields them, so like any other backend an update reloads [directly](../direct_reload.md) by default and must include every weight. Each rank passes full tensors; vLLM shards them for its tensor parallel rank.

## Examples

### With `ModuleSource`

```python
from vllm import LLM
from vllm.distributed.weight_transfer import (
    LLMWeightSyncClient,
    ModuleSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.inproc_engine import InprocTrainerInitInfo

llm = LLM(
    model=model_name,
    tensor_parallel_size=tp_size,
    distributed_executor_backend="external_launcher",
    weight_transfer_config={"backend": "inproc"},
    enable_sleep_mode=True,
)
engine = WeightTransferTrainerFactory.trainer_init(
    InprocTrainerInitInfo(rank=rank),
    client=LLMWeightSyncClient(llm),
    source=ModuleSource(policy),
)

for step in range(num_steps):
    llm.sleep(level=2)
    train_one_step(policy)
    llm.wake_up(tags=["weights"])
    engine.send_weights()
    llm.wake_up(tags=["kv_cache"])
    llm.reset_prefix_cache()
    llm.reset_encoder_cache()  # multimodal models
    outputs = llm.generate(prompts, sampling_params)
```

### With a Custom Iterator

You can also bypass the trainer-side engine and pass your own `(name, tensor)` iterator directly to `llm.update_weights`:

```python
from vllm import LLM

llm = LLM(
    model=model_name,
    tensor_parallel_size=tp_size,
    distributed_executor_backend="external_launcher",
    weight_transfer_config={"backend": "inproc"},
    enable_sleep_mode=True,
)
llm.init_weight_transfer_engine({"init_info": {}})

for step in range(num_steps):
    llm.sleep(level=2)
    train_one_step(policy)
    llm.wake_up(tags=["weights"])
    llm.start_weight_update()
    llm.update_weights(
        {"update_info": {"weights": iter_transformed_weights(policy)}}
    )
    llm.finish_weight_update()
    llm.wake_up(tags=["kv_cache"])
    llm.reset_prefix_cache()
    llm.reset_encoder_cache()  # multimodal models
    outputs = llm.generate(prompts, sampling_params)
```

As with every backend, caches computed with the old weights are reset by the caller: `reset_prefix_cache`, plus `reset_encoder_cache` for a multimodal model.

Yielded tensors only need to stay valid until the next item is pulled from the iterator. Direct reload copies each tensor into the target parameter immediately, and when direct reload does not apply (e.g. online quantization or `VLLM_RELOAD_MODE=layerwise`), `receive_weights` clones each tensor on pull before handing it to the layerwise loader—so iterators that free ZeRO-3 gathers or reuse a staging buffer work on both paths.
