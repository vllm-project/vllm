# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A colocated trainer (TRL-style, `external_launcher`) updates the `LLM` in its
own process through the `inproc` backend: updates reload directly, survive a
level-2 sleep, and restoring the original weights matches the cold start.

Run with `TP_SIZE=2 torchrun --nproc-per-node=2 <this file>` (or TP_SIZE=1)."""

import os

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM

from vllm import LLM, SamplingParams
from vllm.distributed.weight_transfer import (
    LLMWeightSyncClient,
    ModuleSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.inproc_engine import InprocTrainerInitInfo
from vllm.model_executor.model_loader.reload.direct import reloads_directly

MODEL = "Qwen/Qwen3-0.6B"

dist.init_process_group()
torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))

llm = LLM(
    model=MODEL,
    tensor_parallel_size=int(os.getenv("TP_SIZE", "1")),
    distributed_executor_backend="external_launcher",
    weight_transfer_config={"backend": "inproc"},
    enable_sleep_mode=True,
    gpu_memory_utilization=0.3,
    enforce_eager=True,
    seed=0,
)
assert all(llm.apply_model(reloads_directly))

prompts = ["The capital of France is", "The future of AI is"]
params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=0)


def generate() -> list[tuple[list[int], float | None]]:
    outputs = llm.generate(prompts, params, use_tqdm=False)
    return [
        (list(o.outputs[0].token_ids), o.outputs[0].cumulative_logprob) for o in outputs
    ]


policy = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(
    torch.accelerator.current_accelerator()
)
engine = WeightTransferTrainerFactory.trainer_init(
    InprocTrainerInitInfo(rank=dist.get_rank()),
    client=LLMWeightSyncClient(llm),
    source=ModuleSource(policy),
)


def sync() -> None:
    """TRL's colocate pattern: weights wake first, KV cache after the load."""
    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    engine.send_weights()
    llm.wake_up(tags=["kv_cache"])
    llm.reset_prefix_cache()
    llm.reset_encoder_cache()


cold_start = generate()
original = {n: p.detach().clone() for n, p in policy.named_parameters()}

torch.manual_seed(0)
with torch.no_grad():
    for p in policy.parameters():
        p.add_(torch.randn_like(p) * p.float().std().to(p.dtype))
sync()
assert generate() != cold_start, "perturbed weights did not reach vLLM"

with torch.no_grad():
    for n, p in policy.named_parameters():
        p.copy_(original[n])
sync()
assert generate() == cold_start, "restored weights do not match the cold start"

dist.destroy_process_group()
print("Inproc weight transfer test passed")
