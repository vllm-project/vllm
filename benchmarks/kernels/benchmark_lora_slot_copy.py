# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure worker-local update_adapter_weights from the Python call to GPU completion.

The fixture contains resident linear LoRA slots and GPU sources. Model loading,
source allocation and forward execution are outside the measured interval.
"""

import argparse
import json
import time

import torch
from torch import nn

from vllm.config.lora import LoRAConfig
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.lora.model_manager import AdapterLRUCache, LRUCacheLoRAModelManager

ADAPTER_ID = 1
MODULE_SIZES = {
    "q_proj": (1024, 2048),
    "v_proj": (1024, 1024),
    "down_proj": (3072, 1024),
}
Weights = dict[str, tuple[torch.Tensor, torch.Tensor]]


def setup(args: argparse.Namespace) -> tuple[LRUCacheLoRAModelManager, Weights]:
    # Allocate only the state needed by an already active and pinned adapter.
    manager = LRUCacheLoRAModelManager.__new__(LRUCacheLoRAModelManager)
    manager.model = nn.Module()
    manager.device = torch.device("cuda", torch.accelerator.current_device_index())
    manager.is_pooling_model = False
    manager.lora_config = LoRAConfig(max_lora_rank=args.slot_rank)
    manager.lora_index_to_id = [ADAPTER_ID]
    manager._slot_update_targets = {}
    manager._registered_adapters = AdapterLRUCache(1, manager.deactivate_adapter)
    manager._active_adapters = AdapterLRUCache(1, manager._deactivate_adapter)
    manager.modules = {}
    shapes = {}
    cached = {}
    for i in range(args.layers):
        for suffix, (inputs, outputs) in MODULE_SIZES.items():
            name = f"model.layers.{i}.{suffix}"
            layer = BaseLinearLayerWithLoRA.__new__(BaseLinearLayerWithLoRA)
            nn.Module.__init__(layer)
            layer.n_slices = layer.tp_size = 1
            layer.lora_a_stacked = (
                torch.zeros(
                    1, 1, args.slot_rank, inputs, device="cuda", dtype=torch.float16
                ),
            )
            layer.lora_b_stacked = (
                torch.zeros(
                    1, 1, outputs, args.slot_rank, device="cuda", dtype=torch.float16
                ),
            )
            manager.modules[name] = layer
            a = torch.zeros(args.rank, inputs, device="cpu", dtype=torch.float16)
            b = torch.zeros(outputs, args.rank, device="cpu", dtype=torch.float16)
            shapes[name] = (a, b)
            cached[name] = LoRALayerWeights(name, args.rank, args.rank, a, b)
    manager._registered_adapters[ADAPTER_ID] = LoRAModel(ADAPTER_ID, args.rank, cached)
    manager._active_adapters[ADAPTER_ID] = None
    manager.pin_adapter(ADAPTER_ID)
    return manager, shapes


def measure(
    manager: LRUCacheLoRAModelManager,
    groups: list[Weights],
    args: argparse.Namespace,
    *,
    wait_each: bool,
) -> float:
    for i in range(args.warmup):
        manager.update_adapter_weights(ADAPTER_ID, groups[i % len(groups)])
    torch.accelerator.synchronize()
    start = time.perf_counter_ns()
    for i in range(args.warmup, args.warmup + args.steps):
        manager.update_adapter_weights(ADAPTER_ID, groups[i % len(groups)])
        if wait_each:
            torch.accelerator.synchronize()
    torch.accelerator.synchronize()
    elapsed_us = (time.perf_counter_ns() - start) / (1000 * args.steps)
    expected = groups[(args.warmup + args.steps - 1) % len(groups)]
    for name, (a, b) in expected.items():
        layer = manager.modules[name]
        assert isinstance(layer, BaseLinearLayerWithLoRA)
        dst_a = layer.lora_a_stacked[0][0, 0]
        dst_b = layer.lora_b_stacked[0][0, 0]
        assert torch.equal(dst_a[: args.rank], a) and torch.equal(
            dst_b[:, : args.rank], b
        )
        assert (
            not dst_a[args.rank :].count_nonzero()
            and not dst_b[:, args.rank :].count_nonzero()
        )
    return elapsed_us


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--slot-rank", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    if (
        min(args.layers, args.rank, args.steps) < 1
        or args.warmup < 0
        or args.rank > args.slot_rank
    ):
        parser.error("check dimensions and iteration counts")
    torch.set_num_threads(1)
    manager, shapes = setup(args)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    print(
        json.dumps(
            {
                "config": vars(args),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
            }
        )
    )
    for mode, count in (
        ("same_sources", 1),
        ("distinct_sources", args.steps + args.warmup),
    ):
        groups = [
            {
                name: (
                    torch.randn(
                        a.shape, device="cuda", dtype=a.dtype, generator=generator
                    ),
                    torch.randn(
                        b.shape, device="cuda", dtype=b.dtype, generator=generator
                    ),
                )
                for name, (a, b) in shapes.items()
            }
            for _ in range(count)
        ]
        for wait_each in (False, True):
            mean_us = measure(manager, groups, args, wait_each=wait_each)
            print(
                json.dumps(
                    {
                        "sources": mode,
                        "wait_after_each_update": wait_each,
                        "mean_us": mean_us,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
