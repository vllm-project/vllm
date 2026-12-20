# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.offloader.prefetch import (
    PrefetchOffloader,
    _get_next_prefetch_index,
)

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_custom_prefetch_only_affects_its_layer() -> None:
    def negate(name: str, dst: torch.Tensor, src: torch.Tensor) -> None:
        dst.copy_(src, non_blocking=True).neg_()

    offloader = PrefetchOffloader(1, 1, 2)
    custom, default = offloader.wrap_modules(
        torch.nn.LayerNorm(1, device="cuda") for _ in range(2)
    )
    offloader.module_offloaders[0].stage_weight = negate
    offloader.post_init()
    offloader.sync_prev_onload()
    assert (custom.weight.item(), default.weight.item()) == (-1, 1)


@pytest.mark.parametrize(
    ("module_count", "prefetch_step", "expected_targets"),
    [
        (3, 1, [1, 2, 0]),
        (3, 2, [2, 1, 0]),
        (4, 2, [2, 3, 0, 1]),
        (5, 2, [2, 3, 4, 1, 0]),
        (3, 3, [0, 1, 2]),
        (3, 4, [1, 2, 0]),
    ],
)
def test_next_prefetch_index_preserves_slot_ownership(
    module_count: int,
    prefetch_step: int,
    expected_targets: list[int],
) -> None:
    targets = [
        _get_next_prefetch_index(index, prefetch_step, module_count)
        for index in range(module_count)
    ]

    assert targets == expected_targets
    if prefetch_step < module_count:
        assert all(
            target % prefetch_step == index % prefetch_step
            for index, target in enumerate(targets)
        )
