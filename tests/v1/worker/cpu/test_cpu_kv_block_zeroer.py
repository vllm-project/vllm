# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import dense_kv_cache_views
from vllm.platforms import CpuArchEnum, current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout
from vllm.v1.worker.cpu.utils import CPUKVBlockZeroer
from vllm.v1.worker.utils import AttentionGroup

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu()
    or HAS_TRITON
    or current_platform.get_cpu_architecture() == CpuArchEnum.X86,
    reason="Requires a non-x86 CPU without Triton",
)


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_cpu_zeroes_exactly_one_block_per_layer(layout: KVCacheLayout):
    device = torch.device("cpu")
    num_blocks, num_layers = 4, 2
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float32)
    raw = torch.ones(
        num_blocks * num_layers * spec.page_size_bytes,
        dtype=torch.int8,
        device=device,
    )
    views = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)
    groups = [
        AttentionGroup(
            backend=None,
            layer_names=[f"layer.{i}" for i in range(num_layers)],
            kv_cache_spec=spec,
            kv_cache_group_id=0,
        )
    ]
    zeroer = CPUKVBlockZeroer(
        device,
        attn_groups_iter=iter(groups),
        static_forward_context={
            f"layer.{i}": SimpleNamespace(kv_cache=views[i]) for i in range(num_layers)
        },
        num_blocks=[num_blocks],
    )

    zeroer.zero_block_ids(([2],))

    for view in views:
        assert (view[2] == 0).all(), layout
        assert (view[[0, 1, 3]].view(torch.int8) == 1).all(), layout
    assert int((raw == 0).sum()) == num_layers * spec.page_size_bytes, layout


def test_cpu_zeroes_block_ids_through_their_own_group():
    device = torch.device("cpu")
    # Two groups over one buffer: 6 blocks of 12 tokens and 18 blocks of 4.
    specs = [
        AttentionSpec(block_size=bs, num_kv_heads=2, head_size=8, dtype=torch.float32)
        for bs in (12, 4)
    ]
    group_num_blocks = [6, 18]
    raw = torch.ones(6 * specs[0].page_size_bytes, dtype=torch.int8)
    views = [
        dense_kv_cache_views(raw, spec, n, num_layers=1, layout=KVCacheLayout.LBNHC)[0]
        for spec, n in zip(specs, group_num_blocks)
    ]
    zeroer = CPUKVBlockZeroer(
        device,
        attn_groups_iter=iter(
            [
                AttentionGroup(None, [f"layer.{g}"], specs[g], kv_cache_group_id=g)
                for g in range(2)
            ]
        ),
        static_forward_context={
            f"layer.{g}": SimpleNamespace(kv_cache=views[g]) for g in range(2)
        },
        num_blocks=group_num_blocks,
    )

    zeroer.zero_block_ids(([4], []))
    page = specs[0].page_size_bytes
    assert (views[0][4] == 0).all()
    assert (raw[: 4 * page] == 1).all() and (raw[5 * page :] == 1).all()

    raw.fill_(1)
    zeroer.zero_block_ids(([], [13]))
    page = specs[1].page_size_bytes
    assert (views[1][13] == 0).all()
    assert (raw[: 13 * page] == 1).all() and (raw[14 * page :] == 1).all()
