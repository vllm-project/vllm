# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.distributed.device_communicators.mooncake_ep import (
    MooncakeEPAll2AllManager,
)
from vllm.model_executor.layers.fused_moe import all2all_utils
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.mooncake_ep import (
    MOONCAKE_EP_QUANT_BLOCK_SHAPE,
    MooncakeEPPrepareAndFinalize,
    get_mooncake_ep_max_tokens_per_rank,
)
from vllm.utils.math_utils import cdiv

_DISABLED_BACKEND_FLAGS = dict.fromkeys(
    (
        "use_deepep_ht_kernels",
        "use_deepep_ll_kernels",
        "use_deepep_v2_kernels",
        "use_mori_kernels",
        "use_mori_epv1_kernels",
        "use_mori_epv2_kernels",
        "use_pplx_kernels",
        "use_fi_nvl_two_sided_kernels",
        "use_fi_nvl_one_sided_kernels",
        "use_alltoall_batched_kernels",
        "use_ag_rs_all2all_kernels",
        "use_nixl_ep_kernels",
        "use_moonep_kernels",
        "use_flashinfer_cutlass_kernels",
        "use_flashinfer_trtllm_kernels",
        "use_nvshmem_kernels",
        "use_allgather_kernels",
    ),
    False,
)


def _elastic_rdma_size_hint(
    num_max_dispatch_tokens_per_rank: int, hidden: int, num_ranks: int, num_experts: int
) -> int:
    return (
        4 * num_experts * 4
        + 4 * num_experts * num_max_dispatch_tokens_per_rank * (32 + 2 * hidden)
        + 8 * num_ranks
    )


def _make_fake_mooncake_module(created_buffers: list[MagicMock]):
    class _FakeBuffer:
        get_rdma_size_hint = staticmethod(_elastic_rdma_size_hint)

        @staticmethod
        def create_elastic(rank: int, tcp_store_group):
            buf = MagicMock(rank=rank, tcp_store_group=tcp_store_group)
            created_buffers.append(buf)
            return buf

    return {
        "mooncake": SimpleNamespace(),
        "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=_FakeBuffer),
    }


def _make_moe_cfg(
    *,
    max_num_tokens: int,
    sp_size: int,
    hidden_dim: int = 7168,
    num_local_experts: int = 16,
):
    return SimpleNamespace(
        max_num_tokens=max_num_tokens,
        hidden_dim=hidden_dim,
        num_local_experts=num_local_experts,
        use_mooncake_ep_kernels=True,
        **_DISABLED_BACKEND_FLAGS,
        moe_parallel_config=SimpleNamespace(
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
            use_ep=True,
            sp_size=sp_size,
            is_sequence_parallel=sp_size > 1,
        ),
    )


@pytest.mark.parametrize("ep_ranks", [1, 2, 3, 4, 6, 16])
@pytest.mark.parametrize("max_num_tokens", [1, 7, 15, 255, 256])
@pytest.mark.parametrize("sp_size", [1, 2, 4, 8])
def test_get_mooncake_ep_max_tokens_per_rank(
    ep_ranks: int, max_num_tokens: int, sp_size: int
):
    expected = cdiv(max_num_tokens, sp_size)
    assert (
        get_mooncake_ep_max_tokens_per_rank(
            max_num_tokens, sp_size, ep_ranks, use_fp8_dispatch=False
        )
        == expected
    )
    cap_fp8 = get_mooncake_ep_max_tokens_per_rank(
        max_num_tokens, sp_size, ep_ranks, use_fp8_dispatch=True
    )
    assert cap_fp8 >= expected and (ep_ranks * cap_fp8) % 4 == 0
    if ep_ranks % 4 == 0:
        assert cap_fp8 == expected


def test_get_mooncake_ep_max_tokens_per_rank_invalid_args():
    with pytest.raises(ValueError, match="sp_size"):
        get_mooncake_ep_max_tokens_per_rank(256, 0, 16, True)
    with pytest.raises(ValueError, match="max_num_ep_ranks"):
        get_mooncake_ep_max_tokens_per_rank(256, 4, 0, True)


def test_mooncake_ep_sp_sharded_capacity_and_guardrails():
    created_buffers: list[MagicMock] = []
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_elastic_ep=False, elastic_ep_max_dp_size=4, data_parallel_size=4
        )
    )
    quant_cfg = FusedMoEQuantConfig.make(
        quant_dtype=torch.float8_e4m3fn, block_shape=MOONCAKE_EP_QUANT_BLOCK_SHAPE
    )

    prev_buffer = MooncakeEPAll2AllManager._buffer
    MooncakeEPAll2AllManager._buffer = None
    try:
        with (
            patch.dict(sys.modules, _make_fake_mooncake_module(created_buffers)),
            patch(
                "vllm.distributed.device_communicators.mooncake_ep."
                "get_current_vllm_config",
                return_value=vllm_cfg,
            ),
            patch(
                "vllm.distributed.parallel_state.get_dp_group",
                return_value=SimpleNamespace(rank_in_group=0, world_size=4),
            ),
            patch(
                "vllm.distributed.parallel_state.get_tp_group",
                return_value=SimpleNamespace(rank_in_group=0, world_size=4),
            ),
            patch(
                "vllm.distributed.parallel_state.in_the_same_node_as",
                return_value=[True],
            ),
            patch.object(
                all2all_utils,
                "MOONCAKE_EP_QUANT_BLOCK_SHAPE",
                MOONCAKE_EP_QUANT_BLOCK_SHAPE,
                create=True,
            ),
            patch.object(
                all2all_utils,
                "MooncakeEPPrepareAndFinalize",
                MooncakeEPPrepareAndFinalize,
                create=True,
            ),
            patch.object(
                all2all_utils,
                "get_mooncake_ep_max_tokens_per_rank",
                get_mooncake_ep_max_tokens_per_rank,
                create=True,
            ),
            patch.object(
                all2all_utils.current_platform,
                "fp8_dtype",
                return_value=torch.float8_e4m3fn,
            ),
        ):
            manager = MooncakeEPAll2AllManager(
                cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 16),
                tcp_store_group=SimpleNamespace(store=object()),
            )
            assert manager.max_num_ep_ranks == 16

            pf = all2all_utils.maybe_make_prepare_finalize(
                moe=_make_moe_cfg(max_num_tokens=256, sp_size=4),
                quant_config=quant_cfg,
                all2all_manager=manager,
            )
            assert isinstance(pf, MooncakeEPPrepareAndFinalize)
            assert (pf.max_num_tokens_per_rank(), pf.num_dispatchers()) == (64, 16)
            assert pf.expert_capacity == 256
            created_buffers[0].update_memory_buffers.assert_called_once_with(
                num_ranks=16,
                num_experts_per_rank=16,
                num_rdma_bytes=_elastic_rdma_size_hint(64, 7168, 16, 256),
            )

            with pytest.raises(ValueError, match="exceeds max_tokens_per_rank=64"):
                pf.prepare_async(
                    torch.zeros((65, 7168), dtype=torch.bfloat16),
                    torch.ones((65, 2), dtype=torch.float32),
                    torch.zeros((65, 2), dtype=torch.int64),
                    256,
                    None,
                    False,
                    quant_cfg,
                )

            for moe_cfg, match in (
                (_make_moe_cfg(max_num_tokens=256, sp_size=1), "insufficient"),
                (
                    _make_moe_cfg(max_num_tokens=256, sp_size=4, num_local_experts=8),
                    "local experts",
                ),
            ):
                with pytest.raises(ValueError, match=match):
                    all2all_utils.maybe_make_prepare_finalize(
                        moe=moe_cfg, quant_config=quant_cfg, all2all_manager=manager
                    )
    finally:
        MooncakeEPAll2AllManager._buffer = prev_buffer
