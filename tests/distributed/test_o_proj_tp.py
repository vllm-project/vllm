# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check distributed projection weights and local token ownership against FP32."""

from datetime import timedelta

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from vllm.config import (
    ParallelConfig,
    ParallelGroup,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

GROUP = ParallelGroup.O_PROJ


def test_invalid_projection_width():
    with pytest.raises(ValueError, match="divisor of DP"):
        ParallelConfig(
            tensor_parallel_size=2,
            prefill_context_parallel_size=2,
            data_parallel_size=2,
            tensor_parallel_group_sizes={GROUP: 6},
            distributed_executor_backend="mp",
        )


@torch.inference_mode()
def _worker(rank, path, tp, pcp, dp, width, dcp):
    dp_rank, tp_rank = rank // (pcp * tp), rank % tp
    pc = ParallelConfig(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        data_parallel_size=dp,
        decode_context_parallel_size=dcp,
        data_parallel_rank=dp_rank,
        is_moe_model=True,
        distributed_executor_backend="mp",
        tensor_parallel_group_sizes={GROUP: width},
    )
    config = VllmConfig(parallel_config=pc)
    init_distributed_environment(
        tp * pcp * dp, rank, path, rank, "gloo", timeout=timedelta(seconds=60)
    )
    with set_current_vllm_config(config):
        initialize_model_parallel(tp, 1, pcp, backend="gloo")
        if pc.o_proj_dp_size > 1:
            _, sync = dispatch_cg_and_sync_dp(
                None,
                1,
                dp_rank + 1,
                None,
                dp,
                dp_rank,
                need_eager=True,
                parallel_config=pc,
                o_proj_prefill=dp_rank == 0,
            )
            assert sync is not None
            assert sync.o_proj_has_prefill(dp_rank, pc.o_proj_dp_size) == (
                dp_rank < pc.o_proj_dp_size
            )
        torch.manual_seed(31)
        w = torch.randn(8, 32) / 4
        b = torch.randn(8)
        layer = RowParallelLinear(
            32, 8, bias=True, prefix="attn.o_proj", parallel_group=GROUP
        )
        assert layer.weight.shape == (8, 32 // width)
        layer.weight.weight_loader(layer.weight, w)
        layer.bias.weight_loader(layer.bias, b)
        layer.quant_method.process_weights_after_loading(layer)
        if width > tp:
            with pytest.raises(ValueError, match="o_groups"):
                DeepseekV4GroupedWoA(4, 16, n_groups=1, bias=False)
            wa = torch.randn(8, 2, 4)
            wb = torch.randn(8, 16)
            a = DeepseekV4GroupedWoA(4, 16, n_groups=8, bias=False)
            out = RowParallelLinear(
                16,
                8,
                bias=False,
                parallel_group=GROUP,
                prefix="attn.wo_b",
                reduce_results=False,
            )
            out.o_projection.wo_a = a
            a.weight.weight_loader(a.weight, wa.flatten(0, 1))
            out.weight.weight_loader(out.weight, wb)
            out.quant_method.process_weights_after_loading(out)
            assert a.n_local_groups == 8 // width
        for prefill, counts in [
            (False, [3] * dp),
            (False, list(range(dp))),
            (True, [2 + i for i in range(dp)]),
        ]:
            n = counts[dp_rank]
            if not any(counts):
                continue
            # DCP peers process replicated decode rows. All other peers
            # must keep their own input rows, including the empty rank.
            torch.manual_seed(10 + (dp_rank if dcp > 1 and not prefill else rank // tp))
            x = torch.randn(n, 32)
            with set_forward_context(
                None,
                config,
                num_tokens=n,
                num_tokens_across_dp=torch.tensor(counts),
                o_proj_prefill=prefill,
            ):
                if layer.o_projection is not None:
                    layer.o_projection.prefetch(layer)
                actual = layer(x.chunk(tp, dim=1)[tp_rank])[0]
                torch.testing.assert_close(actual, F.linear(x, w, b))
                if width > tp:
                    if not prefill:
                        # The compiled graph calls this opaque operator, which
                        # must look up the same layer as the eager path.
                        captured = torch.ops.vllm.project_rows(
                            x.chunk(tp, dim=1)[tp_rank], None, layer.o_projection.key, 8
                        )
                        torch.testing.assert_close(captured, actual)
                    out.o_projection.prefetch(out)
                    grouped = x.view(n, 8, 4).chunk(tp, dim=1)[tp_rank]
                    partial = out.o_projection(out, grouped)
                    local_wa = wa.chunk(tp)[tp_rank]
                    z = torch.einsum("ngi,gji->ngj", grouped, local_wa)
                    torch.testing.assert_close(
                        partial, F.linear(z.flatten(1), wb.chunk(tp, dim=1)[tp_rank])
                    )
                    assert not out.o_projection.pending
                    assert a.weight.shape == (16 // width, 4)
        if width > tp:
            # A failed attention must drain prefetches without changing the
            # checkpoint parameters, even if no projection op is reached.
            original = layer.weight
            with (
                pytest.raises(RuntimeError, match="attention failed"),
                set_forward_context(
                    None,
                    config,
                    num_tokens=1,
                    num_tokens_across_dp=torch.ones(dp, dtype=torch.int32),
                    o_proj_prefill=True,
                ),
            ):
                layer.o_projection.prefetch(layer)
                assert layer.o_projection.pending
                raise RuntimeError("attention failed")
            assert not layer.o_projection.pending and not layer.o_projection.full
            assert layer.weight is original
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "layout",
    [
        (2, 1, 1, 2, 1),
        (2, 2, 1, 4, 1),
        (2, 2, 1, 4, 2),
        (1, 1, 4, 4, 1),
        (2, 2, 2, 8, 1),
        (1, 2, 4, 4, 1),
    ],
)
def test_projection_tp(tmp_path, layout):
    tp, pcp, dp, _, _ = layout
    mp.start_processes(
        _worker,
        args=((tmp_path / "gloo").as_uri(), *layout),
        nprocs=tp * pcp * dp,
        start_method="fork",
    )
