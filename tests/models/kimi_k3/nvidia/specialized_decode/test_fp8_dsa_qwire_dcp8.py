# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FP8 and BF16 query wires: one real DSA layer step under DCP8 (8 ranks, two nodes, real
multicast mailboxes) through PreparedDsa and through the stock (generic
mla_attention) forward, saved per arm for a bitwise A/X comparison.

Launch it once per arm (VLLM_K31_DSA_FP8_QWIRE=0 / 1, read at import) with
KIMI_K3_SD_DCP_INIT (see test_specialized_decode_dsa.dcp8_group) and P63_OUT
(the output dir), then compare the saved tensors with p63_compare.py."""

import os

import pytest
import torch

from .test_specialized_decode_dsa import (  # noqa: F401 (fixture)
    DCP_INIT,
    LAYER_CORES,
    dcp8_group,
    run_layer_step,
)

OUT = os.environ.get("P63_OUT")
ARM = os.environ.get("P63_ARM", "A")

CASES = [
    ("fi-auto", None, "default"),
    ("fi-prims_ts", "fork", "bf16"),
    ("fi-prims_ts", "wait", "bf16"),
    ("fi-trtllm", "serial", "bf16"),
]


@pytest.mark.skipif(DCP_INIT is None or OUT is None, reason="8-rank DCP8 launch")
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("batch,q", [(6, 6), (24, 6), (48, 6)])
@pytest.mark.parametrize("core,overlap,partials", CASES)
@pytest.mark.parametrize("graph", [False, True])
def test_dcp8_step_saved(dcp8_group, core, overlap, partials, batch, q, graph):
    from vllm.distributed import get_dcp_group
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla import query as mq
    from vllm.utils.flashinfer import has_flashinfer_prims_ts_sparse_mla

    if LAYER_CORES[core][2] == "prims_ts" and not has_flashinfer_prims_ts_sparse_mla():
        pytest.skip("FlashInfer has no prims_ts sparse MLA")
    assert mq.FP8_QWIRE == (ARM.startswith("X")), (mq.FP8_QWIRE, ARM)
    step = run_layer_step(core, batch, q, dcp8_group, overlap, partials, graph=graph)
    rank = get_dcp_group().rank_in_group
    layer = step.attn.mla_attn.mla_attn
    # Engagement: the X arm runs the FP8 transport, A dev's BF16 wire.
    assert layer._quant_after_dcp_gather == (not mq.FP8_QWIRE)
    case = f"{core}.{overlap}.{partials}.b{batch}q{q}.g{int(graph)}"
    os.makedirs(OUT, exist_ok=True)
    torch.save(
        dict(
            out=step.out.cpu(),
            stock=step.stock.cpu(),
            topk=step.topk.cpu(),
            caches=[c.cpu() for c in step.caches],
            stock_caches=[c.cpu() for c in step.stock_caches],
            fp8_qwire=mq.FP8_QWIRE,
        ),
        f"{OUT}/{ARM}.{case}.r{rank}.pt",
    )
    print(f"P63DCP8 arm={ARM} rank={rank} case={case} saved")
