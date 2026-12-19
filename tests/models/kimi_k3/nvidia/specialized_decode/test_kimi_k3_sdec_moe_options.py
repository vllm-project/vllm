# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode: the verify-step MoE layer (`PreparedMoE`, up to 64
rows) with the opt-in MoE options against the defaults, on 8 (TP8 x DCP8) real
ranks.

Options that keep the output bits must give the default layer's outputs bit for
bit: the TP8 options of VLLM_KIMI_K3_LOW_LATENCY_DECODE (direct tail polls,
no-sleep polls ended by a warp vote, the claimed experts work list, SharedDown on
12 SMs, experts beside the split gate/up half). The TP8 late RMS (17-40 rows,
`tail_runtime.LATE`) scales after the up projection, so it only stays within BF16
rounding. The default layer is also checked against the stock `KimiMoE.forward`.
The options' next-layer prefetch tables are not exercised (no prefetch controller).

The module is the production one, built from a K3.1 checkpoint's config on random
weights, as in `test_kimi_k3_sdec_wide_moe`. Three layers (MoE ordinals 0-2) run in
turn, as a decode step runs them, so every tail parity publishes and re-arms.

Launch: `srun -n8` (2 GB300 nodes), one pytest per rank,
`KIMI_K3_SD_INIT` a shared rendezvous file and `KIMI_K31_CONFIG` a K3.1 checkpoint
directory (its config is read; no weights are loaded).
"""

import os

import pytest
import torch

from tests.models.kimi_k3.nvidia.specialized_decode.test_kimi_k3_sdec_wide_moe import (  # noqa: E501
    init_weights,
    make_config,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the specialized decode kernels need SM100/SM103",
)

INIT = os.environ.get("KIMI_K3_SD_INIT")
CONFIG = os.environ.get("KIMI_K31_CONFIG")
HIDDEN, LAYERS, Q = 7168, 3, 5
# Verify batches of one to eight whole requests at k = 4.
BATCHES = {8: (5, 10, 15, 20, 25, 30, 35, 40)}


def exact_options(tp, patch):
    """The options that keep the output bits, set in place (other modules hold
    references to these tables)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import (
        experts_runtime as er,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import (
        front,
        prepared,
        tail_runtime,
    )

    patch.setitem(tail_runtime.TP8_TAIL, 8, "9-16:1")
    patch.setitem(tail_runtime.TP8_TAIL_POLL0, 8, "5-32:1")
    patch.setitem(tail_runtime.TP8_TAIL_VOTE, 8, "5-32:1")
    claimed = er.tables("1", er.CLAIMED)[8] | er.tables("1", er.CLAIMED_WIDE)[8]
    patch.setitem(er.CLAIM, 8, claimed)
    patch.setitem(prepared.JOIN, 8, prepared.JOIN[8] + ",17-32:0")
    gated, split = front.SPLITS[8]
    patch.setitem(front.SPLITS, 8, (gated, split.replace("13-16:6", "13-16:12")))


def build(module, tp, rank, device, beta, linear_beta):
    """`LAYERS` PreparedMoE layers over one module, assembled as
    `SpecializedDecode` assembles a step's MoE layers."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts_runtime import (  # noqa: E501
        PersistentExperts,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.front import (
        SharedFront,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.prepared import (
        MoEScratch,
        PreparedMoE,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.tail_runtime import (  # noqa: E501
        MoeTailBox,
        PreparedTail,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.oproj.prepared import (  # noqa: E501
        OprojMailbox,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers import (
        pack_front,
    )

    batches = BATCHES[tp]
    owner = get_tp_group().device_group, device, tp, rank
    packed = pack_front(module, rank, tp)
    state = MoEScratch(tp, device, batches)
    tail_box = MoeTailBox(*owner)
    front_box = OprojMailbox(*owner, (1, 64, 3584 + 2 * 896))
    routed = module.experts.routed_experts
    w13, w2 = (w.view(torch.uint8) for w in (routed.w13_weight, routed.w2_weight))
    weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
    shared = dict(plan=state.plan, counters=state.shared, q=Q)
    layers = []
    for ordinal in range(LAYERS):
        front = SharedFront(
            module, packed, front_box, state.front, batches, beta, linear_beta, **shared
        )
        experts = PersistentExperts(*weights, beta=beta, linear_beta=linear_beta)
        tail = PreparedTail(
            module.experts._k3_latent_moe_tail_op,
            module.routed_expert_norm.weight,
            module.routed_expert_up_proj.weight,
            batches,
            (tail_box, ordinal, LAYERS),
            dcp=tp,
        )
        layers.append(PreparedMoE(front, experts, tail, state, layer_idx=ordinal))
    return state, layers, consumer(tail_box)


def consumer(tail_box):
    """Stand-in for the next layer's AttnRes, which consumes each MoE output from the
    tail's output ring (`MoeTailBox.out`): once every rank's tail stores have landed,
    every word is set (writers store no -0.0 halves, so no word equals the sentinel),
    then the rows are read and the ring re-armed."""
    from vllm.distributed import get_tp_group

    group, ring = get_tp_group().cpu_group, tail_box.out.buffer[0]

    def consume(out):
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=group)
        rows = ring[: out.shape[0]]
        assert (rows.view(torch.int32) != -0x80000000).all(), "rows not stored"
        out.copy_(rows)
        rows.view(torch.int32).fill_(-0x80000000)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=group)
        return out

    return consume


def run(state, layers, consume, inputs):
    """Two steps per batch, each running every layer on the batch's input."""
    outs = []
    for x in inputs:
        for _ in range(2):
            for layer in layers:
                out = layer.run(x, torch.empty_like(x), consume=consume)
                outs.append(out.clone())
            state.join()
    torch.accelerator.synchronize()
    return outs


def check(config, tp, device, monkeypatch):
    from vllm.distributed import get_tp_group
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.kimi_k3.nvidia.model import KimiMoE
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import (
        tail_runtime,
    )

    rank = get_tp_group().rank_in_group
    text = config.model_config.hf_text_config
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as the model loader
    try:
        with torch.device(device):
            module = KimiMoE(
                text, config, quant_config=config.quant_config,
                prefix="model.layers.1.mlp", layer_idx=1,
            )  # fmt: skip
    finally:
        torch.set_default_dtype(dtype)
    init_weights(module, 211)
    process_weights_after_loading(module, config.model_config, device)
    beta, linear_beta = text.activation_situ_beta, text.activation_situ_linear_beta
    inputs = []
    for rows in BATCHES[tp]:  # the same rows on every rank
        g = torch.Generator(device="cuda").manual_seed(3000 + rows)
        inputs.append(torch.randn(rows, HIDDEN, generator=g, device="cuda").bfloat16())

    default = run(*build(module, tp, rank, device, beta, linear_beta), inputs)
    per_input = 2 * LAYERS
    for i, x in enumerate(inputs):
        with set_forward_context(None, config):
            stock = module(x).float()
        for out in default[i * per_input : (i + 1) * per_input]:
            assert torch.isfinite(out).all()
            err = float((out.float() - stock).norm() / stock.norm())
            assert err < 5e-3, (x.shape[0], err)

    with monkeypatch.context() as patch:
        exact_options(tp, patch)
        exact = run(*build(module, tp, rank, device, beta, linear_beta), inputs)
        for i, x in enumerate(inputs):
            for a, b in zip(
                default[i * per_input : (i + 1) * per_input],
                exact[i * per_input : (i + 1) * per_input],
            ):
                assert torch.equal(a.view(torch.int16), b.view(torch.int16)), x.shape[0]
        if tp == 8:
            patch.setitem(tail_runtime.LATE, 8, "17-40:1")
            late = run(*build(module, tp, rank, device, beta, linear_beta), inputs)
            for i, x in enumerate(inputs):
                rows = x.shape[0]
                for a, b in zip(
                    default[i * per_input : (i + 1) * per_input],
                    late[i * per_input : (i + 1) * per_input],
                ):
                    if not 17 <= rows <= 40:
                        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
                        continue
                    err = float((b.float() - a.float()).norm() / a.float().norm())
                    assert err < 2e-3, (rows, err)
    if rank == 0:
        print(f"TP{tp}: options bit-exact over {len(inputs)} batches x {per_input}")


def run_worker(rank, world, local_rank, init_method, monkeypatch):
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    torch.accelerator.set_device_index(local_rank)
    device = torch.device("cuda", local_rank)
    config = make_config(CONFIG, 8192)
    parallel = config.parallel_config
    parallel.tensor_parallel_size = parallel.world_size = world
    # The layer exchanges through its own mailboxes and the stock reference
    # all-reduces through NCCL; the custom all-reduce's MNNVL buffer is not needed.
    parallel.disable_custom_all_reduce = True
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method=init_method,
        )
        initialize_model_parallel(tensor_model_parallel_size=world)
        init_workspace_manager(device)
        try:
            check(config, world, device, monkeypatch)
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    INIT is None or CONFIG is None or not os.path.isdir(CONFIG or ""),
    reason="needs an srun -n8 launch (KIMI_K3_SD_INIT) and a K3.1 config "
    "(KIMI_K31_CONFIG)",
)
def test_moe_options_match_the_defaults_launched(monkeypatch):
    """One rank of an `srun -n8` (TP8 x DCP8) launch."""
    import vllm.envs as envs

    assert not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    assert world in BATCHES, world
    local = int(os.environ["SLURM_LOCALID"])
    run_worker(rank, world, local, f"file://{INIT}", monkeypatch)
