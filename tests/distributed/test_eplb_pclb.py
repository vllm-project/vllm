# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predict-and-correct EPLB (``eplb_config.mode="pclb"``) on eight SM100 GPUs.

Covers what the single-GPU kernel tests cannot: moving expert weights into
symmetric memory and pulling replicas from peer ranks, the routers agreeing
across real ranks, end-to-end generation with tensor- and data-parallel EP
against PCLB that never places a replica (which routes like static EP on the
same weights), each with one and with two replica slots per rank, and the EPLB
registration of Inkling and Hy-4.
"""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest
import torch

from tests.kernels.moe import pclb_reference as ref
from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_marks
from vllm import SamplingParams
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_tp_group,
)
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.model_executor.layers.fused_moe.fused_moe import (
    get_config_file_name,
    try_get_optimal_moe_config,
)
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

from .eplb_utils import distributed_run, set_env_vars_and_device

NUM_GPUS = 8
NUM_EXPERTS = 256
EXPERTS_PER_RANK = NUM_EXPERTS // NUM_GPUS
PHYSICAL_SLOTS_PER_RANK = EXPERTS_PER_RANK + 2
# Replica slots per rank (num_redundant_experts / NUM_GPUS) the tests cover.
REPLICA_SLOTS_PER_RANK = [2, 1]

pytestmark = [
    *multi_gpu_marks(num_gpus=NUM_GPUS),
    pytest.mark.skipif(
        not current_platform.is_device_capability_family(100),
        reason="PCLB needs SM100-family GPUs.",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def require_pclb_ops():
    from vllm.distributed.eplb.pclb import ops

    if not ops.pclb_ops_available():
        pytest.skip("This build has no PCLB kernels.")


def _init_ep_group(env: dict[str, str], world_size: int):
    """Initialize this worker with its TP group as the EP group."""
    set_env_vars_and_device(env)
    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size
    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )
    group = get_tp_group()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    return group, device


# Expert slot shapes of the fake MoE layers; the second slot is 60 bytes, so
# the pull also takes its unaligned byte path.
SLOT_SHAPES = ((64, 32), (3, 5))
NUM_LAYERS = 2


def _expert_rows(
    layer: int, experts: list[int], tensor: int, device: torch.device
) -> torch.Tensor:
    """int32 rows of ``tensor`` for ``experts``, unique per layer and expert."""
    shape = SLOT_SHAPES[tensor]
    numel = shape[0] * shape[1]
    rows = [
        ((layer * 1024 + expert) * 4 + tensor) * numel + torch.arange(numel)
        for expert in experts
    ]
    return torch.stack(rows).view(len(experts), *shape).to(device, torch.int32)


def _slot_experts(rank: int, replicas: list[int]) -> list[int]:
    homes = list(range(rank * EXPERTS_PER_RANK, (rank + 1) * EXPERTS_PER_RANK))
    return homes + replicas


def _initial_replicas(rank: int, k_slots: int) -> list[int]:
    first = rank * EXPERTS_PER_RANK
    return list(range(first, first + k_slots))


class _FakeMoELayer(torch.nn.Module):
    """Expert tensors of one MoE layer in the initial PCLB layout, plus a
    cached view of the home slots that must move along."""

    def __init__(
        self, layer: int, rank: int, device: torch.device, k_slots: int
    ) -> None:
        super().__init__()
        experts = _slot_experts(rank, _initial_replicas(rank, k_slots))
        self.w13 = torch.nn.Parameter(
            _expert_rows(layer, experts, 0, device), requires_grad=False
        )
        self.w2 = torch.nn.Parameter(
            _expert_rows(layer, experts, 1, device), requires_grad=False
        )
        self.w13_homes = self.w13[:EXPERTS_PER_RANK]


def _migrate_and_pull(
    env: dict[str, str], world_size: int, num_balanced_layers: int, k_slots: int
) -> None:
    from torch.multiprocessing.reductions import StorageWeakRef

    from vllm.distributed.eplb.pclb import ops
    from vllm.distributed.eplb.pclb.peer_memory import (
        collect_storage_aliases,
        migrate_expert_weights,
        pad_peer_expert_weights,
    )

    group, device = _init_ep_group(env, world_size)
    rank = group.rank_in_group
    model = torch.nn.ModuleList(
        _FakeMoELayer(layer, rank, device, k_slots) for layer in range(NUM_LAYERS)
    )
    weights = [[layer.w13, layer.w2] for layer in model]
    old_storages = [[StorageWeakRef(w.untyped_storage()) for w in ws] for ws in weights]
    # As in PclbRuntime, only the balanced layers move into symmetric memory.
    balanced_weights = weights[:num_balanced_layers]
    aliases = collect_storage_aliases(balanced_weights, [model])

    peer_weights = pad_peer_expert_weights(
        migrate_expert_weights(
            balanced_weights,
            aliases,
            routed_slots=EXPERTS_PER_RANK + k_slots,
            experts_per_rank=EXPERTS_PER_RANK,
            group=group,
            device=device,
        ),
        NUM_LAYERS,
    )

    # The tensors keep their values and objects; the old storage of the
    # balanced layers is freed, and the other layers keep theirs.
    for layer_id, storages in enumerate(old_storages):
        balanced = layer_id < num_balanced_layers
        assert all(storage.expired() == balanced for storage in storages)
    for layer_id, layer in enumerate(model):
        assert layer.w13_homes.data_ptr() == layer.w13.data_ptr()
        experts = _slot_experts(rank, _initial_replicas(rank, k_slots))
        assert torch.equal(layer.w13, _expert_rows(layer_id, experts, 0, device))
        assert torch.equal(layer.w2, _expert_rows(layer_id, experts, 1, device))

    # Every rank plans the same moves from the same counts, which make rank
    # 0's experts hot, and pulls its new replicas from their owners.
    hist = torch.full((NUM_EXPERTS,), 8, dtype=torch.int64)
    hist[:EXPERTS_PER_RANK] = 4096
    cnt = ref.home_count_rows(hist.expand(NUM_LAYERS, -1), NUM_GPUS, k_slots)
    cnt = cnt.to(device)
    cur_all = ref.initial_cur_all(NUM_EXPERTS, NUM_GPUS, k_slots)
    cur_all = cur_all.repeat(NUM_LAYERS, 1).to(device)
    own_cur = cur_all[:, k_slots * rank : k_slots * (rank + 1)].clone()
    ops.plan_and_pull(
        cnt,
        torch.zeros(NUM_LAYERS, NUM_EXPERTS, device=device),
        own_cur,
        cur_all,
        torch.zeros(NUM_LAYERS, 8, dtype=torch.int32, device=device),
        torch.zeros(8, dtype=torch.int32, device=device),
        torch.zeros(NUM_LAYERS, dtype=torch.int32, device=device),
        None,
        peer_weights.mirror_ptrs,
        peer_weights.dst_ptrs,
        peer_weights.slot_nbytes,
        rank,
        num_balanced_layers,
        1,
        16,
        False,
        False,
        32,
        0,
        0,
        0.0,
    )
    torch.accelerator.synchronize()

    for layer_id, layer in enumerate(model):
        experts = _slot_experts(rank, own_cur[layer_id].tolist())
        assert torch.equal(layer.w13, _expert_rows(layer_id, experts, 0, device))
        assert torch.equal(layer.w2, _expert_rows(layer_id, experts, 1, device))
    residents: list[Any] = [None] * world_size
    torch.distributed.all_gather_object(
        residents, cur_all.tolist(), group=group.cpu_group
    )
    assert all(row == residents[0] for row in residents)
    eh = EXPERTS_PER_RANK
    moved = [
        (layer, q)
        for layer, row in enumerate(residents[0])
        for q, expert in enumerate(row)
        if expert // eh != q // k_slots
    ]
    assert moved, "the planner moved no replica"
    assert all(layer < num_balanced_layers for layer, _ in moved), moved


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_balanced_layers", [NUM_LAYERS, 1])
def test_pclb_moves_weights_to_symmetric_memory_and_pulls_from_peers(
    num_balanced_layers, k_slots
):
    """With max_balanced_layers below the number of MoE layers, only the
    balanced layers move into symmetric memory and pull replicas."""
    distributed_run(_migrate_and_pull, NUM_GPUS, num_balanced_layers, k_slots)


def _rank_ids(rank: int) -> torch.Tensor:
    """Skewed top-8 expert ids of ``rank``'s tokens; rank 2 has none."""
    generator = torch.Generator().manual_seed(rank)
    num_tokens = 0 if rank == 2 else 300 * (rank + 1)
    if num_tokens == 0:
        return torch.empty(0, 8, dtype=torch.int32)
    order = torch.randperm(NUM_EXPERTS, generator=generator).double()
    weights = ((order + 1.0) ** -1.1).expand(num_tokens, -1)
    return torch.multinomial(weights, 8, generator=generator).to(torch.int32)


def _hot_replicas(hist: torch.Tensor, k_slots: int) -> list[int]:
    """Replica residents copying the hottest experts to the coldest ranks."""
    eh = EXPERTS_PER_RANK
    loads = hist.view(NUM_GPUS, eh).sum(1)
    hot = torch.argsort(hist, descending=True, stable=True).tolist()
    row = ref.initial_cur_all(NUM_EXPERTS, NUM_GPUS, k_slots).tolist()
    used: set[int] = set()
    for rank in torch.argsort(loads).tolist():
        for k in range(k_slots):
            expert = next(e for e in hot if e // eh != rank and e not in used)
            used.add(expert)
            row[k_slots * rank + k] = expert
    return row


def _routers_agree_across_ranks(
    env: dict[str, str], world_size: int, k_slots: int
) -> None:
    from vllm.distributed.eplb.pclb import ops
    from vllm.distributed.eplb.pclb.layout import (
        board_layout,
        router_workspace_numel,
    )
    from vllm.distributed.eplb.pclb.peer_memory import SymmetricBoard

    group, device = _init_ep_group(env, world_size)
    rank = group.rank_in_group
    topo = ref.Topology(NUM_GPUS, NUM_EXPERTS, k_slots)
    workspace = torch.zeros(
        router_workspace_numel(NUM_EXPERTS, NUM_GPUS), dtype=torch.int32, device=device
    )

    # Data-parallel EP: every rank routes its own tokens by the histograms all
    # ranks publish on their symmetric boards.
    num_layers, layer, epoch = 2, 1, 1
    layout = board_layout(num_layers, NUM_EXPERTS, k_slots)
    board = SymmetricBoard(layout.num_words, device, group)
    all_ids = [_rank_ids(r) for r in range(world_size)]
    hists = torch.stack([ref.expert_histogram(ids, NUM_EXPERTS) for ids in all_ids])
    residents = _hot_replicas(hists.sum(0), k_slots)
    entries = torch.tensor(
        [ref.dir_entry(epoch, expert) for expert in residents], dtype=torch.int64
    ).view(NUM_GPUS, k_slots)
    directory = ref.board_directory(board.local, layout.dir_offset, num_layers, k_slots)
    directory[epoch & 1, layer] = entries[rank]
    torch.accelerator.synchronize()
    group.barrier()

    ids = all_ids[rank].to(device)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=device)
    split = torch.zeros_like(cnt)
    ops.route_dp(
        ids,
        board.ptrs_tensor,
        split,
        cnt,
        workspace,
        rank,
        layer,
        num_layers,
        epoch,
        epoch,
        16,
        32,
        200_000,
    )
    expected = ref.route_dp(
        all_ids[rank],
        hists,
        entries,
        torch.zeros(topo.num_physical, dtype=torch.int32),
        rank=rank,
        dir_epoch=epoch,
        block_m=16,
        min_quota=32,
    )
    assert expected.split is not None
    assert torch.equal(ids.cpu(), expected.ids)
    assert torch.equal(cnt.cpu(), expected.cnt_row)
    flat_in = all_ids[rank].reshape(-1).to(torch.int64)
    homes = topo.home_slots()[flat_in]
    to_replica = ids.cpu().reshape(-1).to(torch.int64) != homes
    moved = torch.bincount(flat_in[to_replica], minlength=NUM_EXPERTS).to(device)
    torch.distributed.all_reduce(moved, group=group.device_group)
    assert torch.equal(moved.cpu(), expected.split.global_moves)
    assert expected.split.global_moves.any()

    # Tensor-parallel EP: every rank routes the same tokens identically.
    tp_ids = torch.cat(all_ids).to(device)
    cur_all = torch.tensor(residents, dtype=torch.int32, device=device)
    cnt.zero_()
    ops.route_tp(tp_ids, cur_all, cnt, workspace, 128, True)
    routed: list[Any] = [None] * world_size
    torch.distributed.all_gather_object(
        routed, tp_ids.cpu().tolist(), group=group.cpu_group
    )
    assert all(r == routed[0] for r in routed)
    expected_cnt = ref.home_count_rows(hists.sum(0), NUM_GPUS, k_slots)
    assert torch.equal(cnt.cpu(), expected_cnt)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_pclb_routers_agree_across_ranks(k_slots):
    distributed_run(_routers_agree_across_ranks, NUM_GPUS, k_slots)


MODEL = "Qwen/Qwen3-30B-A3B"
# Two layers with 256 routed experts and top-8 routing, a topology the PCLB
# kernels are built for.
SMALL_MOE_CONFIG = {
    "num_hidden_layers": 2,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "num_experts": NUM_EXPERTS,
    # Two experts per token, the smallest top-k PCLB serves: every placement
    # of a token's two experts rounds the sum of their two bf16 products once,
    # so replicas can match static EP bit for bit. With more experts per token
    # each rank first sums the products of its own experts, and moving an
    # expert to another rank changes how that partial sum is rounded.
    "num_experts_per_tok": 2,
}
# Dummy weights are drawn from +-1e-3, which leaves the routed experts almost
# no influence on the logits; scaled to +-1 they dominate them.
WEIGHT_SCALE = 1000.0
NEVER_SWAP = 2**31 - 1
EPLB_CONFIGS = {
    # Never keeps a swap, so the replicas stay idle copies of each rank's own
    # experts and every token goes home, as with static EP.
    "static": {
        "mode": "pclb",
        "pclb": {"swap_cost": NEVER_SWAP, "swap_cost_floor": NEVER_SWAP},
    },
    # Keeps every swap that lowers the peak load, so replicas move and take
    # tokens from the first prefill step on.
    "pclb": {
        "mode": "pclb",
        "pclb": {"min_move_tokens": 1, "swap_cost": 0, "swap_cost_floor": 0},
    },
    # Also re-places the replicas every two decode steps, keeping every move
    # that lowers the peak load. Every layer keeps physical ids on decode
    # steps, so comparing it with "static" also checks the logical ids that
    # the other configs hand to the experts on decode steps.
    "pclb_decode": {
        "mode": "pclb",
        "pclb": {
            "min_move_tokens": 1,
            "swap_cost": 0,
            "swap_cost_floor": 0,
            "decode_rebalance_interval": 2,
            "decode_swap_cost": 0,
            "decode_min_move_tokens": 1,
        },
    },
    # Balances the first layer only, on prefill and decode steps, so the
    # decode CUDA graphs mix a layer of physical ids with one of logical ids,
    # and only that layer moves into symmetric memory: the planner ops get
    # zero pointer rows for the other.
    "pclb_decode_mixed": {
        "mode": "pclb",
        "pclb": {
            "min_move_tokens": 1,
            "swap_cost": 0,
            "swap_cost_floor": 0,
            "max_balanced_layers": 1,
            "decode_rebalance_interval": 2,
            "decode_max_balanced_layers": 1,
            "decode_swap_cost": 0,
            "decode_min_move_tokens": 1,
        },
    },
}
# Data-parallel EP has no decode re-placement. "static_control" runs "static"
# again after "pclb", to check that two runs of one config agree, which the
# comparison relies on.
DP_EPLB_CONFIGS = {
    "static": EPLB_CONFIGS["static"],
    "pclb": EPLB_CONFIGS["pclb"],
    "static_control": EPLB_CONFIGS["static"],
}
DP_STATIC_RUNS = ("static", "static_control")
# Eager runs of "static", the second of which routes its decode steps home
# with physical ids: a CUDA graph keeps the ids and the expert map it was
# captured with.
DP_EAGER_RUNS = ("static_eager", "static_eager_physical")
NUM_MOE_LAYERS = SMALL_MOE_CONFIG["num_hidden_layers"]
MAX_TOKENS = 16
NUM_LOGPROBS = 5
# One Triton MoE config for every batch size, the one batch-invariant mode
# uses. Without a tuned config for these layers the tiles follow the batch
# size, and with them the order in which a token's products are summed.
MOE_TILE_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 8,
    "SPLIT_K": 1,
}


def _engine_kwargs(eplb_config: dict[str, Any], k_slots: int) -> dict[str, Any]:
    """Engine arguments for ``eplb_config`` with ``k_slots`` replica slots per
    rank; two slots per rank is the PCLB default."""
    if k_slots != 2:
        eplb_config = {**eplb_config, "num_redundant_experts": k_slots * NUM_GPUS}
    return dict(
        load_format="dummy",
        hf_overrides=SMALL_MOE_CONFIG,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=eplb_config,
        moe_backend="triton",
        max_model_len=2048,
        enable_prefix_caching=False,
        # Without torch.compile every config runs the same dense kernels;
        # compiled, each config would run its own graph, and two compiled
        # graphs need not round alike. No compilation also means no fused
        # all-reduce + RMSNorm, which adds the residual to the fp32 sum of the
        # ranks' outputs before rounding it: a token whose two experts sit on
        # two ranks would have their products added in fp32 there, while on
        # one rank moe_sum rounds their sum to bf16 first.
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        seed=0,
    )


def _prompt_token_ids(num_prompts: int, num_tokens: int, seed: int) -> list:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, 50000, (num_prompts, num_tokens), generator=generator)
    return ids.tolist()


def _scale_weights(worker) -> None:
    torch.accelerator.synchronize()
    with torch.no_grad():
        for param in worker.model_runner.model.parameters():
            if param.is_floating_point():
                param.mul_(WEIGHT_SCALE)
    torch.accelerator.synchronize()


def _pclb_state(worker) -> tuple[list[int], list[list[int]], int, int]:
    """Planner counters, replica residents, decode re-placements and the
    number of MoE layers that take logical ids on decode steps of this rank."""
    [model_state] = worker.model_runner.eplb.state.model_states.values()
    pclb = model_state.pclb
    torch.accelerator.synchronize()
    return (
        pclb.stats.tolist(),
        pclb.cur_all.tolist(),
        pclb.n_decode_replans,
        sum(pclb.logical_decode_layers),
    )


def _pclb_progress(before: list[Any], after: list[Any]) -> list[tuple[int, int]]:
    """Expert copies and decode re-placements of each rank between two
    ``_pclb_state`` snapshots. The engine's warmup steps run the planners too,
    so the tests count from the start of the generation."""
    return [
        (stats[2] - stats_0[2], replans - replans_0)
        for (stats_0, _, replans_0, _), (stats, _, replans, _) in zip(before, after)
    ]


def _remote_replicas(cur_all: list[list[int]]) -> list[tuple[int, int, int]]:
    """(layer, replica, expert) of every replica holding a remote expert."""
    eh = EXPERTS_PER_RANK
    remote = []
    for layer, row in enumerate(cur_all):
        k_slots = len(row) // NUM_GPUS
        remote += [
            (layer, q, expert)
            for q, expert in enumerate(row)
            if 0 <= expert < NUM_EXPERTS and expert // eh != q // k_slots
        ]
    return remote


def _prompt_mismatches(
    outputs: dict[str, Any], reference: str, name: str
) -> dict[int, str]:
    """Compare ``name`` with ``reference`` on every prompt.

    ``check_logprobs_close`` stops at the first prompt that differs, so it is
    given one prompt at a time.

    Returns:
        The failure message of each prompt that differs, by prompt index.

    """
    mismatches: dict[int, str] = {}
    for index, (output_0, output_1) in enumerate(
        zip(outputs[reference], outputs[name], strict=True)
    ):
        try:
            check_logprobs_close(
                outputs_0_lst=[output_0],
                outputs_1_lst=[output_1],
                name_0=reference,
                name_1=name,
            )
        except AssertionError as error:
            mismatches[index] = f"Test{index}:" + str(error).removeprefix("Test0:")
    return mismatches


def _check_matches_static(
    outputs: dict[str, Any], references: dict[str, str] | None = None
) -> None:
    """Compare each config with its reference on every prompt and fail once,
    naming each config and prompt that differs, so that one mismatch does not
    hide the others.

    Args:
        outputs: The outputs of each config, one per prompt.
        references: The config each config is compared with, by default
            ``"static"``.

    """
    if references is None:
        references = {name: "static" for name in outputs if name != "static"}
    failures: list[str] = []
    for name, reference in references.items():
        mismatches = _prompt_mismatches(outputs, reference, name)
        if mismatches:
            header = f"{name} differs from {reference} on prompts {sorted(mismatches)}"
            failures.append("\n".join([header, *mismatches.values()]))
    if failures:
        pytest.fail("\n\n".join(failures))


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_pclb_tensor_parallel_matches_static_routing(
    vllm_runner, enable_pickle, k_slots
):
    """Steps of 2048 prefill tokens are balanced, and with decode
    re-placement so are the decode steps of its layers, while the other
    layers take logical ids on decode steps, also inside the CUDA graphs that
    hold both kinds of layers; the replicas must compute exactly what the home
    experts compute."""
    prompts = _prompt_token_ids(num_prompts=8, num_tokens=600, seed=0)
    outputs: dict[str, Any] = {}
    states: dict[str, Any] = {}
    progress: dict[str, Any] = {}
    for name, eplb_config in EPLB_CONFIGS.items():
        with vllm_runner(
            MODEL,
            tensor_parallel_size=NUM_GPUS,
            enable_chunked_prefill=True,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            **_engine_kwargs(eplb_config, k_slots),
        ) as runner:
            runner.collective_rpc(_scale_weights)
            before = runner.collective_rpc(_pclb_state)
            outputs[name] = runner.generate_greedy_logprobs(
                prompts, MAX_TOKENS, NUM_LOGPROBS
            )
            states[name] = runner.collective_rpc(_pclb_state)
            progress[name] = _pclb_progress(before, states[name])

    for name, per_rank in states.items():
        # The ranks plan from identical counts, so they place the same replicas.
        assert all(cur_all == per_rank[0][1] for _, cur_all, *_ in per_rank), name
        assert all(stats[0] == per_rank[0][0][0] for stats, *_ in per_rank), name
    assert not _remote_replicas(states["static"][0][1])
    assert _remote_replicas(states["pclb"][0][1])
    assert sum(stats[2] for stats, *_ in states["pclb"]) > 0
    # The layers without decode re-placement take logical ids on decode steps.
    logical_layers = {
        "static": NUM_MOE_LAYERS,
        "pclb": NUM_MOE_LAYERS,
        "pclb_decode": 0,
        "pclb_decode_mixed": NUM_MOE_LAYERS - 1,
    }
    for name, expected in logical_layers.items():
        assert all(state[3] == expected for state in states[name]), name
    # Decode re-placement ran on the decode steps of every rank and moved
    # experts: both runs take the same steps, and only decode re-placement
    # copies experts on decode steps.
    for name in ("pclb_decode", "pclb_decode_mixed"):
        assert all(replans > 0 for _, replans in progress[name]), name
    copies = {
        name: sum(rank_copies for rank_copies, _ in progress[name])
        for name in ("pclb", "pclb_decode")
    }
    assert copies["pclb_decode"] > copies["pclb"], copies
    _check_matches_static(outputs)


async def _generate(
    engine: AsyncLLM, request_id: str, prompt_token_ids: list[int], rank: int
) -> tuple[list[int], str, Any]:
    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        logprobs=NUM_LOGPROBS,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    final = None
    async for output in engine.generate(
        request_id=request_id,
        prompt={"prompt_token_ids": prompt_token_ids},
        sampling_params=params,
        data_parallel_rank=rank,
    ):
        final = output
    assert final is not None
    completion = final.outputs[0]
    return list(completion.token_ids), completion.text, completion.logprobs


async def _dp_collective_rpc(engine: AsyncLLM, method: Callable[..., Any]) -> list[Any]:
    """Results of ``method`` on the workers of every data-parallel rank;
    ``AsyncLLM.collective_rpc`` returns the first engine's results only."""
    per_engine = await engine.engine_core.call_utility_all_async(
        "collective_rpc", method, None, (), None
    )
    return [result for workers in per_engine for result in workers]


def _decode_with_physical_ids(worker) -> int:
    """Route the decode steps of this rank's logical decode layers home.

    Every MoE layer whose PCLB handle swaps the expert map gets its routed
    experts' own map back and a handle without their buffers, which routes
    every step, as for the MoE kernels that need physical ids.

    Returns:
        The number of layers switched.

    """
    from vllm.distributed.eplb.pclb.runtime import PclbLayer

    [model_state] = worker.model_runner.eplb.state.model_states.values()
    runtime = model_state.pclb
    switched = 0
    for index, layer in enumerate(model_state.model.moe_layers):
        handle = layer.eplb_state.pclb
        if handle._experts_buffers is None:
            continue
        layer.routed_experts._buffers["_expert_map"] = handle._physical_map
        layer.eplb_state.pclb = PclbLayer(runtime, index)
        runtime.logical_decode_layers[index] = False
        switched += 1
    return switched


@pytest.fixture
def fixed_moe_tiles(tmp_path, monkeypatch):
    """Give the MoE layers of the engines ``MOE_TILE_CONFIG`` for every batch
    size, as a tuned config with a single entry: the engines take the entry
    closest to the batch size. The file is named for the experts of a rank,
    the intermediate size and bf16, and the engine processes inherit the
    environment."""
    for k_slots in REPLICA_SLOTS_PER_RANK:
        name = get_config_file_name(
            EXPERTS_PER_RANK + k_slots,
            SMALL_MOE_CONFIG["moe_intermediate_size"],
            None,
        )
        (tmp_path / name).write_text(json.dumps({"1": MOE_TILE_CONFIG}))
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))


def _moe_tile_configs(worker) -> list[dict[str, Any]]:
    """Triton MoE config of each MoE layer of this rank for one token and for
    the 512-token steps of all ranks."""
    [model_state] = worker.model_runner.eplb.state.model_states.values()
    return [
        try_get_optimal_moe_config(
            layer.routed_experts.w13_weight.shape,
            layer.routed_experts.w2_weight.shape,
            top_k=SMALL_MOE_CONFIG["num_experts_per_tok"],
            dtype=None,
            M=num_tokens,
        )
        for layer in model_state.model.moe_layers
        for num_tokens in (1, 512 * NUM_GPUS)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
async def test_pclb_data_parallel_matches_static_routing(
    enable_pickle, fixed_moe_tiles, k_slots
):
    """Each rank prefills one 600-token prompt in a 512-token step, above the
    256-token threshold, and an 88-token step; decode steps then hand the
    logical ids to the experts without a PCLB kernel. Both must compute what
    the home experts compute. Every config here decodes with logical ids, so
    an eager run of "static" is also compared with one whose decode steps
    route home with physical ids.

    With one request per rank, every rank's steps hold the same tokens in
    every run, whenever the requests reach the ranks: the attention and dense
    layers of a rank see the same batches, and the reduce-scatter adds at most
    two nonzero products per token, so a token's output does not depend on
    where its experts run."""
    prompts = _prompt_token_ids(num_prompts=NUM_GPUS, num_tokens=600, seed=1)
    runs = [(name, config, False) for name, config in DP_EPLB_CONFIGS.items()]
    runs += [(name, EPLB_CONFIGS["static"], True) for name in DP_EAGER_RUNS]
    outputs: dict[str, Any] = {}
    states: dict[str, Any] = {}
    switched: list[int] = []
    for name, eplb_config, eager in runs:
        engine_args = AsyncEngineArgs(
            model=MODEL,
            data_parallel_size=NUM_GPUS,
            all2all_backend="allgather_reducescatter",
            max_num_batched_tokens=512,
            enforce_eager=eager,
            **_engine_kwargs(eplb_config, k_slots),
        )
        engine = AsyncLLM.from_engine_args(engine_args)
        try:
            await engine.collective_rpc(_scale_weights)
            tiles = await _dp_collective_rpc(engine, _moe_tile_configs)
            assert tiles == [[MOE_TILE_CONFIG] * 2 * NUM_MOE_LAYERS] * NUM_GPUS, name
            if name == "static_eager_physical":
                switched = await _dp_collective_rpc(engine, _decode_with_physical_ids)
            outputs[name] = await asyncio.gather(
                *(
                    _generate(engine, f"{name}-{i}", prompt, i)
                    for i, prompt in enumerate(prompts)
                )
            )
            states[name] = await _dp_collective_rpc(engine, _pclb_state)
        finally:
            engine.shutdown()

    for name in DP_STATIC_RUNS:
        assert not _remote_replicas(states[name][0][1]), name
    assert _remote_replicas(states["pclb"][0][1])
    assert all(
        state[3] == NUM_MOE_LAYERS for name in DP_EPLB_CONFIGS for state in states[name]
    )
    # The eager control decodes every layer with logical ids, and then with
    # physical ids on every rank, since the experts of each rank read the ids
    # of all ranks.
    assert all(state[3] == NUM_MOE_LAYERS for state in states["static_eager"])
    assert switched == [NUM_MOE_LAYERS] * NUM_GPUS
    # Every run gives each rank the same batches (see the docstring), so the
    # second run of "static" and "pclb" must both match "static" on every
    # prompt. The eager runs compute the same experts with the same kernels
    # and are compared with each other alone.
    _check_matches_static(
        outputs,
        {
            "static_control": "static",
            "pclb": "static",
            "static_eager_physical": "static_eager",
        },
    )


def _small_hy4_config(config):
    config.update(
        {
            "hidden_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 64,
            "q_lora_rank": 128,
            "intermediate_size": 512,
            "moe_intermediate_size": 256,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "index_n_heads": 32,
            "index_topk": 2048,
            "layer_types": ["deepseek_sparse_attention"] * 2,
            "indexer_types": ["full", "shared"],
            "num_nextn_predict_layers": 0,
        }
    )
    return config


def _small_inkling_config(config):
    text_config = getattr(config, "text_config", config)
    text_config.update(
        {
            "num_hidden_layers": 4,
            "dense_mlp_idx": 1,
            "local_layer_ids": [0, 1, 2],
            "hidden_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 8,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "intermediate_size": 256,
            "dense_intermediate_size": 1024,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 6,
        }
    )
    return config


def _eplb_registration(model) -> tuple[int, int, int, int, bool] | None:
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return None
    return (
        moe_model.num_moe_layers,
        moe_model.num_logical_experts,
        moe_model.num_redundant_experts,
        moe_model.num_local_physical_experts,
        len(moe_model.moe_layers) == moe_model.num_moe_layers
        and all(layer.eplb_state is not None for layer in moe_model.moe_layers),
    )


@pytest.mark.parametrize(
    ("model", "hf_overrides", "extra_kwargs"),
    [
        pytest.param(
            "thinkingmachines/Inkling-NVFP4",
            _small_inkling_config,
            {"language_model_only": True},
            id="inkling",
        ),
        # Sparse MLA needs blocks of a multiple of 64 tokens.
        pytest.param(
            "tencent/Hy4-preview",
            _small_hy4_config,
            {"skip_tokenizer_init": True, "block_size": 64},
            id="hy4",
        ),
    ],
)
def test_models_register_with_eplb(
    vllm_runner, enable_pickle, model, hf_overrides, extra_kwargs
):
    """Inkling and Hy-4 expose their MoE layers to EPLB, including the two
    redundant experts per EP rank that PCLB re-places. Inkling's renderer
    needs its tokenizer."""
    with vllm_runner(
        model,
        trust_remote_code=True,
        load_format="dummy",
        hf_overrides=hf_overrides,
        tensor_parallel_size=NUM_GPUS,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={
            "num_redundant_experts": 2 * NUM_GPUS,
            "use_async": False,
            "communicator": "torch_nccl",
        },
        max_model_len=1024,
        enforce_eager=True,
        **extra_kwargs,
    ) as runner:
        registrations = runner.apply_model(_eplb_registration)

    assert all(registration == registrations[0] for registration in registrations)
    num_moe_layers, *experts = registrations[0]
    assert num_moe_layers > 0
    assert experts == [NUM_EXPERTS, 2 * NUM_GPUS, PHYSICAL_SLOTS_PER_RANK, True]
