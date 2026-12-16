# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import torch

from vllm.distributed.device_communicators.pynccl import defer_comm_warmup_on_rocm
from vllm.distributed.elastic_ep.membership import build_active_global_ranks
from vllm.distributed.parallel_state import (
    _init_stateless_group,
    _node_count,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
    get_world_group,
)
from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator

_STANDBY_WORLD: StatelessGroupCoordinator | None = None
_STANDBY_WORLD_NODE_COUNT: int | None = None
_STANDBY_DP: StatelessGroupCoordinator | None = None
_STANDBY_EP: StatelessGroupCoordinator | None = None
_STANDBY_EPLB: StatelessGroupCoordinator | None = None


def get_standby_dp_group() -> StatelessGroupCoordinator | None:
    return _STANDBY_DP


def get_standby_ep_group() -> StatelessGroupCoordinator | None:
    return _STANDBY_EP


def get_standby_eplb_group() -> StatelessGroupCoordinator | None:
    return _STANDBY_EPLB


def get_standby_world_group() -> StatelessGroupCoordinator | None:
    return _STANDBY_WORLD


def create_standby_groups(
    new_dp_size: int,
    new_world_size_across_dp: int,
    master_ip: str,
    coord_store_port: int,
    use_all2all: bool,
    enable_eplb: bool = True,
    backend: str | None = None,
    active_dp_ranks: Sequence[int] | None = None,
) -> None:
    global \
        _STANDBY_WORLD, \
        _STANDBY_WORLD_NODE_COUNT, \
        _STANDBY_DP, \
        _STANDBY_EP, \
        _STANDBY_EPLB

    from vllm.distributed.utils import get_cached_tcp_store_client

    inner_world_size = torch.distributed.get_world_size()
    assert new_world_size_across_dp == inner_world_size * new_dp_size
    world_group = get_world_group()
    assert isinstance(world_group, StatelessGroupCoordinator)
    backend = backend or world_group.backend

    coord_store = get_cached_tcp_store_client(master_ip, coord_store_port)

    resolved_active_dp_ranks = (
        list(active_dp_ranks)
        if active_dp_ranks is not None
        else list(range(new_dp_size))
    )
    assert len(resolved_active_dp_ranks) == new_dp_size
    active_global_ranks = build_active_global_ranks(
        resolved_active_dp_ranks, inner_world_size
    )
    standby_world_ranks = [active_global_ranks]
    _STANDBY_WORLD = _init_stateless_group(
        standby_world_ranks,
        "world",
        master_ip,
        backend,
        use_device_communicator=False,
        coord_store=coord_store,
    )
    _STANDBY_WORLD_NODE_COUNT = _node_count(_STANDBY_WORLD.tcp_store_group)

    tp_size = get_tp_group().world_size
    pcp_size = get_pcp_group().world_size
    pp_size = get_pp_group().world_size

    all_ranks = torch.tensor(active_global_ranks, dtype=torch.int64).reshape(
        -1, new_dp_size, pp_size, pcp_size, tp_size
    )
    standby_dp_ranks = all_ranks.transpose(1, 4).reshape(-1, new_dp_size).unbind(0)
    standby_dp_ranks = [x.tolist() for x in standby_dp_ranks]

    # Deferred to commit so the warm-up runs while the engine is paused.
    with defer_comm_warmup_on_rocm():
        _STANDBY_DP = _init_stateless_group(
            standby_dp_ranks, "dp", master_ip, backend, coord_store=coord_store
        )

        standby_ep_ranks = (
            all_ranks.transpose(1, 2)
            .reshape(-1, new_dp_size * pcp_size * tp_size)
            .unbind(0)
        )
        standby_ep_ranks = [x.tolist() for x in standby_ep_ranks]
        _STANDBY_EP = _init_stateless_group(
            standby_ep_ranks,
            "ep",
            master_ip,
            backend,
            coord_store,
            use_all2all=use_all2all,
        )

        if enable_eplb:
            _STANDBY_EPLB = _init_stateless_group(
                standby_ep_ranks,
                "eplb",
                master_ip,
                backend,
                coord_store=coord_store,
            )


def pop_standby_groups() -> dict:
    """Return all standby groups and clear the standby state."""
    global \
        _STANDBY_WORLD, \
        _STANDBY_WORLD_NODE_COUNT, \
        _STANDBY_DP, \
        _STANDBY_EP, \
        _STANDBY_EPLB

    result = dict(
        world=_STANDBY_WORLD,
        dp=_STANDBY_DP,
        ep=_STANDBY_EP,
        eplb=_STANDBY_EPLB,
        node_count=_STANDBY_WORLD_NODE_COUNT,
    )
    _STANDBY_WORLD = None
    _STANDBY_WORLD_NODE_COUNT = None
    _STANDBY_DP = None
    _STANDBY_EP = None
    _STANDBY_EPLB = None
    return result
