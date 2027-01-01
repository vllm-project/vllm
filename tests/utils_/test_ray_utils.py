# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, patch

import pytest

from vllm.config import ParallelConfig
from vllm.v1.executor import ray_utils
from vllm.v1.executor.ray_utils import (
    build_actor_name,
    get_bundles_sorted_by_node,
    initialize_ray_cluster,
)

NODE_A = "node_a"
NODE_B = "node_b"
NODE_C = "node_c"

IP_A = "10.0.0.1"
IP_B = "10.0.0.2"
IP_C = "10.0.0.3"

NODE_ID_TO_IP = {NODE_A: IP_A, NODE_B: IP_B, NODE_C: IP_C}

MOCK_RAY_NODES = [
    {"NodeID": NODE_A, "NodeManagerAddress": IP_A, "Alive": True},
    {"NodeID": NODE_B, "NodeManagerAddress": IP_B, "Alive": True},
    {"NodeID": NODE_C, "NodeManagerAddress": IP_C, "Alive": True},
]


@pytest.mark.parametrize(
    "bundles_to_node_id,bundle_specs,expected",
    [
        pytest.param(
            {0: NODE_C, 1: NODE_A, 2: NODE_B, 3: NODE_C, 4: NODE_A, 5: NODE_B},
            [{"GPU": 1}] * 6,
            [
                (1, NODE_A, IP_A),
                (4, NODE_A, IP_A),
                (2, NODE_B, IP_B),
                (5, NODE_B, IP_B),
                (0, NODE_C, IP_C),
                (3, NODE_C, IP_C),
            ],
        ),
        pytest.param(
            {0: NODE_B, 1: NODE_B, 2: NODE_A, 3: NODE_A},
            [{"GPU": 1}] * 4,
            [
                (2, NODE_A, IP_A),
                (3, NODE_A, IP_A),
                (0, NODE_B, IP_B),
                (1, NODE_B, IP_B),
            ],
        ),
        pytest.param(
            {0: NODE_C, 1: NODE_B, 2: NODE_C, 3: NODE_B},
            [{"GPU": 1}] * 4,
            [
                (1, NODE_B, IP_B),
                (3, NODE_B, IP_B),
                (0, NODE_C, IP_C),
                (2, NODE_C, IP_C),
            ],
        ),
        pytest.param(
            {0: NODE_A, 1: NODE_A, 2: NODE_A},
            [{"GPU": 1}] * 3,
            [(0, NODE_A, IP_A), (1, NODE_A, IP_A), (2, NODE_A, IP_A)],
        ),
        pytest.param(
            {},
            [],
            [],
        ),
        pytest.param(
            {0: NODE_A, 1: NODE_B, 2: NODE_A},
            [{"CPU": 1}, {"GPU": 1}, {"GPU": 1}],
            [(2, NODE_A, IP_A), (1, NODE_B, IP_B)],
        ),
    ],
)
def test_get_bundles_sorted_by_node(bundles_to_node_id, bundle_specs, expected):
    mock_pg = MagicMock()
    mock_pg.bundle_specs = bundle_specs

    mock_ctx = MagicMock()
    mock_ctx.get_node_id.return_value = NODE_A

    with (
        patch(
            "vllm.v1.executor.ray_utils.placement_group_table",
            return_value={"bundles_to_node_id": bundles_to_node_id},
        ),
        patch("vllm.v1.executor.ray_utils.ray") as mock_ray,
        patch("vllm.v1.executor.ray_utils.current_platform") as mock_platform,
    ):
        mock_ray.get_runtime_context.return_value = mock_ctx
        mock_ray.nodes.return_value = MOCK_RAY_NODES
        mock_platform.ray_device_key = "GPU"

        result = get_bundles_sorted_by_node(mock_pg)

    assert result == expected


def test_build_actor_name_follows_pp_pcp_tp_layout():
    # Workers are laid out as PP x PCP x TP, TP innermost.
    names = [build_actor_name("x", rank, 2, 2, 2) for rank in range(8)]
    assert names[5] == "vllm_Worker_x_TP1_PP1_PCP0"
    assert names[6] == "vllm_Worker_x_TP0_PP1_PCP1"


def _run_init_ray(
    monkeypatch,
    env_value: str | None,
    device_key: str = "GPU",
    cluster_devices: float = 4,
    tp_size: int = 4,
    placement_group=None,
):
    if env_value is None:
        monkeypatch.delenv("VLLM_RAY_PER_WORKER_GPUS", raising=False)
    else:
        monkeypatch.setenv("VLLM_RAY_PER_WORKER_GPUS", env_value)

    parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        distributed_executor_backend="ray",
        placement_group=placement_group,
    )
    mock_pg = MagicMock()
    mock_ray = MagicMock()
    mock_ray.is_initialized.return_value = True
    mock_ray.cluster_resources.return_value = {device_key: cluster_devices}
    mock_ray.util.get_current_placement_group.return_value = None
    mock_ray.util.placement_group.return_value = mock_pg

    mock_platform = MagicMock()
    mock_platform.ray_device_key = device_key
    mock_platform.is_cuda.return_value = False

    with (
        patch("vllm.platforms.current_platform", mock_platform),
        patch.object(ray_utils, "ray", mock_ray),
        patch.object(ray_utils, "_wait_until_pg_ready"),
        patch.object(ray_utils, "_verify_bundles"),
        patch.object(ray_utils.logger, "warning") as mock_warning,
    ):
        initialize_ray_cluster(parallel_config)

    return parallel_config, mock_ray, mock_pg, mock_warning


@pytest.mark.parametrize(
    ("env_value", "device_key", "expected_share"),
    [
        pytest.param(None, "GPU", 1.0, id="gpu-default"),
        pytest.param("1.0", "GPU", 1.0, id="gpu-full"),
        pytest.param("0.6", "GPU", 0.6, id="gpu-0.6"),
        pytest.param("0.5", "GPU", 0.5, id="gpu-0.5"),
        pytest.param("0.25", "GPU", 0.25, id="gpu-0.25"),
        pytest.param("0.5", "NPU", 1.0, id="non-gpu-unchanged"),
    ],
)
def test_initialize_ray_cluster_respects_per_worker_gpus(
    monkeypatch, env_value, device_key, expected_share
):
    parallel_config, mock_ray, mock_pg, _ = _run_init_ray(
        monkeypatch, env_value, device_key=device_key
    )
    mock_ray.util.placement_group.assert_called_once_with(
        [{device_key: expected_share} for _ in range(4)], strategy="PACK"
    )
    assert parallel_config.placement_group is mock_pg


@pytest.mark.parametrize(
    ("cluster_gpus", "expect_warning"),
    [
        pytest.param(3, False, id="enough-fractional-capacity"),
        pytest.param(2, True, id="insufficient-fractional-capacity"),
    ],
)
def test_initialize_ray_cluster_capacity_warning_uses_per_worker_gpus(
    monkeypatch, cluster_gpus, expect_warning
):
    _, _, _, mock_warning = _run_init_ray(
        monkeypatch, "0.6", cluster_devices=cluster_gpus
    )
    exceeds = [
        c for c in mock_warning.call_args_list if "exceeds the total" in c.args[0]
    ]
    assert bool(exceeds) is expect_warning


@pytest.mark.parametrize(
    ("env_value", "expect_warning"),
    [
        pytest.param("0.5", True, id="half-gpu-warns"),
        pytest.param("0.25", True, id="quarter-gpu-warns"),
        pytest.param("0.6", False, id="over-half-no-warning"),
    ],
)
def test_initialize_ray_cluster_warns_on_colocation_risk(
    monkeypatch, env_value, expect_warning
):
    _, _, _, mock_warning = _run_init_ray(monkeypatch, env_value)
    coloc = [c for c in mock_warning.call_args_list if "co-locate" in c.args[0]]
    assert bool(coloc) is expect_warning


@pytest.mark.parametrize("env_value", ["0", "-0.5", "1.5"])
def test_initialize_ray_cluster_rejects_invalid_per_worker_gpus(monkeypatch, env_value):
    with pytest.raises(ValueError, match="VLLM_RAY_PER_WORKER_GPUS"):
        _run_init_ray(monkeypatch, env_value, cluster_devices=2, tp_size=2)


def test_initialize_ray_cluster_reuses_existing_fractional_pg(monkeypatch):
    existing_pg = MagicMock()
    existing_pg.bundle_specs = [{"GPU": 0.6} for _ in range(4)]
    parallel_config, mock_ray, _, _ = _run_init_ray(
        monkeypatch, "0.6", placement_group=existing_pg
    )
    mock_ray.util.placement_group.assert_not_called()
    assert parallel_config.placement_group is existing_pg
