# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm.config.parallel import ParallelConfig
from vllm.config.vllm import VllmConfig


def _make_multinode_dp_tp_parallel_config(node_rank: int) -> ParallelConfig:
    return ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=4,
        data_parallel_size_local=1,
        nnodes=8,
        node_rank=node_rank,
        distributed_executor_backend="mp",
    )


def test_vllm_config_reconfigure_for_independent_dp_rank_updates_draft() -> None:
    target_pc = _make_multinode_dp_tp_parallel_config(node_rank=3)
    draft_pc = _make_multinode_dp_tp_parallel_config(node_rank=3)
    assert target_pc.nnodes_within_dp == 2
    assert target_pc.node_rank_within_dp == 1

    cfg = SimpleNamespace(
        parallel_config=target_pc,
        speculative_config=SimpleNamespace(draft_parallel_config=draft_pc),
    )
    VllmConfig.reconfigure_for_independent_dp_rank(cfg)  # type: ignore[arg-type]

    for pc in (target_pc, draft_pc):
        assert pc.data_parallel_size == 1
        assert pc.data_parallel_size_local == 1
        assert pc.data_parallel_rank == 0
        assert pc.nnodes == 2
        assert pc.node_rank == 1
        assert pc.world_size_across_dp == 2


def test_run_headless_tp_follower_reconfigures_non_moe_dp_rank() -> None:
    from vllm.entrypoints.cli import serve as serve_mod

    for is_moe, expected_dp, expected_nnodes, expected_node_rank in (
        (False, 1, 2, 1),
        (True, 4, 8, 3),
    ):
        target_pc = _make_multinode_dp_tp_parallel_config(node_rank=3)
        draft_pc = _make_multinode_dp_tp_parallel_config(node_rank=3)
        fake_vllm_config = SimpleNamespace(
            parallel_config=target_pc,
            model_config=SimpleNamespace(is_moe=is_moe),
            speculative_config=SimpleNamespace(draft_parallel_config=draft_pc),
        )
        fake_vllm_config.reconfigure_for_independent_dp_rank = (
            lambda cfg=fake_vllm_config: VllmConfig.reconfigure_for_independent_dp_rank(
                cfg  # type: ignore[arg-type]
            )
        )

        fake_engine_args = MagicMock()
        fake_engine_args.create_engine_config.return_value = fake_vllm_config
        fake_executor = MagicMock()
        args = SimpleNamespace(headless_client_handshake_address=None)

        with (
            patch.object(
                serve_mod.vllm.AsyncEngineArgs,
                "from_cli_args",
                return_value=fake_engine_args,
            ),
            patch.object(serve_mod, "propagate_flash_late_interaction"),
            patch.object(serve_mod, "MultiprocExecutor", return_value=fake_executor),
        ):
            serve_mod.run_headless(args)  # type: ignore[arg-type]

        assert target_pc.data_parallel_size == expected_dp
        assert target_pc.nnodes == expected_nnodes
        assert target_pc.node_rank == expected_node_rank
        assert draft_pc.data_parallel_size == expected_dp
        assert draft_pc.nnodes == expected_nnodes
        assert draft_pc.node_rank == expected_node_rank
        fake_executor.start_worker_monitor.assert_called_once_with(inline=True)
