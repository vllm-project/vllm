# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for weight transfer engine backends.

Unit tests for engine classes (parsing, validation, registry).
Integration tests for NCCL and IPC weight transfer between processes using Ray.
"""

import builtins
import dataclasses
import importlib
import importlib.util
import math
import pickle
import runpy
import threading
import time
from contextlib import ExitStack, nullcontext
from functools import cached_property
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pybase64 as base64
import pytest
import ray
import safetensors.torch
import torch
from huggingface_hub import save_torch_state_dict
from torch.multiprocessing.reductions import reduce_tensor

from vllm.config.load import LoadConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    ModuleSource,
    ParamMeta,
    RayVLLMWeightSyncClient,
    Shard,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
    sparse_disk_engine,
)
from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
)
from vllm.distributed.weight_transfer.ipc_engine import (
    IPCTrainerInitInfo,
    IPCTrainerWeightTransferEngine,
    IPCWeightTransferEngine,
    IPCWeightTransferInitInfo,
    IPCWeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.nccl_common import (
    run_trainer_rendezvous,
    uid_init_process_group,
)
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
    NCCLWeightTransferInitInfo,
    NCCLWeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.packed_tensor import (
    DEFAULT_PACKED_BUFFER_SIZE_BYTES,
    DEFAULT_PACKED_NUM_BUFFERS,
)
from vllm.distributed.weight_transfer.sparse_disk_engine import (
    SparseDiskTrainerInitInfo,
    SparseDiskTrainerWeightTransferEngine,
    SparseDiskWeightTransferEngine,
    patch_file,
    save_sparse_patches,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseNCCLTrainerInitInfo,
    SparseNCCLTrainerWeightTransferEngine,
    SparseNCCLWeightTransferEngine,
    SparseNCCLWeightTransferUpdateInfo,
    SparseWeightPatch,
)
from vllm.platforms import current_platform
from vllm.utils.nccl import _nccl_has_no_cache
from vllm.utils.network_utils import get_open_port, get_open_ports_list


def _init_ray_for_weight_transfer() -> None:
    if ray.is_initialized():
        return
    ray.init(
        ignore_reinit_error=True,
        runtime_env={
            "env_vars": {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
            }
        },
    )


def _get_ray_assigned_device() -> torch.device:
    gpu_ids = ray.get_gpu_ids()
    if not gpu_ids:
        return torch.device("cuda:0")
    return torch.device(f"cuda:{int(gpu_ids[0])}")


def _set_ray_assigned_device() -> torch.device:
    device = _get_ray_assigned_device()
    current_platform.set_device(device)
    return device


def create_mock_parallel_config(
    rank: int = 0,
    world_size: int = 1,
    dp_rank: int = 0,
) -> ParallelConfig:
    """Create a mock ParallelConfig for testing."""
    config = MagicMock(spec=ParallelConfig)
    config.rank = rank
    config.world_size = world_size
    config.data_parallel_rank = dp_rank
    config.data_parallel_index = dp_rank
    return config


def create_mock_vllm_config(
    rank: int = 0,
    world_size: int = 1,
    dp_rank: int = 0,
) -> MagicMock:
    """Create a mock VllmConfig exposing parallel_config and model_config."""
    vllm_config = MagicMock()
    vllm_config.parallel_config = create_mock_parallel_config(rank, world_size, dp_rank)
    vllm_config.model_config = MagicMock()
    return vllm_config


# --- Unit Tests: NCCLWeightTransferUpdateInfo Validation ---


class TestNCCLWeightTransferUpdateInfoValidation:
    """Test NCCLWeightTransferUpdateInfo dataclass validation."""

    def test_valid_update_info(self):
        info = NCCLWeightTransferUpdateInfo(
            names=["layer.weight", "layer.bias"],
            dtype_names=["float32", "float32"],
            shapes=[[10, 10], [10]],
        )
        assert info.names == ["layer.weight", "layer.bias"]
        assert info.dtype_names == ["float32", "float32"]
        assert info.shapes == [[10, 10], [10]]

    def test_mismatched_dtype_names_raises(self):
        with pytest.raises(ValueError, match="dtype_names"):
            NCCLWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32"],  # Only one dtype
                shapes=[[10, 10], [10]],
            )

    def test_mismatched_shapes_raises(self):
        with pytest.raises(ValueError, match="shapes"):
            NCCLWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32", "float32"],
                shapes=[[10, 10]],  # Only one shape
            )

    def test_empty_lists_valid(self):
        info = NCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[])
        assert len(info.names) == 0


# --- Unit Tests: SparseNCCLWeightTransferUpdateInfo Validation ---


class TestSparseNCCLWeightTransferUpdateInfoValidation:
    """Test SparseNCCLWeightTransferUpdateInfo dataclass validation."""

    def test_valid_sparse_update_info(self):
        info = SparseNCCLWeightTransferUpdateInfo(
            names=["layer.weight", "layer.bias"],
            dtype_names=["float32", "bfloat16"],
            shapes=[[10, 10], [10]],
            num_updates_list=[4, 2],
            wire_batch_bytes=1024,
        )
        assert info.num_updates_list == [4, 2]

    def test_mismatched_dtype_names_raises(self):
        with pytest.raises(ValueError, match="dtype_names"):
            SparseNCCLWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32"],
                shapes=[[10, 10], [10]],
                num_updates_list=[4, 2],
                wire_batch_bytes=1024,
            )

    def test_rejects_empty_num_updates_list(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            SparseNCCLWeightTransferUpdateInfo(
                names=[],
                dtype_names=[],
                shapes=[],
                num_updates_list=[],
                wire_batch_bytes=1024,
            )

    def test_rejects_mismatched_num_updates(self):
        with pytest.raises(ValueError, match="`num_updates_list`"):
            SparseNCCLWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32", "float32"],
                shapes=[[10, 10], [10]],
                num_updates_list=[3],
                wire_batch_bytes=1024,
            )

    def test_rejects_negative_num_updates(self):
        with pytest.raises(ValueError, match="non-negative"):
            SparseNCCLWeightTransferUpdateInfo(
                names=["layer.weight"],
                dtype_names=["float32"],
                shapes=[[10, 10]],
                num_updates_list=[-1],
                wire_batch_bytes=1024,
            )


# --- Unit Tests: Engine Parsing ---


@pytest.mark.parametrize(
    "engine_type",
    [
        NCCLWeightTransferEngine,
        NCCLTrainerWeightTransferEngine,
        SparseNCCLWeightTransferEngine,
        SparseNCCLTrainerWeightTransferEngine,
    ],
)
def test_nccl_shutdown_destroys_communicator_once(engine_type):
    engine = object.__new__(engine_type)
    group = MagicMock()
    engine.model_update_group = group

    engine.shutdown()
    engine.shutdown()

    group.destroy.assert_called_once_with()
    assert engine.model_update_group is None


class TestNCCLEngineParsing:
    """Test NCCLWeightTransferEngine parsing methods."""

    def _make_engine(self):
        config = WeightTransferConfig(backend="nccl")
        return NCCLWeightTransferEngine(
            config,
            create_mock_vllm_config(),
            torch.device("cuda"),
            MagicMock(spec=torch.nn.Module),
        )

    def test_parse_init_info_valid(self):
        engine = self._make_engine()
        init_info = engine.parse_init_info(
            {
                "master_address": "127.0.0.1",
                "master_port": 12345,
                "rank_offset": 1,
                "world_size": 3,
            }
        )
        assert isinstance(init_info, NCCLWeightTransferInitInfo)
        assert init_info.master_address == "127.0.0.1"
        assert init_info.master_port == 12345
        assert init_info.rank_offset == 1
        assert init_info.world_size == 3

    def test_parse_init_info_missing_field_raises(self):
        engine = self._make_engine()
        with pytest.raises(ValueError, match="Invalid init_info"):
            engine.parse_init_info({"master_address": "127.0.0.1"})

    def test_parse_update_info_valid(self):
        engine = self._make_engine()
        update_info = engine.parse_update_info(
            {
                "names": ["w1", "w2"],
                "dtype_names": ["float32", "bfloat16"],
                "shapes": [[100, 100], [50]],
                "src": 1,
            }
        )
        assert isinstance(update_info, NCCLWeightTransferUpdateInfo)
        assert update_info.names == ["w1", "w2"]
        assert update_info.dtype_names == ["float32", "bfloat16"]
        assert update_info.shapes == [[100, 100], [50]]
        assert update_info.src == 1

    def _planning_engine(self, monkeypatch, plan_loads):
        """An engine initialised with `use_load_plan`, and the log of its
        `start_reload` and `plan_loads` calls."""
        import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod
        import vllm.model_executor.model_loader.reload as reload_mod

        monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
        monkeypatch.setattr(
            nccl_engine_mod, "worker_init_process_group", lambda info, pc: MagicMock()
        )
        calls: list[tuple] = []
        monkeypatch.setattr(
            reload_mod, "start_reload", lambda model: calls.append(("start", model))
        )

        def logged_plan_loads(model, metas):
            calls.append(("plan", model, list(metas)))
            return plan_loads(model, metas)

        monkeypatch.setattr(reload_mod, "plan_loads", logged_plan_loads)
        engine = self._make_engine()
        engine.model._ckpt_param_names = frozenset()  # as a direct cold start records
        engine.init_transfer_engine(
            NCCLWeightTransferInitInfo(
                master_address="127.0.0.1",
                master_port=12345,
                rank_offset=1,
                world_size=2,
                use_load_plan=True,
                metadata=[("w", "float32", [4])],
            )
        )
        return engine, calls

    def test_use_load_plan_plans_at_the_first_target_update(self, monkeypatch):
        """Not at init: after `start_reload`, once, and not for a draft."""
        engine, calls = self._planning_engine(monkeypatch, lambda m, metas: "plan")
        assert calls == []
        target, draft = engine.model, MagicMock(spec=torch.nn.Module)
        engine.set_weight_update_target(draft, None)
        engine.start_weight_update()
        engine.reset_weight_update_target()
        assert calls == [("start", draft)]
        for _ in range(2):
            engine.start_weight_update()
        assert calls[1:] == [
            ("start", target),
            ("plan", target, [ParamMeta("w", torch.float32, (4,))]),
            ("start", target),
        ]
        assert engine._plan == "plan"

    def test_use_load_plan_failure_falls_back_to_load_weights(self, monkeypatch):
        """A plan failure at the first update raises with a note; later
        updates skip planning (load_weights repairs the model)."""

        def plan_loads(model, metas):
            raise RuntimeError("load plan: lonely names")

        engine, calls = self._planning_engine(monkeypatch, plan_loads)
        with pytest.raises(RuntimeError, match="lonely names") as exc:
            engine.start_weight_update()
        assert any("mid-reload" in note for note in exc.value.__notes__)
        engine.start_weight_update()  # plans no more
        assert [c[0] for c in calls] == ["start", "plan", "start"]
        assert engine._plan is None

    @pytest.mark.parametrize("refusal", ["layerwise", "eplb"])
    def test_use_load_plan_refusal_at_init_leaves_the_model(self, monkeypatch, refusal):
        """A configuration no plan supports is refused at init, after the
        group forms (then destroyed) and before any `start_reload` changes the
        model."""
        import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod
        from vllm.model_executor.model_loader.reload.direct import (
            record_checkpoint_layout,
        )

        monkeypatch.setenv(
            "VLLM_RELOAD_MODE", "layerwise" if refusal == "layerwise" else "direct"
        )
        group = MagicMock()
        monkeypatch.setattr(
            nccl_engine_mod, "worker_init_process_group", lambda info, pc: group
        )
        model = _module_with(("w", torch.arange(6.0).view(2, 3)))
        if refusal == "eplb":  # a layerwise cold start records no layout
            record_checkpoint_layout(model)
        model.w.data = model.w.data.t()  # post-load processing re-laid it out
        if refusal == "eplb":
            parallel = SimpleNamespace(enable_eplb=True)
            model.moe_config = SimpleNamespace(moe_parallel_config=parallel)
        engine = NCCLWeightTransferEngine(
            WeightTransferConfig(backend="nccl"),
            create_mock_vllm_config(),
            torch.device("cpu"),
            model,
        )
        match = "reloads layerwise" if refusal == "layerwise" else "EPLB"
        with pytest.raises(RuntimeError, match=match):
            engine.init_transfer_engine(
                NCCLWeightTransferInitInfo(
                    master_address="127.0.0.1",
                    master_port=12345,
                    rank_offset=1,
                    world_size=2,
                    use_load_plan=True,
                    metadata=[("w", "float32", [2, 3])],
                )
            )
        group.destroy.assert_called_once()
        assert engine.model_update_group is None
        assert model.w.device.type == "cpu"  # not moved to meta (layerwise)
        assert model.w.shape == (3, 2)  # not viewed back (direct)
        assert not hasattr(model, "_direct_reload_begun")

    @pytest.mark.parametrize("draft", [False, True])
    def test_use_load_plan_worker_backstop(self, monkeypatch, draft):
        """`receive_weights` checks a target update against the init
        metadata; a draft update is not checked (it uses load_weights)."""
        import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod

        engine = self._make_engine()
        engine.model_update_group = MagicMock()
        engine._plan = MagicMock()
        engine._plan_manifest = nccl_engine_mod._manifest(
            [ParamMeta("w", torch.float32, (4,))]
        )
        consumed = []
        monkeypatch.setattr(
            nccl_engine_mod,
            "packed_nccl_broadcast_consumer",
            lambda **kw: consumed.append(list(kw["iterator"])),
        )
        engine.packed = True
        if draft:
            engine.set_weight_update_target(MagicMock(), None)
        update = NCCLWeightTransferUpdateInfo(
            names=["w"], dtype_names=["float32"], shapes=[[8]]
        )
        if draft:
            engine.receive_weights(update)
            assert consumed == [[("w", ([8], torch.float32))]]
        else:
            with pytest.raises(ValueError, match="declared at init as"):
                engine.receive_weights(update)
            assert consumed == []


@pytest.mark.parametrize("backend", ["nccl", "sparse_nccl"])
def test_use_load_plan_refused_after_the_group_forms(monkeypatch, backend):
    """Both dense and sparse NCCL backends refuse `use_load_plan` without
    metadata after the group forms, so the error reaches the trainer, and
    destroy the group."""
    import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod
    import vllm.distributed.weight_transfer.sparse_nccl_engine as sparse_mod

    sparse = backend == "sparse_nccl"
    group = MagicMock()
    monkeypatch.setattr(
        sparse_mod if sparse else nccl_engine_mod,
        "worker_init_process_group",
        lambda info, pc: group,
    )
    cls = SparseNCCLWeightTransferEngine if sparse else NCCLWeightTransferEngine
    engine = cls(
        WeightTransferConfig(backend=backend),
        create_mock_vllm_config(),
        torch.device("cuda"),
        MagicMock(spec=torch.nn.Module),
    )
    init_info = NCCLWeightTransferInitInfo(
        master_address="127.0.0.1",
        master_port=12345,
        rank_offset=1,
        world_size=2,
        use_load_plan=True,
    )
    with pytest.raises(ValueError, match="metadata"):
        engine.init_transfer_engine(init_info)
    group.destroy.assert_called_once()
    assert engine.model_update_group is None


def test_nccl_update_must_match_the_load_plan_manifest():
    from vllm.distributed.weight_transfer.nccl_engine import (
        _check_manifest,
        _manifest,
    )

    manifest = _manifest(
        [ParamMeta("w", torch.float32, (4,)), ParamMeta("v", torch.float32, (4,))]
    )
    _check_manifest(manifest, [("w", torch.float32, [4])])  # a subset
    for sent in (
        ("x", torch.float32, [4]),
        ("w", torch.bfloat16, [4]),
        ("w", torch.float32, [8]),
    ):
        problem = "not declared" if sent[0] == "x" else "declared at init as"
        with pytest.raises(ValueError, match=f"{sent[0]!r}.*{problem}.*re-init"):
            _check_manifest(manifest, [sent])


@pytest.mark.parametrize("rank", [0, 1])
def test_nccl_trainer_refuses_an_update_off_the_load_plan(monkeypatch, rank):
    """With `use_load_plan` every trainer rank (the sender, and rank 1 that
    is outside the transfer group) checks each update against the metadata
    sent at init, before any RPC, broadcast or gather."""
    import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod

    monkeypatch.setattr(
        nccl_engine_mod, "open_trainer_endpoint", lambda info, rank: object()
    )
    module = _module_with(("w", torch.zeros(4)), ("v", torch.zeros(2)))
    source = ModuleSource(module)
    client = RecordingClient()
    engine = NCCLTrainerWeightTransferEngine.trainer_init(
        NCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank=rank,
            use_load_plan=True,
        ),
        client=client,
        source=source,
    )
    module.w = torch.nn.Parameter(torch.zeros(8), requires_grad=False)
    del source.metadata  # cached on first read
    with pytest.raises(ValueError, match="'w'.*declared at init as"):
        engine.send_weights()
    assert client.order == (["init"] if rank == 0 else [])


# --- Unit Tests: Engine Registry ---


class TestEngineRegistry:
    """Test weight transfer engine registry."""

    def test_create_engine_nccl(self):
        config = WeightTransferConfig(backend="nccl")
        engine = WeightTransferEngineFactory.create_engine(
            config,
            create_mock_vllm_config(),
            torch.device("cuda"),
            MagicMock(spec=torch.nn.Module),
        )
        assert isinstance(engine, NCCLWeightTransferEngine)

    def test_create_engine_ipc(self):
        config = WeightTransferConfig(backend="ipc")
        engine = WeightTransferEngineFactory.create_engine(
            config,
            create_mock_vllm_config(),
            torch.device("cuda"),
            MagicMock(spec=torch.nn.Module),
        )
        assert isinstance(engine, IPCWeightTransferEngine)

    def test_create_engine_sparse_nccl(self):
        config = WeightTransferConfig(backend="sparse_nccl")
        engine = WeightTransferEngineFactory.create_engine(
            config,
            create_mock_vllm_config(),
            torch.device("cuda"),
            MagicMock(spec=torch.nn.Module),
        )
        assert isinstance(engine, SparseNCCLWeightTransferEngine)

    def test_modelexpress_registration_is_native_and_lazy(self, monkeypatch):
        from vllm.distributed.weight_transfer import factory

        imported = []
        module = MagicMock()
        module.ModelExpressWeightTransferEngine.__name__ = (
            "ModelExpressWeightTransferEngine"
        )

        def import_module(name):
            imported.append(name)
            return module

        monkeypatch.setattr(factory.importlib, "import_module", import_module)
        config = WeightTransferConfig(backend="modelexpress")
        vllm_config = create_mock_vllm_config()
        device = torch.device("cpu")
        model = MagicMock(spec=torch.nn.Module)

        assert imported == []
        engine = WeightTransferEngineFactory.create_engine(
            config, vllm_config, device, model
        )

        assert imported == ["vllm.distributed.weight_transfer.modelexpress_engine"]
        module.ModelExpressWeightTransferEngine.assert_called_once_with(
            config, vllm_config, device, model
        )
        assert engine is module.ModelExpressWeightTransferEngine.return_value

    def test_connex_registration_is_native_and_lazy(self, monkeypatch):
        from vllm.distributed.weight_transfer import factory

        imported = []
        module = MagicMock()
        module.ConnexWeightTransferEngine.__name__ = "ConnexWeightTransferEngine"

        def import_module(name):
            imported.append(name)
            return module

        monkeypatch.setattr(factory.importlib, "import_module", import_module)
        config = WeightTransferConfig(backend="connex")
        vllm_config = create_mock_vllm_config()
        device = torch.device("cpu")
        model = MagicMock(spec=torch.nn.Module)

        assert imported == []
        engine = WeightTransferEngineFactory.create_engine(
            config, vllm_config, device, model
        )

        assert imported == ["vllm.distributed.weight_transfer.connex_engine"]
        module.ConnexWeightTransferEngine.assert_called_once_with(
            config, vllm_config, device, model
        )
        assert engine is module.ConnexWeightTransferEngine.return_value

    def test_connex_missing_package_raises_install_hint(self, monkeypatch):
        import sys

        for name in [
            m for m in sys.modules if m == "connex" or m.startswith("connex.")
        ]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.delitem(
            sys.modules, "vllm.distributed.weight_transfer.connex_engine", raising=False
        )
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "connex" or name.startswith("connex."):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ImportError, match="connex-ai"):
            importlib.import_module("vllm.distributed.weight_transfer.connex_engine")

    def test_create_engine_invalid_backend(self):
        config = WeightTransferConfig(backend="invalid")
        with pytest.raises(ValueError, match="Invalid weight transfer backend"):
            WeightTransferEngineFactory.create_engine(
                config,
                create_mock_vllm_config(),
                torch.device("cuda"),
                MagicMock(spec=torch.nn.Module),
            )

    def test_register_duplicate_raises(self):
        with pytest.raises(ValueError, match="already registered"):
            WeightTransferEngineFactory.register_engine(
                "nccl", NCCLWeightTransferEngine
            )


# --- Test receive_weights without init raises ---


def test_nccl_receive_weights_without_init_raises():
    """Test that receive_weights raises if init_transfer_engine wasn't called."""
    if torch.accelerator.device_count() < 1:
        pytest.skip("Need at least 1 GPU for this test")

    config = WeightTransferConfig(backend="nccl")
    engine = NCCLWeightTransferEngine(
        config,
        create_mock_vllm_config(),
        torch.device("cuda"),
        MagicMock(spec=torch.nn.Module),
    )

    update_info = NCCLWeightTransferUpdateInfo(
        names=["w"], dtype_names=["float32"], shapes=[[10]]
    )

    with pytest.raises(RuntimeError, match="not initialized"):
        engine.receive_weights(update_info)


def test_nccl_disabled_communicator_raises(monkeypatch):
    """A disabled PyNccl communicator would turn every broadcast into a no-op."""
    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "1")
    with pytest.raises(RuntimeError, match="would be a no-op"):
        uid_init_process_group(b"\x00" * 128, rank=0, world_size=2, device=0)


def test_sparse_nccl_receive_weights_without_init_raises():
    """Test that sparse receive raises if init_transfer_engine wasn't called."""
    if torch.accelerator.device_count() < 1:
        pytest.skip("Need at least 1 GPU for this test")

    config = WeightTransferConfig(backend="sparse_nccl")
    engine = SparseNCCLWeightTransferEngine(
        config,
        create_mock_vllm_config(),
        torch.device("cuda"),
        MagicMock(spec=torch.nn.Module),
    )

    update_info = SparseNCCLWeightTransferUpdateInfo(
        names=["w"],
        dtype_names=["float32"],
        shapes=[[10]],
        num_updates_list=[2],
        wire_batch_bytes=1024,
    )

    with pytest.raises(RuntimeError, match="not initialized"):
        engine.receive_weights(update_info)


# --- Integration Test: NCCL Weight Transfer Between Ray Tasks ---


@ray.remote(num_gpus=1)
def trainer_broadcast_tensor(
    master_address: str,
    master_port: int,
    world_size: int,
    tensor_shape: list[int],
    tensor_dtype: str,
    stale_master_port: int | None = None,
) -> bool:
    """Trainer task that broadcasts a tensor via NCCL.

    With `stale_master_port`, it first connects there and abandons that
    connection without shutdown, like a trainer that crashed and reconnected.
    """
    import torch

    device = _set_ray_assigned_device()

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    if stale_master_port is not None:
        stale_pg = StatelessProcessGroup.create(
            host=master_address,
            port=stale_master_port,
            rank=0,
            world_size=world_size,
        )
        PyNcclCommunicator(stale_pg, device=device.index)

    # Create process group as rank 0 (trainer)
    pg = StatelessProcessGroup.create(
        host=master_address,
        port=master_port,
        rank=0,
        world_size=world_size,
    )
    comm = PyNcclCommunicator(pg, device=device.index)

    # Create and broadcast the tensor
    dtype = getattr(torch, tensor_dtype)
    tensor_to_send = torch.ones(tensor_shape, dtype=dtype, device=device)
    comm.broadcast(tensor_to_send, src=0, stream=torch.cuda.current_stream())
    torch.accelerator.synchronize()

    return True


# max_calls=1: a batch-invariant run leaves NCCL pins in the worker process.
@ray.remote(num_gpus=1, max_calls=1)
def inference_receive_tensor(
    master_address: str,
    master_port: int,
    world_size: int,
    tensor_shape: list[int],
    tensor_dtype: str,
    batch_invariant: bool = False,
    stale_master_port: int | None = None,
) -> dict:
    """Inference task that receives tensor via NCCLWeightTransferEngine.

    With `stale_master_port`, the engine is first initialized there and then
    initialized again without shutdown.
    """
    import contextlib
    from unittest.mock import MagicMock

    import torch

    _set_ray_assigned_device()
    if batch_invariant:
        from vllm.model_executor.determinism.batch_invariant import (
            override_envs_for_invariance,
        )

        override_envs_for_invariance()
        # Like vLLM's own groups, a pinned communicator makes NCCL read the
        # pins before the transfer group exists.
        torch.distributed.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{get_open_port()}",
            rank=0,
            world_size=1,
        )
        torch.distributed.all_reduce(torch.ones(1, device="cuda"))

    from vllm.config.parallel import ParallelConfig
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.distributed.weight_transfer.nccl_engine import (
        NCCLWeightTransferEngine,
        NCCLWeightTransferInitInfo,
        NCCLWeightTransferUpdateInfo,
    )

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.received = []

        def load_weights(self, weights):
            for name, tensor in weights:
                self.received.append((name, tensor.clone()))

    config = WeightTransferConfig(backend="nccl")
    vllm_config = MagicMock()
    parallel_config = MagicMock(spec=ParallelConfig)
    parallel_config.rank = 0
    parallel_config.world_size = 1
    parallel_config.data_parallel_rank = 0
    parallel_config.data_parallel_index = 0
    vllm_config.parallel_config = parallel_config
    vllm_config.model_config = MagicMock()

    recorder = Recorder()
    engine = NCCLWeightTransferEngine(
        config, vllm_config, torch.device("cuda"), recorder
    )
    # Transport-only test: bypass the set_current_vllm_config context that
    # receive_weights enters, since vllm_config here is a mock.
    import vllm.config as _vllm_config_mod

    _vllm_config_mod.set_current_vllm_config = (
        lambda cfg: contextlib.nullcontext()  # type: ignore[misc]
    )

    # Initialize the engine (joins as rank 1)
    # Trainer broadcasts a single tensor unpacked, so the worker must not
    # expect the packed wire format (packed is a must-agree wire param shipped
    # on the init info).
    init_info = NCCLWeightTransferInitInfo(
        master_address=master_address,
        master_port=master_port,
        rank_offset=1,  # Trainer is rank 0, we become rank 1
        world_size=world_size,
        packed=False,
    )
    stale_group = None
    if stale_master_port is not None:
        engine.init_transfer_engine(
            dataclasses.replace(init_info, master_port=stale_master_port)
        )
        stale_group = engine.model_update_group
    engine.init_transfer_engine(init_info)

    update_info = NCCLWeightTransferUpdateInfo(
        names=["test.weight"],
        dtype_names=[tensor_dtype],
        shapes=[tensor_shape],
    )
    engine.receive_weights(update_info)
    torch.accelerator.synchronize()

    # Verify we received the tensor
    success = False
    received_shape = None
    received_sum = None

    if len(recorder.received) == 1:
        name, tensor = recorder.received[0]
        received_shape = list(tensor.shape)
        received_sum = tensor.sum().item()
        if received_shape == tensor_shape:
            expected_sum = 1.0 * torch.tensor(tensor_shape).prod().item()
            if abs(received_sum - expected_sum) < 0.01:
                success = True

    engine.shutdown()

    return {
        "success": success,
        "received_shape": received_shape,
        "received_sum": received_sum,
        "stale_group_destroyed": stale_group is not None and stale_group.disabled,
    }


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2,
    reason="Need at least 2 GPUs to run NCCL weight transfer test.",
)
@pytest.mark.parametrize(
    "batch_invariant",
    [
        pytest.param(False, id="default"),
        pytest.param(
            True,
            id="batch-invariant-worker",
            marks=pytest.mark.skipif(
                not _nccl_has_no_cache(), reason="Needs CUDA NCCL >= 2.29.7."
            ),
        ),
    ],
)
def test_nccl_weight_transfer_between_processes(batch_invariant):
    """Test NCCL weight transfer from trainer to inference process using Ray.

    This test verifies that the NCCLWeightTransferEngine can receive
    tensors broadcast by a trainer process via NCCL, including when the
    worker runs with batch-invariance NCCL pins the trainer does not have.
    """
    _init_ray_for_weight_transfer()

    master_address = "127.0.0.1"
    master_port = get_open_port()
    world_size = 2  # 1 trainer + 1 inference worker

    tensor_shape = [100, 100]
    tensor_dtype = "float32"

    inference_future = inference_receive_tensor.remote(
        master_address,
        master_port,
        world_size,
        tensor_shape,
        tensor_dtype,
        batch_invariant,
    )
    trainer_future = trainer_broadcast_tensor.remote(
        master_address, master_port, world_size, tensor_shape, tensor_dtype
    )

    # A mismatched NCCL config deadlocks instead of failing.
    trainer_result, result = ray.get([trainer_future, inference_future], timeout=300)

    assert trainer_result, "Trainer should complete successfully"
    assert result["success"], (
        f"Weight transfer failed. "
        f"Received shape: {result['received_shape']}, "
        f"Received sum: {result['received_sum']}"
    )


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2,
    reason="Need at least 2 GPUs to run NCCL weight transfer test.",
)
def test_nccl_weight_transfer_reinit_without_shutdown():
    """Re-initializing without shutdown, as a trainer that crashed and reconnected
    does, must destroy the previous communicator and still transfer."""
    _init_ray_for_weight_transfer()

    master_address = "127.0.0.1"
    stale_master_port, master_port = get_open_ports_list(2)
    world_size = 2
    tensor_shape = [100, 100]
    tensor_dtype = "float32"

    inference_future = inference_receive_tensor.remote(
        master_address,
        master_port,
        world_size,
        tensor_shape,
        tensor_dtype,
        stale_master_port=stale_master_port,
    )
    trainer_future = trainer_broadcast_tensor.remote(
        master_address,
        master_port,
        world_size,
        tensor_shape,
        tensor_dtype,
        stale_master_port=stale_master_port,
    )
    trainer_result, result = ray.get([trainer_future, inference_future], timeout=300)

    assert trainer_result
    assert result["success"], result
    assert result["stale_group_destroyed"], "previous communicator is still alive"


@ray.remote(num_gpus=1)
class MultiSourceInferenceWorker:
    def __init__(self, worker_rank: int, num_workers: int):
        import contextlib

        device = _set_ray_assigned_device()

        from vllm.config.weight_transfer import WeightTransferConfig
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLWeightTransferEngine,
        )

        class Recorder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.received: dict[str, float] = {}
                self.load_counts: dict[str, int] = {}

            def load_weights(self, weights):
                for name, tensor in weights:
                    self.received[name] = tensor.sum().item()
                    self.load_counts[name] = self.load_counts.get(name, 0) + 1

        self.recorder = Recorder()
        self.engine = NCCLWeightTransferEngine(
            WeightTransferConfig(backend="nccl"),
            create_mock_vllm_config(rank=worker_rank, world_size=num_workers),
            device,
            self.recorder,
        )
        import vllm.config as vllm_config_mod

        vllm_config_mod.set_current_vllm_config = (
            lambda cfg: contextlib.nullcontext()  # type: ignore[misc]
        )

    def ready(self):
        return True

    def initialize(self, init_info):
        self.engine.init_transfer_engine(self.engine.parse_init_info(init_info))

    def update(self, update_info):
        self.engine.receive_weights(self.engine.parse_update_info(update_info))

    def results(self):
        torch.accelerator.synchronize()
        results = {
            "received": self.recorder.received,
            "load_counts": self.recorder.load_counts,
        }
        self.engine.shutdown()
        return results


@ray.remote(num_gpus=1)
def trainer_send_from_source(
    receivers,
    master_address: str,
    master_port: int,
    world_size: int,
    num_sources: int,
    rank: int,
    tensor_shape: list[int],
    num_tensors_per_source: int,
    packed: bool,
) -> bool:
    from functools import cached_property

    device = _set_ray_assigned_device()

    from vllm.distributed.weight_transfer import (
        ParamMeta,
        WeightSource,
        WeightTransferTrainerFactory,
    )
    from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

    class Source(WeightSource):
        """Rank r owns (and broadcasts) `source_r.*`, like a pipeline stage."""

        @cached_property
        def metadata(self):
            return [
                ParamMeta(
                    f"source_{r}.weight_{i}",
                    torch.float32,
                    tuple(tensor_shape),
                    owners=(r,),
                )
                for r in range(num_sources)
                for i in range(num_tensors_per_source)
            ]

        def iter_full(self):
            for i in range(num_tensors_per_source):
                value = rank * num_tensors_per_source + i + 1
                yield (
                    f"source_{rank}.weight_{i}",
                    torch.full(tensor_shape, value, dtype=torch.float32, device=device),
                )

    class Client:
        def call(self, method, *args):
            return ray.get(
                [getattr(receiver, method).remote(*args) for receiver in receivers]
            )

        def init_weight_transfer_engine(self, init_info):
            self.call("initialize", init_info)

        def start_weight_update(self):
            pass

        def update_weights(self, update_info):
            self.call("update", update_info)

        def finish_weight_update(self, weight_version=None):
            pass

    engine = WeightTransferTrainerFactory.trainer_init(
        NCCLTrainerInitInfo(
            master_address=master_address,
            master_port=master_port,
            world_size=world_size,
            rank=rank,
            packed=packed,
            packed_buffer_size_bytes=1024,
        ),
        client=Client(),
        source=Source(),
    )
    for _ in range(2):
        engine.send_weights()
    engine.shutdown()
    return True


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4,
    reason="Need 4 GPUs for two NCCL sources and two inference workers.",
)
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
def test_nccl_weight_transfer_from_multiple_sources(packed):
    """Two trainer ranks each own and broadcast half the parameters (like
    pipeline stages); both workers receive all of them, twice (the second
    round reusing metadata)."""
    _init_ray_for_weight_transfer()

    master_address = "127.0.0.1"
    master_port = get_open_port()
    num_sources = 2
    num_workers = 2
    world_size = num_sources + num_workers
    tensor_shape = [8, 8]
    num_tensors_per_source = 10

    receivers = [
        MultiSourceInferenceWorker.remote(  # type: ignore[attr-defined]
            worker_rank, num_workers
        )
        for worker_rank in range(num_workers)
    ]
    ray.get([receiver.ready.remote() for receiver in receivers])
    futures = [
        trainer_send_from_source.remote(
            receivers,
            master_address,
            master_port,
            world_size,
            num_sources,
            rank,
            tensor_shape,
            num_tensors_per_source,
            packed,
        )
        for rank in range(num_sources)
    ]
    assert ray.get(futures, timeout=300) == [True] * num_sources
    expected_numel = math.prod(tensor_shape)
    expected = {
        f"source_{r}.weight_{i}": (r * num_tensors_per_source + i + 1) * expected_numel
        for r in range(num_sources)
        for i in range(num_tensors_per_source)
    }
    results = ray.get([receiver.results.remote() for receiver in receivers])
    for result in results:
        assert result["received"] == expected
        assert result["load_counts"] == dict.fromkeys(expected, 2)
    for receiver in receivers:
        ray.kill(receiver)


def test_sparse_nccl_checkpoint_chunks_to_ep_local_experts_cpu(monkeypatch):
    """Replay global expert patches through two EP-local loaders on CPU."""

    class CaptureClient:
        def __init__(self):
            self.order: list[str] = []
            self.update_infos: list[dict] = []

        def start_weight_update(self):
            self.order.append("start")

        def update_weights(self, update_info):
            self.order.append("update")
            self.update_infos.append(update_info)

        def finish_weight_update(self):
            self.order.append("finish")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_, **__: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda *_: nullcontext())

    client = CaptureClient()
    sender = SparseNCCLTrainerWeightTransferEngine(client=client)
    sender.model_update_group = MagicMock()
    sender.model_update_group.device = torch.device("cpu")
    wire_payloads = []
    sender.model_update_group.broadcast.side_effect = lambda tensor, **_: (
        wire_payloads.append(tensor.clone())
    )

    expert_names = [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
    ]
    client.start_weight_update()
    for name, index, value in zip(
        expert_names,
        (0, 3),
        (5.0, 7.0),
        strict=True,
    ):
        sender.send_weight_chunk(
            [
                SparseWeightPatch(
                    name=name,
                    indices=torch.tensor([index], dtype=torch.int32),
                    values=torch.tensor([value]),
                    full_shape=(2, 2),
                )
            ]
        )
    client.finish_weight_update()

    assert client.order == ["start", "update", "update", "finish"]
    assert [info["names"] for info in client.update_infos] == [
        [expert_names[0]],
        [expert_names[1]],
    ]
    assert [info["shapes"] for info in client.update_infos] == [
        [[2, 2]],
        [[2, 2]],
    ]
    assert [info["num_updates_list"] for info in client.update_infos] == [
        [1],
        [1],
    ]

    expected_gates = (
        [[5.0, -1.0], [-1.0, -1.0]],
        [[-1.0, -1.0], [-1.0, 7.0]],
    )
    for ep_rank, expected_gate in enumerate(expected_gates):
        model = torch.nn.Module()
        model.register_parameter(
            "w13_weight",
            torch.nn.Parameter(torch.full((1, 4, 2), -1.0), requires_grad=False),
        )
        local_name = expert_names[ep_rank]
        seen_names: list[str] = []
        loaded_names: set[str] = set()
        copy_count = [0]

        def load_weights(
            weights,
            local_name=local_name,
            target=model,
            seen=seen_names,
            loaded=loaded_names,
            count=copy_count,
        ):
            for name, checkpoint_weight in weights:
                seen.append(name)
                if name != local_name:
                    continue
                target.w13_weight.data[0, :2].copy_(checkpoint_weight)
                loaded.add(name)
                count[0] += 1
            return loaded

        model.load_weights = load_weights
        receiver = SparseNCCLWeightTransferEngine(
            WeightTransferConfig(backend="sparse_nccl"),
            create_mock_vllm_config(rank=ep_rank, world_size=2),
            torch.device("cpu"),
            model,
        )
        receiver.model_update_group = MagicMock()
        receiver.model_update_group.device = torch.device("cpu")
        payloads = iter(wire_payloads)
        receiver.model_update_group.broadcast.side_effect = (
            lambda tensor, payloads=payloads, **_: tensor.copy_(next(payloads))
        )

        receiver.start_weight_update()
        for update_info in client.update_infos:
            receiver.receive_weights(SparseNCCLWeightTransferUpdateInfo(**update_info))
        receiver.finish_weight_update()

        assert seen_names == expert_names
        assert loaded_names == {local_name}
        assert copy_count == [1]
        assert model.w13_weight[0, :2].tolist() == expected_gate
        assert model.w13_weight[0, 2:].eq(-1).all()
        foreign_value = 7.0 if ep_rank == 0 else 5.0
        assert not model.w13_weight.eq(foreign_value).any()
        receiver.shutdown()

    sender.shutdown()


def _sparse_test_patch(name, indices, values, dtype, full_shape=(4,)):
    return SparseWeightPatch(
        name=name,
        indices=torch.tensor(indices, dtype=torch.int32),
        values=torch.tensor(values, dtype=dtype),
        full_shape=full_shape,
    )


def _replay_sparse_patches(monkeypatch, patches, batch_bytes):
    """Send patches over a fake wire. Returns the receiving toy model, the wire, the
    tensors received, the number received at each load, and the receive call."""
    monkeypatch.setattr(
        "vllm.distributed.weight_transfer.sparse_nccl_engine._WIRE_BATCH_BYTES",
        batch_bytes,
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_, **__: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda *_: nullcontext())

    client = RecordingClient()
    sender = SparseNCCLTrainerWeightTransferEngine(client=client)
    sender.model_update_group = MagicMock()
    sender.model_update_group.device = torch.device("cpu")
    wire = []
    sender.model_update_group.broadcast.side_effect = lambda tensor, **_: wire.append(
        tensor.clone()
    )
    sender.send_weights(patches)

    model = torch.nn.Module()
    model.a = torch.nn.Parameter(
        torch.full((4,), -1.0, dtype=torch.bfloat16), requires_grad=False
    )
    model.b = torch.nn.Parameter(torch.full((2, 2), -1.0), requires_grad=False)

    received: list[torch.Tensor] = []
    loads: list[int] = []

    def load_weights(weights):
        loads.append(len(received))
        for name, weight in weights:
            getattr(model, name).data.copy_(weight)
        return {name for name, _ in weights}

    def receive_broadcast(tensor, **_):
        tensor.copy_(wire[len(received)])
        received.append(tensor)

    model.load_weights = load_weights
    receiver = SparseNCCLWeightTransferEngine(
        WeightTransferConfig(backend="sparse_nccl"),
        create_mock_vllm_config(),
        torch.device("cpu"),
        model,
    )
    receiver.model_update_group = MagicMock()
    receiver.model_update_group.device = torch.device("cpu")
    receiver.model_update_group.broadcast.side_effect = receive_broadcast
    info = SparseNCCLWeightTransferUpdateInfo(**client.last_update_info)
    return model, wire, received, loads, lambda: receiver.receive_weights(info)


@pytest.mark.parametrize(
    ("batch_bytes", "received_at_each_load"),
    [(1, [2, 4, 6]), (18, [2, 4]), (1 << 20, [3, 3])],
)
def test_sparse_nccl_wire_batches_land_every_patch_cpu(
    monkeypatch, batch_bytes, received_at_each_load
):
    """Each batch is applied before the next is received, and every patch lands in
    input order, including one name sent in two dtypes."""
    model, _, _, loads, receive = _replay_sparse_patches(
        monkeypatch,
        [
            _sparse_test_patch("a", [0, 1, 2], [1.0, 2.0, 3.0], torch.bfloat16),
            _sparse_test_patch("b", [3], [4.0], torch.float32, (2, 2)),
            _sparse_test_patch("a", [0], [5.0], torch.float32),
        ],
        batch_bytes,
    )

    receive()

    assert loads == received_at_each_load
    assert model.a.tolist() == [5.0, 2.0, 3.0, -1.0]
    assert model.b.tolist() == [[-1.0, -1.0], [-1.0, 4.0]]


def test_sparse_nccl_failed_batch_still_drains_the_wire_cpu(monkeypatch):
    """A failed batch skips the rest of the update but raises only once every
    broadcast has its receive, since an unmatched one would hang the trainer."""
    model, wire, received, _, receive = _replay_sparse_patches(
        monkeypatch,
        [
            _sparse_test_patch("a", [0], [float("nan")], torch.bfloat16),
            _sparse_test_patch("b", [2], [6.0], torch.float32, (2, 2)),
            _sparse_test_patch("b", [3], [7.0], torch.float32, (2, 2)),
        ],
        1,
    )

    with pytest.raises(ValueError, match="NaN"):
        receive()

    assert len(received) == len(wire)
    assert model.b.eq(-1).all()


class _SparsePlanModel(torch.nn.Module):
    """Small real model exercising every LoadPlan geometry under sparse NCCL:
    contiguous full tensor, row slice, strided column slice, transpose,
    split-dim reshape, multi-write, shared storage (packed experts), copy-time
    dtype cast, 0-D scalar, fill_on_reload padding, unneeded foreign expert /
    other PP stage, fallback loader, and derived state rebuilt in finish."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.full = torch.nn.Parameter(
            torch.zeros(4, 4, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.row_tp = torch.nn.Parameter(
            torch.zeros(2, 4, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.col_tp = torch.nn.Parameter(
            torch.zeros(4, 4, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.transposed = torch.nn.Parameter(
            torch.zeros(4, 3, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.reshaped = torch.nn.Parameter(
            torch.zeros(2, 3, 2, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.split_a = torch.nn.Parameter(
            torch.zeros(2, 2, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.split_b = torch.nn.Parameter(
            torch.zeros(2, 2, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        # Shared storage: two local experts packed into one w13 parameter.
        self.experts_w13 = torch.nn.Parameter(
            torch.zeros(2, 4, 4, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        # Copy-time cast: float32 checkpoint weight into bfloat16 parameter.
        self.cast_dst = torch.nn.Parameter(
            torch.zeros(4, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.scalar = torch.nn.Parameter(
            torch.zeros((), dtype=torch.float32, device=device), requires_grad=False
        )
        # Padded parameter marked fill_on_reload=True: padding rows must stay 0
        # and untouched live rows must NOT be zeroed by sparse updates.
        self.padded = torch.nn.Parameter(
            torch.zeros(6, 4, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.padded.fill_on_reload = True  # type: ignore[attr-defined]
        # Fallback weight: loader multiplies incoming tensor (not a pure copy_).
        self.fallback_w = torch.nn.Parameter(
            torch.zeros(4, dtype=torch.float32, device=device), requires_grad=False
        )
        self.derived = torch.zeros(4, 4, dtype=torch.bfloat16, device=device)
        self.load_calls: list[list[str]] = []

    def process_weights_after_loading(self) -> None:
        self.derived.copy_(self.full * 2)

    def load_weights(self, weights):
        loaded = set()
        seen = []
        for name, w in weights:
            seen.append(name)
            if name == "full":
                self.full.data.copy_(w)
            elif name == "row_tp":
                self.row_tp.data.copy_(w[2:4])
            elif name == "col_tp":
                # Non-contiguous destination slice (columns 1:3 of a 4x4 param).
                self.col_tp.data[:, 1:3].copy_(w[:, 2:4])
            elif name == "transposed":
                self.transposed.data.copy_(w.t())
            elif name == "reshaped":
                self.reshaped.data.copy_(w.unflatten(0, (2, 3)))
            elif name == "split":
                self.split_a.data.copy_(w[:, :2])
                self.split_b.data.copy_(w[:, 2:])
            elif name == "experts.0.gate":
                self.experts_w13.data[0, :2].copy_(w[:2, :])
            elif name == "experts.0.up":
                self.experts_w13.data[0, 2:].copy_(w[2:, :])
            elif name == "experts.1.gate":
                self.experts_w13.data[1, :2].copy_(w[:2, :])
            elif name == "experts.1.up":
                self.experts_w13.data[1, 2:].copy_(w[2:, :])
            elif name in ("experts.2.gate", "pp_other_stage.weight"):
                continue  # unneeded on this rank
            elif name == "cast_dst":
                self.cast_dst.data.copy_(w)
            elif name == "scalar":
                self.scalar.data.copy_(w)
            elif name == "padded":
                self.padded.data[:4].copy_(w)
                self.padded.data[4:].zero_()
            elif name == "fallback_w":
                # Reading/transforming incoming weight forces fallback.
                self.fallback_w.data.copy_(w + 1.0)
            else:
                raise AssertionError(name)
            loaded.add(name)
        self.load_calls.append(seen)
        return loaded


def _sparse_plan_base_weights(device: torch.device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(17)

    def make(shape, dtype):
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(
            dtype=dtype, device=device
        )

    return {
        "full": make((4, 4), torch.bfloat16),
        "row_tp": make((4, 4), torch.bfloat16),
        "col_tp": make((4, 4), torch.bfloat16),
        "transposed": make((3, 4), torch.bfloat16),
        "reshaped": make((6, 2), torch.bfloat16),
        "split": make((2, 4), torch.bfloat16),
        "experts.0.gate": make((4, 4), torch.bfloat16),
        "experts.0.up": make((4, 4), torch.bfloat16),
        "experts.1.gate": make((4, 4), torch.bfloat16),
        "experts.1.up": make((4, 4), torch.bfloat16),
        "experts.2.gate": make((4, 4), torch.bfloat16),
        "pp_other_stage.weight": make((4, 4), torch.bfloat16),
        "cast_dst": make((4,), torch.float32),
        "scalar": make((), torch.float32),
        "padded": make((4, 4), torch.bfloat16),
        "fallback_w": make((4,), torch.float32),
    }


def _cold_start_sparse_plan_model(
    weights: dict[str, torch.Tensor], device: torch.device
) -> _SparsePlanModel:
    from vllm.model_executor.model_loader.reload.direct import (
        record_checkpoint_layout,
    )

    model = _SparsePlanModel(device)
    model.load_weights(weights.items())
    record_checkpoint_layout(model)
    model.process_weights_after_loading()
    return model


def _apply_patches_to_dense(
    base: dict[str, torch.Tensor], patches: list[SparseWeightPatch]
) -> dict[str, torch.Tensor]:
    updated = {k: v.clone() for k, v in base.items()}
    for p in patches:
        flat = updated[p.name].reshape(-1)
        if p.indices.numel():
            flat[p.indices.to(torch.long)] = p.values.to(
                dtype=flat.dtype, device=flat.device
            )
    return updated


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda"),
        ),
    ],
)
@pytest.mark.parametrize("wire_batch_bytes", [16, 1 << 20])
def test_sparse_nccl_load_plan_bit_equal_to_cold_start(
    monkeypatch, device_type, wire_batch_bytes
):
    """Planned sparse NCCL matches a cold start on the patched checkpoint bit
    for bit across all geometries, skips unneeded weights, falls back only for
    non-direct loaders, keeps parameter addresses, and preserves fill_on_reload
    untouched/padding elements."""
    import vllm.distributed.weight_transfer.sparse_common as sparse_common_mod
    import vllm.distributed.weight_transfer.sparse_nccl_engine as sparse_mod

    device = torch.device(device_type)
    monkeypatch.setattr(sparse_mod, "_WIRE_BATCH_BYTES", wire_batch_bytes)
    monkeypatch.setattr(sparse_common_mod, "_INPLACE_APPLY_CHUNK", 5)
    if device_type == "cpu":
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_, **__: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.accelerator, "device_index", lambda *_: nullcontext())

    base = _sparse_plan_base_weights(device)
    metas = [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in base.items()]
    model = _cold_start_sparse_plan_model(base, device)
    ptrs = {n: p.data_ptr() for n, p in model.named_parameters()}
    derived_ptr = model.derived.data_ptr()

    # Drive real sender and receiver over an in-memory queue (sender and
    # receiver run on separate threads inside `_broadcast_chunk`).
    import queue

    wire: queue.Queue[torch.Tensor] = queue.Queue()

    receiver = SparseNCCLWeightTransferEngine(
        WeightTransferConfig(backend="sparse_nccl"),
        create_mock_vllm_config(),
        device,
        model,
    )
    recv_group = MagicMock()
    recv_group.device = device
    recv_group.broadcast.side_effect = lambda tensor, **_: tensor.copy_(wire.get())
    monkeypatch.setattr(
        sparse_mod, "worker_init_process_group", lambda info, pc: recv_group
    )

    send_group = MagicMock()
    send_group.device = device
    send_group.broadcast.side_effect = lambda tensor, **_: wire.put(tensor.clone())
    monkeypatch.setattr(sparse_mod, "open_trainer_endpoint", lambda info: send_group)

    class DirectClient:
        def init_weight_transfer_engine(self, init_info: dict) -> None:
            receiver.init_transfer_engine(NCCLWeightTransferInitInfo(**init_info))

        def start_weight_update(self) -> None:
            receiver.start_weight_update()

        def update_weights(self, update_info: dict) -> None:
            receiver.receive_weights(SparseNCCLWeightTransferUpdateInfo(**update_info))

        def finish_weight_update(self) -> None:
            receiver.finish_weight_update()

    client = DirectClient()
    sender = WeightTransferTrainerFactory.trainer_init(
        init_info=SparseNCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank=0,
            use_load_plan=True,
            metadata=metas,
        ),
        client=client,
    )
    assert isinstance(sender, SparseNCCLTrainerWeightTransferEngine)

    def make_patch(name: str, indices: list[int], values: list[float]):
        t = base[name]
        return SparseWeightPatch(
            name=name,
            indices=torch.tensor(indices, dtype=torch.int32, device=device),
            values=torch.tensor(values, dtype=t.dtype, device=device),
            full_shape=tuple(t.shape),
        )

    # Round 1: unsorted indices, mixed dtypes, repeated name, empty patch,
    # foreign expert, other PP stage, strided col_tp, split, padding, fallback.
    round1 = [
        make_patch("full", [15, 0, 5], [11.0, -3.5, 2.25]),
        make_patch("row_tp", [1, 10, 8, 15], [99.0, 4.5, -2.0, 7.5]),
        make_patch("col_tp", [0, 2, 3, 6, 15], [88.0, 1.5, -1.5, 3.25, 6.5]),
        make_patch("transposed", [11, 0, 5], [5.0, -4.0, 2.5]),
        make_patch("reshaped", [11, 2, 7], [-6.0, 1.25, 8.5]),
        make_patch("split", [7, 0, 3, 5], [10.0, 1.0, 4.0, 6.0]),
        make_patch("experts.0.gate", [1, 7, 12], [2.0, 3.0, 99.0]),
        make_patch("experts.0.up", [2, 9, 15], [99.0, -5.0, 8.0]),
        make_patch("experts.1.gate", [0, 5], [4.0, -2.5]),
        make_patch("experts.1.up", [8, 14], [6.0, 7.0]),
        make_patch("experts.2.gate", [0, 1, 2], [100.0, 200.0, 300.0]),
        make_patch("pp_other_stage.weight", [3, 4], [50.0, 60.0]),
        make_patch("cast_dst", [3, 1], [1.5, -2.5]),
        make_patch("scalar", [0], [9.25]),
        make_patch("padded", [0, 15], [3.5, -7.5]),
        make_patch("fallback_w", [2, 0], [5.0, -1.0]),
        # Empty patch and repeated name overwriting earlier index 0 on `full`.
        make_patch("full", [], []),
        make_patch("full", [0, 1], [42.0, -8.0]),
    ]
    # Round 2 reuses the same plan without re-tracing.
    round2 = [
        make_patch("col_tp", [7, 10], [-9.0, 12.5]),
        make_patch("experts.0.gate", [0, 1], [-1.25, 9.5]),
        make_patch("padded", [3], [6.25]),
        make_patch("experts.2.gate", [5], [123.0]),
    ]

    model.load_calls.clear()
    current = base
    for round_idx, patches in enumerate((round1, round2), start=1):
        sender.send_weights(patches)
        current = _apply_patches_to_dense(current, patches)
        expected = _cold_start_sparse_plan_model(current, device)
        for name, param in model.named_parameters():
            exp = expected.get_parameter(name)
            assert torch.equal(
                param.reshape(-1).view(torch.uint8),
                exp.reshape(-1).view(torch.uint8),
            ), f"round {round_idx} mismatch on {name}"
            assert param.data_ptr() == ptrs[name], f"{name} moved"
        assert torch.equal(
            model.derived.view(torch.uint8), expected.derived.view(torch.uint8)
        )
        assert model.derived.data_ptr() == derived_ptr
        assert not model.padded[4:].any()

    # After the first update's trace, only fallback_w should invoke load_weights
    # (and round 2 has no fallback, so zero load_weights calls in round 2).
    assert model.load_calls == [list(base.keys()), ["fallback_w"]]

    sender.shutdown()
    receiver.shutdown()


def test_sparse_nccl_load_plan_refusals_and_validation(monkeypatch):
    """Unsupported models (re-laid-out weight, non-in-place MoE backend, quant
    method, missing metadata) are refused at init; bad patches fail before
    touching the model and still drain the wire."""
    import vllm.distributed.weight_transfer.sparse_nccl_engine as sparse_mod
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.reload.direct import (
        record_checkpoint_layout,
    )

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_, **__: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda *_: nullcontext())

    # Trainer refuses use_load_plan=True without metadata before any RPC.
    client = RecordingClient()
    with pytest.raises(ValueError, match="requires metadata"):
        WeightTransferTrainerFactory.trainer_init(
            init_info=SparseNCCLTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=29500,
                world_size=2,
                rank=0,
                use_load_plan=True,
            ),
            client=client,
        )
    assert client.order == []

    # Worker refuses layout-changed, shuffled MoE, and quantized models at init
    # and destroys the NCCL group without touching model weights.
    class _FakeQuantMethod(QuantizeMethodBase):
        def create_weights(self, layer, *args, **kwargs):
            pass

        def apply(self, layer, *args, **kwargs):
            raise NotImplementedError

    for case, match in (
        ("layout_changed", "changed the layout"),
        ("moe_cutlass", "reorders or transforms"),
        ("quantized", "quant method"),
    ):
        model = _module_with(("w", torch.arange(6.0).view(2, 3)))
        record_checkpoint_layout(model)
        if case == "layout_changed":
            model.w.data = model.w.data.t()
        elif case == "moe_cutlass":
            m = object.__new__(UnquantizedFusedMoEMethod)
            torch.nn.Module.__init__(m)
            m.unquantized_backend = UnquantizedMoeBackend.FLASHINFER_CUTLASS
            model.quant_method = m
        elif case == "quantized":
            model.quant_method = _FakeQuantMethod()

        group = MagicMock()
        monkeypatch.setattr(
            sparse_mod, "worker_init_process_group", lambda info, pc, g=group: g
        )
        engine = SparseNCCLWeightTransferEngine(
            WeightTransferConfig(backend="sparse_nccl"),
            create_mock_vllm_config(),
            torch.device("cpu"),
            model,
        )
        with pytest.raises(RuntimeError, match=match):
            engine.init_transfer_engine(
                NCCLWeightTransferInitInfo(
                    master_address="127.0.0.1",
                    master_port=12345,
                    rank_offset=1,
                    world_size=2,
                    use_load_plan=True,
                    metadata=[("w", "float32", [2, 3])],
                )
            )
        group.destroy.assert_called_once()
        assert engine.model_update_group is None

    # Trainer manifest check rejects undeclared name / wrong shape before RPC.
    monkeypatch.setattr(sparse_mod, "open_trainer_endpoint", lambda info: MagicMock())
    client = RecordingClient()
    trainer = WeightTransferTrainerFactory.trainer_init(
        init_info=SparseNCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank=0,
            use_load_plan=True,
            metadata=[ParamMeta("w", torch.float32, (4, 4))],
        ),
        client=client,
    )
    assert client.last_init_info["use_load_plan"] is True
    assert client.last_init_info["metadata"] == [("w", "float32", [4, 4])]
    with pytest.raises(ValueError, match="not declared"):
        trainer.send_weights(
            [
                SparseWeightPatch(
                    name="unknown",
                    indices=torch.tensor([0], dtype=torch.int32),
                    values=torch.tensor([1.0]),
                    full_shape=(4, 4),
                )
            ]
        )
    assert client.order == ["init"]

    # Worker validation rejects NaN, OOB, and duplicate indices without writing
    # and still drains remaining wire batches.
    base = {"a": torch.zeros(4, dtype=torch.float32), "b": torch.zeros(4)}
    for bad_indices, bad_values, err_match in (
        ([0], [float("nan")], "NaN"),
        ([4], [1.0], "out-of-range"),
        ([-1], [1.0], "out-of-range"),
        ([2, 0, 2], [1.0, 2.0, 3.0], "duplicate"),
    ):
        model = torch.nn.Module()
        model.a = torch.nn.Parameter(base["a"].clone(), requires_grad=False)
        model.b = torch.nn.Parameter(base["b"].clone(), requires_grad=False)

        def load_weights(weights, m=model):
            for name, w in weights:
                getattr(m, name).data.copy_(w)
            return {n for n, _ in weights}

        model.load_weights = load_weights
        record_checkpoint_layout(model)

        monkeypatch.setattr(sparse_mod, "_WIRE_BATCH_BYTES", 1)
        wire: list[torch.Tensor] = []
        send_group = MagicMock()
        send_group.device = torch.device("cpu")
        send_group.broadcast.side_effect = lambda t, w=wire, **_: w.append(t.clone())
        monkeypatch.setattr(
            sparse_mod, "open_trainer_endpoint", lambda info, g=send_group: g
        )

        recv_group = MagicMock()
        recv_group.device = torch.device("cpu")
        received: list[torch.Tensor] = []

        def recv_bcast(t, w=wire, r=received, **_):
            t.copy_(w[len(r)])
            r.append(t)

        recv_group.broadcast.side_effect = recv_bcast
        monkeypatch.setattr(
            sparse_mod, "worker_init_process_group", lambda info, pc, g=recv_group: g
        )

        receiver = SparseNCCLWeightTransferEngine(
            WeightTransferConfig(backend="sparse_nccl"),
            create_mock_vllm_config(),
            torch.device("cpu"),
            model,
        )
        metas = [
            ParamMeta("a", torch.float32, (4,)),
            ParamMeta("b", torch.float32, (4,)),
        ]
        rec_client = RecordingClient()
        sender = WeightTransferTrainerFactory.trainer_init(
            init_info=SparseNCCLTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=29500,
                world_size=2,
                rank=0,
                use_load_plan=True,
                metadata=metas,
            ),
            client=rec_client,
        )
        receiver.init_transfer_engine(
            NCCLWeightTransferInitInfo(**rec_client.last_init_info)
        )
        receiver.start_weight_update()
        sender.send_weights(
            [
                _sparse_test_patch("a", bad_indices, bad_values, torch.float32),
                _sparse_test_patch("b", [1], [9.0], torch.float32),
            ]
        )
        info = SparseNCCLWeightTransferUpdateInfo(**rec_client.last_update_info)
        with pytest.raises(ValueError, match=err_match):
            receiver.receive_weights(info)
        assert len(received) == len(wire)
        assert model.a.eq(0).all()
        assert model.b.eq(0).all()
        receiver.shutdown()
        sender.shutdown()


_SPARSE_DISK_BASE = {
    "a": torch.arange(4, dtype=torch.bfloat16),
    "b": torch.zeros(2, 2),
    "c": torch.tensor([0.5, 1.0, 2.0]).to(torch.float8_e4m3fn),
    "rows": torch.arange(16, dtype=torch.bfloat16).view(4, 4),
    "cols": torch.arange(16, 32, dtype=torch.bfloat16).view(4, 4),
    "unused": torch.zeros(2),
    "norm": torch.ones(3, dtype=torch.bfloat16),
    "split": torch.arange(8, dtype=torch.bfloat16).view(2, 4),
    "scale": torch.tensor(2.0),
}
_SPARSE_DISK_MODEL_CONFIG = SimpleNamespace(
    quantization=None, dtype=torch.bfloat16, word_embeddings_untied_by_checkpoint=False
)


def _write_sparse_disk_checkpoint(folder, weights=_SPARSE_DISK_BASE):
    """A two-shard checkpoint with an index, in three dtypes."""
    folder.mkdir()
    save_torch_state_dict(dict(weights), folder, max_shard_size=80)
    assert len(list(folder.glob("model-*-of-00002.safetensors"))) == 2
    assert (folder / "model.safetensors.index.json").exists()


def _read_sparse_disk_checkpoint(folder):
    weights: dict[str, torch.Tensor] = {}
    for file in sorted(folder.glob("*.safetensors")):
        weights |= safetensors.torch.load_file(file)
    return weights


def _sparse_disk_model(weights):
    """A model cold-started on `weights` whose loaders take the halves a second
    tensor-parallel rank takes ("rows" along dim 0, "cols" along dim 1), split
    "split" along dim 1 over two parameters and double "a" in place, which a load
    plan leaves to `load_weights`; it skips "unused"."""
    from vllm.model_executor.model_loader.reload.direct import track_loaded_params
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    loaders = {
        "a": lambda p, w: p.copy_(w.mul_(2)),  # changes its input
        "rows": lambda p, w: p.copy_(w[2:]),
        "cols": lambda p, w: p.copy_(w[:, 2:]),
    }
    shapes = {"rows": (2, 4), "cols": (4, 2)}
    model = torch.nn.Module()
    params = {n: (t.shape, t.dtype) for n, t in _SPARSE_DISK_BASE.items()}
    params |= dict.fromkeys(("split_lo", "split_hi"), ((2, 2), torch.bfloat16))
    for name, (shape, dtype) in params.items():
        if name in ("unused", "split"):
            continue
        p = torch.nn.Parameter(
            torch.zeros(shapes.get(name, shape), dtype=dtype), requires_grad=False
        )
        p.weight_loader = loaders.get(name, lambda p, w: p.copy_(w))
        model.register_parameter(name, p)

    def load_weights(weights):
        params = dict(model.named_parameters())
        loaded = set()
        for name, w in weights:
            if name == "split":
                params["split_lo"].copy_(w[:, :2])
                params["split_hi"].copy_(w[:, 2:])
                loaded |= {"split_lo", "split_hi"}
            elif name in params:
                params[name].weight_loader(params[name], w)
                loaded.add(name)
        return loaded

    model.load_weights = load_weights
    track_loaded_params(model)  # as a direct-mode cold start does
    model.load_weights(weights.items())
    process_weights_after_loading(model, _SPARSE_DISK_MODEL_CONFIG, torch.device("cpu"))
    return model


def _bits(model):
    return {
        n: p.data.reshape(-1).view(torch.uint8).tolist()
        for n, p in model.named_parameters()
    }


def _dense_patch(weights, versions):
    """The weights after writing every patch of `versions`, in order."""
    weights = {name: t.clone() for name, t in weights.items()}
    for patches in versions:
        for patch in patches:
            weights[patch.name].view(-1)[patch.indices.long()] = patch.values
    return weights


_SPARSE_DISK_VERSIONS = [
    [
        _sparse_test_patch("a", [0, 3], [9.0, -9.0], torch.bfloat16),
        _sparse_test_patch("b", [3], [5.0], torch.float32, (2, 2)),
        _sparse_test_patch("c", [1], [4.0], torch.float8_e4m3fn, (3,)),
        _sparse_test_patch(
            "rows", [1, 9, 14], [-1.0, -2.0, -3.0], torch.bfloat16, (4, 4)
        ),
        _sparse_test_patch("norm", [0, 2], [0.5, 1.5], torch.bfloat16, (3,)),
        _sparse_test_patch(
            "split", [1, 2, 3, 6], [-1.0, -2.0, -3.0, -4.0], torch.bfloat16, (2, 4)
        ),
        _sparse_test_patch("scale", [0], [3.0], torch.float32, ()),
        _sparse_test_patch("cols", [], [], torch.bfloat16, (4, 4)),
    ],
    [
        _sparse_test_patch("a", [3], [7.0], torch.bfloat16),
        _sparse_test_patch("b", [0, 3], [1.0, 2.0], torch.float32, (2, 2)),
        _sparse_test_patch("unused", [1], [6.0], torch.float32, (2,)),
        _sparse_test_patch(
            "cols", [0, 3, 6, 13], [-4.0, -5.0, -6.0, -7.0], torch.bfloat16, (4, 4)
        ),
    ],
]


class _SparseDiskServer:
    """An inference server with one sparse disk worker on a toy model, driven
    as a `VLLMWeightSyncClient`."""

    def __init__(self, checkpoint):
        self.model = _sparse_disk_model(_read_sparse_disk_checkpoint(checkpoint))
        vllm_config = create_mock_vllm_config()
        vllm_config.load_config = LoadConfig()
        vllm_config.model_config = SimpleNamespace(
            model=str(checkpoint), revision=None, **vars(_SPARSE_DISK_MODEL_CONFIG)
        )
        self.engine = WeightTransferEngineFactory.create_engine(
            WeightTransferConfig(backend="sparse_disk"),
            vllm_config,
            torch.device("cpu"),
            self.model,
        )
        assert isinstance(self.engine, SparseDiskWeightTransferEngine)

    def catch_up(self, version):
        self.start_weight_update()
        self.update_weights({"version": version})
        self.finish_weight_update()

    def init_weight_transfer_engine(self, init_info):
        self.engine.init_transfer_engine(self.engine.parse_init_info(init_info))

    def start_weight_update(self):
        self.engine.start_weight_update()

    def update_weights(self, update_info):
        self.engine.receive_weights(self.engine.parse_update_info(update_info))

    def finish_weight_update(self, weight_version=None):
        self.engine.finish_weight_update()


@pytest.fixture
def _sparse_disk(tmp_path, monkeypatch):
    """A checkpoint, a patch directory and one server whose trainer published
    and sent both versions."""
    from vllm.model_executor.model_loader.reload import lifecycle

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(sparse_disk_engine, "_APPLY_CHUNK", 3)  # chunks cut names
    checkpoint, patch_dir = tmp_path / "checkpoint", tmp_path / "patches"
    _write_sparse_disk_checkpoint(checkpoint)
    patch_dir.mkdir()
    server = _SparseDiskServer(checkpoint)
    trainer = WeightTransferTrainerFactory.trainer_init(
        SparseDiskTrainerInitInfo(patch_dir=str(patch_dir), rank=0), client=server
    )
    assert isinstance(trainer, SparseDiskTrainerWeightTransferEngine)
    for patches in _SPARSE_DISK_VERSIONS:
        trainer.publish(patches)
        trainer.send_weights()
    return checkpoint, patch_dir, server


def test_sparse_disk_updates_equal_a_cold_start_on_the_patched_checkpoint_cpu(
    tmp_path, _sparse_disk
):
    """The trainer's sends, a reload after the weights were lost, and servers
    started later from the startup or a newer checkpoint all end bit for bit as a
    cold start on the densely patched checkpoint. A re-init with another base
    version and an update older than the model are refused."""
    checkpoint, patch_dir, server = _sparse_disk
    base = _read_sparse_disk_checkpoint(checkpoint)
    expected = _bits(_sparse_disk_model(_dense_patch(base, _SPARSE_DISK_VERSIONS)))
    assert _bits(server.model) == expected
    for p in server.model.parameters():
        p.data.fill_(0)  # as level 2 sleep discards them
    server.catch_up(2)
    assert _bits(server.model) == expected
    with pytest.raises(FileExistsError):  # each version is written once
        save_sparse_patches(_SPARSE_DISK_VERSIONS[1], patch_dir, 2)
    with pytest.raises(ValueError, match="started from version 0"):
        server.init_weight_transfer_engine(
            {"patch_dir": str(patch_dir), "base_version": 2}
        )
    server.init_weight_transfer_engine({"patch_dir": str(patch_dir)})  # reconnect
    v2, hidden = patch_file(patch_dir, 2), tmp_path / "v2"
    v2.rename(hidden)
    with pytest.raises(FileNotFoundError):
        server.catch_up(2)  # the rebuilt copy stops at version 1
    hidden.rename(v2)
    for older in (0, 1):  # would roll the model back
        with pytest.raises(RuntimeError, match="only move forward"):
            server.catch_up(older)
    newer = tmp_path / "newer"
    _write_sparse_disk_checkpoint(newer, _dense_patch(base, _SPARSE_DISK_VERSIONS[:1]))
    for start, base_version in ((checkpoint, 0), (newer, 1)):
        if base_version:
            patch_file(patch_dir, 1).unlink()  # pruned: in the newer checkpoint
        late = _SparseDiskServer(start)
        late.init_weight_transfer_engine(
            {"patch_dir": str(patch_dir), "base_version": base_version}
        )
        late.catch_up(2)
        assert _bits(late.model) == expected


def _rewrite_patch_file(path, edit):
    """Rewrite a patch file through `edit(tensors)`, past the writer's checks."""
    with safetensors.safe_open(path, framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        metadata = f.metadata()
    edit(tensors)
    path.write_bytes(safetensors.torch.save(tensors, metadata))


@pytest.mark.parametrize(
    ("bad", "edit", "error"),
    [
        (_sparse_test_patch("d", [0], [1.0], torch.float32), None, "not in the"),
        (
            _sparse_test_patch("a", [0], [1.0], torch.bfloat16, (2, 2)),
            None,
            ", the checkpoint",
        ),
        (_sparse_test_patch("a", [0], [1.0], torch.float32), None, ", the checkpoint"),
        (  # repeated across a chunk boundary
            _sparse_test_patch("a", [0, 1, 2, 3], [1.0] * 4, torch.bfloat16),
            lambda t: t["1.indices"].copy_(torch.tensor([0, 1, 2, 2])),
            "bad indices",
        ),
        (
            _sparse_test_patch("a", [3], [1.0], torch.bfloat16),
            lambda t: t["1.indices"].fill_(4),
            "bad indices",
        ),
    ],
)
def test_sparse_disk_bad_file_is_refused_before_any_write_cpu(
    _sparse_disk, bad, edit, error
):
    """A file with one bad patch is refused before it writes the host copy, so
    a new update to the last version restores the model."""
    _, patch_dir, server = _sparse_disk
    expected = _bits(server.model)
    good = _sparse_test_patch("b", [1], [3.0], torch.float32, (2, 2))
    path = save_sparse_patches([good, bad], patch_dir, 3)
    if edit is not None:
        _rewrite_patch_file(path, edit)
    server.start_weight_update()
    with pytest.raises(ValueError, match=error):
        server.update_weights({"version": 3})
    server.catch_up(2)  # a failed update ends the worker's session
    assert _bits(server.model) == expected


# --- Unit Tests: IPCWeightTransferUpdateInfo Validation ---


class TestIPCWeightTransferUpdateInfoValidation:
    """Test IPCWeightTransferUpdateInfo dataclass validation."""

    def test_valid_update_info(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        _, ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}]

        info = IPCWeightTransferUpdateInfo(
            names=["layer.weight"],
            dtype_names=["float32"],
            shapes=[[10, 10]],
            ipc_handles=ipc_handles,
        )
        assert info.names == ["layer.weight"]
        assert info.dtype_names == ["float32"]
        assert info.shapes == [[10, 10]]
        assert len(info.ipc_handles) == 1

    def test_mismatched_dtype_names_raises(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        _, ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}, {gpu_uuid: ipc_handle}]

        with pytest.raises(ValueError, match="dtype_names"):
            IPCWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32"],  # Only one dtype
                shapes=[[10, 10], [10]],
                ipc_handles=ipc_handles,
            )

    def test_mismatched_shapes_raises(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        _, ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}, {gpu_uuid: ipc_handle}]

        with pytest.raises(ValueError, match="shapes"):
            IPCWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32", "float32"],
                shapes=[[10, 10]],  # Only one shape
                ipc_handles=ipc_handles,
            )

    def test_mismatched_ipc_handles_raises(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        _, ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}]  # Only one handle

        with pytest.raises(ValueError, match="ipc_handles"):
            IPCWeightTransferUpdateInfo(
                names=["layer.weight", "layer.bias"],
                dtype_names=["float32", "float32"],
                shapes=[[10, 10], [10]],
                ipc_handles=ipc_handles,
            )

    def test_valid_update_info_from_pickled(self, monkeypatch):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}]

        pickled = base64.b64encode(pickle.dumps(ipc_handles)).decode("utf-8")

        info = IPCWeightTransferUpdateInfo(
            names=["layer.weight"],
            dtype_names=["float32"],
            shapes=[[10, 10]],
            ipc_handles_pickled=pickled,
        )
        assert info.ipc_handles == ipc_handles
        assert info.ipc_handles_pickled is None

    def test_pickled_requires_insecure_serialization_flag(self, monkeypatch):
        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")

        with pytest.raises(ValueError, match="VLLM_ALLOW_INSECURE_SERIALIZATION=1"):
            IPCWeightTransferUpdateInfo(
                names=[],
                dtype_names=[],
                shapes=[],
                ipc_handles_pickled=base64.b64encode(pickle.dumps([])).decode("utf-8"),
            )

    def test_both_handles_and_pickled_raises(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}]

        pickled = base64.b64encode(pickle.dumps(ipc_handles)).decode("utf-8")

        with pytest.raises(ValueError, match="Cannot specify both"):
            IPCWeightTransferUpdateInfo(
                names=["layer.weight"],
                dtype_names=["float32"],
                shapes=[[10, 10]],
                ipc_handles=ipc_handles,
                ipc_handles_pickled=pickled,
            )

    def test_neither_handles_nor_pickled_raises(self):
        with pytest.raises(ValueError, match="must be provided"):
            IPCWeightTransferUpdateInfo(
                names=["layer.weight"],
                dtype_names=["float32"],
                shapes=[[10, 10]],
            )

    def test_empty_lists_valid(self):
        info = IPCWeightTransferUpdateInfo(
            names=[],
            dtype_names=[],
            shapes=[],
            ipc_handles=[],
        )
        assert len(info.names) == 0


# --- Unit Tests: IPC Engine Parsing ---


class TestIPCEngineParsing:
    """Test IPCWeightTransferEngine parsing methods."""

    def _make_engine(self):
        config = WeightTransferConfig(backend="ipc")
        return IPCWeightTransferEngine(
            config,
            create_mock_vllm_config(),
            torch.device("cuda"),
            MagicMock(spec=torch.nn.Module),
        )

    def test_parse_update_info_valid(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        engine = self._make_engine()

        dummy_tensor1 = torch.ones(100, 100, device="cuda:0")
        dummy_tensor2 = torch.ones(50, device="cuda:0")
        _, ipc_args1 = reduce_tensor(dummy_tensor1)
        _, ipc_args2 = reduce_tensor(dummy_tensor2)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_args1}, {gpu_uuid: ipc_args2}]

        update_info = engine.parse_update_info(
            {
                "names": ["w1", "w2"],
                "dtype_names": ["float32", "bfloat16"],
                "shapes": [[100, 100], [50]],
                "ipc_handles": ipc_handles,
            }
        )

        assert isinstance(update_info, IPCWeightTransferUpdateInfo)
        assert update_info.names == ["w1", "w2"]
        assert update_info.dtype_names == ["float32", "bfloat16"]
        assert update_info.shapes == [[100, 100], [50]]
        assert len(update_info.ipc_handles) == 2

    def test_parse_update_info_pickled(self, monkeypatch):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        engine = self._make_engine()

        dummy_tensor1 = torch.ones(100, 100, device="cuda:0")
        dummy_tensor2 = torch.ones(50, device="cuda:0")
        _, ipc_args1 = reduce_tensor(dummy_tensor1)
        _, ipc_args2 = reduce_tensor(dummy_tensor2)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_args1}, {gpu_uuid: ipc_args2}]

        pickled = base64.b64encode(pickle.dumps(ipc_handles)).decode("utf-8")

        update_info = engine.parse_update_info(
            {
                "names": ["w1", "w2"],
                "dtype_names": ["float32", "bfloat16"],
                "shapes": [[100, 100], [50]],
                "ipc_handles_pickled": pickled,
            }
        )

        assert isinstance(update_info, IPCWeightTransferUpdateInfo)
        assert update_info.names == ["w1", "w2"]
        assert isinstance(update_info.ipc_handles, list)
        assert len(update_info.ipc_handles) == 2
        assert gpu_uuid in update_info.ipc_handles[0]
        assert gpu_uuid in update_info.ipc_handles[1]

    def test_parse_update_info_ignores_none_pickled_handles(self):
        engine = self._make_engine()
        ipc_handles = [{"gpu-uuid": ("ipc-args",)}]

        update_info = engine.parse_update_info(
            {
                "names": ["w1"],
                "dtype_names": ["float32"],
                "shapes": [[1]],
                "ipc_handles": ipc_handles,
                "ipc_handles_pickled": None,
            }
        )

        assert isinstance(update_info, IPCWeightTransferUpdateInfo)
        assert update_info.ipc_handles == ipc_handles

    def test_parse_update_info_both_handles_and_pickled_raises(self):
        if torch.accelerator.device_count() < 1:
            pytest.skip("Need at least 1 GPU for this test")

        engine = self._make_engine()

        dummy_tensor = torch.ones(10, 10, device="cuda:0")
        _, ipc_handle = reduce_tensor(dummy_tensor)
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        ipc_handles = [{gpu_uuid: ipc_handle}]

        pickled = base64.b64encode(pickle.dumps(ipc_handles)).decode("utf-8")

        with pytest.raises(ValueError, match="Cannot specify both"):
            engine.parse_update_info(
                {
                    "names": ["layer.weight"],
                    "dtype_names": ["float32"],
                    "shapes": [[10, 10]],
                    "ipc_handles": ipc_handles,
                    "ipc_handles_pickled": pickled,
                }
            )


# --- Integration Test: IPC Weight Transfer Between Ray Tasks ---


def get_physical_gpu_id(device_index: int = 0) -> str:
    """Get physical GPU UUID for a device."""
    props = torch.cuda.get_device_properties(device_index)
    return str(props.uuid)


@ray.remote(num_gpus=0.5)
class TrainerActor:
    """Trainer actor that creates and holds CUDA IPC handles."""

    def __init__(self, tensor_shape: list[int], tensor_dtype: str):
        device = _set_ray_assigned_device()

        # Create tensor on GPU and keep it alive
        dtype = getattr(torch, tensor_dtype)
        self.tensor = torch.ones(tensor_shape, dtype=dtype, device=device)
        self.tensor.fill_(42.0)  # Fill with 42 to verify correct transfer

        _, ipc_args = reduce_tensor(self.tensor)
        gpu_uuid = get_physical_gpu_id(device.index)

        torch.accelerator.synchronize()

        self.ipc_handle_dict = {
            "ipc_handle": ipc_args,
            "gpu_uuid": gpu_uuid,
            "shape": tensor_shape,
            "dtype": tensor_dtype,
        }

    def get_ipc_handle_dict(self) -> dict:
        """Return IPC handle dict. Tensor stays alive in this actor."""
        return self.ipc_handle_dict


@ray.remote(num_gpus=0.5)
def inference_receive_ipc_tensor(
    ipc_handle_dict: dict,
    mode: str = "ray",
) -> dict:
    """Inference task that receives tensor via IPCWeightTransferEngine."""
    import contextlib
    import os

    # Worker-side: ipc_handles_pickled is deserialized via pickle.
    if mode == "http":
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from unittest.mock import MagicMock

    import torch

    device = _set_ray_assigned_device()

    from vllm.config.parallel import ParallelConfig
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.distributed.weight_transfer.ipc_engine import (
        IPCWeightTransferEngine,
    )

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.received = []

        def load_weights(self, weights):
            for name, tensor in weights:
                self.received.append((name, tensor.clone()))

    # Trainer sends unpacked IPC handles; the worker learns packed=False from
    # the init handshake below (IPCWeightTransferInitInfo defaults to False).
    config = WeightTransferConfig(backend="ipc")
    vllm_config = MagicMock()
    parallel_config = MagicMock(spec=ParallelConfig)
    parallel_config.rank = 0
    parallel_config.world_size = 1
    parallel_config.data_parallel_rank = 0
    parallel_config.data_parallel_index = 0
    vllm_config.parallel_config = parallel_config
    vllm_config.model_config = MagicMock()

    recorder = Recorder()
    engine = IPCWeightTransferEngine(config, vllm_config, device, recorder)
    # Transport-only test: bypass the set_current_vllm_config context that
    # receive_weights enters, since vllm_config here is a mock.
    import vllm.config as _vllm_config_mod

    _vllm_config_mod.set_current_vllm_config = (
        lambda cfg: contextlib.nullcontext()  # type: ignore[misc]
    )

    init_info = IPCWeightTransferInitInfo()
    engine.init_transfer_engine(init_info)

    ipc_handles = [{ipc_handle_dict["gpu_uuid"]: ipc_handle_dict["ipc_handle"]}]

    if mode == "ray":
        update_dict: dict = {
            "names": ["test.weight"],
            "dtype_names": [ipc_handle_dict["dtype"]],
            "shapes": [ipc_handle_dict["shape"]],
            "ipc_handles": ipc_handles,
        }
    elif mode == "http":
        pickled = base64.b64encode(pickle.dumps(ipc_handles)).decode("utf-8")
        update_dict = {
            "names": ["test.weight"],
            "dtype_names": [ipc_handle_dict["dtype"]],
            "shapes": [ipc_handle_dict["shape"]],
            "ipc_handles_pickled": pickled,
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    update_info = engine.parse_update_info(update_dict)
    engine.receive_weights(update_info)
    torch.accelerator.synchronize()

    success = False
    received_shape = None
    received_sum = None

    if len(recorder.received) == 1:
        name, tensor = recorder.received[0]
        received_shape = list(tensor.shape)
        received_sum = tensor.sum().item()
        if received_shape == ipc_handle_dict["shape"]:
            expected_sum = 42.0 * torch.tensor(ipc_handle_dict["shape"]).prod().item()
            if abs(received_sum - expected_sum) < 0.01:
                success = True

    engine.shutdown()

    return {
        "success": success,
        "received_shape": received_shape,
        "received_sum": received_sum,
    }


@pytest.mark.skipif(
    torch.accelerator.device_count() < 1,
    reason="Need at least 1 GPU to run IPC weight transfer test.",
)
@pytest.mark.parametrize("mode", ["ray", "http"])
def test_ipc_weight_transfer_between_processes(mode: str):
    """Test IPC weight transfer from trainer to inference process using Ray."""
    from ray.util.placement_group import placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    _init_ray_for_weight_transfer()

    pg = placement_group([{"GPU": 1, "CPU": 2}])
    ray.get(pg.ready())

    scheduling_strategy = PlacementGroupSchedulingStrategy(
        placement_group=pg,
        placement_group_capture_child_tasks=True,
    )

    tensor_shape = [100, 100]
    tensor_dtype = "float32"

    trainer_actor = TrainerActor.options(  # type: ignore[attr-defined]
        scheduling_strategy=scheduling_strategy
    ).remote(tensor_shape, tensor_dtype)

    ipc_handle_dict = ray.get(trainer_actor.get_ipc_handle_dict.remote())

    inference_result = ray.get(
        inference_receive_ipc_tensor.options(
            scheduling_strategy=scheduling_strategy
        ).remote(ipc_handle_dict, mode=mode)
    )

    assert inference_result["success"], (
        f"IPC weight transfer failed (mode={mode}). "
        f"Received shape: {inference_result['received_shape']}, "
        f"Received sum: {inference_result['received_sum']}"
    )


def test_ipc_receive_weights_missing_gpu_uuid_raises():
    """Test that receive_weights raises if GPU UUID not found in IPC handles."""
    if torch.accelerator.device_count() < 1:
        pytest.skip("Need at least 1 GPU for this test")

    config = WeightTransferConfig(backend="ipc")
    engine = IPCWeightTransferEngine(
        config,
        create_mock_vllm_config(),
        torch.device("cuda:0"),
        MagicMock(spec=torch.nn.Module),
    )
    # No init handshake here, so the engine keeps its default packed=False.

    dummy_tensor = torch.ones(10, 10, device="cuda:0")
    _, ipc_handle = reduce_tensor(dummy_tensor)
    wrong_uuid = "wrong-uuid-12345"
    ipc_handles = [{wrong_uuid: ipc_handle}]

    update_info = IPCWeightTransferUpdateInfo(
        names=["w"],
        dtype_names=["float32"],
        shapes=[[10, 10]],
        ipc_handles=ipc_handles,
    )

    with pytest.raises(ValueError, match="IPC handle not found"):
        engine.receive_weights(update_info)


def _packed_ipc_engine(monkeypatch, bufs: list[torch.Tensor]):
    """A packed IPC worker engine whose handle `(i, ...)` rebuilds to
    `bufs[i]`."""
    import vllm.distributed.weight_transfer.packed_tensor as packed_mod
    import vllm.model_executor.model_loader.reload as reload_mod

    monkeypatch.setattr(packed_mod, "rebuild_cuda_tensor", lambda *a: bufs[a[0]])
    monkeypatch.setattr(reload_mod, "start_reload", lambda model: None)
    monkeypatch.setattr(reload_mod, "finish_reload", lambda *args: None)
    model = MagicMock(spec=torch.nn.Module)
    model.load_weights = MagicMock()
    engine = IPCWeightTransferEngine(
        WeightTransferConfig(backend="ipc"),
        create_mock_vllm_config(),
        torch.device("cuda:0"),
        model,
    )
    engine.init_transfer_engine(IPCWeightTransferInitInfo(packed=True))
    return engine, model


def _packed_ipc_chunk(handle: dict, names: list[str], n: int, last: bool = False):
    return IPCWeightTransferUpdateInfo(
        names=names,
        dtype_names=["float32"] * len(names),
        shapes=[[n]] * len(names),
        ipc_handles=handle,
        chunk_capacity=16 if handle else None,
        last=last,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_ipc_handle_once_and_cut_short_transfer_raises(monkeypatch):
    """Only each transfer's first chunk carries the handle; finishing before
    the last chunk raises."""
    bufs = [
        torch.arange(k, k + 4, dtype=torch.float32, device="cuda:0").view(torch.uint8)
        for k in (0, 4)
    ]
    engine, model = _packed_ipc_engine(monkeypatch, bufs)
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    starts = [_packed_ipc_chunk({uuid: (k, *range(7))}, ["w"], 8) for k in (0, 1)]
    rest = _packed_ipc_chunk({}, [], 8, last=True)  # each transfer has 2 chunks

    engine.start_weight_update()
    for start in starts:
        engine.receive_weights(start)
        engine.receive_weights(rest)
    engine.finish_weight_update()
    loaded = [a[0][0][1].tolist() for a, _ in model.load_weights.call_args_list]
    assert loaded == [[0, 1, 2, 3] * 2, [4, 5, 6, 7] * 2]

    engine.start_weight_update()
    engine.receive_weights(starts[0])
    with pytest.raises(RuntimeError, match="before its last chunk"):
        engine.finish_weight_update()


class RecordingClient:
    """A fake VLLMWeightSyncClient that records the order of calls."""

    def __init__(self):
        self.order: list[str] = []
        self.last_init_info: dict | None = None
        self.last_update_info: dict | None = None

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        self.order.append("init")
        self.last_init_info = init_info

    def start_weight_update(self) -> None:
        self.order.append("start")

    def update_weights(self, update_info: dict) -> None:
        self.order.append("update")
        self.last_update_info = update_info

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.order.append("finish")


def _module_with(*pairs):
    """A tiny nn.Module exposing the given (name, tensor) pairs as parameters,
    so trainer tests can build a ModuleSource without a real model."""
    module = torch.nn.Module()
    for name, tensor in pairs:
        module.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
    return module


class _DummyTrainerEngine(TrainerWeightTransferEngine):
    """Minimal concrete trainer engine to exercise base-class + factory."""

    @classmethod
    def trainer_init(cls, init_info, *, client, source):  # type: ignore[override]
        return cls(client=client, source=source)

    def send_weights(self):
        pass


class TestTrainerClients:
    """Structural protocol conformance for the built-in clients."""

    def test_recording_client_is_protocol(self):
        assert isinstance(RecordingClient(), VLLMWeightSyncClient)

    def test_http_client_is_protocol(self):
        assert isinstance(
            HTTPVLLMWeightSyncClient("http://localhost:8000"), VLLMWeightSyncClient
        )

    def test_ray_client_is_protocol(self):
        assert isinstance(RayVLLMWeightSyncClient(MagicMock()), VLLMWeightSyncClient)

    def test_ray_client_sends_typed_requests(self, monkeypatch):
        """Ray client must hand the actor typed Request objects, not raw dicts."""
        import ray

        monkeypatch.setattr(ray, "get", lambda refs: None)
        handle = MagicMock()
        client = RayVLLMWeightSyncClient(handle)

        client.init_weight_transfer_engine({"master_addr": "x"})
        (init_req,), _ = handle.init_weight_transfer_engine.remote.call_args
        assert isinstance(init_req, WeightTransferInitRequest)
        assert init_req.init_info == {"master_addr": "x"}

        client.update_weights({"names": ["w"]})
        (update_req,), _ = handle.update_weights.remote.call_args
        assert isinstance(update_req, WeightTransferUpdateRequest)
        assert update_req.update_info == {"names": ["w"]}

        client.finish_weight_update("step-42")
        handle.finish_weight_update.remote.assert_called_once_with()
        handle.update_weight_version.remote.assert_called_once_with("step-42")

        client.shutdown_weight_transfer_engine()
        handle.shutdown_weight_transfer_engine.remote.assert_called_once_with()

    def test_http_client_pickles_ipc_handles_for_json(self, monkeypatch):
        """HTTP update_weights must encode raw ipc_handles as a base64 pickle."""
        captured = {}

        def fake_post(self, path, json=None):
            captured["path"] = path
            captured["json"] = json

        monkeypatch.setattr(HTTPVLLMWeightSyncClient, "_post", fake_post)
        client = HTTPVLLMWeightSyncClient("http://localhost:8000")
        client.update_weights({"names": ["w"], "ipc_handles": [{"gpu": ("args",)}]})
        sent = captured["json"]["update_info"]
        assert "ipc_handles" not in sent
        assert "ipc_handles_pickled" in sent
        assert pickle.loads(base64.b64decode(sent["ipc_handles_pickled"])) == [
            {"gpu": ("args",)}
        ]

        client.update_weights([{"ipc_handles": {"gpu": ("args",)}}, {"names": []}])
        sent = captured["json"]["update_info"]
        assert sent[1] == {"names": []}
        assert pickle.loads(base64.b64decode(sent[0]["ipc_handles_pickled"])) == {
            "gpu": ("args",)
        }

    def test_http_client_passes_through_nccl_update_info(self, monkeypatch):
        """NCCL update_info has only JSON-native fields and passes unchanged."""
        captured = {}

        def fake_post(self, path, json=None):
            captured["path"] = path
            captured["json"] = json

        monkeypatch.setattr(HTTPVLLMWeightSyncClient, "_post", fake_post)
        client = HTTPVLLMWeightSyncClient("http://localhost:8000")
        update_info = {"names": ["w"], "dtype_names": ["float32"], "shapes": [[4]]}
        client.update_weights(update_info)
        assert captured["json"]["update_info"] == update_info

        client.finish_weight_update("step-42")
        assert captured["json"] == {"weight_version": "step-42"}

        client.shutdown_weight_transfer_engine()
        assert captured == {"path": "shutdown_weight_transfer_engine", "json": None}

    def test_http_client_finish_raises_on_baseline_mismatch(self, monkeypatch):
        """finish_weight_update sends the baseline and raises on a mismatch."""
        captured = {}

        def fake_post(self, path, json=None):
            captured["json"] = json
            return {"match": False, "mismatches": ["dp0:pp0:pcp0:tp0:w"]}

        monkeypatch.setattr(HTTPVLLMWeightSyncClient, "_post", fake_post)
        client = HTTPVLLMWeightSyncClient("http://localhost:8000")
        baseline = {"dp0:pp0:pcp0:tp0:w": "0" * 64}
        with pytest.raises(RuntimeError, match="dp0:pp0:pcp0:tp0:w"):
            client.finish_weight_update(baseline=baseline)
        assert captured["json"] == {"baseline": baseline}


class TestModuleSource:
    """`ModuleSource` metadata vs. its iteration modes (dense, no GPU)."""

    def test_metadata_agrees_with_both_modes(self):
        """Engines declare the round from `metadata` and send what a mode
        yields, so both modes must match it."""
        source = ModuleSource(
            _module_with(("w", torch.zeros(2, 3)), ("b", torch.zeros(3)))
        )
        declared = [(m.name, m.dtype, m.shape) for m in source.metadata]
        for pairs in (source.iter_full(), source.iter_local()):
            assert [(n, t.dtype, tuple(t.shape)) for n, t in pairs] == declared


@pytest.fixture
def fake_world():
    """A 4-rank process group, as rank 1, without other processes: enough to
    build DTensors and read their layouts."""
    from torch.testing._internal.distributed.fake_pg import FakeStore

    torch.distributed.init_process_group(
        "fake", store=FakeStore(), rank=1, world_size=4
    )
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()


class TestModuleSourceDTensor:
    """`ModuleSource` declares a DTensor's mesh ranks as its owners."""

    @staticmethod
    def _dtensor_module(placements_of):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import distribute_tensor

        mesh = init_device_mesh("cpu", (2, 2))
        module = torch.nn.Module()
        for name, placements in placements_of.items():
            module.register_parameter(
                name,
                torch.nn.Parameter(
                    distribute_tensor(torch.zeros(6, 4), mesh, placements),
                    requires_grad=False,
                ),
            )
        return module

    def test_metadata_declares_mesh_and_placements(self, fake_world):
        from torch.distributed.tensor import Replicate as TR
        from torch.distributed.tensor import Shard as TS

        source = ModuleSource(
            self._dtensor_module({"w": [TS(0), TS(1)], "r": [TR(), TR()]})
        )
        w, r = source.metadata
        assert w.owners == (0, 1, 2, 3)
        assert w.mesh_shape == (2, 2)
        assert w.placements == (Shard(0), Shard(1))
        assert r.owners == (0, 1, 2, 3)
        assert r.placements is None

    def test_iter_local_yields_this_ranks_shard(self, fake_world):
        """Rank 1 is mesh coordinate (0, 1): rows 0:3 of 6, columns 2:4 of 4."""
        from torch.distributed.tensor import Shard as TS

        source = ModuleSource(self._dtensor_module({"w": [TS(0), TS(1)]}))
        ((name, local),) = list(source.iter_local())
        assert name == "w"
        assert tuple(local.shape) == (3, 2)

    def test_partial_placement_is_declared_replicated(self, fake_world):
        """`Partial` has no `Shard`/`Replicate` spelling, so the source declares
        the parameter replicated and `iter_local` must gather it."""
        from torch.distributed.tensor import Partial

        source = ModuleSource(self._dtensor_module({"p": [Partial(), Partial()]}))
        (meta,) = source.metadata
        assert meta.owners == (0, 1, 2, 3)
        assert meta.placements is None


class TestParamMetaOwnership:
    """Ownership and layout fields on `ParamMeta`, and how a `WeightSource`
    declares them. Every engine plans from these without exchanging them."""

    def test_owners_default_to_a_flat_mesh(self):
        meta = ParamMeta("w", torch.float32, [4], owners=[2, 3])
        assert meta.shape == (4,)  # engines compare against tuple(t.shape)
        assert meta.owners == (2, 3)
        assert meta.mesh_shape == (2,)
        assert meta.placements is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"placements": (Shard(0),)}, "without owners"),
            ({"owners": (0, 0)}, "distinct"),
            ({"owners": (0, 1, 2), "mesh_shape": (2, 2)}, "does not cover"),
            ({"owners": (0, 1), "placements": (Shard(0), Shard(0))}, "1-D mesh"),
            ({"owners": (0, 1), "placements": (Shard(1),)}, "shards dim 1"),
        ],
    )
    def test_inconsistent_layouts_are_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ParamMeta("w", torch.float32, (4,), **kwargs)

    @pytest.mark.parametrize("wrap", [lambda f: f, property])
    def test_metadata_must_be_a_cached_property(self, wrap):
        """A plain method would hand engines a bound method, and a plain
        property would rebuild on every read, so both fail at definition."""
        with pytest.raises(TypeError, match="cached_property"):

            class _Uncached(WeightSource):
                metadata = wrap(lambda self: [])


class TestTrainerFactory:
    """WeightTransferTrainerFactory registry mechanics."""

    def test_registry_has_all_backends(self):
        assert "nccl" in WeightTransferTrainerFactory._registry
        assert "ipc" in WeightTransferTrainerFactory._registry
        assert "sparse_nccl" in WeightTransferTrainerFactory._registry

    def test_register_and_dispatch(self):
        saved = dict(WeightTransferTrainerFactory._registry)
        try:
            WeightTransferTrainerFactory.register_engine("dummy", _DummyTrainerEngine)
            engine = WeightTransferTrainerFactory.trainer_init(
                MagicMock(backend="dummy"),  # backend read from the init info
                client=RecordingClient(),
                source=ModuleSource(_module_with(("w", torch.zeros(2)))),
            )
            assert isinstance(engine, _DummyTrainerEngine)
            with pytest.raises(ValueError, match="already registered"):
                WeightTransferTrainerFactory.register_engine(
                    "dummy", _DummyTrainerEngine
                )
        finally:
            WeightTransferTrainerFactory._registry = saved

    def test_connex_trainer_registration_is_lazy(self, monkeypatch):
        from vllm.distributed.weight_transfer import factory

        imported = []
        module = MagicMock()
        module.ConnexTrainerWeightTransferEngine.__name__ = (
            "ConnexTrainerWeightTransferEngine"
        )

        def import_module(name):
            imported.append(name)
            return module

        monkeypatch.setattr(factory.importlib, "import_module", import_module)
        init_info = MagicMock(backend="connex")
        client = RecordingClient()
        source = ModuleSource(_module_with(("w", torch.zeros(2))))

        assert imported == []
        engine = WeightTransferTrainerFactory.trainer_init(
            init_info, client=client, source=source
        )

        assert imported == ["vllm.distributed.weight_transfer.connex_engine"]
        trainer_init = module.ConnexTrainerWeightTransferEngine.trainer_init
        trainer_init.assert_called_once_with(
            init_info=init_info, client=client, source=source
        )
        assert engine is trainer_init.return_value

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="Invalid weight transfer backend"):
            WeightTransferTrainerFactory.trainer_init(
                MagicMock(backend="nope"),
                client=RecordingClient(),
                source=ModuleSource(_module_with(("w", torch.zeros(2)))),
            )

    def test_ipc_init_info_declares_backend(self):
        assert IPCTrainerInitInfo.backend == "ipc"

    def test_nccl_init_info_declares_backend(self):
        assert NCCLTrainerInitInfo.backend == "nccl"

    def test_sparse_nccl_init_info_declares_backend(self):
        assert SparseNCCLTrainerInitInfo.backend == "sparse_nccl"

    def test_trainer_init_info_subclass_must_set_backend(self):
        with pytest.raises(TypeError, match="class-level `backend`"):

            class _NoBackend(TrainerInitInfo):
                pass


class TestTrainerEngineBase:
    """Base-class construction (no GPU)."""

    def test_source_stored_and_sender_by_default(self):
        engine = _DummyTrainerEngine(
            client=RecordingClient(),
            source=ModuleSource(_module_with(("w", torch.zeros(2)))),
        )
        assert engine.is_sender is True
        assert engine.source is not None
        assert [n for n, _ in engine.source.iter_full()] == ["w"]

    def test_shutdown_default_is_noop(self):
        engine = _DummyTrainerEngine(
            client=RecordingClient(),
            source=ModuleSource(_module_with(("w", torch.zeros(2)))),
            is_sender=False,
        )
        assert engine.is_sender is False
        engine.shutdown()  # must not raise


@pytest.mark.skipif(
    torch.accelerator.device_count() < 1,
    reason="Need at least 1 GPU (CUDA IPC handles).",
)
def test_ipc_trainer_send_weights_drives_client_in_order():
    """send_weights issues start -> update -> finish and ships per-round metadata;
    the packed wire param rides the init info, not the per-round update_info.
    The trainer's queued writes land before the update is shipped."""
    pending: list[bool] = []

    class Client(RecordingClient):
        def update_weights(self, update_info: dict) -> None:
            pending.append(not torch.cuda.current_stream().query())
            super().update_weights(update_info)

    client = Client()
    w = torch.ones(4, device="cuda")
    engine = IPCTrainerWeightTransferEngine(
        client=client,
        source=ModuleSource(_module_with(("w", w))),
        packed=False,
    )
    torch.cuda._sleep(2_000_000_000)  # ~1 s, so the write is still queued
    w.fill_(2)

    engine.send_weights()

    assert pending == [False], "update shipped before the weights were written"
    assert client.order == ["start", "update", "finish"]
    assert client.last_update_info is not None
    assert client.last_update_info["names"] == ["w"]
    assert client.last_update_info["shapes"] == [[4]]
    assert "packed" not in client.last_update_info


def test_ipc_trainer_init_ships_packed_to_worker():
    """trainer_init drives the inference-side init handshake and propagates the
    must-agree `packed` flag to the worker."""
    if torch.accelerator.device_count() < 1:
        pytest.skip("Need at least 1 GPU (CUDA IPC handles).")

    client = RecordingClient()
    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=IPCTrainerInitInfo(rank=0, packed=True),  # backend from init info
        client=client,
        source=ModuleSource(_module_with(("w", torch.ones(4, device="cuda")))),
    )

    assert isinstance(engine, IPCTrainerWeightTransferEngine)
    assert engine.is_sender is True
    assert engine.packed is True
    assert client.order == ["init"]
    assert client.last_init_info == {"packed": True}


def test_ipc_trainer_init_rejects_a_partitioned_source():
    """Each rank serves its colocated worker, so a rank that lacks a parameter
    must fail at init, before any inference-side RPC."""
    client = RecordingClient()
    meta = [ParamMeta("w", torch.float32, (4,), owners=(1,))]
    with pytest.raises(ValueError, match="rank 0 does not own every parameter"):
        IPCTrainerWeightTransferEngine.trainer_init(
            IPCTrainerInitInfo(rank=0), client=client, source=_ScriptedSource(meta, [])
        )
    assert client.order == []


def test_nccl_trainer_rendezvous_runs_concurrently_and_waits_for_worker():
    worker_started = threading.Event()
    trainer_started = threading.Event()
    worker_finished = threading.Event()
    trainer_thread = threading.get_ident()

    def init_worker():
        assert threading.get_ident() != trainer_thread
        worker_started.set()
        assert trainer_started.wait(timeout=5)
        worker_finished.set()

    def init_trainer():
        try:
            assert threading.get_ident() == trainer_thread
            assert worker_started.wait(timeout=5)
            assert not worker_finished.is_set()
        finally:
            trainer_started.set()

    run_trainer_rendezvous(init_worker=init_worker, init_trainer=init_trainer)
    assert worker_finished.is_set()


@pytest.mark.parametrize("failure_side", ["worker", "trainer"])
def test_nccl_trainer_rendezvous_propagates_errors_after_worker_exits(failure_side):
    trainer_started = threading.Event()
    worker_finished = threading.Event()
    error = RuntimeError(f"{failure_side} initialization failed")

    def init_worker():
        assert trainer_started.wait(timeout=5)
        worker_finished.set()
        if failure_side == "worker":
            raise error

    def init_trainer():
        trainer_started.set()
        if failure_side == "trainer":
            raise error

    with pytest.raises(RuntimeError) as exc_info:
        run_trainer_rendezvous(init_worker=init_worker, init_trainer=init_trainer)
    assert exc_info.value is error
    assert worker_finished.is_set()


@pytest.mark.parametrize("use_load_plan", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_nccl_trainer_init_ships_worker_init_info(monkeypatch, packed, use_load_plan):
    """The sender's trainer_init drives the inference-side init handshake with
    the worker-shaped init info (rank_offset=1) while opening its own endpoint,
    and propagates the must-agree wire params (and, with `use_load_plan`, the
    metadata) to the worker."""
    import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod

    # Bypass the real NCCL rendezvous.
    group = object()
    monkeypatch.setattr(
        nccl_engine_mod, "open_trainer_endpoint", lambda info, rank: group
    )

    client = RecordingClient()
    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=NCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=3,
            rank=0,
            packed=packed,
            packed_buffer_size_bytes=1024,
            packed_num_buffers=3,
            use_load_plan=use_load_plan,
        ),
        client=client,
        source=ModuleSource(_module_with(("w", torch.zeros(4)))),
    )

    assert isinstance(engine, NCCLTrainerWeightTransferEngine)
    assert engine.is_sender is True
    assert engine.packed is packed
    assert engine.model_update_group is group
    assert client.order == ["init"]
    assert client.last_init_info == {
        "master_address": "127.0.0.1",
        "master_port": 29500,
        "rank_offset": 1,
        "world_size": 3,
        "packed": packed,
        "packed_buffer_size_bytes": 1024,
        "packed_num_buffers": 3,
        "use_load_plan": use_load_plan,
        **({"metadata": [("w", "float32", [4])]} if use_load_plan else {}),
    }


@pytest.mark.parametrize("rank", [0, 1])
def test_nccl_trainer_init_dispatches_subclass_hooks_only_on_sender(rank):
    group = object()
    calls = []

    class Trainer(NCCLTrainerWeightTransferEngine):
        @classmethod
        def _build_worker_init_payload(cls, init_info):  # type: ignore[override]
            calls.append(("payload", cls, init_info))
            payload = super()._build_worker_init_payload(init_info)
            payload["master_port"] += 1
            return payload

        def _open_trainer_endpoint(self, init_info):
            calls.append(("endpoint", self, init_info))
            self.model_update_group = group

    init_info = NCCLTrainerInitInfo(
        master_address="127.0.0.1", master_port=29500, world_size=3, rank=rank
    )
    client = RecordingClient()
    engine = Trainer.trainer_init(
        init_info, client=client, source=ModuleSource(_module_with())
    )

    assert type(engine) is Trainer
    if rank == 0:
        assert calls == [
            ("payload", Trainer, init_info),
            ("endpoint", engine, init_info),
        ]
        assert client.last_init_info is not None
        assert client.last_init_info["master_port"] == 29501
        assert engine.model_update_group is group
    else:
        assert calls == []
        assert client.order == []
        assert engine.model_update_group is None


def test_nccl_worker_learns_wire_params_from_init_handshake(monkeypatch):
    """The worker engine reads packed + buffer geometry from the
    trainer-supplied init info at the handshake, not from the config or the
    per-round update info."""
    import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod

    monkeypatch.setattr(
        nccl_engine_mod, "worker_init_process_group", lambda info, pc: MagicMock()
    )

    engine = NCCLWeightTransferEngine(
        WeightTransferConfig(backend="nccl"),
        create_mock_vllm_config(),
        torch.device("cuda:0"),
        MagicMock(spec=torch.nn.Module),
    )
    assert engine.packed is False  # pre-handshake default (legacy unpacked)
    engine.init_transfer_engine(
        NCCLWeightTransferInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            rank_offset=1,
            world_size=2,
            packed=True,
            packed_buffer_size_bytes=2048,
            packed_num_buffers=4,
        )
    )

    assert engine.packed is True
    assert engine.packed_buffer_size_bytes == 2048
    assert engine.packed_num_buffers == 4


def test_nccl_trainer_init_non_sender_skips_rendezvous_and_client():
    """Non-sender trainer ranks build an engine without opening an endpoint or
    touching the client; they only join the collectives in send_weights."""
    client = RecordingClient()
    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=NCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=3,
            rank=1,
        ),
        client=client,
        source=ModuleSource(_module_with(("w", torch.zeros(4)))),
    )

    assert engine.is_sender is False
    assert isinstance(engine, NCCLTrainerWeightTransferEngine)
    assert engine.model_update_group is None
    assert client.order == []

    # send_weights on a non-sender only iterates the source (packed mode needs
    # no CUDA stream on non-senders), never the client.
    engine.send_weights()
    assert client.order == []


@pytest.mark.skipif(
    torch.accelerator.device_count() < 1,
    reason="Need at least 1 GPU (NCCL broadcast / CUDA stream).",
)
def test_nccl_trainer_send_weights_drives_client_in_order():
    """send_weights issues start -> update -> finish and ships per-round
    metadata; the packed wire params ride the init handshake, not the
    per-round update_info."""
    client = RecordingClient()
    engine = NCCLTrainerWeightTransferEngine(
        client=client,
        source=ModuleSource(_module_with(("w", torch.zeros(4, device="cuda")))),
        packed=False,
    )
    # Bypass the real NCCL rendezvous; broadcast is a no-op.
    engine.model_update_group = MagicMock(rank=0)

    engine.send_weights()

    assert client.order == ["start", "update", "finish"]
    assert client.last_update_info is not None
    assert client.last_update_info["names"] == ["w"]
    assert client.last_update_info["shapes"] == [[4]]
    assert "packed" not in client.last_update_info


@pytest.mark.skipif(
    torch.accelerator.device_count() < 1,
    reason="Need at least 1 GPU (NCCL broadcast / CUDA stream).",
)
def test_nccl_trainer_sends_metadata_only_when_changed():
    """An unchanged parameter set ships empty update info; a changed one ships
    the full metadata again."""
    client = RecordingClient()
    engine = NCCLTrainerWeightTransferEngine(
        client=client,
        source=ModuleSource(_module_with(("w", torch.zeros(4, device="cuda")))),
        packed=False,
    )
    engine.model_update_group = MagicMock(rank=0)

    engine.send_weights()
    assert client.last_update_info is not None
    assert client.last_update_info["shapes"] == [[4]]
    engine.send_weights()
    assert client.last_update_info == {"names": [], "dtype_names": [], "shapes": []}
    engine.source = ModuleSource(_module_with(("w", torch.zeros(8, device="cuda"))))
    engine.send_weights()
    assert client.last_update_info["shapes"] == [[8]]


@pytest.mark.skipif(
    torch.accelerator.device_count() < 1,
    reason="Need at least 1 GPU (NCCL broadcast / CUDA stream).",
)
def test_nccl_trainer_resends_metadata_after_a_failed_update():
    """The workers keep the metadata of an update whose finish failed (a
    partial update a direct reload refuses): the next update must send its
    own metadata, not reuse the one before the failed update."""

    class FailingFinish(RecordingClient):
        fail = False

        def finish_weight_update(self, weight_version=None):
            super().finish_weight_update(weight_version)
            if self.fail:
                raise RuntimeError("refused")

    def source(*names):
        pairs = [(n, torch.zeros(4, device="cuda")) for n in names]
        return ModuleSource(_module_with(*pairs))

    client = FailingFinish()
    engine = NCCLTrainerWeightTransferEngine(
        client=client, source=source("v", "w"), packed=False
    )
    engine.model_update_group = MagicMock(rank=0)

    engine.send_weights()  # full
    engine.source, client.fail = source("w"), True  # partial, refused
    with pytest.raises(RuntimeError, match="refused"):
        engine.send_weights()
    assert client.last_update_info is not None
    assert client.last_update_info["names"] == ["w"]
    engine.source, client.fail = source("v", "w"), False  # full again
    engine.send_weights()
    assert client.last_update_info is not None
    assert client.last_update_info["names"] == ["v", "w"]


def test_nccl_worker_reuses_metadata_per_model(monkeypatch):
    """Empty update info reuses the previous call's metadata for the same
    (model, src) and receives from that src; re-init clears every entry, and
    src must be a trainer rank."""
    import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod

    monkeypatch.setattr(
        nccl_engine_mod, "worker_init_process_group", lambda info, pc: MagicMock()
    )
    target, draft = MagicMock(spec=torch.nn.Module), MagicMock(spec=torch.nn.Module)
    received: list = []
    for model in (target, draft):
        model.load_weights = lambda w, m=model: received.append(
            (m, w[0][0], tuple(w[0][1].shape))
        )
    engine = NCCLWeightTransferEngine(
        WeightTransferConfig(backend="nccl"),
        create_mock_vllm_config(),
        torch.device("cpu"),
        target,
    )
    init_info = NCCLWeightTransferInitInfo(
        master_address="127.0.0.1", master_port=29500, rank_offset=2, world_size=3
    )
    engine.init_transfer_engine(init_info)
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock())

    def update(model, src, name=None, shape=None):
        engine.set_weight_update_target(model, None)
        engine.receive_weights(
            NCCLWeightTransferUpdateInfo(
                names=[name] if name else [],
                dtype_names=["float32"] if name else [],
                shapes=[shape] if name else [],
                src=src,
            )
        )

    seeded = {
        (target, 0): ("t0", [2]),
        (target, 1): ("t1", [3]),
        (draft, 0): ("d0", [4]),
        (draft, 1): ("d1", [5]),
    }
    for (model, src), (name, shape) in seeded.items():
        update(model, src, name, shape)
    reused = [(draft, 1), (target, 0), (draft, 0), (target, 1)]
    for model, src in reused:
        update(model, src)

    order = [*seeded, *reused]
    assert received == [
        (model, seeded[model, src][0], tuple(seeded[model, src][1]))
        for model, src in order
    ]
    group = engine.model_update_group
    assert isinstance(group, Mock)
    assert [c.kwargs["src"] for c in group.broadcast.call_args_list] == [
        src for _, src in order
    ]

    engine.init_transfer_engine(init_info)
    for model, src in seeded:
        update(model, src)
    assert len(received) == len(order)
    assert isinstance(engine.model_update_group, Mock)
    engine.model_update_group.broadcast.assert_not_called()

    for bad in (-1, 2):
        with pytest.raises(ValueError, match=r"sender rank in \[0, 2\)"):
            update(target, bad, "c", [2])


class _ScriptedSource(WeightSource):
    """Declares `meta` but yields whatever `pairs` says — used to drive the
    metadata/iteration agreement checks."""

    def __init__(self, meta, pairs):
        self._meta = meta
        self._pairs = pairs

    @cached_property
    def metadata(self):
        return list(self._meta)

    def iter_full(self):
        yield from self._pairs


def _mock_group_engine(source, monkeypatch, **kwargs):
    """Unpacked trainer engine with a mocked group and stream (no GPU needed)."""
    engine = NCCLTrainerWeightTransferEngine(
        client=RecordingClient(), source=source, packed=False, **kwargs
    )
    engine.model_update_group = MagicMock(rank=0)
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock())
    return engine


def test_nccl_trainer_init_requires_source():
    """NCCL is a full-resync backend: it cannot run without a WeightSource."""
    with pytest.raises(ValueError, match="requires a WeightSource"):
        NCCLTrainerWeightTransferEngine.trainer_init(
            NCCLTrainerInitInfo(
                master_address="127.0.0.1", master_port=29500, world_size=2, rank=0
            ),
            client=RecordingClient(),
        )


def test_nccl_trainer_send_weights_rejects_reordered_source(monkeypatch):
    """The worker sizes its buffers (and cuts packed chunks) from metadata, so
    iteration disagreeing with it must raise rather than corrupt the stream."""
    meta = [
        ParamMeta("w", torch.float32, (4,)),
        ParamMeta("b", torch.float32, (2,)),
    ]
    reordered = [("b", torch.zeros(2)), ("w", torch.zeros(4))]
    engine = _mock_group_engine(_ScriptedSource(meta, reordered), monkeypatch)

    with pytest.raises(ValueError, match="disagrees with iteration at index 0"):
        engine.send_weights()


def test_nccl_trainer_send_weights_rejects_dtype_disagreement(monkeypatch):
    """A source that declares one wire dtype and materializes another would make
    the two sides disagree on every byte offset."""
    meta = [ParamMeta("w", torch.float32, (4,))]
    engine = _mock_group_engine(
        _ScriptedSource(meta, [("w", torch.zeros(4, dtype=torch.bfloat16))]),
        monkeypatch,
    )

    with pytest.raises(ValueError, match="disagrees with iteration"):
        engine.send_weights()


def test_nccl_trainer_send_weights_rejects_truncated_source(monkeypatch):
    """Yielding fewer parameters than declared leaves the worker waiting."""
    meta = [
        ParamMeta("w", torch.float32, (4,)),
        ParamMeta("b", torch.float32, (2,)),
    ]
    engine = _mock_group_engine(
        _ScriptedSource(meta, [("w", torch.zeros(4))]), monkeypatch
    )

    with pytest.raises(ValueError, match="yielded 1 parameters"):
        engine.send_weights()


_TWO_STAGES = [
    ParamMeta("w", torch.float32, (4,), owners=(0, 1)),
    ParamMeta("b", torch.float32, (2,), owners=(2, 3)),
]


@pytest.mark.parametrize(
    ("meta", "match"),
    [
        (
            [ParamMeta("w", torch.float32, (4,)), _TWO_STAGES[1]],
            "'w' has no owners",
        ),
        (
            [*_TWO_STAGES, ParamMeta("x", torch.float32, (2,), owners=(1, 2))],
            "rank 1 owns parameters broadcast by ranks 0 and 1",
        ),
        (
            [ParamMeta("w", torch.float32, (4,), owners=(1, 0))],
            r"'w' has owners \(1, 0\)",
        ),
        (
            [ParamMeta("w", torch.float32, (4,), owners=(1, 0)), _TWO_STAGES[1]],
            r"'w' has owners \(1, 0\)",
        ),
    ],
)
def test_nccl_trainer_rejects_ranks_spanning_broadcasters(meta, match):
    """Each broadcaster sends in its own turn, so a rank owning parameters of
    two broadcasters would gather out of turn; every rank sees the same
    metadata and raises alike."""
    for rank in (0, 2):
        with pytest.raises(ValueError, match=match):
            NCCLTrainerWeightTransferEngine.trainer_init(
                NCCLTrainerInitInfo(
                    master_address="127.0.0.1",
                    master_port=29500,
                    world_size=3,
                    rank=rank,
                ),
                client=RecordingClient(),
                source=_ScriptedSource(meta, []),
            )


def test_nccl_trainer_rejects_world_size_without_workers():
    with pytest.raises(ValueError, match="leaves no inference workers"):
        NCCLTrainerWeightTransferEngine.trainer_init(
            NCCLTrainerInitInfo(
                master_address="127.0.0.1", master_port=29500, world_size=2, rank=0
            ),
            client=RecordingClient(),
            source=_ScriptedSource(_TWO_STAGES, []),
        )


def test_nccl_trainer_non_sender_owner_drives_its_gathers(monkeypatch):
    """A non-sender owner (an FSDP peer) still iterates what it owns, since
    the sender's gathers need it; it never touches the client or the group."""
    meta = [ParamMeta("w", torch.float32, (4,), owners=(0, 1))]
    yielded: list[str] = []

    class _Recording(_ScriptedSource):
        def iter_full(self):
            for name, tensor in super().iter_full():
                yielded.append(name)
                yield name, tensor

    engine = _mock_group_engine(
        _Recording(meta, [("w", torch.zeros(4))]),
        monkeypatch,
        is_sender=False,
        rank=1,
    )
    engine.send_weights()
    assert yielded == ["w"]
    assert engine.client.order == []
    engine.model_update_group.broadcast.assert_not_called()


def test_nccl_trainer_send_weights_broadcasts_contiguous(monkeypatch):
    """NCCL sends numel elements from data_ptr(), so a non-contiguous view must
    be linearized first or the worker receives unrelated memory."""
    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    view = base.t()  # non-contiguous
    meta = [ParamMeta("w", torch.float32, tuple(view.shape))]
    engine = _mock_group_engine(_ScriptedSource(meta, [("w", view)]), monkeypatch)

    engine.send_weights()

    sent = engine.model_update_group.broadcast.call_args.args[0]
    assert sent.is_contiguous()
    assert torch.equal(sent, view)


def test_nccl_trainer_send_weights_raises_instead_of_hanging(monkeypatch):
    """A failed broadcast must surface even while the inference-side
    update_weights is still blocked in its matching NCCL call.

    Joining the RPC thread there would deadlock: the worker only returns once
    the broadcast it is waiting for arrives, which never happens.
    """
    rpc_entered = threading.Event()
    release_rpc = threading.Event()

    class _BlockingClient(RecordingClient):
        def update_weights(self, update_info):
            rpc_entered.set()
            release_rpc.wait(timeout=30)  # stands in for a wedged NCCL recv
            super().update_weights(update_info)

    class _FailingSource(WeightSource):
        @cached_property
        def metadata(self):
            return [ParamMeta("w", torch.float32, (4,))]

        def iter_full(self):
            # Fail only once the RPC is provably in flight.
            rpc_entered.wait(timeout=60)
            raise RuntimeError("broadcast blew up")

    engine = NCCLTrainerWeightTransferEngine(
        client=_BlockingClient(), source=_FailingSource(), packed=False
    )
    engine.model_update_group = MagicMock(rank=0)
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock())

    started = time.perf_counter()
    try:
        with pytest.raises(RuntimeError, match="broadcast blew up"):
            engine.send_weights()
        elapsed = time.perf_counter() - started
        assert rpc_entered.is_set(), "the RPC was never in flight"
        assert not release_rpc.is_set(), "send_weights waited for the wedged RPC"
        # Regression guard: joining the RPC thread would park here until the
        # client's own timeout expires instead of raising immediately.
        assert elapsed < 5.0, f"send_weights blocked {elapsed:.1f}s on the RPC"
    finally:
        release_rpc.set()


def _sparse_patch(device: str = "cpu") -> SparseWeightPatch:
    return SparseWeightPatch(
        name="w",
        indices=torch.tensor([1, 3], dtype=torch.int32, device=device),
        values=torch.tensor([1.0, 2.0], dtype=torch.float32, device=device),
        full_shape=(4, 4),
    )


def test_sparse_nccl_trainer_init_ships_worker_init_info(monkeypatch):
    """The sender's trainer_init sends worker-shaped init info with
    `packed=False` and default buffer settings. Sparse takes no `source`."""
    import vllm.distributed.weight_transfer.sparse_nccl_engine as sparse_mod

    group = object()
    monkeypatch.setattr(sparse_mod, "open_trainer_endpoint", lambda info: group)

    client = RecordingClient()
    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=SparseNCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank=0,
        ),
        client=client,
    )

    assert isinstance(engine, SparseNCCLTrainerWeightTransferEngine)
    assert engine.model_update_group is group
    assert client.order == ["init"]
    assert client.last_init_info == {
        "master_address": "127.0.0.1",
        "master_port": 29500,
        "rank_offset": 1,
        "world_size": 2,
        "packed": False,
        "packed_buffer_size_bytes": DEFAULT_PACKED_BUFFER_SIZE_BYTES,
        "packed_num_buffers": DEFAULT_PACKED_NUM_BUFFERS,
        "use_load_plan": False,
    }


class _RefusingClient(RecordingClient):
    def init_weight_transfer_engine(self, init_info: dict) -> None:
        raise ValueError("the workers refused")


@pytest.mark.parametrize("backend", ["nccl", "sparse_nccl"])
def test_trainer_init_destroys_its_group_when_the_workers_refuse(monkeypatch, backend):
    """A worker refusal reaches the trainer after it opened its endpoint; the
    trainer destroys that group before raising, so a retry starts clean."""
    import vllm.distributed.weight_transfer.nccl_engine as nccl_engine_mod
    import vllm.distributed.weight_transfer.sparse_nccl_engine as sparse_mod

    group = MagicMock()
    sparse = backend == "sparse_nccl"
    monkeypatch.setattr(
        sparse_mod if sparse else nccl_engine_mod,
        "open_trainer_endpoint",
        (lambda info: group) if sparse else (lambda info, rank: group),
    )
    common = dict(master_address="127.0.0.1", master_port=29500, world_size=2, rank=0)
    if sparse:
        kwargs: dict[str, Any] = dict(init_info=SparseNCCLTrainerInitInfo(**common))
    else:
        kwargs = dict(
            init_info=NCCLTrainerInitInfo(**common, use_load_plan=True),
            source=ModuleSource(_module_with(("w", torch.zeros(4)))),
        )
    with pytest.raises(ValueError, match="the workers refused"):
        WeightTransferTrainerFactory.trainer_init(client=_RefusingClient(), **kwargs)
    group.destroy.assert_called_once()


def test_sparse_nccl_trainer_send_weights_drives_client_in_order(monkeypatch):
    """One-shot send drives start, update, and finish in order."""
    client = RecordingClient()
    engine = SparseNCCLTrainerWeightTransferEngine(client=client)
    engine.model_update_group = MagicMock()
    engine.model_update_group.device = torch.device("cpu")
    # The group is a mock, so the stream is just a handle it is handed (and a
    # handle _post_send_sync can synchronize).
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock())

    engine.send_weights([_sparse_patch()])

    assert client.order == ["start", "update", "finish"]
    assert client.last_update_info is not None
    assert client.last_update_info["names"] == ["w"]
    assert client.last_update_info["shapes"] == [[4, 4]]
    assert client.last_update_info["num_updates_list"] == [2]
    # One broadcast for indices + one for values per wire batch.
    assert engine.model_update_group.broadcast.call_count == 2
    engine.shutdown()


def test_sparse_nccl_trainer_send_weights_empty_round_is_noop():
    """A round with no patches must not touch the client (an empty sparse
    update info is invalid by construction)."""
    client = RecordingClient()
    engine = SparseNCCLTrainerWeightTransferEngine(client=client)
    engine.model_update_group = MagicMock()

    engine.send_weights([])
    engine.send_weights()  # no argument is also a no-op round
    engine.send_weight_chunk([])
    engine.send_weight_chunk()

    assert client.order == []


def test_sparse_nccl_trainer_send_weights_requires_full_shape():
    patch = _sparse_patch()
    patch.full_shape = None
    engine = SparseNCCLTrainerWeightTransferEngine(client=RecordingClient())
    engine.model_update_group = MagicMock()
    engine.model_update_group.device = torch.device("cpu")

    with pytest.raises(ValueError, match="full_shape"):
        engine.send_weights([patch])


def test_sparse_nccl_trainer_rejects_source():
    """Sparse is a delta backend; a WeightSource would silently never be sent."""
    with pytest.raises(ValueError, match="takes no WeightSource"):
        SparseNCCLTrainerWeightTransferEngine(
            client=RecordingClient(),
            source=ModuleSource(_module_with(("w", torch.zeros(2)))),
        )


def test_sparse_nccl_trainer_validates_patch_before_any_rpc():
    """Malformed patches must fail on the trainer, before start_weight_update:
    the worker's own checks only run once the broadcasts are already in flight,
    where a size mismatch wedges both sides instead of raising."""
    client = RecordingClient()
    engine = SparseNCCLTrainerWeightTransferEngine(client=client)
    engine.model_update_group = MagicMock()
    engine.model_update_group.device = torch.device("cpu")

    mismatched = SparseWeightPatch(
        name="w",
        indices=torch.tensor([1, 3], dtype=torch.int32),
        values=torch.tensor([1.0], dtype=torch.float32),
        full_shape=(4, 4),
    )
    with pytest.raises(ValueError, match="matching lengths"):
        engine.send_weights([mismatched])

    wrong_index_dtype = SparseWeightPatch(
        name="w",
        indices=torch.tensor([1, 3], dtype=torch.int64),
        values=torch.tensor([1.0, 2.0], dtype=torch.float32),
        full_shape=(4, 4),
    )
    with pytest.raises(ValueError, match="int32 indices"):
        engine.send_weights([wrong_index_dtype])

    assert client.order == []


def test_sparse_nccl_trainer_non_sender_skips_client():
    client = RecordingClient()
    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=SparseNCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank=1,
        ),
        client=client,
    )

    assert engine.is_sender is False
    assert isinstance(engine, SparseNCCLTrainerWeightTransferEngine)
    assert engine.model_update_group is None
    engine.send_weights([_sparse_patch()])
    engine.send_weight_chunk([_sparse_patch()])
    assert client.order == []


# --- Optional ModelExpress Client Lifecycle ---


def _import_modelexpress_shim():
    spec = importlib.util.find_spec(
        "vllm.distributed.weight_transfer.modelexpress_engine"
    )
    assert spec is not None and spec.origin is not None
    runpy.run_path(spec.origin, run_name="_test_modelexpress_shim")


@pytest.mark.parametrize(
    "missing_module",
    [
        "modelexpress",
        "modelexpress_rl",
        "modelexpress_rl.inference",
        "modelexpress_rl.inference.engines",
        "modelexpress_rl.inference.engines.vllm",
        "modelexpress_rl.inference.engines.vllm.weight_transfer_engine",
    ],
)
def test_modelexpress_missing_backend_explains_source_install(
    monkeypatch, missing_module
):
    original_import = builtins.__import__
    error = ModuleNotFoundError(name=missing_module)

    def import_without_backend(name, *args, **kwargs):
        if name == "modelexpress":
            raise error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_backend)
    with pytest.raises(ImportError, match="modelexpress_client/python") as exc_info:
        _import_modelexpress_shim()
    assert exc_info.value.__cause__ is error
    assert "uv pip install" in str(exc_info.value)


@pytest.mark.parametrize("missing_module", ["grpc", "modelexpress.internal_dependency"])
def test_modelexpress_preserves_transitive_import_errors(monkeypatch, missing_module):
    original_import = builtins.__import__
    error = ModuleNotFoundError(name=missing_module)

    def import_without_dependency(name, *args, **kwargs):
        if name == "modelexpress":
            raise error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_dependency)
    with pytest.raises(ModuleNotFoundError) as exc_info:
        _import_modelexpress_shim()
    assert exc_info.value is error


@pytest.fixture
def mx_client(monkeypatch):
    client_module = pytest.importorskip("modelexpress_rl.inference.client")
    client = MagicMock()
    monkeypatch.setattr(
        client_module.ModelExpressGeneratorClient,
        "initialize",
        MagicMock(return_value=client),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", MagicMock())
    return client


def _make_modelexpress_engine():
    return WeightTransferEngineFactory.create_engine(
        WeightTransferConfig(backend="modelexpress"),
        SimpleNamespace(
            parallel_config=SimpleNamespace(),
            model_config=SimpleNamespace(model="test/model"),
        ),
        torch.device("cpu"),
        torch.nn.Linear(2, 2),
    )


@pytest.fixture
def mx_worker(mx_client, monkeypatch):
    from vllm.v1.worker import gpu_worker

    monkeypatch.setattr(gpu_worker, "set_current_vllm_config", lambda _: nullcontext())
    worker = object.__new__(gpu_worker.Worker)
    worker.weight_transfer_engine = _make_modelexpress_engine()
    worker.vllm_config = worker.weight_transfer_engine.vllm_config
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    worker._weight_update_is_draft = False
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()
    worker.model_runner = MagicMock(extensible_kv_cache=None)
    return worker


def test_modelexpress_worker_rejects_updates_before_initialization(
    mx_worker, mx_client
):
    with pytest.raises(RuntimeError, match="not initialized"):
        mx_worker.start_weight_update()
    with pytest.raises(RuntimeError, match="start_weight_update must be called"):
        mx_worker.update_weights({"version_id": "version-a"})
    with pytest.raises(RuntimeError, match="without a matching"):
        mx_worker.finish_weight_update()
    mx_client.stage_weight.assert_not_called()


@pytest.mark.parametrize(
    "second_update, error_type",
    [
        ({"version_id": "version-a"}, RuntimeError),
        ({"version_id": "version-b"}, RuntimeError),
        ({"version_id": ""}, ValueError),
        ({"version_id": None}, ValueError),
        ({}, ValueError),
    ],
)
def test_modelexpress_worker_recovers_after_rejected_update(
    mx_worker, mx_client, second_update, error_type
):
    """A rejected payload must release A so a fresh session can actually install B."""
    mx_worker.weight_transfer_engine.init_transfer_engine(
        mx_worker.weight_transfer_engine.parse_init_info({})
    )
    staged_a = SimpleNamespace(version_id="version-a", metrics={}, release=MagicMock())
    staged_b = SimpleNamespace(version_id="version-b", metrics={}, release=MagicMock())
    mx_client.stage_weight.side_effect = [staged_a, staged_b]
    mx_client.apply_weight.return_value = {}
    mx_worker.start_weight_update()
    mx_worker.update_weights({"version_id": "version-a"})

    with pytest.raises(error_type):
        mx_worker.update_weights(second_update)
    staged_a.release.assert_called_once_with()
    mx_client.apply_weight.assert_called_once_with(staged_a)

    mx_worker.start_weight_update()
    mx_worker.update_weights({"version_id": "version-b"})
    mx_worker.finish_weight_update()

    assert [
        call.kwargs["version"].version_id
        for call in mx_client.stage_weight.call_args_list
    ] == ["version-a", "version-b"]
    mx_client.apply_weight.assert_called_with(staged_b)
    staged_b.release.assert_called_once_with()


def test_modelexpress_worker_can_retry_failed_finish(mx_worker, mx_client):
    mx_worker.weight_transfer_engine.init_transfer_engine(
        mx_worker.weight_transfer_engine.parse_init_info({})
    )
    staged = mx_client.stage_weight.return_value
    staged.release.side_effect = [RuntimeError("release failed"), None]
    mx_worker.start_weight_update()
    mx_worker.update_weights({"version_id": "version-a"})

    with pytest.raises(RuntimeError, match="release failed"):
        mx_worker.finish_weight_update()
    mx_worker.finish_weight_update()

    assert staged.release.call_count == 2
    assert not mx_worker._weight_update_active
    mx_worker.start_weight_update()


def test_native_engine_applies_and_releases_exact_versions(mx_client):
    from modelexpress_rl.inference.engines.vllm import (
        weight_transfer_engine as mx_engine,
    )

    from vllm.distributed.weight_transfer import modelexpress_engine

    engine = _make_modelexpress_engine()
    assert type(engine) is mx_engine.ModelExpressWeightTransferEngine
    assert (
        modelexpress_engine.ModelExpressWeightTransferInitInfo
        is mx_engine.ModelExpressWeightTransferInitInfo
    )
    assert (
        modelexpress_engine.ModelExpressWeightTransferUpdateInfo
        is mx_engine.ModelExpressWeightTransferUpdateInfo
    )
    assert not engine.supports_draft_weight_update
    engine.init_transfer_engine(engine.parse_init_info({}))

    for version_id in ("version-a", "version-b"):
        staged = SimpleNamespace(version_id=version_id, metrics={}, release=MagicMock())
        mx_client.stage_weight.return_value = staged
        mx_client.apply_weight.return_value = {}
        engine.start_weight_update()
        engine.update_weights({"version_id": version_id})

        assert (
            mx_client.stage_weight.call_args.kwargs["version"].version_id == version_id
        )
        mx_client.apply_weight.assert_called_with(staged)
        torch.accelerator.synchronize.assert_called()
        staged.release.assert_not_called()
        engine.finish_weight_update()
        staged.release.assert_called_once_with()

    engine.shutdown()
    engine.shutdown()
    mx_client.close.assert_called_once_with()


def test_vime_init_config_reaches_mx_client(mx_client):
    from modelexpress_rl.inference.client import ModelExpressGeneratorClient

    engine = _make_modelexpress_engine()
    ModelExpressGeneratorClient.initialize.assert_not_called()
    engine.init_transfer_engine(
        engine.parse_init_info(
            {
                "model_name": "policy",
                "server_url": "mx:8001",
                "initial_serving_version_id": "serving-a",
                "object_storage_type": "S3",
                "initial_base_version_id": "base-a",
                "seed_checkpoint_path": "/models/launch",
                "refit_checkpoint_dir": "/mxdelta/receiver",
                "refit_checkpoint_max_size_gb": 200,
                "object_storage_endpoint_url": "http://minio:9000",
                "object_storage_region_name": "us-west-2",
                "registration_ttl_seconds": 90,
                "lease_ttl_seconds": 60,
                "max_transfer_attempts": 4,
                "max_replay_chain_length": 17,
                "rpc_timeout_seconds": 12.5,
            }
        )
    )
    config = ModelExpressGeneratorClient.initialize.call_args.args[0]
    assert config.engine_context.model is engine.model
    assert config.engine_context.vllm_config is engine.vllm_config
    assert config.model_name == "policy"
    assert config.server_url == "mx:8001"
    assert config.initial_serving_version_id == "serving-a"
    assert config.registration_ttl_seconds == 90
    assert config.lease_ttl_seconds == 60
    assert config.max_transfer_attempts == 4
    assert config.max_replay_chain_length == 17
    assert config.rpc_timeout_seconds == 12.5
    storage = config.object_storage
    assert storage.storage_type.value == "S3"
    assert storage.initial_base_version_id == "base-a"
    assert storage.seed_checkpoint_path == "/models/launch"
    assert storage.refit_checkpoint_dir == "/mxdelta/receiver"
    assert storage.refit_checkpoint_max_size_gb == 200
    assert storage.endpoint_url == "http://minio:9000"
    assert storage.region_name == "us-west-2"


@pytest.mark.parametrize(
    "key",
    [
        "object_storage_type",
        "initial_base_version_id",
        "seed_checkpoint_path",
        "refit_checkpoint_dir",
        "object_storage_endpoint_url",
        "object_storage_region_name",
    ],
)
def test_incomplete_storage_config_rejected_before_init(mx_client, key):
    from modelexpress_rl.inference.client import ModelExpressGeneratorClient

    engine = _make_modelexpress_engine()
    with pytest.raises(ValueError, match="object storage requires"):
        engine.init_transfer_engine(engine.parse_init_info({key: "value"}))
    ModelExpressGeneratorClient.initialize.assert_not_called()


@pytest.mark.parametrize("version_id", ["", "   ", None, 1])
def test_invalid_version_rejected_before_staging(mx_client, version_id):
    engine = _make_modelexpress_engine()
    engine.init_transfer_engine(engine.parse_init_info({}))
    engine.start_weight_update()
    with pytest.raises(ValueError, match="version_id is required"):
        engine.update_weights({"version_id": version_id})
    mx_client.stage_weight.assert_not_called()


@pytest.mark.parametrize("failure", ["stage", "apply", "release"])
def test_update_failure_preserves_error_and_releases_handle(mx_client, failure):
    engine = _make_modelexpress_engine()
    engine.init_transfer_engine(engine.parse_init_info({}))
    staged = SimpleNamespace(version_id="version-a", metrics={}, release=MagicMock())
    mx_client.stage_weight.return_value = staged
    if failure == "stage":
        mx_client.stage_weight.side_effect = RuntimeError("stage failed")
    else:
        mx_client.apply_weight.side_effect = RuntimeError("apply failed")
        if failure == "release":
            staged.release.side_effect = RuntimeError("release failed")
    engine.start_weight_update()
    with pytest.raises(RuntimeError, match="stage failed|apply failed"):
        engine.update_weights({"version_id": "version-a"})
    assert staged.release.call_count == (0 if failure == "stage" else 1)
    torch.accelerator.synchronize.assert_not_called()
    engine.shutdown()
    mx_client.close.assert_called_once_with()


def test_plugin_does_not_replace_native_backend(mx_client):
    from modelexpress.engines.vllm.registration import (
        register_plugin_weight_transfer_engine,
    )
    from modelexpress_rl.inference.engines.vllm.weight_transfer_engine import (
        ModelExpressWeightTransferEngine,
    )

    native_loader = WeightTransferEngineFactory._registry["modelexpress"]
    register_plugin_weight_transfer_engine()
    assert WeightTransferEngineFactory._registry["modelexpress"] is native_loader
    assert type(_make_modelexpress_engine()) is ModelExpressWeightTransferEngine


def test_deprecated_deferral_and_layer_groups_still_answer():
    from vllm.distributed.weight_transfer.base import layerwise_groups

    engine = object.__new__(WeightTransferEngineFactory._registry["nccl"]())
    assert engine.defers_processing is False
    with pytest.warns(DeprecationWarning):
        engine.drain_pending()
    names = ["embed", "model.layers.1.w", "model.layers.0.w", "norm"]
    with pytest.warns(DeprecationWarning):
        groups = layerwise_groups(names)
    assert groups == [["embed"], ["model.layers.0.w"], ["model.layers.1.w"], ["norm"]]


def test_inproc_receive_weights_clones_only_on_layerwise_fallback(monkeypatch):
    from vllm.distributed.weight_transfer.inproc_engine import (
        InprocWeightTransferEngine,
        InprocWeightTransferUpdateInfo,
    )

    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", False)

    def _make_engine(direct: bool) -> tuple[InprocWeightTransferEngine, list]:
        buffered: list[tuple[str, torch.Tensor]] = []

        class _DummyModel(torch.nn.Module):
            def load_weights(self, weights):
                for name, tensor in weights:
                    buffered.append((name, tensor))

        model = _DummyModel()
        if direct:
            model._ckpt_param_names = frozenset()

        vllm_config = create_mock_vllm_config()
        vllm_config.parallel_config.distributed_executor_backend = "external_launcher"
        engine = InprocWeightTransferEngine(
            config=WeightTransferConfig(backend="inproc"),
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            model=model,
        )
        return engine, buffered

    # Layerwise fallback: a trainer iterator reusing a single staging buffer
    # across pulls must not corrupt tensors buffered by layerwise reload.
    layerwise_engine, layerwise_buffered = _make_engine(direct=False)
    staging = torch.empty(4, dtype=torch.float32)

    def _reused_buffer_iter():
        for idx, value in enumerate((1.0, 2.0, 3.0)):
            staging.fill_(value)
            yield f"layer.{idx}.weight", staging

    layerwise_engine.receive_weights(
        InprocWeightTransferUpdateInfo(weights=_reused_buffer_iter())
    )
    assert [name for name, _ in layerwise_buffered] == [
        "layer.0.weight",
        "layer.1.weight",
        "layer.2.weight",
    ]
    for expected, (_, tensor) in zip((1.0, 2.0, 3.0), layerwise_buffered):
        assert tensor.data_ptr() != staging.data_ptr()
        assert torch.equal(tensor, torch.full((4,), expected))

    # Direct reload: tensors are passed by reference without extra copies.
    direct_engine, direct_buffered = _make_engine(direct=True)
    source_tensors = [
        ("layer.0.weight", torch.ones(4)),
        ("layer.1.weight", torch.full((4,), 2.0)),
    ]
    direct_engine.receive_weights(
        InprocWeightTransferUpdateInfo(weights=iter(source_tensors))
    )
    for (exp_name, exp_tensor), (got_name, got_tensor) in zip(
        source_tensors, direct_buffered
    ):
        assert got_name == exp_name
        assert got_tensor.data_ptr() == exp_tensor.data_ptr()
