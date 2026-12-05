# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MooncakeWeightTransferEngine, MooncakeTrainerWeightTransferEngine,
and MooncakeVersionStore (including multi-version peer pull & reader-drain leases)."""

import ctypes
import socket
import threading
import time
from typing import Any

import pytest
import torch
import torch.nn as nn

import vllm.distributed.weight_transfer.mooncake_engine as mc_mod
from vllm.config import LoadConfig, ParallelConfig, VllmConfig
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import ModuleSource
from vllm.distributed.weight_transfer.factory import (
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.mooncake_engine import (
    MooncakeTrainerInitInfo,
    MooncakeTrainerWeightTransferEngine,
    MooncakeVersionStore,
    MooncakeWeightTransferEngine,
    MooncakeWeightTransferInitInfo,
    MooncakeWeightTransferUpdateInfo,
    _recv_json_line,
    _send_json_line,
)
from vllm.model_executor.model_loader.reload.direct import (
    record_checkpoint_layout,
    track_loaded_params,
)


class _InProcFakeTransferEngine:
    """In-process memory-mapped stand-in for `mooncake.engine.TransferEngine`
    that enforces strict MR bounds checking so registration bugs fail loudly."""

    _lock = threading.Lock()
    _next_port = 41000
    _sessions: dict[str, "_InProcFakeTransferEngine"] = {}

    def __init__(self) -> None:
        self._port = 0
        self._session_id = ""
        # base_addr -> capacity
        self._mrs: dict[int, int] = {}

    def initialize(
        self,
        local_hostname: str,
        metadata_server: str,
        protocol: str,
        device_name: str,
    ) -> int:
        with self._lock:
            type(self)._next_port += 1
            self._port = type(self)._next_port
            self._session_id = f"{local_hostname}:{self._port}"
            self._sessions[self._session_id] = self
        return 0

    def get_rpc_port(self) -> int:
        return self._port

    def register_memory(
        self,
        buffer_addr: int,
        capacity: int,
        location: str = "*",
        remote_accessible: bool = True,
    ) -> int:
        with self._lock:
            if buffer_addr in self._mrs:
                return -1
            self._mrs[buffer_addr] = capacity
        return 0

    def unregister_memory(self, buffer_addr: int) -> int:
        with self._lock:
            if buffer_addr not in self._mrs:
                return -1
            del self._mrs[buffer_addr]
        return 0

    def batch_register_memory(
        self,
        buffer_addresses: list[int],
        capacities: list[int],
        location: str = "*",
    ) -> int:
        for addr, cap in zip(buffer_addresses, capacities):
            if self.register_memory(addr, cap, location) != 0:
                return -1
        return 0

    def batch_unregister_memory(self, buffer_addresses: list[int]) -> int:
        rc = 0
        for addr in buffer_addresses:
            if self.unregister_memory(addr) != 0:
                rc = -1
        return rc

    def _check_mr(self, addr: int, length: int) -> bool:
        with self._lock:
            for base, cap in self._mrs.items():
                if base <= addr and addr + length <= base + cap:
                    return True
        return False

    def transfer_sync_read(
        self,
        target_hostname: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
    ) -> int:
        if length == 0:
            return 0
        if not self._check_mr(buffer, length):
            return -10
        with self._lock:
            peer = self._sessions.get(target_hostname)
        if peer is None or not peer._check_mr(peer_buffer_address, length):
            return -11
        ctypes.memmove(buffer, peer_buffer_address, length)
        return 0

    def batch_transfer_sync_read(
        self,
        target_hostname: str,
        buffers: list[int],
        peer_buffer_addresses: list[int],
        lengths: list[int],
    ) -> int:
        for l_ptr, r_ptr, n in zip(buffers, peer_buffer_addresses, lengths):
            rc = self.transfer_sync_read(target_hostname, l_ptr, r_ptr, n)
            if rc != 0:
                return rc
        return 0


class _ToyVllmModel(nn.Module):
    """Toy model implementing vLLM's `load_weights` contract (including 0-D
    scalar scale and large multi-chunk parameters)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.embed = nn.Parameter(
            torch.zeros((512, 128), dtype=torch.bfloat16, device=device)
        )
        self.proj = nn.Parameter(
            torch.zeros((128, 64), dtype=torch.float32, device=device)
        )
        self.scale = nn.Parameter(torch.ones((), dtype=torch.float32, device=device))

    def load_weights(self, weights: list[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            params[name].data.copy_(tensor)
            loaded.add(name)
        return loaded


def _make_direct_ready_model(
    device: torch.device, *, dummy_start: bool = False
) -> _ToyVllmModel:
    model = _ToyVllmModel(device)
    track_loaded_params(model)
    if not dummy_start:
        # Simulate cold-start load recording all parameter names
        model.load_weights(
            [(k, v.detach().clone()) for k, v in model.named_parameters()]
        )
    record_checkpoint_layout(model)
    return model


def _make_vllm_config(load_format: str = "auto") -> VllmConfig:
    cfg = VllmConfig.__new__(VllmConfig)
    cfg.parallel_config = ParallelConfig(
        tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
    )
    cfg.parallel_config.rank = 0
    cfg.parallel_config.data_parallel_index = 0
    cfg.load_config = LoadConfig(load_format=load_format)
    cfg.model_config = None
    cfg.weight_transfer_config = WeightTransferConfig(backend="mooncake")
    return cfg


class _DirectSyncClient:
    """Drives a `MooncakeWeightTransferEngine` directly through
    `VLLMWeightSyncClient`."""

    def __init__(self, engine: MooncakeWeightTransferEngine) -> None:
        self.engine = engine
        self.last_version: str | None = None

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self.engine.init_transfer_engine(self.engine.parse_init_info(init_info))

    def start_weight_update(self) -> None:
        self.engine.start_weight_update()

    def update_weights(
        self, update_info: dict[str, Any] | list[dict[str, Any]]
    ) -> None:
        assert isinstance(update_info, dict)
        self.engine.receive_weights(self.engine.parse_update_info(update_info))

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.engine.finish_weight_update()
        self.last_version = weight_version


@pytest.fixture(autouse=True)
def _patch_mooncake_engine(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mc_mod, "TransferEngine", _InProcFakeTransferEngine)
    monkeypatch.setattr(mc_mod, "finish_reload", None, raising=False)


def _patch_finish_reload_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.model_executor.model_loader.reload as reload_pkg

    orig_finish = reload_pkg.finish_reload

    def _safe_finish(model, model_config, device):
        if model_config is None:
            model.__dict__.pop("_direct_reload_begun", None)
            model.__dict__.pop("_loaded_params", None)
            return
        orig_finish(model, model_config, device)

    monkeypatch.setattr(reload_pkg, "finish_reload", _safe_finish)


def test_factory_registers_mooncake(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    from vllm.distributed.weight_transfer import factory

    cfg = _make_vllm_config()
    device = torch.device("cpu")
    model = _make_direct_ready_model(device)
    engine = WeightTransferEngineFactory.create_engine(
        cfg.weight_transfer_config, cfg, device, model
    )
    assert isinstance(engine, MooncakeWeightTransferEngine)
    assert "mooncake" in WeightTransferTrainerFactory._registry

    # Verify lazy import mechanics match built-in factory conventions
    imported: list[str] = []
    fake_mod = MagicMock()
    fake_mod.MooncakeWeightTransferEngine.__name__ = "MooncakeWeightTransferEngine"

    def _fake_import(name: str) -> Any:
        imported.append(name)
        return fake_mod

    monkeypatch.setattr(factory.importlib, "import_module", _fake_import)
    assert imported == []
    WeightTransferEngineFactory.create_engine(
        cfg.weight_transfer_config, cfg, device, model
    )
    assert imported == ["vllm.distributed.weight_transfer.mooncake_engine"]


def test_trainer_push_splits_large_tensors_across_small_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_finish_reload_cpu(monkeypatch)
    device = torch.device("cpu")
    trainer_model = _ToyVllmModel(device)
    with torch.no_grad():
        trainer_model.embed.normal_(mean=1.5, std=0.5)
        trainer_model.proj.uniform_(-2.0, 2.0)
        trainer_model.scale.fill_(3.25)

    worker_model = _make_direct_ready_model(device, dummy_start=True)
    cfg = _make_vllm_config(load_format="dummy")
    worker_engine = MooncakeWeightTransferEngine(
        cfg.weight_transfer_config, cfg, device, worker_model
    )
    client = _DirectSyncClient(worker_engine)

    # Use tiny 16 KiB bucket so the 128 KiB `embed` tensor splits into 8 chunks
    trainer_engine = WeightTransferTrainerFactory.trainer_init(
        MooncakeTrainerInitInfo(
            rank=0,
            protocol="tcp",
            local_hostname="127.0.0.1",
            bucket_size_bytes=16 * 1024,
        ),
        client=client,
        source=ModuleSource(trainer_model),
    )
    assert isinstance(trainer_engine, MooncakeTrainerWeightTransferEngine)
    try:
        trainer_engine.send_weights(weight_version="step-7")
        assert client.last_version == "step-7"
        assert worker_engine.published_weight_version == "step-7"
        assert torch.equal(worker_model.embed, trainer_model.embed)
        assert torch.equal(worker_model.proj, trainer_model.proj)
        assert torch.equal(worker_model.scale, trainer_model.scale)
    finally:
        trainer_engine.shutdown()
        worker_engine.shutdown()


@pytest.mark.parametrize("reg_mode", ["bucket", "direct"])
def test_multi_version_peer_pull_and_poison_guards(
    reg_mode: str,
) -> None:
    device = torch.device("cpu")

    # Replica A: version "v1"
    model_a = _make_direct_ready_model(device)
    with torch.no_grad():
        model_a.embed.fill_(11.0)
        model_a.proj.fill_(1.25)
        model_a.scale.fill_(0.5)
    cfg_a = _make_vllm_config()
    eng_a = MooncakeWeightTransferEngine(
        cfg_a.weight_transfer_config, cfg_a, device, model_a
    )

    # Replica C: version "v2"
    model_c = _make_direct_ready_model(device)
    with torch.no_grad():
        model_c.embed.fill_(22.0)
        model_c.proj.fill_(-3.75)
        model_c.scale.fill_(2.5)
    cfg_c = _make_vllm_config()
    eng_c = MooncakeWeightTransferEngine(
        cfg_c.weight_transfer_config, cfg_c, device, model_c
    )

    # Replica B: cold-started with `--load-format dummy` (initially poisoned!)
    model_b = _make_direct_ready_model(device, dummy_start=True)
    orig_embed_ptr = model_b.embed.data_ptr()
    cfg_b = _make_vllm_config(load_format="dummy")
    eng_b = MooncakeWeightTransferEngine(
        cfg_b.weight_transfer_config, cfg_b, device, model_b
    )

    try:
        eng_a.init_transfer_engine(
            MooncakeWeightTransferInitInfo(
                protocol="tcp",
                local_hostname="127.0.0.1",
                bucket_size_bytes=16 * 1024,
                registration_mode=reg_mode,  # type: ignore[arg-type]
                peer_listen_port=0,
                initial_weight_version="v1",
            )
        )
        eng_c.init_transfer_engine(
            MooncakeWeightTransferInitInfo(
                protocol="tcp",
                local_hostname="127.0.0.1",
                bucket_size_bytes=16 * 1024,
                registration_mode=reg_mode,  # type: ignore[arg-type]
                peer_listen_port=0,
                initial_weight_version="v2",
            )
        )
        eng_b.init_transfer_engine(
            MooncakeWeightTransferInitInfo(
                protocol="tcp",
                local_hostname="127.0.0.1",
                bucket_size_bytes=16 * 1024,
                registration_mode=reg_mode,  # type: ignore[arg-type]
                peer_listen_port=0,
            )
        )
        assert eng_a.peer_listen_port is not None
        assert eng_c.peer_listen_port is not None
        assert eng_b.peer_listen_port is not None

        # 1. Pulling from dummy-initialized Replica B must be rejected as POISONED
        eng_a.start_weight_update()
        with pytest.raises(ValueError, match="POISONED"):
            eng_a.receive_weights(
                MooncakeWeightTransferUpdateInfo(
                    source_peer_host="127.0.0.1",
                    source_peer_port=eng_b.peer_listen_port,
                )
            )
        # Recover Replica A back to v1 cleanly
        eng_a.start_weight_update()
        eng_a.receive_weights(
            MooncakeWeightTransferUpdateInfo(
                source_peer_host="127.0.0.1",
                source_peer_port=eng_c.peer_listen_port,
                expected_version="v2",
                target_weight_version="v2-temp",
            )
        )
        eng_a.finish_weight_update()
        assert eng_a.published_weight_version == "v2-temp"

        # 2. Version mismatch check on Replica C (holds "v2", ask for "v999")
        eng_b.start_weight_update()
        with pytest.raises(ValueError, match="VERSION_MISMATCH"):
            eng_b.receive_weights(
                MooncakeWeightTransferUpdateInfo(
                    source_peer_host="127.0.0.1",
                    source_peer_port=eng_c.peer_listen_port,
                    expected_version="v999",
                )
            )

        # 3. Replica B pulls exact version "v2" from Replica C
        eng_b.start_weight_update()
        eng_b.receive_weights(
            MooncakeWeightTransferUpdateInfo(
                source_peer_host="127.0.0.1",
                source_peer_port=eng_c.peer_listen_port,
                expected_version="v2",
                target_weight_version="v2",
            )
        )
        eng_b.finish_weight_update()

        assert eng_b.published_weight_version == "v2"
        assert model_b.embed.data_ptr() == orig_embed_ptr  # CUDA/HIP Graph safe!
        assert torch.equal(model_b.embed, model_c.embed)
        assert torch.equal(model_b.proj, model_c.proj)
        assert torch.equal(model_b.scale, model_c.scale)
    finally:
        eng_a.shutdown()
        eng_b.shutdown()
        eng_c.shutdown()


def test_reader_drain_lease_blocks_concurrent_overwrite() -> None:
    device = torch.device("cpu")
    model_src = _make_direct_ready_model(device)
    cfg = _make_vllm_config()
    eng_src = MooncakeWeightTransferEngine(
        cfg.weight_transfer_config, cfg, device, model_src
    )
    eng_src.init_transfer_engine(
        MooncakeWeightTransferInitInfo(
            protocol="tcp",
            local_hostname="127.0.0.1",
            bucket_size_bytes=16 * 1024,
            peer_listen_port=0,
            initial_weight_version="v1",
            reader_drain_timeout_s=0.15,
        )
    )
    assert eng_src.peer_listen_port is not None

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(("127.0.0.1", eng_src.peer_listen_port))
        rfile = sock.makefile("rb")
        _send_json_line(sock, {"op": "acquire", "expected_version": "v1"})
        resp = _recv_json_line(rfile)
        assert resp is not None and resp["status"] == "ok"

        # While reader holds lease, `start_weight_update` must block and time out
        with pytest.raises(TimeoutError, match="active Mooncake peer reader"):
            eng_src.start_weight_update()

        # Release lease after 60ms and verify start_weight_update drains cleanly
        eng_src._init_info.reader_drain_timeout_s = 2.0  # type: ignore[union-attr]

        def _delayed_release() -> None:
            time.sleep(0.06)
            _send_json_line(sock, {"op": "release"})

        t = threading.Thread(target=_delayed_release)
        t.start()
        t0 = time.perf_counter()
        eng_src.start_weight_update()
        elapsed = time.perf_counter() - t0
        t.join()
        assert elapsed >= 0.04
        rfile.close()
    finally:
        sock.close()
        eng_src.shutdown()


def test_version_store_multi_version_cpu_offload_and_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_finish_reload_cpu(monkeypatch)
    device = torch.device("cpu")
    store = MooncakeVersionStore(
        listen_port=0,
        local_hostname="127.0.0.1",
        protocol="tcp",
        bucket_size_bytes=16 * 1024,
        max_versions=2,
    )
    worker_model = _make_direct_ready_model(device, dummy_start=True)
    cfg = _make_vllm_config(load_format="dummy")
    worker_engine = MooncakeWeightTransferEngine(
        cfg.weight_transfer_config, cfg, device, worker_model
    )
    worker_engine.init_transfer_engine(
        MooncakeWeightTransferInitInfo(
            protocol="tcp",
            local_hostname="127.0.0.1",
            bucket_size_bytes=16 * 1024,
        )
    )

    try:
        for step_idx, val in [(1, 10.0), (2, 20.0), (3, 30.0)]:
            m = _ToyVllmModel(device)
            with torch.no_grad():
                m.embed.fill_(val)
                m.proj.fill_(val + 0.5)
                m.scale.fill_(float(step_idx))
            store.publish_version(f"step-{step_idx}", dict(m.named_parameters()))

        # max_versions=2 -> step-1 evicted, step-2 and step-3 both retained!
        assert store.list_versions() == ["step-2", "step-3"]

        worker_engine.start_weight_update()
        with pytest.raises(ValueError, match="VERSION_NOT_FOUND"):
            worker_engine.receive_weights(
                MooncakeWeightTransferUpdateInfo(
                    source_peer_host="127.0.0.1",
                    source_peer_port=store.listen_port,
                    expected_version="step-1",
                )
            )

        # Pull older retained version "step-2" while "step-3" also coexists!
        worker_engine.start_weight_update()
        worker_engine.receive_weights(
            MooncakeWeightTransferUpdateInfo(
                source_peer_host="127.0.0.1",
                source_peer_port=store.listen_port,
                expected_version="step-2",
                target_weight_version="step-2",
            )
        )
        worker_engine.finish_weight_update()
        assert torch.all(worker_model.embed == 20.0)
        assert float(worker_model.scale.item()) == 2.0

        # Now pull latest "step-3"
        worker_engine.start_weight_update()
        worker_engine.receive_weights(
            MooncakeWeightTransferUpdateInfo(
                source_peer_host="127.0.0.1",
                source_peer_port=store.listen_port,
                expected_version="step-3",
                target_weight_version="step-3",
            )
        )
        worker_engine.finish_weight_update()
        assert torch.all(worker_model.embed == 30.0)
        assert float(worker_model.scale.item()) == 3.0
    finally:
        worker_engine.shutdown()
        store.shutdown()
