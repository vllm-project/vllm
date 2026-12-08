# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `SeedTransport`, `EngineWeightSeed`, and `CompileCacheSeed`."""

import json
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.preload.weight_seed.vmm_fabric as vmm_fabric_mod
from vllm.preload.peer_weights.compile_caches import CompileCacheSeed
from vllm.preload.peer_weights.session import (
    EngineWeightSeed,
    build_cache_key,
)
from vllm.preload.protocol import WeightCacheKey, recv_json, send_json
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.weight_seed.core import acknowledge_lease
from vllm.preload.weight_seed.vmm_fabric import VmmFabricMover


def _fake_engine():
    return SimpleNamespace(
        batch_register_memory=lambda ptrs, sizes: 0,
        batch_unregister_memory=lambda ptrs: 0,
    )


def test_engine_seed_transport_auth_roles_leases_and_eplb_holds():
    version = [3, False]

    weight_seed = EngineWeightSeed(lease_ttl_s=60.0)
    weight_seed.register_entry(
        role="target",
        rank=0,
        cache_config={"checkpoint": "ck", "tp_rank": 0},
        model="test-model",
        manifest={"storages": [], "tensors": {}},
        aliases={},
        attrs={},
        seeds={
            "vmm_fabric": {"backend": "vmm_fabric", "segments": [], "storages": []},
            "mooncake": {"backend": "mooncake", "session": "s:1", "regions": []},
        },
        weights_version=lambda: (int(version[0]), bool(version[1])),
    )
    weight_seed.register_entry(
        role="draft",
        rank=0,
        cache_config={"checkpoint": "ck-draft", "tp_rank": 0},
        model="draft-model",
        manifest={"storages": [], "tensors": {}},
        seeds={"mooncake": {"backend": "mooncake", "session": "s:1", "regions": []}},
    )
    cache_seed = CompileCacheSeed(
        engine_getter=lambda: (_fake_engine(), "s:1"),
        pack_fn=lambda: (b"tarbytes", 2),
    )

    with (
        weight_seed,
        SeedTransport(
            [weight_seed, cache_seed],
            SeedConfig(listen=("127.0.0.1", 0), token="seed-secret"),
            max_workers=8,
        ) as server,
    ):
        addr = server.start_listener()
        assert addr is not None
        assert server.address == addr

        client = SeedTransport(seed_config=SeedConfig(token="seed-secret"))

        # Missing token fails closed.
        with pytest.raises(ValueError, match="requires a token"):
            SeedTransport(seed_config=SeedConfig(source=addr, token=""))

        # Wrong token rejected.
        bad_client = SeedTransport(seed_config=SeedConfig(source=addr, token="wrong"))
        bad = bad_client.request(
            {
                "kind": "weights",
                "role": "target",
                "rank": 0,
                "seed_backend": "mooncake",
            },
            timeout_s=5.0,
        )
        assert bad is not None and bad["status"] == "error"

        # Mismatched cache_config rejected before acquiring a lease or EPLB hold.
        mm = client.request(
            {
                "kind": "weights",
                "role": "target",
                "rank": 0,
                "seed_backend": "mooncake",
                "cache_config": {"checkpoint": "other", "tp_rank": 0},
            },
            source=addr,
        )
        assert mm is not None and mm["status"] == "error"
        assert "checkpoint" in mm["message"]
        assert weight_seed.hold_requested() is False

        # Safetensors-absent fallback matches when checkpoint == model == source model.
        fallback_rep = client.fetch(
            EngineWeightSeed(),
            {
                "role": "target",
                "rank": 0,
                "model": "test-model",
                "seed_backend": "mooncake",
                "cache_config": {"checkpoint": "test-model", "tp_rank": 0},
            },
            source=addr,
        )
        assert fallback_rep is not None
        acknowledge_lease(
            client,
            lease_id=fallback_rep["lease_id"],
            role="target",
            source=addr,
        )
        assert weight_seed.hold_requested() is False

        # Unknown rank is a clean miss.
        miss = client.request(
            {
                "kind": "weights",
                "role": "target",
                "rank": 7,
                "seed_backend": "mooncake",
            },
            source=addr,
        )
        assert miss == {"status": "miss"}

        # Valid target fetch over vmm_fabric gets UUID lease, EPLB hold, host_seed.
        payload = client.fetch(
            EngineWeightSeed(),
            {
                "role": "target",
                "rank": 0,
                "seed_backend": "vmm_fabric",
                "cache_config": {"checkpoint": "ck", "tp_rank": 0},
            },
            source=addr,
        )
        assert payload is not None
        assert payload["weights_version"] == [3, False]
        assert payload["host_seed"]["backend"] == "mooncake"
        assert isinstance(payload["lease_id"], str) and len(payload["lease_id"]) == 32
        assert weight_seed.hold_requested() is True

        # Ack after version change reports version_ok=False and drops the hold.
        version[0] = 4
        ack = acknowledge_lease(
            client,
            lease_id=payload["lease_id"],
            role="target",
            source=addr,
            timeout_s=5.0,
        )
        assert ack == {
            "acknowledged": True,
            "version_ok": False,
            "weights_version": [4, False],
        }
        assert weight_seed.hold_requested() is False

        # Ack with unchanged version reports version_ok=True.
        rep_ok = client.fetch(
            EngineWeightSeed(),
            {"role": "target", "rank": 0, "seed_backend": "mooncake"},
            source=addr,
        )
        assert rep_ok is not None
        ack_ok = acknowledge_lease(
            client,
            lease_id=rep_ok["lease_id"],
            role="target",
            source=addr,
        )
        assert ack_ok == {
            "acknowledged": True,
            "version_ok": True,
            "weights_version": [4, False],
        }

        # Lease expiry releases unacked holds and marks late ack version_ok=False.
        rep_exp = client.fetch(
            EngineWeightSeed(),
            {"role": "target", "rank": 0, "seed_backend": "mooncake"},
            source=addr,
        )
        assert rep_exp is not None
        assert weight_seed.hold_requested() is True
        assert weight_seed.expire_stale_leases(now=time.monotonic() + 120.0) == 1
        assert weight_seed.hold_requested() is False
        late_ack = acknowledge_lease(
            client,
            lease_id=rep_exp["lease_id"],
            role="target",
            source=addr,
        )
        assert late_ack == {
            "acknowledged": True,
            "version_ok": False,
            "weights_version": None,
        }

        # Draft role and compile_caches share the same SeedTransport.
        draft_rep = client.fetch(
            EngineWeightSeed(),
            {"role": "draft", "rank": 0, "seed_backend": "mooncake"},
            source=addr,
        )
        assert draft_rep is not None
        assert acknowledge_lease(
            client,
            lease_id=draft_rep["lease_id"],
            role="draft",
            source=addr,
        ) == {"acknowledged": True, "version_ok": True}

        cache_payload = client.fetch(CompileCacheSeed(enabled=False), None, source=addr)
        assert cache_payload is not None and cache_payload["files"] == 2

        # Concurrent requests under max_workers=8 all succeed.
        results: list[dict[str, Any] | None] = []

        def _fetch_draft() -> None:
            rep = client.fetch(
                EngineWeightSeed(),
                {"role": "draft", "rank": 0, "seed_backend": "mooncake"},
                source=addr,
            )
            results.append(rep)
            if rep is not None:
                acknowledge_lease(
                    client, lease_id=rep["lease_id"], role="draft", source=addr
                )

        threads = [threading.Thread(target=_fetch_draft) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 8
        assert all(r is not None for r in results)

    cache_seed.close()


def test_seed_transport_rejects_oversized_request_and_handles_moving_eplb():
    weight_seed = EngineWeightSeed(settle_timeout_s=0.1)
    weight_seed.register_entry(
        role="target",
        rank=0,
        cache_config={"k": 1},
        manifest={"storages": [], "tensors": {}},
        seeds={"mooncake": {"backend": "mooncake", "session": "s", "regions": []}},
        weights_version=lambda: (1, True),  # stuck moving
    )
    with (
        weight_seed,
        SeedTransport(
            [weight_seed],
            SeedConfig(listen=("127.0.0.1", 0), token="tok"),
            max_workers=4,
        ) as server,
    ):
        addr = server.start_listener()
        assert addr is not None
        client = SeedTransport(seed_config=SeedConfig(source=addr, token="tok"))

        busy = client.request(
            {
                "kind": "weights",
                "role": "target",
                "rank": 0,
                "seed_backend": "mooncake",
                "cache_config": {"k": 1},
            }
        )
        assert busy is not None and busy["status"] == "error"
        assert "moving" in busy["message"]
        assert weight_seed.hold_requested() is False

        # Oversized (>64 KiB) request fails closed (error reply or reset).
        big_req = {"kind": "weights", "token": "tok", "pad": "x" * 70_000}
        assert len(json.dumps(big_req)) > 65536
        try:
            with socket.create_connection(addr, timeout=5.0) as sock:
                send_json(sock, big_req)
                reply = recv_json(sock)
        except OSError:
            pass
        else:
            assert reply["status"] == "error"


def test_vmm_fabric_mover_validates_bounds(monkeypatch: pytest.MonkeyPatch):
    class _FakeImported:
        def __init__(self, fabric: bytes, size: int, device_index: int) -> None:
            self.closed = False
            self._t = torch.arange(size, dtype=torch.uint8)

        def tensor(self) -> torch.Tensor:
            return self._t

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(vmm_fabric_mod, "ImportedSegment", _FakeImported)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)

    mover = VmmFabricMover(device_index=0)
    storages = [{"device": "cuda", "nbytes": 8}]
    buf = torch.zeros(8, dtype=torch.uint8)
    valid_fabric = (b"\x01" * 64).hex()

    # Negative offset rejected.
    with pytest.raises(RuntimeError, match="overruns"):
        mover.copy_into(
            storages,
            {
                "backend": "vmm_fabric",
                "segments": [{"fabric": valid_fabric, "size": 16}],
                "storages": [[0, -1]],
            },
            [buf],
        )

    # Upper-bound overrun rejected.
    with pytest.raises(RuntimeError, match="overruns"):
        mover.copy_into(
            storages,
            {
                "backend": "vmm_fabric",
                "segments": [{"fabric": valid_fabric, "size": 16}],
                "storages": [[0, 12]],
            },
            [buf],
        )

    # Valid slice copies cleanly.
    mover.copy_into(
        storages,
        {
            "backend": "vmm_fabric",
            "segments": [{"fabric": valid_fabric, "size": 16}],
            "storages": [[0, 4]],
        },
        [buf],
    )
    assert torch.equal(buf, torch.arange(4, 12, dtype=torch.uint8))


def test_full_weight_cache_key_json_round_trip(monkeypatch: pytest.MonkeyPatch):
    """Full WeightCacheKey (including tuple fields) round-trips through JSON."""
    full_key = WeightCacheKey(
        checkpoint="sha256-deadbeef",
        model_arch="LlamaForCausalLM",
        tp_size=2,
        tp_rank=0,
        dtype="torch.bfloat16",
        quantization=None,
        quant_config_hash="qhash",
        rope_parameters_hash="rhash",
        kv_cache_dtype="auto",
        kv_cache_dtype_skip_layers=("layer.0", "layer.1"),
        revision=None,
        vllm_version="0.0.test",
        linear_backend_per_quant=(("fp8", "cutlass"),),
        mm_disabled_modalities=("audio",),
    )
    monkeypatch.setattr(
        "vllm.preload.peer_weights.session.build_weight_cache_key",
        lambda *a, **k: full_key,
    )
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_eplb=True,
            eplb_config=SimpleNamespace(num_redundant_experts=4),
        )
    )
    built = build_cache_key(vllm_cfg, SimpleNamespace(), is_draft=False)
    wire = json.loads(json.dumps(built))
    assert wire["kv_cache_dtype_skip_layers"] == ["layer.0", "layer.1"]
    assert wire["linear_backend_per_quant"] == [["fp8", "cutlass"]]
    assert wire["mm_disabled_modalities"] == ["audio"]
    assert wire["eplb_redundant_experts"] == 4

    seed = EngineWeightSeed()
    seed.register_entry(
        role="target",
        rank=0,
        cache_config=wire,
        model="org/model",
        manifest={"storages": [], "tensors": {}},
        seeds={"mooncake": {"backend": "mooncake", "session": "s", "regions": []}},
    )
    try:
        # Exact JSON match succeeds.
        ok = seed.resolve(
            {
                "role": "target",
                "rank": 0,
                "model": "org/model",
                "seed_backend": "mooncake",
                "cache_config": json.loads(json.dumps(built)),
            }
        )
        assert ok is not None and "lease_id" in ok

        # Safetensors-absent fallback matches when checkpoint == model == source model.
        no_st = {**wire, "checkpoint": "org/model"}
        fb = seed.resolve(
            {
                "role": "target",
                "rank": 0,
                "model": "org/model",
                "seed_backend": "mooncake",
                "cache_config": no_st,
            }
        )
        assert fb is not None and "lease_id" in fb

        # Mismatched tuple field rejected.
        bad_tuple = {**wire, "mm_disabled_modalities": ["video"]}
        with pytest.raises(ValueError, match="mm_disabled_modalities"):
            seed.resolve(
                {
                    "role": "target",
                    "rank": 0,
                    "model": "org/model",
                    "seed_backend": "mooncake",
                    "cache_config": bad_tuple,
                }
            )

        # Mismatched eplb_redundant_experts rejected.
        bad_eplb = {**wire, "eplb_redundant_experts": 8}
        with pytest.raises(ValueError, match="eplb_redundant_experts"):
            seed.resolve(
                {
                    "role": "target",
                    "rank": 0,
                    "model": "org/model",
                    "seed_backend": "mooncake",
                    "cache_config": bad_eplb,
                }
            )
    finally:
        seed.close()
