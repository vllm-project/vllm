# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real owners and schedulers shared by the peer L1 component suites."""

import hashlib
import sys
import threading
from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from types import ModuleType

import msgspec
import pytest
import torch
from transformers import DeepseekV3Config, OPTConfig

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.peer_l1.utils import (
    bound_scheduler,
    cached_prefix_hashes,
    collect_match,
    make_member,
    publish_to_column,
    scheduler_of,
    wait_remote_snapshot,
    wait_until,
)
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVEventsConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_events import BlockStored, KVEventBatch, ZmqEventPublisher
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_engine
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    PeerL1Connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerHandshake
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    Manifest,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    OwnerServer,
    ReaderChannel,
    ipc_endpoint,
)
from vllm.utils.hashing import sha256
from vllm.utils.network_utils import get_open_port, get_open_ports_list
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager


class ManualClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


@pytest.fixture
def clock():
    return ManualClock()


@dataclass
class PeerConfig:
    vllm_config: VllmConfig
    kv_cache_config: KVCacheConfig
    credential: bytes = bytes(range(32))


@dataclass
class LocalScheduler:
    scheduler: PeerScheduler
    manager: KVCacheManager
    channel: ReaderChannel


@dataclass
class RemoteScheduler:
    scheduler: PeerScheduler
    manager: KVCacheManager
    owner: PeerScheduler


def make_config(
    tmp_path,
    *,
    mtp=False,
    bounded_replay=False,
    compressed=False,
    moe=False,
    sliding=False,
    extra_retained_tokens=0,
    max_model_len=None,
):
    large = mtp or bounded_replay or compressed
    max_length = max_model_len or (33024 if large else 256)
    if mtp or moe:
        DeepseekV3Config(
            architectures=["DeepseekV3ForCausalLM"],
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            intermediate_size=128,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=8,
            num_nextn_predict_layers=2,
            max_position_embeddings=max_length,
        ).save_pretrained(tmp_path)
    else:
        OPTConfig(
            hidden_size=64,
            num_attention_heads=2,
            ffn_dim=128,
            num_hidden_layers=1,
            vocab_size=128,
            max_position_embeddings=max_length,
        ).save_pretrained(tmp_path)
    model = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=max_length,
    )
    parallel = ParallelConfig()
    config = VllmConfig(
        model_config=model,
        parallel_config=parallel,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=2,
            target_model_config=model,
            target_parallel_config=parallel,
        )
        if mtp
        else None,
        device_config=DeviceConfig("cpu"),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_model_len=max_length,
            max_num_seqs=2,
            max_num_batched_tokens=max_length,
        ),
        kv_events_config=KVEventsConfig(enable_kv_cache_events=True),
        kv_transfer_config=KVTransferConfig(
            kv_connector="PeerL1Connector",
            kv_role="kv_both",
        ),
    )
    if large:
        groups = []
        for group, size in enumerate(
            (32, 32, 32, 32, 128) if bounded_replay else (64, 64, 256, 8, 4)
        ):
            spec = AttentionSpec(
                block_size=size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
            )
            policy = (
                spec
                if group == (4 if bounded_replay else 2)
                else SlidingWindowManager.layer_config(
                    spec,
                    sliding_window=8 if group == 4 else 128,
                    bounded_replay=bounded_replay or (compressed and group < 2),
                    rebuilt_by_replay=compressed and group > 2,
                    extra_retained_tokens=config.num_reprefillable_tokens,
                )
            )
            cache_group = new_kv_cache_group([f"layer{group}"], policy)
            groups.append(cache_group)
        cache = KVCacheConfig(
            20000 if mtp or bounded_replay else 4096,
            [],
            groups,
            hash_block_size=128 if bounded_replay else 256 if compressed else 4,
            cache_hit_alignment_tokens=128 if bounded_replay else 256,
            prefix_cache_retention_interval=0,
        )
    else:
        groups = []
        for name, size in (("full", 16), ("fine", 4)):
            spec = AttentionSpec(
                block_size=size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
            )
            policy = (
                SlidingWindowManager.layer_config(
                    spec, sliding_window=32, extra_retained_tokens=extra_retained_tokens
                )
                if sliding and name == "fine"
                else spec
            )
            groups.append(new_kv_cache_group([name], policy))
        cache = KVCacheConfig(
            32,
            [],
            groups,
            hash_block_size=4,
            cache_hit_alignment_tokens=16,
        )
    init_none_hash(sha256)
    return PeerConfig(config, cache)


@pytest.fixture
def peer_config(tmp_path, request):
    return make_config(tmp_path, **getattr(request, "param", {}))


@pytest.fixture
def local_scheduler(peer_config, request):
    options = peer_config.vllm_config.kv_transfer_config.kv_connector_extra_config
    options.update(getattr(request, "param", {}))
    with bound_scheduler(peer_config, pin_cap=4) as (peer, manager):
        local = make_member(
            epoch=101,
            role=peer.peer_config.role,
            num_blocks=peer_config.kv_cache_config.num_blocks,
        )
        peer.handshake(PeerHandshake([local], peer_config.credential))
        channel = ReaderChannel(
            local.endpoint,
            local.epoch,
            ("reader", 0, 9),
            peer_config.credential,
            lambda: None,
        )
        try:
            yield LocalScheduler(peer, manager, channel)
        finally:
            channel.close()


@pytest.fixture
def remote_scheduler(peer_config, request):
    capacity = peer_config.kv_cache_config.num_blocks
    with ExitStack() as stack:
        source, _ = stack.enter_context(bound_scheduler(peer_config))
        member = make_member(epoch=1, num_blocks=capacity)
        source.handshake(PeerHandshake([member], peer_config.credential))
        reader, manager = stack.enter_context(
            bound_scheduler(peer_config, pin_window=512)
        )
        members = [
            make_member(epoch=101, num_blocks=capacity),
            replace(member, rank=1, num_blocks=capacity - getattr(request, "param", 0)),
        ]
        reader.handshake(PeerHandshake(members, peer_config.credential))
        yield RemoteScheduler(reader, manager, source)


@pytest.fixture
def async_config(tmp_path, request):
    bounded = getattr(request, "param", False)
    return make_config(tmp_path, mtp=not bounded, bounded_replay=bounded, moe=bounded)


@dataclass
class TcpMembers:
    create: Callable
    publish: Callable
    store: Callable
    publishers: dict[str, ZmqEventPublisher]
    credential: bytes


@pytest.fixture
def tcp_members(peer_config):
    auth = hashlib.sha256(b"deployment secret").digest()
    with ExitStack() as stack:
        publishers = {}

        def shutdown_publishers():
            for publisher in publishers.values():
                publisher.shutdown()

        stack.callback(shutdown_publishers)

        def create(
            rank=0,
            epoch=19,
            endpoint=None,
            config=peer_config,
        ):
            owner, _ = stack.enter_context(bound_scheduler(config))
            endpoint = endpoint or f"tcp://127.0.0.1:{get_open_port()}"
            owner.owner.server = OwnerServer(
                ipc_endpoint(), epoch, auth, tcp_endpoint=endpoint
            )
            port = get_open_port()
            publisher = ZmqEventPublisher(0, endpoint=f"tcp://*:{port}")
            events_endpoint = f"tcp://127.0.0.1:{port}"
            publishers[events_endpoint] = publisher
            member = make_member(
                rank=rank,
                endpoint=endpoint,
                kv_events_endpoint=events_endpoint,
                epoch=epoch,
                host="reader",
                compatibility="geometry",
                geometry=((((0, 1, 1),),),),
                instance_id="source",
                kv_compatibility_id="weights",
                hash_settings="sha256-seed-fixed",
                role=owner.peer_config.role,
                rdma=b"registered memory",
                backing_bytes=128,
            )
            publish([(owner, member)])
            return owner, member

        def publish(entries):
            manifest = Manifest(
                1, "source", tuple(member for _, member in entries), len(entries)
            )
            for owner, member in entries:
                owner.owner.server.descriptor = msgspec.json.encode(member)
                owner.owner.server.members = msgspec.json.encode(manifest)

        def store(slot, key):
            batch = KVEventBatch(
                ts=0,
                events=[
                    BlockStored([key], None, [1], 1, None, "GPU", None, group_idx=0)
                ],
            )

            def received():
                if key in slot.replica.slots[slot.index]:
                    return True
                publishers[slot.endpoint].publish(batch)
                return False

            wait_until(received)

        yield TcpMembers(create, publish, store, publishers, auth)


@dataclass
class AsyncScheduler:
    scheduler: Scheduler
    request: Request
    remote: PeerScheduler
    ipc: PeerScheduler | None

    def match(self, request, local_tokens=0):
        sources = (self.remote,) if self.ipc is None else (self.remote, self.ipc)
        return collect_match(
            scheduler_of(self.scheduler.connector), request, local_tokens, *sources
        )

    def schedule(self, expected):
        connector = self.scheduler.connector
        assert isinstance(connector, PeerL1Connector)
        assert self.match(self.request) == expected
        return self.scheduler.schedule()


@pytest.fixture
def async_scheduler(async_config, tcp_members, monkeypatch):
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "deployment secret")

    with ExitStack() as stack:

        def start(
            *,
            ipc_tokens=0,
            remote_tokens=1024,
            prompt_tokens=1024,
            num_blocks=None,
            lease_s=None,
            remote_cap=None,
            enqueue=True,
        ):
            config = async_config.vllm_config
            cache = async_config.kv_cache_config
            remote_config = async_config
            if remote_cap is not None:
                remote_config = deepcopy(async_config)
                remote_config.vllm_config.kv_transfer_config.kv_connector_extra_config.update(
                    role="decode", protected_cap_blocks=remote_cap
                )
            remote, member = tcp_members.create(config=remote_config)
            if lease_s is not None:
                member = replace(member, lease_s=lease_s)
            tcp_members.publish([(remote, member)])
            ipc = None
            if ipc_tokens:
                ipc, ipc_member = tcp_members.create(rank=1, config=async_config)
                ipc_member = replace(
                    ipc_member,
                    instance_id="reader",
                    host="reader",
                    ipc_endpoint=f"ipc://{ipc.owner.server._path}",
                )

            port, events_port = get_open_ports_list(2)
            config.kv_events_config.endpoint = f"tcp://*:{events_port}"
            local = replace(
                member,
                endpoint=f"tcp://127.0.0.1:{port}",
                ipc_endpoint=ipc_endpoint(),
                kv_events_endpoint=f"tcp://127.0.0.1:{events_port}",
                epoch=911,
                instance_id="reader",
                role="full",
                host="reader",
            )
            config.kv_transfer_config.kv_load_failure_policy = "recompute"
            config.kv_transfer_config.kv_connector_extra_config.update(
                instance_id="reader",
                kv_compatibility_id="weights",
                control_host="127.0.0.1",
                control_port=port,
                peer_seeds=[member.endpoint],
                shared_secret_env="PEER_L1_TEST_SECRET",
            )
            if num_blocks is not None:
                cache = replace(cache, num_blocks=num_blocks)
            config.cache_config.num_gpu_blocks = cache.num_blocks
            scheduler = Scheduler(
                config,
                cache,
                StructuredOutputManager(config),
                block_size=cache.cache_hit_alignment_tokens,
                hash_block_size=cache.hash_block_size,
                collect_stats=True,
            )
            stack.callback(scheduler.shutdown)
            members = [local]
            if ipc is not None:
                members.append(ipc_member)
            connector = scheduler.connector
            assert isinstance(connector, PeerL1Connector)
            connector.set_xfer_handshake_metadata({0: PeerHandshake(members)})
            init_none_hash(sha256)
            request = make_request(
                "real-async",
                list(range(prompt_tokens + 3)),
                cache.hash_block_size,
                sha256,
                num_hash_lookahead_tokens=config.num_hash_lookahead_tokens,
            )
            policy = scheduler_of(connector)

            def seed(replica, column, owner, *spans):
                hashes = list(
                    dict.fromkeys(
                        key
                        for span in dict.fromkeys(spans)
                        for key in cached_prefix_hashes(
                            async_config.kv_cache_config, config, span
                        )
                    )
                )
                publish_to_column(
                    replica, owner, hashes, list(range(1, len(hashes) + 1)), column
                )

            wait_remote_snapshot(policy, lambda view: view.members == (member,))
            slot = policy._resolver.snapshot().slots[0]
            seed(slot.replica, slot.index, remote, prompt_tokens, remote_tokens)
            if ipc is not None:
                seed(policy._local_replica, 0, ipc, ipc_tokens)
            if enqueue:
                scheduler.add_request(request)
            return AsyncScheduler(scheduler, request, remote, ipc)

        yield start


@pytest.fixture
def mori_sdk(monkeypatch):
    """An in-memory external MoRI SDK; vLLM's wrapper and transport stay real."""

    class Descriptor:
        key = "engine"
        registered = {}

        def __init__(self, tensor=None):
            self.tensor = tensor
            self.packed = str(id(self)).encode()
            self.registered[self.packed] = self

        def pack(self):
            return self.packed

        @classmethod
        def unpack(cls, packed):
            return cls.registered[packed]

    class Status:
        result = "pending"

        def Succeeded(self):
            return self.result == "success"

        def Failed(self):
            return self.result == "failed"

    class Engine:
        def __init__(self, *args):
            self._engine = self
            self.descriptor = Descriptor()
            self.posted = threading.Event()
            self.statuses = []
            self.registered = []

        def create_backend(self, backend, config):
            pass

        def get_engine_desc(self):
            return self.descriptor

        def register_remote_engine(self, descriptor):
            pass

        def register_torch_tensor(self, tensor):
            self.registered.append(tensor)
            return Descriptor(tensor)

        def create_session(self, local, remote):
            return (local, remote)

        def allocate_transfer_uid(self):
            return len(self.statuses)

        def BatchRead(
            self, locals, local_offsets, remotes, remote_offsets, sizes, statuses, uids
        ):
            self.statuses.extend(statuses)
            for local, dsts, remote, srcs, widths in zip(
                locals, local_offsets, remotes, remote_offsets, sizes
            ):
                for dst, src, width in zip(dsts, srcs, widths):
                    local.tensor[dst : dst + width].copy_(
                        remote.tensor[src : src + width].clone()
                    )
            for status in statuses:
                status.result = "success"
            self.posted.set()

    io, cpp, package = ModuleType("mori.io"), ModuleType("mori.cpp"), ModuleType("mori")
    io.__dict__.update(
        BackendType=type("BackendType", (), {"RDMA": "rdma", "XGMI": "xgmi"}),
        PollCqMode=type("PollCqMode", (), {"POLLING": 0}),
        RdmaBackendConfig=lambda *args, **kwargs: None,
        IOEngineConfig=lambda **kwargs: None,
        EngineDesc=Descriptor,
        MemoryDesc=Descriptor,
        IOEngine=Engine,
    )
    cpp.__dict__["TransferStatus"] = Status
    package.__dict__.update(io=io, cpp=cpp)
    for name, module in (("mori", package), ("mori.io", io), ("mori.cpp", cpp)):
        monkeypatch.setitem(sys.modules, name, module)
    # The CPU image can lack the optional SDK, leaving these imports unbound.
    for name in (
        "BackendType",
        "PollCqMode",
        "RdmaBackendConfig",
        "EngineDesc",
        "MemoryDesc",
    ):
        monkeypatch.setitem(vars(moriio_engine), name, getattr(io, name))
    return io
