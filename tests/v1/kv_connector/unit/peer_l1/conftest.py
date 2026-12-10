# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real owners and schedulers shared by the peer L1 component suites."""

import ctypes
import hashlib
import shlex
import subprocess
import sys
import threading
from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import msgspec
import pytest
import torch
from torch.utils.cpp_extension import get_cxx_compiler
from transformers import DeepseekV3Config, OPTConfig

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.peer_l1.utils import (
    OwnerSession,
    bind_control_pair,
    bound_scheduler,
    cached_prefix_keys,
    make_member,
    scheduler_of,
    wait_published,
    wait_remote_snapshot,
    wait_until,
)
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_engine
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import native
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    PeerL1Connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerHandshake,
    TensorGeometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    CleanupQueue,
    NativeOwner,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    Manifest,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    make_peer_key,
)
from vllm.utils.hashing import sha256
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
    credential: bytes = make_peer_key(b"scheduler")


@dataclass
class LocalScheduler:
    scheduler: PeerScheduler
    manager: KVCacheManager
    channel: NativeOwnerChannel


@dataclass
class RemoteScheduler:
    scheduler: PeerScheduler
    manager: KVCacheManager
    owner: NativeOwner


def make_config(
    tmp_path,
    *,
    mtp=False,
    bounded_replay=False,
    compressed=False,
    moe=False,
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
        cache = KVCacheConfig(
            32,
            [],
            [
                new_kv_cache_group(
                    [name],
                    AttentionSpec(
                        block_size=size,
                        num_kv_heads=1,
                        head_size=8,
                        dtype=torch.bfloat16,
                    ),
                )
                for name, size in (("full", 16), ("fine", 4))
            ],
            hash_block_size=4,
            cache_hit_alignment_tokens=16,
        )
    init_none_hash(sha256)
    return PeerConfig(config, cache)


@pytest.fixture
def peer_config(tmp_path, request):
    return make_config(tmp_path, **getattr(request, "param", {}))


@pytest.fixture
def async_config(tmp_path, request):
    bounded = getattr(request, "param", False)
    return make_config(tmp_path, mtp=not bounded, bounded_replay=bounded, moe=bounded)


@pytest.fixture
def local_scheduler(peer_config):
    with (
        bound_scheduler(peer_config, pin_window=2, pin_cap=4096) as (
            scheduler,
            manager,
        ),
        ExitStack() as stack,
    ):
        local = make_member(
            endpoint=f"scheduler/{uuid4().hex}",
            epoch=101,
            num_blocks=peer_config.kv_cache_config.num_blocks,
        )
        scheduler.handshake(PeerHandshake([local], credential=peer_config.credential))
        cleanup = CleanupQueue(credential=peer_config.credential)
        stack.callback(cleanup.close)
        yield LocalScheduler(
            scheduler,
            manager,
            NativeOwnerChannel(local.endpoint, local.epoch, 9, cleanup),
        )


@pytest.fixture
def remote_scheduler(peer_config, request):
    capacity = peer_config.kv_cache_config.num_blocks
    with ExitStack() as stack:
        owner = NativeOwner(
            f"source/{uuid4().hex}",
            1,
            capacity,
            pin_window=512,
            pin_cap=4096,
            credential=peer_config.credential,
        )
        stack.callback(owner.close)
        scheduler, manager = stack.enter_context(
            bound_scheduler(peer_config, pin_window=512, pin_cap=4096)
        )
        members = [
            make_member(
                endpoint=f"reader/{uuid4().hex}", epoch=101, num_blocks=capacity
            ),
            make_member(
                rank=1,
                endpoint=owner.endpoint,
                epoch=owner.epoch,
                num_blocks=capacity - getattr(request, "param", 0),
            ),
        ]
        scheduler.handshake(PeerHandshake(members, credential=peer_config.credential))
        yield RemoteScheduler(scheduler, manager, owner)


@pytest.fixture
def adaptive_peer(peer_config):
    with ExitStack() as stack:

        def create(free, maximum, *, max_model_len=1024, watermark=0.0, **options):
            config = deepcopy(peer_config.vllm_config)
            config.model_config.max_model_len = max_model_len
            config.kv_transfer_config.kv_connector_extra_config.update(options)
            cache = KVCacheConfig(
                free + 1,
                [],
                [peer_config.kv_cache_config.kv_cache_groups[0]],
                hash_block_size=16,
                cache_hit_alignment_tokens=16,
            )
            manager = KVCacheManager(
                cache,
                max_model_len=max_model_len,
                watermark=watermark,
                enable_caching=True,
                scheduler_block_size=16,
                hash_block_size=16,
            )
            peer = PeerScheduler(config, cache, (0,), pin_window=maximum)
            stack.callback(peer.close)
            peer.bind(manager)
            member = make_member(
                endpoint=f"vllm-peer-l1/adaptive/{uuid4().hex}",
                epoch=19,
                num_blocks=free + 1,
                role=config.kv_transfer_config.kv_connector_extra_config.get(
                    "role", "full"
                ),
            )
            peer.handshake(PeerHandshake([member], credential=peer_config.credential))
            cleanup = CleanupQueue(credential=peer_config.credential)
            stack.callback(cleanup.close)
            channel = NativeOwnerChannel(member.endpoint, member.epoch, 91, cleanup)
            return LocalScheduler(peer, manager, channel)

        yield create


@dataclass
class TcpMembers:
    create: Callable
    publish: Callable
    cleanup: CleanupQueue
    credential: bytes


@pytest.fixture
def tcp_members(clock):
    auth = hashlib.sha256(b"deployment secret").digest()
    with ExitStack() as stack:
        cleanup = CleanupQueue(credential=auth)
        stack.callback(cleanup.close)

        def create(
            rank=0,
            epoch=19,
            endpoint=None,
            pin_window=10,
            lease_ms=1000,
            protected_cap=None,
        ):
            def start(address):
                return NativeOwner(
                    address,
                    epoch,
                    128,
                    pin_window=pin_window,
                    credential=auth,
                    lease_ms=lease_ms,
                    clock=clock,
                    protected_cap=protected_cap,
                )

            owner = (
                start(endpoint)
                if endpoint
                else bind_control_pair(lambda port: start(f"tcp://127.0.0.1:{port}"))
            )
            endpoint = owner.endpoint
            stack.callback(owner.close)
            member = make_member(
                rank=rank,
                endpoint=endpoint,
                epoch=epoch,
                host="owner",
                compatibility="geometry",
                geometry=((TensorGeometry((0,), 0, 128, 1, ((0, 1),), 1),),),
                instance_id="source",
                kv_compatibility_id="weights",
                hash_settings="sha256-seed-fixed",
                rdma=b"registered memory",
                lease_s=lease_ms / 1000,
                backing_bytes=128,
            )
            publish([(owner, member)])
            return owner, member

        def publish(entries):
            manifest = Manifest(
                1, "source", tuple(member for _, member in entries), len(entries)
            )
            for owner, member in entries:
                owner.set_descriptors(
                    msgspec.json.encode(member), msgspec.json.encode(manifest)
                )

        yield TcpMembers(create, publish, cleanup, auth)


@dataclass
class AsyncScheduler:
    scheduler: Scheduler
    request: Request
    remote: NativeOwner
    ipc: NativeOwner | None

    def schedule(self, expected):
        connector = self.scheduler.connector
        assert isinstance(connector, PeerL1Connector)
        wait_until(
            lambda: connector.get_num_new_matched_tokens(self.request, 0) == expected
        )
        return self.scheduler.schedule()


@pytest.fixture
def async_scheduler(async_config, tcp_members, monkeypatch):
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "deployment secret")

    with ExitStack() as stack:

        def start(
            *,
            ipc_tokens=0,
            remote_role="full",
            remote_cap=None,
            remote_tokens=1024,
            prompt_tokens=1024,
            num_blocks=None,
        ):
            config = async_config.vllm_config
            cache = async_config.kv_cache_config
            remote, member = tcp_members.create(
                pin_window=512, lease_ms=30000, protected_cap=remote_cap
            )
            member = replace(member, role=remote_role)
            tcp_members.publish([(remote, member)])
            ipc = None
            if ipc_tokens:
                ipc, ipc_member = tcp_members.create(
                    rank=1, pin_window=512, lease_ms=30000
                )
                ipc_member = replace(ipc_member, instance_id="reader", host="reader")

            def bind(port):
                local = replace(
                    member,
                    endpoint=f"tcp://127.0.0.1:{port}",
                    epoch=911,
                    instance_id="reader",
                    host="reader",
                    role="full",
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
                cache = (
                    async_config.kv_cache_config
                    if num_blocks is None
                    else replace(async_config.kv_cache_config, num_blocks=num_blocks)
                )
                config.cache_config.num_gpu_blocks = cache.num_blocks
                scheduler = Scheduler(
                    config,
                    cache,
                    StructuredOutputManager(config),
                    block_size=cache.cache_hit_alignment_tokens,
                    hash_block_size=cache.hash_block_size,
                    collect_stats=True,
                )
                members = [local]
                if ipc is not None:
                    members.append(ipc_member)
                connector = scheduler.connector
                assert isinstance(connector, PeerL1Connector)
                try:
                    connector.set_xfer_handshake_metadata({0: PeerHandshake(members)})
                except BaseException:
                    scheduler.shutdown()
                    raise
                return scheduler

            scheduler = bind_control_pair(bind)
            stack.callback(scheduler.shutdown)
            connector = scheduler.connector
            init_none_hash(sha256)
            request = make_request(
                "real-async",
                list(range(prompt_tokens + 3)),
                cache.hash_block_size,
                sha256,
                num_hash_lookahead_tokens=config.num_hash_lookahead_tokens,
            )
            policy = scheduler_of(connector)

            def seed(owner, *spans):
                peer_keys = list(
                    dict.fromkeys(
                        key
                        for span in dict.fromkeys(spans)
                        for key in cached_prefix_keys(
                            async_config.kv_cache_config, config, span
                        )
                    )
                )
                owner.publish(peer_keys, list(range(1, len(peer_keys) + 1)))
                return peer_keys

            peer_keys = seed(remote, prompt_tokens, remote_tokens)
            if ipc is not None:
                wait_published(policy, seed(ipc, ipc_tokens), column=0)
            wait_remote_snapshot(
                policy, lambda view: view.instances[0].replica.query(peer_keys).all()
            )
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


@pytest.fixture
def owner_resources(clock, request):
    num_blocks, pin_window, cap = getattr(request, "param", (128, 10, 64))
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/test/{uuid4().hex}",
            17,
            num_blocks,
            pin_window=pin_window,
            pin_cap=cap,
            log_capacity=16,
            clock=clock,
            credential=bytes(32),
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue(credential=bytes(32))
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 1, cleanup)
        yield OwnerSession(owner, channel)


@pytest.fixture(scope="module")
def native_allocation_probe(tmp_path_factory):
    """Link the real server with an allocator probe, without replacing its classes."""
    directory = tmp_path_factory.mktemp("native-allocation")
    probe = directory / "allocation.cpp"
    probe.write_text(
        '#include "rpc.h"\n'
        "#include <atomic>\n#include <cstdlib>\n#include <new>\n#include <stdexcept>\n"
        "static std::atomic<size_t> largest{0};\n"
        "static std::atomic<int> failure{0};\n"
        "void* operator new(size_t n) {\n"
        "  if (n == sizeof(vllm::peer_l1::TcpConnection)) {\n"
        "    if (failure.load() == 1) throw std::bad_alloc();\n"
        "    if (failure.load() == 2) throw 7;\n"
        "  }\n"
        "  size_t old = largest.load();\n"
        "  while (old < n && !largest.compare_exchange_weak(old, n)) {}\n"
        "  if (auto* p = std::malloc(n ? n : 1)) return p;\n"
        "  throw std::bad_alloc();\n}\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        "void operator delete(void* p, size_t) noexcept { std::free(p); }\n"
        'extern "C" int64_t failing_clock() {\n'
        '  throw std::logic_error("maintenance clock failed");\n}\n'
        'extern "C" void reset_allocation() { largest.store(0); }\n'
        'extern "C" size_t largest_allocation() { return largest.load(); }\n'
        'extern "C" void fail_connection(int mode) { failure.store(mode); }\n'
    )
    with probe.open("a") as f:
        f.write(
            """
#include <thread>

static std::atomic<int> scan_permits{-1}, scan_timeout{-1};

extern "C" void snapshot_poll_step(int permits) {
  scan_timeout.store(-1);
  scan_permits.store(permits);
}
extern "C" int snapshot_poll_timeout() { return scan_timeout.load(); }
extern "C" int __real_poll(pollfd*, nfds_t, int);
extern "C" int __wrap_poll(pollfd* fds, nfds_t n, int timeout) {
  auto result = __real_poll(fds, n, timeout);
  if (scan_permits.load() < 0 || n != 2 || fds[1].events ||
      fds[1].revents) return result;
  sockaddr_un addr{};
  socklen_t length = sizeof(addr);
  if (getsockname(fds[0].fd, reinterpret_cast<sockaddr*>(&addr), &length) ||
      addr.sun_family != AF_UNIX || length < offsetof(sockaddr_un, sun_path) + 5 ||
      memcmp(reinterpret_cast<char*>(&addr) + length - 4, ".sub", 4))
    return result;
  scan_timeout.store(timeout);
  while (scan_permits.load() == 0) std::this_thread::yield();
  if (scan_permits.load() > 0) scan_permits.fetch_sub(1);
  return result;
}
"""
        )
    target = directory / "probe.so"
    sources = Path(native.__file__).with_suffix("")
    subprocess.run(
        [
            *shlex.split(get_cxx_compiler()),
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-pthread",
            "-O1",
            "-U_FORTIFY_SOURCE",
            "-Wl,-Bsymbolic,--wrap=poll",
            "-I",
            str(sources),
            *map(str, sorted(sources.glob("*.cpp"))),
            str(probe),
            "-o",
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lib = ctypes.CDLL(str(target))
    for name in (
        "l1_owner_start",
        "l1_owner_stop",
        "l1_owner_pending",
        "l1_owner_rpc",
    ):
        function = getattr(lib, name)
        function.argtypes = getattr(native.library(), name).argtypes
        function.restype = ctypes.c_int64
    lib.snapshot_poll_step.argtypes = [ctypes.c_int]
    lib.snapshot_poll_step.restype = None
    lib.snapshot_poll_timeout.restype = ctypes.c_int
    lib.largest_allocation.restype = ctypes.c_size_t
    lib.l1_owner_error.restype = ctypes.c_char_p
    return lib
