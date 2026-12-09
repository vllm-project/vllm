# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real owners and schedulers shared by the peer L1 component suites."""

import ctypes
import shlex
import subprocess
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest
import torch
from torch.utils.cpp_extension import get_cxx_compiler
from transformers import DeepseekV3Config, OPTConfig

from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.peer_l1.utils import (
    OwnerSession,
    bound_scheduler,
    make_member,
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
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import native
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerHandshake,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    CleanupQueue,
    NativeOwner,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    make_peer_key,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig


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

        def create(free, maximum, *, max_model_len=1024, watermark=0.0):
            config = deepcopy(peer_config.vllm_config)
            config.model_config.max_model_len = max_model_len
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
            )
            peer.handshake(PeerHandshake([member], credential=peer_config.credential))
            cleanup = CleanupQueue(credential=peer_config.credential)
            stack.callback(cleanup.close)
            channel = NativeOwnerChannel(member.endpoint, member.epoch, 91, cleanup)
            return LocalScheduler(peer, manager, channel)

        yield create


@pytest.fixture
def owner_resources(request):
    num_blocks, pin_window, cap = getattr(request, "param", (128, 10, 64))
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/test/{uuid4().hex}",
            17,
            num_blocks,
            pin_window=pin_window,
            pin_cap=cap,
            log_capacity=16,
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
        "void* operator new(size_t n) {\n"
        "  size_t old = largest.load();\n"
        "  while (old < n && !largest.compare_exchange_weak(old, n)) {}\n"
        "  if (auto* p = std::malloc(n ? n : 1)) return p;\n"
        "  throw std::bad_alloc();\n}\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        "void operator delete(void* p, size_t) noexcept { std::free(p); }\n"
        'extern "C" void reset_allocation() { largest.store(0); }\n'
        'extern "C" size_t largest_allocation() { return largest.load(); }\n'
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
