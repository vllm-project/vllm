# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real owners and schedulers shared by the peer L1 component suites."""

from contextlib import ExitStack
from dataclasses import dataclass, replace

import pytest
import torch
from transformers import DeepseekV3Config, OPTConfig

from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.peer_l1.utils import (
    bound_scheduler,
    make_member,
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
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerHandshake
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import ReaderChannel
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
def local_scheduler(peer_config):
    with bound_scheduler(peer_config, pin_cap=4) as (peer, manager):
        local = make_member(
            epoch=101, num_blocks=peer_config.kv_cache_config.num_blocks
        )
        peer.handshake(PeerHandshake([local], peer_config.credential))
        channel = ReaderChannel(
            local.endpoint, local.epoch, 9, peer_config.credential, lambda: None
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
