# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-CPU unit tests for the MoRIIO hybrid (attention + mamba/KDA) scheduler
and the KDA offset-template cache.

These exercise the highest-risk, otherwise-untested scheduler logic without a
GPU or the `mori` runtime: per-group block-id splitting, the READ/WRITE
`N-1` token accounting, P-side prompt truncation, and offset-template cache
wiring.
"""

import contextlib
import importlib
import mmap
import socket
import threading
from collections import defaultdict
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import msgspec
import pytest
import torch
import zmq

from vllm import SamplingParams
from vllm.config import CacheConfig, KVTransferConfig, ParallelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    KVLoadRange,
)
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    KVCacheBlockCopy,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from ..utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)

moriio_connector = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector"
)
moriio_layout = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout"
)
ssm_conv_transfer_utils = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils"
)
MambaConvSplitInfo = ssm_conv_transfer_utils.MambaConvSplitInfo
MoRIIOMode = moriio_connector.MoRIIOMode
moriio_engine = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine"
)
moriio_common = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common"
)
get_role = moriio_common.get_role
set_role = moriio_common.set_role


@pytest.fixture
def restore_moriio_role():
    """Undo the process-global role a full scheduler construction leaves behind."""
    role = get_role()
    yield
    set_role(role)


class _FakeScheduler(moriio_connector.MoRIIOConnectorScheduler):  # type: ignore[name-defined]
    """Constructs a scheduler without the heavy real `__init__`; only the
    attributes read by the method under test are set."""

    def __init__(self, **attrs):
        self.mode = MoRIIOMode.READ
        self.is_producer = False
        self.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={})
        self._mamba_group_ids: list[int] = []
        self._attn_group_ids: list[int] = [0]
        self._num_ssm_scratch_blocks = 0
        self._mamba_align_block_size = None
        self._failed_read_block_ids_to_zero: set[int] = set()
        self._mamba_block_size = 16
        self._is_hma_required = False
        self.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[None, None],
            select_transfer_block_ids=lambda block_ids: tuple(block_ids),
            hash_block_size=16,
        )
        self.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
        for k, v in attrs.items():
            setattr(self, k, v)


class _FakeConnector(moriio_connector.MoRIIOConnector):  # type: ignore[name-defined]
    def __init__(self, connector_scheduler):
        self.connector_scheduler = connector_scheduler


class _FakeWorker(moriio_connector.MoRIIOConnectorWorker):  # type: ignore[name-defined]
    def __init__(self, **attrs):
        for k, v in attrs.items():
            setattr(self, k, v)


def _make_blocks(all_groups):
    return KVCacheBlocks(
        tuple([KVCacheBlock(i) for i in group] for group in all_groups)
    )


def _slot_strided(num_slots, per_slot_shape, slot_stride, dtype=torch.bfloat16):
    inner = 1
    for d in per_slot_shape:
        inner *= d
    assert slot_stride >= inner
    backing = torch.zeros(num_slots * slot_stride, dtype=dtype)
    inner_strides: list[int] = []
    acc = 1
    for d in reversed(per_slot_shape):
        inner_strides.insert(0, acc)
        acc *= d
    return backing.as_strided(
        (num_slots, *per_slot_shape), (slot_stride, *inner_strides)
    )


def _gdn_split_info(conv_rows=3, key_dim=4, value_dim=8, dtype_size=2):
    conv_dim = 2 * key_dim + value_dim
    conv_state_bytes = conv_dim * conv_rows * dtype_size
    ssm_state_bytes = 64
    return MambaConvSplitInfo(
        conv_rows=conv_rows,
        local_proj_dims=(key_dim, key_dim, value_dim),
        conv_dtype_size=dtype_size,
        ssm_sizes=(conv_state_bytes, ssm_state_bytes),
    )


def _mamba_spec(num_states: int = 2):
    shapes = tuple((1, 1) for _ in range(num_states))
    return moriio_connector.MambaSpec(
        block_size=16,
        shapes=shapes,
        dtypes=(torch.float32,) * num_states,
    )


def _tail_spec(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )


def _attn_group(
    name: str = "attn",
    *,
    enable_kv_transfer: bool = True,
    specs: dict[str, KVCacheSpec] | None = None,
) -> KVCacheGroup:
    if specs is None:
        specs = {
            name: AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            )
        }
    config = FullAttentionManager.config()
    return KVCacheGroup.from_layers(
        {n: KVCacheLayerConfig(config, s) for n, s in specs.items()},
        enable_kv_transfer=enable_kv_transfer,
    )


def _mamba_group(
    spec=None,
    *,
    name: str = "mamba",
    num_speculative_blocks: int = 0,
    enable_kv_transfer: bool = True,
) -> KVCacheGroup:
    config = MambaManager.config(
        enable_prefix_caching=True, num_speculative_blocks=num_speculative_blocks
    )
    layer = KVCacheLayerConfig(config, spec or _mamba_spec())
    return KVCacheGroup.from_layers(
        {name: layer}, enable_kv_transfer=enable_kv_transfer
    )


def _spec_config(method: str):
    return SimpleNamespace(method=method, use_dspark=lambda: method == "dspark")


def _gate_vllm_config(
    *,
    read_mode: bool = True,
    speculative_config=None,
    block_size: int = 16,
    num_lookahead_tokens: int = 0,
    num_speculative_tokens: int = 0,
    dcp_size: int = 1,
):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "read_mode": read_mode,
                "host_ip": "127.0.0.1",
                "handshake_port": 6001,
                "notify_port": 6002,
            },
            kv_role="kv_consumer",
        ),
        speculative_config=speculative_config,
        cache_config=SimpleNamespace(block_size=block_size),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        num_lookahead_tokens=num_lookahead_tokens,
        num_speculative_tokens=num_speculative_tokens,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=dcp_size,
            decode_context_parallel_group_sizes={},
            data_parallel_rank=0,
            data_parallel_size_local=1,
            data_parallel_size=1,
        ),
    )


# --------------------------------------------------------------------------
# split_block_groups
# --------------------------------------------------------------------------
@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("prompt", [1, 8, 9, 11, 13, 16, 17])
@pytest.mark.parametrize("extra_retained_tokens", [0, 3])
@pytest.mark.parametrize("read_mode", [True, False])
@pytest.mark.parametrize("dcp_size,dcp_sharded", [(1, False), (2, False), (2, True)])
def test_hybrid_transfer_draft_window_ignores_allocated_lookahead(
    prompt, extra_retained_tokens, read_mode, dcp_size, dcp_sharded, monkeypatch
):
    """P and D must transfer the same logical SWA pages despite unequal tails."""
    # Capture the external socket, exercising the real WRITE notification path.
    notify_socket = Mock()
    monkeypatch.setattr(
        moriio_connector, "make_zmq_socket", Mock(return_value=notify_socket)
    )
    draft = KVCacheGroup.from_layers(
        {
            "draft": SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=8,
                    dtype=torch.float32,
                    dcp_sharded=dcp_sharded,
                ),
                sliding_window=8,
                extra_retained_tokens=extra_retained_tokens,
            )
        }
    )
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[_mamba_group(), draft, _attn_group()],
        hash_block_size=4,
    )
    computed = max(1, prompt - 1)
    draft_block_size = 4 * (dcp_size if dcp_sharded else 1)
    results = []
    remote_params = None
    for producer in (True, False):
        vconfig = VllmConfig(
            cache_config=CacheConfig(block_size=16),
            parallel_config=ParallelConfig(
                tensor_parallel_size=dcp_size,
                decode_context_parallel_size=dcp_size,
                # Skip the GPU-count check: scheduler side only.
                distributed_executor_backend="mp",
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MoRIIOConnector",
                kv_role="kv_producer" if producer else "kv_consumer",
                kv_connector_extra_config={
                    "read_mode": read_mode,
                    "host_ip": "127.0.0.1",
                    "handshake_port": 6001,
                    "notify_port": 6002,
                },
            ),
        )
        connector = moriio_connector.MoRIIOConnector(
            vconfig, KVConnectorRole.SCHEDULER, config
        )
        request = Request(
            "test",
            list(range(prompt)),
            SamplingParams(max_tokens=1),
            None,
        )
        if producer:
            request.kv_transfer_params = {
                "do_remote_decode": True,
                "transfer_id": "test",
            }
        else:
            assert remote_params is not None
            request.kv_transfer_params = dict(remote_params)
        connector.on_new_request(request)
        assert request.num_prompt_tokens == (computed if producer else prompt)
        # D's speculative allocation crosses additional block boundaries.
        allocated = computed if producer else prompt + 7
        draft_blocks = list(range(10, 10 + cdiv(allocated, draft_block_size)))
        try:
            block_ids = ([50], draft_blocks, [90, 91])
            if producer:
                request.status = RequestStatus.FINISHED_LENGTH_CAPPED
                delay_free, remote_params = connector.request_finished_all_groups(
                    request, block_ids
                )
                assert delay_free and remote_params is not None
                results.append(remote_params["remote_block_ids"])
            else:
                connector.update_state_after_alloc(
                    request,
                    KVCacheBlocks(
                        tuple([KVCacheBlock(i) for i in group] for group in block_ids)
                    ),
                    # READ imports N - 1 tokens; D computes the last one.
                    prompt - 1 if read_mode else computed,
                )
                assert connector.connector_scheduler is not None
                if read_mode:
                    results.append(
                        connector.connector_scheduler._reqs_need_recv["test"][1]
                    )
                else:
                    (payload,), _ = notify_socket.send.call_args
                    notification = msgpack.loads(payload)
                    assert notification["type"] == "remote_blocks"
                    assert notification["transfer_id"] == "test"
                    results.append(notification["block_notify_list"])
        finally:
            connector.shutdown()
    start = max(0, computed - (7 + extra_retained_tokens)) // draft_block_size
    end = cdiv(computed, draft_block_size)
    expected = [[*range(10 + start, 10 + end)], [90, 91], [50]]
    if not read_mode:
        assert results == [
            [[50], expected[0], [90]],
            [
                [50],
                expected[0],
                [90, 91] if prompt > 16 * dcp_size else [90],
            ],
        ]
    else:
        # D reads only the full-attention pages holding the N - 1 prompt tokens.
        attn_pages = cdiv(prompt - 1, 16 * dcp_size)
        # A 1-token prompt imports nothing: one empty list per group.
        local = [[], [], []]
        if prompt > 1:
            local = [expected[0], [90, 91][:attn_pages], [50]]
        assert results == [expected, local]
    assert config.transfer_group_ids == (0, 1, 2)


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize(
    "block_size,window,prompt",
    # The K3.1 DSpark drafter shape: N = 1024 * m + 2047 hits the null slot.
    [
        *((4, 8, n) for n in range(12, 48)),
        *((1024, 2048, n) for n in (3071, 3072, 5119)),
    ],
)
@pytest.mark.parametrize("read_mode", [True, False])
def test_dflash_window_prefix_hit_transfers_no_null_block(
    block_size, window, prompt, read_mode, monkeypatch
):
    """D's drafter prefix hit leaves the blocks below (N - reach) // block_size
    null, while both peers select the window from N - 1 tokens. When
    (N - reach) % block_size == 0 the first selected D block is null: P must
    not fill it, and the other pairs must stay aligned."""
    notify_socket = Mock()
    monkeypatch.setattr(
        moriio_connector, "make_zmq_socket", Mock(return_value=notify_socket)
    )
    draft_layer = DFlashSlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float32
        ),
        sliding_window=window,
        num_speculative_tokens=3,
    )
    draft = KVCacheGroup.from_layers({"draft": draft_layer})
    attn_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[_mamba_group(), draft, _attn_group(specs={"a": attn_spec})],
        hash_block_size=block_size,
    )
    # D's real drafter lookup with nothing cached in its group: the hit the
    # drafter allows when the other groups hit at least as far.
    num_blocks = cdiv(prompt, block_size)
    (hit_blocks,), hit = DFlashSlidingWindowManager.find_longest_cache_hit(
        block_hashes=[BlockHash(bytes([i])) for i in range(num_blocks)],
        max_length=prompt - 1,
        kv_cache_group_ids=[1],
        block_pool=BlockPool(
            num_gpu_blocks=8, enable_caching=True, hash_block_size=block_size
        ),
        block_size=block_size,
        manager_config=draft_layer.manager_config,
        alignment_tokens=block_size,
        num_request_tokens=prompt,
    )
    # D allocates real draft blocks past the hit, up to its lookahead.
    d_draft = hit_blocks + [
        KVCacheBlock(100 + i)
        for i in range(len(hit_blocks), cdiv(prompt + 7, block_size))
    ]
    reach = draft.sliding_window_reach
    window_start = (prompt - 1 - reach) // block_size
    # The bug's shape: D's first window block is a null slot.
    assert d_draft[window_start].is_null == ((prompt - reach) % block_size == 0)
    start = max(window_start, hit // block_size)
    d_attn = _hit_blocks(range(300, 300 + num_blocks), hit // block_size)
    p_window: list[int] = []
    remote_params: dict = {}
    for producer in (True, False):
        vconfig = VllmConfig(
            cache_config=CacheConfig(block_size=16),
            parallel_config=ParallelConfig(),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MoRIIOConnector",
                kv_role="kv_producer" if producer else "kv_consumer",
                kv_connector_extra_config={
                    "read_mode": read_mode,
                    "host_ip": "127.0.0.1",
                    "handshake_port": 6001,
                    "notify_port": 6002,
                },
            ),
        )
        vconfig.scheduler_config.disable_hybrid_kv_cache_manager = False
        connector = moriio_connector.MoRIIOConnector(
            vconfig, KVConnectorRole.SCHEDULER, config
        )
        sched = connector.connector_scheduler
        assert sched is not None
        request = Request(
            "test", list(range(prompt)), SamplingParams(max_tokens=1), None
        )
        try:
            if producer:
                request.kv_transfer_params = {
                    "do_remote_decode": True,
                    "transfer_id": "test",
                }
                connector.on_new_request(request)
                p_blocks = cdiv(prompt - 1, block_size)
                block_ids = (
                    [50],
                    [*range(200, 200 + p_blocks)],
                    [*range(400, 400 + p_blocks)],
                )
                p_window = sched._clamp_to_prompt_blocks(request, block_ids)[1]
                request.status = RequestStatus.FINISHED_LENGTH_CAPPED
                _, params = connector.request_finished_all_groups(request, block_ids)
                assert params is not None
                remote_params = params
            else:
                request.kv_transfer_params = dict(remote_params)
                connector.on_new_request(request)
                connector.update_state_after_alloc(
                    request,
                    KVCacheBlocks(([KVCacheBlock(50)], d_draft, d_attn)),
                    prompt - 1 - hit,
                )
        finally:
            connector.shutdown()
    if read_mode:
        # Attention groups first: the drafter is group 0.
        pairs = zip(
            sched._req_kv_params["test"]["remote_block_ids"][0],
            sched._reqs_need_recv["test"][1][0],
            strict=True,
        )
    else:
        (payload,), _ = notify_socket.send.call_args
        notification = msgpack.loads(payload)
        skip = notification.get("num_skip_blocks_per_group", [0, 0, 0])[1]
        d_window = notification["block_notify_list"][1]
        pairs = zip(p_window[skip:], d_window[skip:], strict=True)
    pairs = list(pairs)
    assert all(d != 0 for _, d in pairs), f"N={prompt} hit={hit}: {pairs}"
    assert all(p - 200 == d - 100 for p, d in pairs), pairs
    end = cdiv(prompt - 1, block_size)
    assert [d - 100 for _, d in pairs] == [*range(start, end)]


@pytest.mark.parametrize(
    ("mode", "has_mamba", "local_reaches", "refused"),
    [
        (MoRIIOMode.WRITE, False, [0, 7, 0], True),
        (MoRIIOMode.WRITE, True, [0, 7, 0], True),
        (MoRIIOMode.READ, True, [0, 7, 0], True),
        (MoRIIOMode.READ, True, [0, 10, 0], False),
        (MoRIIOMode.READ, False, [0, 7, 0], False),
    ],
)
def test_handshake_window_reach_mismatch(
    mode, has_mamba, local_reaches, refused, monkeypatch
):
    """Peers that cut sliding-window spans from N - reach must agree on reach."""
    peer = moriio_common.MoRIIOAgentMetadata(
        engine_id="peer",
        agent_metadata=b"",
        kv_caches_base_addr=[],
        num_blocks=1,
        block_len=1,
        attn_backend_name="x",
        sliding_window_reaches=[0, 10, 0],
    )

    @contextlib.contextmanager
    def handshake_socket(_socket_type, _path):
        frame = [b"", msgspec.msgpack.encode(peer)]
        yield SimpleNamespace(send=lambda _m: None, recv_multipart=lambda: frame)

    class _Validated(Exception):
        pass

    def register_remote_engine(_metadata):
        raise _Validated

    monkeypatch.setattr(moriio_connector, "zmq_ctx", handshake_socket)
    monkeypatch.setattr(moriio_connector, "validate_peer_dcp_layout", Mock())
    worker = _FakeWorker(
        mode=mode,
        _has_mamba=has_mamba,
        sliding_window_reaches=local_reaches,
        moriio_wrapper=SimpleNamespace(register_remote_engine=register_remote_engine),
        dcp_size=1,
        cp_kv_cache_interleave_size=1,
        is_producer=mode == MoRIIOMode.WRITE,
        block_size=16,
        world_size=1,
    )
    worker._non_mla_dcp_layer = lambda _meta: None
    worker._whole_block_dcp_layer = lambda _size, _meta: None
    expected = (
        pytest.raises(moriio_common.HandshakeRefusedError, match="reach")
        if refused
        else pytest.raises(_Validated)
    )
    with expected:
        worker._moriio_handshake("peer", 6001, 1, "peer", remote_tp_rank=0)


@pytest.mark.parametrize(
    ("pipeline_stage", "peer_attn", "peer_mamba", "refused"),
    [
        (True, True, True, False),
        (True, False, True, True),
        (True, True, False, True),
        (False, False, False, False),
    ],
)
def test_handshake_refuses_a_peer_without_strides(
    pipeline_stage, peer_attn, peer_mamba, refused, monkeypatch
):
    """A pipeline stage under a block-outermost layout addresses the peer by
    its advertised strides; a peer on an older vLLM is refused at the
    handshake, so the decode is told instead of waiting for KV."""
    peer = moriio_common.MoRIIOAgentMetadata(
        engine_id="peer",
        agent_metadata=b"",
        kv_caches_base_addr=[],
        num_blocks=1,
        block_len=1,
        attn_backend_name="x",
        attention_block_strides={"attn": 8192} if peer_attn else {},
        mamba_state_layouts={"kda": [512, 512, 64, 24]} if peer_mamba else {},
    )

    @contextlib.contextmanager
    def handshake_socket(_socket_type, _path):
        frame = [b"", msgspec.msgpack.encode(peer)]
        yield SimpleNamespace(send=lambda _m: None, recv_multipart=lambda: frame)

    class _Validated(Exception):
        pass

    def register_remote_engine(_metadata):
        raise _Validated

    monkeypatch.setattr(moriio_connector, "zmq_ctx", handshake_socket)
    monkeypatch.setattr(moriio_connector, "validate_peer_dcp_layout", Mock())
    worker = _FakeWorker(
        mode=MoRIIOMode.WRITE,
        _has_mamba=True,
        sliding_window_reaches=[],
        moriio_wrapper=SimpleNamespace(register_remote_engine=register_remote_engine),
        dcp_size=1,
        cp_kv_cache_interleave_size=1,
        is_producer=True,
        block_size=16,
        world_size=1,
        _block_stride_differs_from_peer=pipeline_stage,
        attention_block_strides={"attn": 4096, "draft": 4096},
        mamba_state_layouts={"kda": None},
        # The peer reports only the layers it holds; "draft" is not written.
        _transfer_layer_names={"attn", "kda"},
    )
    worker._non_mla_dcp_layer = lambda _meta: None
    worker._whole_block_dcp_layer = lambda _size, _meta: None
    expected = (
        pytest.raises(moriio_common.HandshakeRefusedError, match="older vLLM")
        if refused
        else pytest.raises(_Validated)
    )
    with expected:
        worker._moriio_handshake("peer", 6001, 1, "peer", remote_tp_rank=0)


def test_split_block_groups_separates_attention_and_mamba():
    sched = _FakeScheduler(_has_mamba=True, _attn_group_ids=[0], _mamba_group_ids=[1])
    block_ids = ([1, 2], [99])
    attn, mamba = sched.split_block_groups(block_ids)
    assert attn == [[1, 2]]
    assert mamba == [[99]]


def test_split_block_groups_ignores_transfer_disabled_group():
    mamba_spec = moriio_connector.MambaSpec(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    config = SimpleNamespace(
        kv_cache_groups=[
            _attn_group("attn0"),
            _attn_group("attn1", enable_kv_transfer=False),
            _mamba_group(mamba_spec),
        ],
    )
    config.transfer_groups = tuple(
        group for group in config.kv_cache_groups if group.enable_kv_transfer
    )
    config.select_transfer_block_ids = lambda block_ids: tuple(
        block_ids[group_id]
        for group_id, group in enumerate(config.kv_cache_groups)
        if group.enable_kv_transfer
    )
    attn_groups, mamba_groups = moriio_connector._split_kv_cache_group_kinds(config)
    assert attn_groups == [0]
    assert mamba_groups == [1]

    sched = _FakeScheduler(
        _has_mamba=True,
        _attn_group_ids=attn_groups,
        _mamba_group_ids=mamba_groups,
        kv_cache_config=config,
    )
    assert sched.split_block_groups(([1, 2], [70, 71], [99])) == (
        [[1, 2]],
        [[99]],
    )


def test_exchange_blocks_ignore_transfer_disabled_group():
    config = SimpleNamespace(
        kv_cache_groups=[None, None, None],
        select_transfer_block_ids=lambda block_ids: (block_ids[0], block_ids[2]),
    )
    sched = _FakeScheduler(
        kv_cache_config=config,
        _is_hma_required=True,
        blocks_per_sw=[0, 2],
    )

    assert sched.get_exchange_clipped_blocks(([1, 2], [70, 71], [90, 91, 92])) == [
        [1, 2],
        [91, 92],
    ]


def test_exchange_clipped_blocks_match_select_for_single_full_attention():
    # With blocks_per_sw == 0 the wire payload must match the pre-multigroup one.
    def select(block_ids):
        # Group 1 is not transfer-enabled.
        return (block_ids[0], block_ids[2])

    config = SimpleNamespace(
        kv_cache_groups=[None, None, None],
        select_transfer_block_ids=select,
    )
    raw = ([1, 2, 3], [70, 71], [90, 91, 92])

    hma = _FakeScheduler(
        kv_cache_config=config, _is_hma_required=True, blocks_per_sw=[0, 0]
    )
    plain = _FakeScheduler(kv_cache_config=config, _is_hma_required=False)

    clipped = hma.get_exchange_clipped_blocks(raw)

    assert clipped == [list(group) for group in select(raw)]
    assert clipped == plain.get_exchange_clipped_blocks(raw)


def test_scheduler_rejects_hybrid_without_attention_group():
    config = SimpleNamespace(
        kv_cache_groups=[
            _mamba_group(),
        ],
    )
    config.transfer_groups = tuple(config.kv_cache_groups)

    with pytest.raises(moriio_common.MoRIIOError, match="attention group"):
        moriio_connector.MoRIIOConnectorScheduler(_gate_vllm_config(), "engine", config)


def _glm5_next_mtp_kv_cache_config(
    enable_prefix_caching: bool = True,
) -> KVCacheConfig:
    """GLM-5.3-Flash-shaped groups from the real grouping, with an MTP layer."""
    kpool, num_spec = 4, 1
    mamba = MambaManager.layer_config(
        _mamba_spec(),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_spec,
    )
    layers: dict[str, KVCacheLayerConfig] = {}
    for i in range(7):
        if i % 3 != 2 and i != 6:
            layers[f"layers.{i}.linear_attn"] = mamba
            continue
        layers[f"layers.{i}.attn"] = FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=1024, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
            )
        )
        layers[f"layers.{i}.indexer"] = FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=1024,
                num_kv_heads=1,
                head_size=132,
                dtype=torch.uint8,
                tokens_per_state=kpool,
            )
        )
        layers[f"layers.{i}.tail"] = CircularBufferManager.layer_config(
            _tail_spec(block_size=2 * kpool)
        )
    return _group_kv_cache_layers(layers)


def _mixed_precision_mla_kv_cache_config(block_size: int) -> KVCacheConfig:
    layers: dict[str, KVCacheLayerConfig] = {}
    for i in range(2):
        layers[f"layers.{i}.attn"] = FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            )
        )
        layers[f"layers.{i}.indexer"] = FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=132,
                dtype=torch.uint8,
            )
        )
    return _group_kv_cache_layers(layers)


def _group_kv_cache_layers(layers: dict[str, KVCacheLayerConfig]) -> KVCacheConfig:
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=None,
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC
        ),
    )
    groups = get_kv_cache_groups(vllm_config, layers)
    return KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


def _glm5_next_mtp_scheduler(
    kv_role: str = "kv_consumer", enable_prefix_caching: bool = True
):
    vllm_config = _gate_vllm_config(
        speculative_config=_spec_config("mtp"),
        block_size=1024,
        num_lookahead_tokens=1,
        num_speculative_tokens=1,
    )
    vllm_config.kv_transfer_config.kv_role = kv_role
    config = _glm5_next_mtp_kv_cache_config(enable_prefix_caching)
    return moriio_connector.MoRIIOConnectorScheduler(vllm_config, "engine", config)


@pytest.mark.usefixtures("restore_moriio_role")
def test_scheduler_accepts_glm5_next_groups_with_mtp():
    """Several attention groups (MLA + indexer, kpool tail) plus KDA, with MTP."""
    scheduler = _glm5_next_mtp_scheduler()
    groups = scheduler.kv_cache_config.transfer_groups

    # The MTP layer shares the target's MLA and tail groups.
    assert {"layers.6.attn", "layers.6.indexer"} <= set(groups[1].layer_names)
    assert "layers.6.tail" in groups[2].layer_names
    assert scheduler._attn_group_ids == [1, 2]
    assert scheduler._mamba_group_ids == [0]
    assert scheduler._attn_read_block_sizes == [1024, None]
    assert scheduler.blocks_per_sw == [0, 0, 0]
    assert scheduler._num_ssm_scratch_blocks == 1
    # 1 recomputed token + 1 padded spec row + 1 drafter lookahead slot.
    assert scheduler._max_decode_tail_blocks == 1


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("external_tokens,cached_pages", [(0, 2), (476, 1), (1500, 0)])
def test_glm5_next_mtp_read_pairs_every_group(external_tokens, cached_pages):
    """P payload -> D alignment -> zeroing filter across all transfer groups."""
    producer = _glm5_next_mtp_scheduler("kv_producer")
    p_request = SimpleNamespace(
        request_id="req",
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tx"},
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
    )
    # KDA group: [running state, MTP scratch slot].
    p_blocks = ([90, 91], [10, 11], [50])
    delay_free, p_params = _FakeConnector(producer).request_finished_all_groups(
        p_request, p_blocks
    )
    assert delay_free is True
    assert p_params["remote_block_ids"] == [[10, 11], [50], [90]]

    consumer = _glm5_next_mtp_scheduler()
    d_request = _make_read_request(p_params["remote_block_ids"], 1501)
    # The decode's MLA group holds one extra local block for the spec tail.
    d_blocks = _make_blocks(([200, 201], [100, 101, 102], [300]))
    consumer.update_state_after_alloc(
        d_request, d_blocks, num_external_tokens=external_tokens
    )

    local = consumer._reqs_need_recv["req"][1]
    if external_tokens:
        # Locally cached MLA pages are skipped; the tail ring is always read.
        assert local == [[100, 101][cached_pages:], [300], [200]]
        assert consumer._req_kv_params["req"]["remote_block_ids"] == [
            [10, 11][cached_pages:],
            [50],
            [90],
        ]
    else:
        assert local == [[], [], []]

    output = SchedulerOutput.make_empty()
    output.new_block_ids_to_zero = [100, 101, 102, 300]
    consumer.build_connector_meta(output)
    expected_zero = (
        [100, 101][:cached_pages] + [102] if external_tokens else [100, 101, 102, 300]
    )
    assert output.new_block_ids_to_zero == expected_zero


def test_read_blocks_routes_each_hybrid_layer_to_its_group():
    offsets: dict[str, tuple[list[int], list[int]]] = {}
    worker = _FakeWorker(
        mode=MoRIIOMode.READ,
        world_size=1,
        _has_mamba=True,
        _num_attn_transfer_groups=2,
        _num_mamba_transfer_groups=1,
        _hybrid_payload_index_by_layer={"mla.0": 0, "tail.0": 1, "kda.0": 2},
        layer_name_to_local_kv_cache_metadata={"mla.0": 0, "tail.0": 0, "kda.0": 0},
        moriio_wrapper=SimpleNamespace(lock=threading.Lock(), shutdown=lambda: None),
        moriio_config=SimpleNamespace(transfer_timeout=1.0),
        _recving_transfers=defaultdict(dict),
        _recving_transfers_start={},
        _recving_local_blocks={},
        _reads_issued_this_step=[],
        _mamba_reads_this_step=[],
        _recving_transfers_callback_addr={},
    )
    worker._remote_tp_rank = lambda remote_tp_size: 0
    worker.get_engine_name_with_dp = lambda engine_id, dp_rank: engine_id
    worker._get_built_session = lambda engine_id: ([None, None], None)
    worker._region_session_indices = lambda layer_name: [0, 1]
    worker._is_mamba_layer = lambda layer_name: layer_name.startswith("kda")

    def _offsets(layer_name, local, remote, meta, *args):
        offsets[layer_name] = (local, remote)
        return [], [], []

    def _mamba_reads(layer_name, sessions, regions, local, remote, *args):
        offsets[layer_name] = (local, remote)
        return []

    worker._compute_read_attention_offsets = _offsets
    worker._post_read_with_backoff = lambda *args: None
    worker._post_mamba_reads = _mamba_reads

    worker._read_blocks(
        [[100, 101], [300], [200]],
        [[10, 11], [50], [90]],
        dst_engine_id="prefill",
        request_id="req",
        transfer_id="tx",
        remote_host="127.0.0.1",
        remote_notify_port=6001,
        remote_tp_size=1,
    )

    assert offsets == {
        "mla.0": ([100, 101], [10, 11]),
        "tail.0": ([300], [50]),
        "kda.0": ([200], [90]),
    }
    assert worker._recving_local_blocks["req"] == [100, 101, 300]


def test_read_blocks_without_destination_only_releases_the_producer():
    worker = _FakeWorker(
        mode=MoRIIOMode.READ,
        world_size=2,
        tp_rank=1,
        _has_mamba=True,
        moriio_wrapper=Mock(),
    )

    worker._read_blocks(
        [[], []],
        [[10], [90]],
        dst_engine_id="prefill",
        request_id="req",
        transfer_id="tx",
        remote_host="127.0.0.1",
        remote_notify_port=6001,
        remote_tp_size=2,
    )

    worker.moriio_wrapper.send_notify.assert_called_once_with(
        "tx",
        "127.0.0.1",
        "6002",
        message_type="release",
        message_fields={"consumer_tp_size": 2},
    )


def test_split_block_groups_preserves_multiple_mamba_groups():
    sched = _FakeScheduler(
        _has_mamba=True,
        _attn_group_ids=[0],
        _mamba_group_ids=[1, 2],
    )

    assert sched.split_block_groups(([1, 2], [40], [70])) == (
        [[1, 2]],
        [[40], [70]],
    )


def test_scheduler_rejects_incompatible_mamba_groups():
    incompatible = _mamba_spec()
    object.__setattr__(incompatible, "page_size_padded", 4096)
    config = SimpleNamespace(
        kv_cache_groups=[
            _attn_group(),
            _mamba_group(name="mamba0"),
            _mamba_group(incompatible, name="mamba1"),
        ]
    )
    config.transfer_groups = tuple(config.kv_cache_groups)

    with pytest.raises(moriio_common.MoRIIOError, match="same cache spec"):
        moriio_connector.MoRIIOConnectorScheduler(_gate_vllm_config(), "engine", config)


def test_scheduler_rejects_mamba_group_without_two_states():
    config = SimpleNamespace(
        kv_cache_groups=[
            _attn_group(),
            _mamba_group(_mamba_spec(1)),
        ],
    )
    config.transfer_groups = tuple(config.kv_cache_groups)

    with pytest.raises(moriio_common.MoRIIOError, match="exactly two Mamba states"):
        moriio_connector.MoRIIOConnectorScheduler(_gate_vllm_config(), "engine", config)


def test_scheduler_rejects_non_dspark_speculative_hybrid_write():
    config = SimpleNamespace(
        kv_cache_groups=[
            _attn_group(),
            _mamba_group(),
        ],
    )
    config.transfer_groups = tuple(config.kv_cache_groups)

    with pytest.raises(moriio_common.MoRIIOError, match="speculative decoding"):
        moriio_connector.MoRIIOConnectorScheduler(
            _gate_vllm_config(
                read_mode=False, speculative_config=_spec_config("ngram")
            ),
            "engine",
            config,
        )


def _dspark_multi_layer_attention_config(*, dcp_sharded: bool = True):
    """Mamba first, so a multi-layer full-attention group at index 1 has to be
    found; otherwise `_full_attn_group_idx` stays at its initial 0, which is
    the Mamba group.
    """
    full = AttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        dcp_sharded=dcp_sharded,
    )
    config = SimpleNamespace(
        kv_cache_groups=[
            _mamba_group(num_speculative_blocks=2),
            _attn_group(specs={"target": full, "draft": full}),
        ],
    )
    config.transfer_groups = tuple(config.kv_cache_groups)
    return config


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("read_mode", [True, False])
@pytest.mark.parametrize(
    "dcp_size,dcp_sharded,expected_tail", [(1, True, 4), (4, True, 1), (4, False, 4)]
)
def test_scheduler_accepts_dspark_with_multi_layer_full_attention(
    dcp_size, dcp_sharded, expected_tail, read_mode
):
    config = _dspark_multi_layer_attention_config(dcp_sharded=dcp_sharded)
    vllm_config = _gate_vllm_config(
        read_mode=read_mode,
        speculative_config=_spec_config("dspark"),
        block_size=4,
        num_lookahead_tokens=7,
        num_speculative_tokens=7,
        dcp_size=dcp_size,
    )
    scheduler = moriio_connector.MoRIIOConnectorScheduler(vllm_config, "engine", config)

    assert scheduler._full_attn_group_idx == 1
    assert scheduler._num_ssm_scratch_blocks == 2
    assert scheduler._max_decode_tail_blocks == expected_tail

    # A first decode step reserves padded target rows AND drafter lookahead.
    manager = FullAttentionManager(
        config.transfer_groups[1],
        block_pool=BlockPool(32, enable_caching=False, hash_block_size=4),
        enable_caching=False,
        kv_cache_group_id=1,
        scheduler_block_size=16,
        dcp_world_size=dcp_size,
    )
    imported_tokens = manager.block_size
    assert scheduler._attn_read_block_sizes == [manager.block_size]
    request = _make_read_request([[10, 11], [90]], 2 * manager.block_size + 1)
    assert scheduler._select_read_attention(
        request, manager.block_size, [100, 101, 102], [10, 11], manager.block_size
    ) == ([101], [11])
    target_tokens = 1 + vllm_config.num_speculative_tokens
    manager.allocate_new_blocks(
        "decode",
        num_tokens=imported_tokens + target_tokens + vllm_config.num_lookahead_tokens,
        num_tokens_main_model=imported_tokens + target_tokens,
    )
    local = [b.block_id for b in manager.req_to_blocks["decode"]]
    remote = [100]
    assert scheduler._align_read_blocks(
        local, remote, scheduler._max_decode_tail_blocks
    ) == (local[:1], remote)
    with pytest.raises(ValueError, match="tail"):
        scheduler._align_read_blocks(
            local + [99], remote, scheduler._max_decode_tail_blocks
        )


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("draft_block_size,expected", [(4, [4, 4]), (8, [None, None])])
def test_read_selects_pages_only_with_one_attention_lookup(draft_block_size, expected):
    # A drafter group looked up separately (e.g. EAGLE) can hit a page shorter.
    def full(name, block_size):
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        return _attn_group(specs={name: spec})

    config = SimpleNamespace(
        kv_cache_groups=[
            _mamba_group(),
            full("target", 4),
            full("draft", draft_block_size),
        ]
    )
    config.transfer_groups = tuple(config.kv_cache_groups)
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(block_size=4), "engine", config
    )
    assert scheduler._attn_read_block_sizes == expected


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_write_clamps_attention_and_excludes_scratch_slots():
    config = _dspark_multi_layer_attention_config()
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)
    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(read_mode=False, dcp_size=2), "engine", config
    )
    assert sched._clamp_to_prompt_blocks(
        SimpleNamespace(num_prompt_tokens=9), [[10, 11, 12, 13], [1, 2, 3, 4]]
    ) == [[11], [1, 2]]


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_write_resolves_current_state_instead_of_cached_block_ids():
    config = _dspark_multi_layer_attention_config()
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)
    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(read_mode=False, dcp_size=2), "engine", config
    )
    state = KVConnectorBlockState(
        req_ids={"req"},
        resolve_block_ids=lambda _: ([0, 51, 52, 53], [31, 32, 33]),
        boundary_state_offloads={},
    )
    assert sched._get_write_blocks(
        SimpleNamespace(request_id="req", num_prompt_tokens=9),
        [[10, 11, 12], [1]],
        SimpleNamespace(kv_connector_block_state=state),
    ) == [[51], [31, 32]]


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("external_tokens", [0, 9])
def test_hybrid_write_notifies_grouped_slots_or_releases_a_complete_local_hit(
    external_tokens,
):
    config = _dspark_multi_layer_attention_config()
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)
    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(read_mode=False), "engine", config
    )
    sched.send_notify_block = Mock()
    sched._send_transfer_release = Mock()
    req = _mk_request(
        list(range(10)),
        params={
            "do_remote_prefill": True,
            "transfer_id": "tx",
            "remote_host": "127.0.0.2",
            "remote_notify_port": 7000,
        },
    )
    req.request_id = "req"
    sched.update_state_after_alloc(
        req, _make_blocks(([10, 11, 12], [1, 2, 3])), external_tokens
    )
    if external_tokens:
        sched.send_notify_block.assert_called_once_with(
            req_id="req",
            transfer_id="tx",
            block_notify_list=[[10], [1, 2, 3]],
            host="127.0.0.2",
            port=7000,
            num_skip_blocks=0,
        )
        sched._send_transfer_release.assert_not_called()
    else:
        sched.send_notify_block.assert_not_called()
        sched._send_transfer_release.assert_called_once_with("tx", "127.0.0.2", 7000)
    assert not req.kv_transfer_params["do_remote_prefill"]


@pytest.mark.parametrize(
    "num_cached,load,notified,num_skip_blocks",
    [
        (0, 40, [10, 11, 12], 0),
        (1, 24, [10, 11, 12], 1),
        # A load trimmed by whole blocks still skips only the cached blocks.
        (1, 8, [10, 11, 12], 1),
        # Range loads: another connector loads block 1, or the range ends early.
        (1, KVLoadRange(32, 40), [10, 11, 12], 2),
        (0, KVLoadRange(16, 20), [10, 11], 1),
    ],
)
@pytest.mark.usefixtures("restore_moriio_role")
def test_plain_write_notify_skips_blocks_of_the_local_prefix_hit(
    num_cached, load, notified, num_skip_blocks
):
    connector = _range_connector([_attn_group()])
    sched = connector.connector_scheduler
    sched.send_notify_block = Mock()
    req = _mk_request(
        list(range(40)),
        params={
            "do_remote_prefill": True,
            "transfer_id": "tx",
            "remote_host": "127.0.0.2",
            "remote_notify_port": 7000,
        },
    )
    req.request_id = "req"
    table = [KVCacheBlock(block_id) for block_id in (10, 11, 12)]
    for block in table[:num_cached]:
        block.set_block_hash(BlockHashWithGroupId(b"cached"))

    blocks = KVCacheBlocks((table,))
    if isinstance(load, KVLoadRange):
        assert connector.supports_load_range
        connector.update_state_after_alloc_for_range(req, blocks, load)
    else:
        sched.update_state_after_alloc(req, blocks, load)

    sched.send_notify_block.assert_called_once_with(
        req_id="req",
        transfer_id="tx",
        block_notify_list=notified,
        host="127.0.0.2",
        port=7000,
        num_skip_blocks=num_skip_blocks,
    )


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_write_keeps_separate_draft_groups_and_their_block_spans():
    config = _dspark_multi_layer_attention_config()
    # A disabled cache is absent from the wire. Target and draft may have
    # different token spans, and neither can borrow the other's block IDs.
    draft = _attn_group(
        "draft_only",
        specs={
            "draft_only": AttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=2,
                dtype=torch.float32,
                dcp_sharded=False,
            )
        },
    )
    disabled = _attn_group("disabled", enable_kv_transfer=False)
    config.kv_cache_groups.insert(1, disabled)
    config.kv_cache_groups.append(draft)
    config.transfer_groups = tuple(
        g for g in config.kv_cache_groups if g.enable_kv_transfer
    )
    config.select_transfer_block_ids = lambda blocks: (blocks[0], blocks[2], blocks[3])
    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(
            read_mode=False, dcp_size=2, speculative_config=_spec_config("dspark")
        ),
        "engine",
        config,
    )
    req = _mk_request(
        list(range(9)),
        params={
            "do_remote_decode": True,
            "transfer_id": "tx",
        },
    )
    req.request_id = "req"
    req.status = moriio_connector.RequestStatus.FINISHED_LENGTH_CAPPED
    blocks = ([10, 11, 12, 13], [99], [20, 21, 22], [30, 31, 32, 33])
    expected = [[11], [20, 21], [30, 31, 32]]
    assert sched._clamp_to_prompt_blocks(req, blocks) == expected
    # Exercise the connector entry point too: completion must not flatten
    # a multi-group WRITE payload through READ's single-attention helper.
    delay_free, params = _FakeConnector(sched).request_finished_all_groups(req, blocks)
    assert delay_free
    assert params["remote_block_ids"] == expected


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize(
    "blocks,delay_free",
    [(([0, 51, 52, 53], [31, 32, 33]), True), (([], []), False)],
)
def test_hybrid_write_request_finished_defers_free_only_with_blocks_to_send(
    blocks, delay_free
):
    config = _dspark_multi_layer_attention_config()
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)
    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(read_mode=False, dcp_size=2), "engine", config
    )
    sched.is_producer = True
    req = _mk_request(
        list(range(9)), params={"do_remote_decode": True, "transfer_id": "tx"}
    )
    req.request_id = "req"
    req.status = moriio_connector.RequestStatus.FINISHED_LENGTH_CAPPED

    assert sched.request_finished(req, blocks)[0] is delay_free
    # The WRITE ACK, not the READ watchdog, releases the deferred blocks.
    if delay_free:
        assert sched._deferred_send_deadlines["req"][1] == "tx"
    else:
        assert "req" not in sched._deferred_send_deadlines


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_write_build_meta_saves_current_state_on_the_final_chunk():
    """Chunked prefill must not ship block ids cached at admission: align-mode
    state slots move between chunks without appending a block."""
    config = _dspark_multi_layer_attention_config()
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)
    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(read_mode=False, dcp_size=2), "engine", config
    )
    sched.is_producer = True
    set_role(moriio_common.ROLE.PRODUCER)
    params = {
        "do_remote_decode": True,
        "transfer_id": "tx",
        "remote_engine_id": "decode",
        "remote_block_ids": [],
        "remote_host": "127.0.0.1",
        "remote_handshake_port": 6000,
        "remote_notify_port": 6001,
    }
    req = _mk_request(list(range(9)), params=params)
    req.request_id = "req"
    req.num_computed_tokens = 0
    sched._reqs_need_save["req"] = (req, [[10, 11, 12], [1]])
    sched._req_kv_params["req"] = dict(params)

    def _output(cached_req_ids, new_block_ids, num_scheduled):
        return SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=cached_req_ids, new_block_ids=new_block_ids
            ),
            num_scheduled_tokens={"req": num_scheduled},
            new_block_ids_to_zero=None,
            kv_connector_block_state=KVConnectorBlockState(
                req_ids={"req"},
                resolve_block_ids=lambda _: ([0, 51, 52, 53], [31, 32, 33]),
                boundary_state_offloads={},
            ),
        )

    # First chunk: not final, so nothing is saved yet.
    meta = sched.build_connector_meta(_output([], [], 4))
    assert not meta.reqs_to_save
    assert "req" in sched._reqs_need_pending_save

    # Final chunk: stale cached ids plus new ids are ignored in favour of
    # the scheduler's current table, clamped to the prompt.
    req.num_computed_tokens = 4
    meta = sched.build_connector_meta(_output(["req"], [([77], [78])], 5))
    assert meta.reqs_to_save["req"].local_block_ids == [[51], [31, 32]]
    assert "req" not in sched._reqs_need_pending_save


@pytest.mark.parametrize(
    "mode,deadlines,expected",
    [
        (MoRIIOMode.WRITE, {"req": (0.0, "tx")}, True),
        (MoRIIOMode.WRITE, {}, False),
        (MoRIIOMode.READ, {"req": (0.0, "tx")}, False),
    ],
)
def test_has_pending_push_work_tracks_write_deferred_frees(mode, deadlines, expected):
    connector = _FakeConnector(_FakeScheduler(_deferred_send_deadlines=deadlines))
    connector.mode = mode
    assert connector.has_pending_push_work() is expected


def test_has_pending_push_work_is_false_on_worker_role():
    connector = _FakeConnector(None)
    connector.mode = MoRIIOMode.WRITE
    assert connector.has_pending_push_work() is False


def test_loaded_kv_cache_groups_are_every_transfer_group():
    # The connector restores the request's own blocks, not a hash-addressed
    # prefix, so a transfer-enabled Mamba group counts as loaded too.
    connector = _FakeConnector(None)
    connector._kv_cache_config = SimpleNamespace(
        transfer_group_ids=(0, 2), prefix_cacheable_group_ids=(0,)
    )
    assert connector.get_loaded_kv_cache_group_ids(SimpleNamespace()) == (0, 2)


@pytest.mark.usefixtures("restore_moriio_role")
def test_scheduler_rejects_circular_buffer_without_mamba():
    tail = KVCacheGroup.from_layers(
        {"tail": CircularBufferManager.layer_config(_tail_spec(block_size=8))}
    )
    config = SimpleNamespace(
        kv_cache_groups=[
            _attn_group(),
            tail,
        ],
    )
    config.transfer_groups = tuple(config.kv_cache_groups)

    with pytest.raises(NotImplementedError, match="CircularBufferManager"):
        moriio_connector.MoRIIOConnectorScheduler(_gate_vllm_config(), "engine", config)


@pytest.mark.usefixtures("restore_moriio_role")
def test_scheduler_rejects_circular_buffer_in_hybrid_write():
    tail = KVCacheGroup.from_layers(
        {"tail": CircularBufferManager.layer_config(_tail_spec(block_size=8))}
    )
    config = SimpleNamespace(
        kv_cache_groups=[
            _attn_group(),
            tail,
            _mamba_group(),
        ],
    )
    config.transfer_groups = tuple(config.kv_cache_groups)

    with pytest.raises(NotImplementedError, match="CircularBufferManager"):
        moriio_connector.MoRIIOConnectorScheduler(
            _gate_vllm_config(read_mode=False), "engine", config
        )


@pytest.mark.usefixtures("restore_moriio_role")
def test_write_keeps_circular_buffer_block_without_mamba():
    # DeepSeek-V4.1 shape: attention plus a ring group (its KV compressor).
    tail = KVCacheGroup.from_layers(
        {"tail": CircularBufferManager.layer_config(_tail_spec(block_size=8))}
    )
    config = SimpleNamespace(kv_cache_groups=[_attn_group(), tail])
    config.transfer_groups = tuple(config.kv_cache_groups)
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)

    sched = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(read_mode=False), "engine", config
    )

    # Both the decode's notify and the prefill's save list come from this
    # clamp: 20 prompt tokens keep two 16-token attention blocks and drop the
    # lookahead block, while the ring keeps its single block.
    assert sched._clamp_to_prompt_blocks(
        SimpleNamespace(num_prompt_tokens=20), [[10, 11, 12], [42]]
    ) == [[10, 11], [42]]


def test_split_block_groups_rejects_non_hybrid_use():
    sched = _FakeScheduler(_has_mamba=False)

    with pytest.raises(moriio_common.MoRIIOError, match="non-hybrid"):
        sched.split_block_groups(([5, 6, 7],))


def test_split_block_groups_accepts_empty_abort_payload():
    sched = _FakeScheduler(_has_mamba=True)

    assert sched.split_block_groups(()) == ([], [])


def test_split_block_groups_keeps_only_running_state():
    sched = _FakeScheduler(
        _has_mamba=True,
        _attn_group_ids=[0],
        _mamba_group_ids=[1],
    )
    assert sched.split_block_groups(([1], [40, 41])) == ([[1]], [[41]])


@pytest.mark.parametrize(
    "blocks,expected",
    [
        # The running state is picked only after the scratch slots are gone.
        ([40, 41, 42, 43], [41]),
        # Never empty: a list shorter than the scratch count keeps one state.
        ([40], [40]),
        ([], []),
    ],
)
def test_split_block_groups_strips_dspark_scratch_slots(blocks, expected):
    sched = _FakeScheduler(
        _has_mamba=True,
        _attn_group_ids=[0],
        _mamba_group_ids=[1],
        _num_ssm_scratch_blocks=2,
    )

    assert sched.split_block_groups(([1], blocks)) == ([[1]], [expected])


# --------------------------------------------------------------------------
# request_finished_all_groups
# --------------------------------------------------------------------------
def test_request_finished_all_groups_carries_attn_and_mamba_in_one_field():
    seen = {}

    def _fake_request_finished(request, attn_block_groups, mamba_block_groups):
        seen["attn"] = [list(group) for group in attn_block_groups]
        seen["mamba"] = [list(group) for group in mamba_block_groups]
        return True, {
            "do_remote_prefill": True,
            "remote_block_ids": [*attn_block_groups, *mamba_block_groups],
        }

    sched = _FakeScheduler(_has_mamba=True, _attn_group_ids=[0], _mamba_group_ids=[1])
    sched.request_finished = _fake_request_finished
    conn = _FakeConnector(sched)

    request = SimpleNamespace(request_id="r0")
    block_ids = ([10, 11], [42])
    delay_free, params = conn.request_finished_all_groups(request, block_ids)

    assert delay_free is True
    # Attention ids drive request_finished; the mamba slot rides the SAME
    # remote_block_ids channel as [attn, *mamba_groups], so the proxy/router
    # needs no KDA-specific field.
    assert seen["attn"] == [[10, 11]]
    assert seen["mamba"] == [[42]]
    assert params["remote_block_ids"] == [[10, 11], [42]]
    assert "remote_mamba_block_ids" not in params


def test_request_finished_all_groups_pure_attention_stays_grouped():
    def _fake_request_finished(request, block_ids):
        return True, {"remote_block_ids": block_ids}

    sched = _FakeScheduler(_has_mamba=False, _mamba_group_ids=[])
    sched.request_finished = _fake_request_finished
    conn = _FakeConnector(sched)

    delay_free, params = conn.request_finished_all_groups(
        SimpleNamespace(request_id="r1"), ([7, 8],)
    )
    # Main's HMA contract keeps pure-attention block ids grouped.
    assert params["remote_block_ids"] == ([7, 8],)
    assert "remote_mamba_block_ids" not in params


def test_connector_supports_divergent_local_hybrid_hits():
    connector = _FakeConnector(None)
    connector._transfers_mamba_state = True
    connector.mode = MoRIIOMode.READ
    assert connector.supports_divergent_local_hybrid_hits is True
    connector.mode = MoRIIOMode.WRITE
    assert connector.supports_divergent_local_hybrid_hits is False

    connector.mode = MoRIIOMode.READ
    connector._transfers_mamba_state = False
    assert connector.supports_divergent_local_hybrid_hits is False


def _make_read_scheduler():
    return _FakeScheduler(
        is_producer=False,
        mode=MoRIIOMode.READ,
        _has_mamba=True,
        _attn_group_ids=[0],
        _mamba_group_ids=[1],
        request_id_to_transfer_id={},
        transfer_id_to_request_id={},
        _reqs_need_recv={},
        _reqs_need_save={},
        _reqs_need_send={},
        _reqs_need_abort={},
        _req_kv_params={},
        _write_recvs_in_flight={},
        _max_decode_tail_blocks=1,
        _attn_read_block_sizes=[128],
    )


def _make_read_request(remote_block_ids, num_prompt_tokens=None):
    return SimpleNamespace(
        request_id="req",
        num_prompt_tokens=(
            len(remote_block_ids[0]) * 128 + 1
            if num_prompt_tokens is None
            else num_prompt_tokens
        ),
        kv_transfer_params={
            "do_remote_prefill": True,
            "transfer_id": "tx",
            "remote_engine_id": "prefill",
            "remote_block_ids": remote_block_ids,
            "remote_host": "127.0.0.1",
            "remote_handshake_port": 6000,
            "remote_notify_port": 6001,
        },
    )


@pytest.mark.parametrize("peer_known", [True, False])
def test_read_release_without_prefill_address_is_skipped(peer_known):
    """After a failed KV load the frontend finishes a cleanup copy of the
    request under an id that embeds no prefill address. Its release cannot be
    routed, so it is skipped instead of failing the next connector metadata."""
    sched = _make_read_scheduler()
    sched._has_mamba = False
    sched.blocks_per_sw = [0]
    sched._write_recvs_in_flight = {}
    params = {
        "do_remote_prefill": True,
        "transfer_id": "tx",
        "remote_engine_id": "prefill",
        "remote_block_ids": [[10, 11]],
    }
    if peer_known:
        params.update(
            remote_host="127.0.0.1", remote_handshake_port=6000, remote_notify_port=6001
        )
    request = SimpleNamespace(
        request_id="ad780c39f0ad1090", kv_transfer_params=params, status=None
    )

    assert sched.request_finished(request, []) == (False, None)
    meta = sched.build_connector_meta(SchedulerOutput.make_empty())

    assert list(meta.reqs_to_recv) == (["ad780c39f0ad1090"] if peer_known else [])


@pytest.mark.parametrize("external_tokens", [0, 256])
@pytest.mark.parametrize("has_mamba", [False, True])
@pytest.mark.parametrize("zero_ids", [None, [], [101], [101, 102, 202, 999]])
def test_update_state_drops_decode_recompute_tail_block(
    external_tokens, has_mamba, zero_ids
):
    """Paired READ destinations skip zeroing but the recomputed local tail does not."""
    sched = _make_read_scheduler()
    sched._has_mamba = has_mamba
    remote_blocks = [[10, 11], [91]] if has_mamba else [[10, 11]]
    request = _make_read_request(remote_blocks)
    blocks = _make_blocks(
        all_groups=([100, 101, 102], [200, 201, 202])
        if has_mamba
        else ([100, 101, 102],),
    )

    sched.update_state_after_alloc(request, blocks, num_external_tokens=external_tokens)

    expected_blocks = [[100, 101] if external_tokens else []]
    if has_mamba:
        expected_blocks.append([202] if external_tokens else [])
    assert sched._reqs_need_recv["req"][1] == expected_blocks
    assert sched._req_kv_params["req"]["remote_block_ids"] == remote_blocks

    output = SchedulerOutput.make_empty()
    output.new_block_ids_to_zero = None if zero_ids is None else list(zero_ids)
    before = asdict(output)
    meta = sched.build_connector_meta(output)
    assert meta.reqs_to_recv["req"].local_block_ids == expected_blocks
    if external_tokens and zero_ids:
        before["new_block_ids_to_zero"] = [
            b for b in zero_ids if b not in expected_blocks[0]
        ]
    assert asdict(output) == before

    # A later local allocation of the same pages must still be zeroed.
    output.new_block_ids_to_zero = [100, 101, 102]
    meta = sched.build_connector_meta(output)
    assert not meta.reqs_to_recv
    assert output.new_block_ids_to_zero == [100, 101, 102]


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize(
    ("hybrid", "num_external_tokens", "zero_ids", "copies", "expected"),
    [
        pytest.param(False, 127, [100, 101, 102], None, False, id="zeroing-skipped"),
        pytest.param(
            False, 127, None, [KVCacheBlockCopy(7, 101)], True, id="copied-dst"
        ),
        pytest.param(True, 0, None, None, False, id="hybrid-full-local-hit"),
        pytest.param(False, 127, [102], None, False, id="zeroed-elsewhere"),
        pytest.param(False, 127, None, None, False, id="no-stream-work"),
        pytest.param(False, 0, [100, 101, 102], None, False, id="release-only"),
    ],
)
def test_read_meta_orders_reads_after_stream_work(
    hybrid, num_external_tokens, zero_ids, copies, expected
):
    if hybrid:
        scheduler = _glm5_next_mtp_scheduler()
        remote_blocks = [[10, 11], [50], [90]]
        local_blocks = ([200, 201], [100, 101, 102], [300])
    else:
        scheduler = moriio_connector.MoRIIOConnectorScheduler(
            _gate_vllm_config(block_size=64),
            "engine",
            _mixed_precision_mla_kv_cache_config(block_size=64),
        )
        remote_blocks = [[10, 11]]
        local_blocks = ([100, 101, 102],)
    scheduler.update_state_after_alloc(
        _make_read_request(remote_blocks),
        _make_blocks(local_blocks),
        num_external_tokens=num_external_tokens,
    )
    output = SchedulerOutput.make_empty()
    output.has_sync_kv_loads = num_external_tokens > 0
    output.new_block_ids_to_zero = zero_ids
    output.kv_cache_block_copies = copies

    meta = scheduler.build_connector_meta(output)

    assert meta.order_reads_after_compute_stream is expected


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize(
    ("prefix_caching", "num_computed_tokens", "num_scheduled_tokens", "expected"),
    [
        pytest.param(True, 1504, 1, True, id="crosses-block"),
        pytest.param(True, 1500, 1, False, id="within-block"),
        pytest.param(True, 1503, 1, False, id="fills-block"),
        pytest.param(True, 1500, 5, True, id="chunk-crosses-block"),
        pytest.param(True, 1500, 4, False, id="chunk-fills-block"),
        pytest.param(False, 1504, 1, False, id="no-prefix-caching"),
    ],
)
def test_hybrid_read_waits_only_when_state_is_copied_into_its_destination(
    prefix_caching, num_computed_tokens, num_scheduled_tokens, expected
):
    assert _mamba_spec().block_size == 16
    scheduler = _glm5_next_mtp_scheduler(enable_prefix_caching=prefix_caching)
    request = _make_read_request([[10, 11], [50], [90]], num_computed_tokens + 1)
    request.num_computed_tokens = num_computed_tokens
    scheduler.update_state_after_alloc(
        request,
        _make_blocks(([200, 201], [100, 101, 102], [300])),
        num_external_tokens=num_computed_tokens,
    )
    output = SchedulerOutput.make_empty()
    output.has_sync_kv_loads = True
    output.num_scheduled_tokens = {"req": num_scheduled_tokens}
    output.new_block_ids_to_zero = [100, 101, 102]

    meta = scheduler.build_connector_meta(output)

    assert meta.order_reads_after_compute_stream is expected


def _mixed_precision_read_step(scheduler, local_block_ids):
    scheduler.update_state_after_alloc(
        _make_read_request([[10, 11]]),
        _make_blocks((local_block_ids,)),
        num_external_tokens=127,
    )
    step = SchedulerOutput.make_empty()
    step.has_sync_kv_loads = True
    step.new_block_ids_to_zero = list(local_block_ids)
    return step, scheduler.build_connector_meta(step)


def _report_read_result(scheduler, meta, dst_block_ids, read_failed):
    worker = _FakeWorker(
        _has_mamba=False,
        _single_kv_cache_group=True,
        _recving_local_blocks={"req": dst_block_ids},
        _invalid_block_ids=set(),
        _unzeroed_read_block_ids=meta.unzeroed_read_block_ids,
        _failed_read_block_ids_to_zero=set(),
    )
    if read_failed:
        worker._record_failed_recv("req")
    connector = _FakeConnector(scheduler)
    connector.connector_worker = worker
    scheduler.update_connector_output(
        KVConnectorOutput(
            invalid_block_ids=connector.get_block_ids_with_load_errors(),
            kv_connector_worker_meta=connector.build_connector_worker_meta(),
        )
    )


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize(
    ("read_failed", "expected_zero_ids"),
    [(True, [300, 100, 101]), (False, [300])],
)
def test_failed_read_destinations_are_zeroed_in_the_next_step(
    read_failed, expected_zero_ids
):
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(block_size=64),
        "engine",
        _mixed_precision_mla_kv_cache_config(block_size=64),
    )
    read_step, meta = _mixed_precision_read_step(scheduler, [100, 101, 102])
    assert read_step.new_block_ids_to_zero == [102]
    _report_read_result(scheduler, meta, [100, 101], read_failed)
    next_step = SchedulerOutput.make_empty()
    next_step.new_block_ids_to_zero = [300]

    scheduler.build_connector_meta(next_step)

    assert next_step.new_block_ids_to_zero == expected_zero_ids


@pytest.mark.usefixtures("restore_moriio_role")
def test_failed_read_destination_reused_by_a_read_is_not_zeroed():
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _gate_vllm_config(block_size=64),
        "engine",
        _mixed_precision_mla_kv_cache_config(block_size=64),
    )
    _, meta = _mixed_precision_read_step(scheduler, [100, 101, 102])
    _report_read_result(scheduler, meta, [100, 101], read_failed=True)

    next_step, next_meta = _mixed_precision_read_step(scheduler, [100, 300, 301])

    assert next_step.new_block_ids_to_zero == [301, 101]
    assert next_meta.unzeroed_read_block_ids == {100, 300}


@pytest.mark.parametrize("local,remote", [([100], [10, 11]), ([100, 101], [10])])
def test_update_state_rejects_incomplete_attention_tables(local, remote):
    # Admission supplies complete tables, not an unhashed receive suffix.
    sched = _make_read_scheduler()
    request = _make_read_request([remote, [92]], num_prompt_tokens=257)
    with pytest.raises(moriio_common.MoRIIOError, match="do not cover"):
        sched.update_state_after_alloc(
            request, _make_blocks((local, [202])), num_external_tokens=128
        )


@pytest.mark.parametrize("local_tokens", [0, 64, 128, 192, 256])
def test_update_state_selects_missing_attention_pages(local_tokens):
    sched = _make_read_scheduler()
    request = _make_read_request([[10, 11], [90]], num_prompt_tokens=257)
    blocks = _make_blocks(([100, 101, 102], [200]))
    external, asynchronous = sched.get_num_new_matched_tokens(request, local_tokens)
    assert (external, asynchronous) == (256 - local_tokens, False)
    sched.update_state_after_alloc(request, blocks, external)
    output = SchedulerOutput.make_empty()
    output.new_block_ids_to_zero = [100, 101, 102, 999]
    meta = sched.build_connector_meta(output).reqs_to_recv["req"]
    expected = [100, 101][local_tokens // 128 :]
    if external:
        assert meta.local_block_ids == [expected, [200]]
        assert meta.remote_block_ids == [[10, 11][local_tokens // 128 :], [90]]
    else:
        # A full local hit reads nothing; the empty lists only release P.
        assert meta.local_block_ids == [[], []]
    assert output.new_block_ids_to_zero == [
        block for block in [100, 101, 102, 999] if block not in expected
    ]


@pytest.mark.parametrize("external", [128, 256])
def test_update_state_uses_final_external_token_count(external):
    sched = _make_read_scheduler()
    request = _make_read_request([[10, 11], [90]], num_prompt_tokens=257)
    assert sched.get_num_new_matched_tokens(request, 128) == (128, False)
    sched.update_state_after_alloc(
        request, _make_blocks(([100, 101, 102], [200])), external
    )
    assert sched._reqs_need_recv["req"][1][0] == (
        [101] if external == 128 else [100, 101]
    )


def test_update_state_pairs_trimmed_mamba_state_with_remote_state():
    """The DSpark shape end to end: scratch slots are stripped, the running
    state is then selected, and the attention list loses its lookahead tail."""
    sched = _make_read_scheduler()
    sched._num_ssm_scratch_blocks = 2
    sched._max_decode_tail_blocks = 2
    request = _make_read_request([[10, 11], [90]])
    # Mamba group: [null, running state, scratch, scratch].
    blocks = _make_blocks(all_groups=([100, 101, 102, 103], [200, 201, 202, 203]))

    sched.update_state_after_alloc(request, blocks, num_external_tokens=256)

    assert sched._reqs_need_recv["req"][1] == [[100, 101], [201]]
    assert sched._req_kv_params["req"]["remote_block_ids"] == [[10, 11], [90]]


def test_update_state_full_local_hit_queues_no_hybrid_reads():
    sched = _make_read_scheduler()
    request = _make_read_request([[10], [90]])

    sched.update_state_after_alloc(
        request,
        _make_blocks(all_groups=([100], [200])),
        num_external_tokens=0,
    )

    assert sched._reqs_need_recv["req"][1] == [[], []]


def _make_hybrid_read_consumer(block_size: int = 16):
    vllm_config = create_vllm_config(
        block_size=block_size,
        kv_connector="MoRIIOConnector",
        kv_connector_extra_config={"read_mode": "true", "host_ip": "127.0.0.1"},
    )
    attn_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return create_scheduler(
        vllm_config,
        num_blocks=64,
        kv_cache_config=KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[_attn_group(specs={"attn": attn_spec}), _mamba_group()],
        ),
    )


def _schedule_remote_prefill(scheduler, request_id: int, num_tokens: int):
    request = create_request(
        request_id=request_id,
        num_tokens=num_tokens,
        common_prefix_len=num_tokens,
        max_tokens=1,
        block_size=16,
    )
    request.kv_transfer_params = {
        # The producer sends the attention blocks for its N-1 prompt tokens.
        **_make_read_request(
            [list(range(10, 10 + cdiv(num_tokens - 1, 16))), [90]]
        ).kv_transfer_params,
        "transfer_id": f"tx-{request_id}",
    }
    scheduler.add_request(request)
    return request, scheduler.schedule()


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_read_full_local_prefix_hit_schedules_no_read():
    scheduler = _make_hybrid_read_consumer()
    num_tokens = 2 * 16 + 1

    first, output = _schedule_remote_prefill(scheduler, 1, num_tokens)
    scheduler.update_from_output(output, create_model_runner_output([first]))
    second, output = _schedule_remote_prefill(scheduler, 2, num_tokens)

    [new_req] = output.scheduled_new_reqs
    assert new_req.num_computed_tokens == num_tokens - 1
    assert not output.has_sync_kv_loads
    recv = output.kv_connector_metadata.reqs_to_recv[second.request_id]
    assert recv.local_block_ids == [[], []]


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_read_writes_the_state_block_a_full_local_hit_resumes_from():
    scheduler = _make_hybrid_read_consumer()
    num_tokens = 2 * 16 + 1

    first, output = _schedule_remote_prefill(scheduler, 1, num_tokens)
    first_attn_blocks, first_state_blocks = output.scheduled_new_reqs[0].block_ids
    recv = output.kv_connector_metadata.reqs_to_recv[first.request_id]
    # The block of the locally recomputed last token has no remote source.
    assert len(first_attn_blocks) == 3
    assert recv.local_block_ids[0] == first_attn_blocks[:2]
    assert recv.remote_block_ids[0] == [10, 11]
    scheduler.update_from_output(output, create_model_runner_output([first]))
    _, output = _schedule_remote_prefill(scheduler, 2, num_tokens)

    [resend] = output.scheduled_new_reqs
    resumed_state = resend.block_ids[1][(resend.num_computed_tokens - 1) // 16]
    assert recv.local_block_ids[1] == [resumed_state, first_state_blocks[-1]]
    assert recv.remote_block_ids[1] == [90, 90]


@pytest.mark.usefixtures("restore_moriio_role")
def test_hybrid_read_of_a_prompt_not_ending_a_block_reads_only_the_running_slot():
    scheduler = _make_hybrid_read_consumer()

    request, output = _schedule_remote_prefill(scheduler, 1, 2 * 16 + 2)

    state_blocks = output.scheduled_new_reqs[0].block_ids[1]
    recv = output.kv_connector_metadata.reqs_to_recv[request.request_id]
    assert recv.local_block_ids[1] == [state_blocks[-1]]
    assert recv.remote_block_ids[1] == [90]


def test_update_state_preserves_each_mamba_group():
    sched = _make_read_scheduler()
    sched._mamba_group_ids = [1, 2]
    request = _make_read_request([[10], [90], [80]])

    sched.update_state_after_alloc(
        request,
        _make_blocks(all_groups=([100], [200], [300])),
        num_external_tokens=64,
    )

    assert sched._reqs_need_recv["req"][1] == [[100], [200], [300]]
    assert sched._req_kv_params["req"]["remote_block_ids"] == [
        [10],
        [90],
        [80],
    ]


@pytest.mark.parametrize(
    "case, routable",
    [
        ("full", True),
        ("no_address", False),
        ("no_transfer_id", False),
        ("bad_port", False),
        ("no_remote_engine", False),
    ],
)
def test_read_abort_before_scheduling_releases_only_routable_requests(case, routable):
    """The serving layer submits a pre-aborted request under its own id after
    rejecting one; unless add_new_req can route its release, it must not reach
    build_connector_meta, which would raise and kill the engine."""
    sched = _make_read_scheduler()
    sched._has_mamba = False
    sched.blocks_per_sw = [0]
    request = _make_read_request([[10, 11]])
    request.request_id = "9ed3b2574f8750be"
    request.status = moriio_connector.RequestStatus.FINISHED_ABORTED
    params = request.kv_transfer_params
    if case == "no_address":
        for key in ("remote_host", "remote_handshake_port", "remote_notify_port"):
            del params[key]
    elif case == "no_transfer_id":  # llm-d sidecar requests carry none
        del params["transfer_id"]
    elif case == "bad_port":
        params["remote_notify_port"] = "not-a-port"
    elif case == "no_remote_engine":
        del params["remote_engine_id"]

    assert sched.request_finished(request, [[]]) == (False, None)

    assert ("9ed3b2574f8750be" in sched._reqs_need_recv) is routable
    meta = sched.build_connector_meta(SchedulerOutput.make_empty())
    assert ("9ed3b2574f8750be" in meta.reqs_to_recv) is routable


def test_align_read_blocks_allows_configured_lookahead_tail():
    assert moriio_connector.MoRIIOConnectorScheduler._align_read_blocks(
        [100, 101, 102], [10], max_decode_tail_blocks=2
    ) == ([100], [10])
    with pytest.raises(ValueError, match="allowed local tail"):
        moriio_connector.MoRIIOConnectorScheduler._align_read_blocks(
            [100, 101, 102], [10], max_decode_tail_blocks=1
        )


def test_update_state_aligns_attention_only_decode_tail():
    sched = _make_read_scheduler()
    sched._has_mamba = False
    sched._mamba_group_ids = []
    request = _make_read_request([[10, 11]])

    sched.update_state_after_alloc(
        request,
        _make_blocks(all_groups=([100, 101, 102],)),
        num_external_tokens=256,
    )

    assert sched._reqs_need_recv["req"][1] == [[100, 101]]
    assert sched._req_kv_params["req"]["remote_block_ids"] == [[10, 11]]


def test_read_producer_does_not_queue_write_only_save_state():
    sched = _FakeScheduler(
        is_producer=True,
        mode=MoRIIOMode.READ,
        _has_mamba=True,
        _attn_group_ids=[0],
        _mamba_group_ids=[1],
        request_id_to_transfer_id={},
        transfer_id_to_request_id={},
        _reqs_need_save={},
        _req_kv_params={},
    )
    request = SimpleNamespace(
        request_id="req",
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tx"},
    )

    sched.update_state_after_alloc(
        request,
        _make_blocks(all_groups=([100, 101], [200])),
        num_external_tokens=0,
    )

    assert sched._reqs_need_save == {}
    assert sched._req_kv_params == {}


def test_write_producer_queues_grouped_attention_blocks():
    sched = _FakeScheduler(
        is_producer=True,
        mode=MoRIIOMode.WRITE,
        _has_mamba=False,
        _attn_group_ids=[0],
        _mamba_group_ids=[],
        request_id_to_transfer_id={},
        transfer_id_to_request_id={},
        _reqs_need_save={},
        _req_kv_params={},
        _unfinished_write_sends=set(),
    )
    request = SimpleNamespace(
        request_id="req",
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tx"},
    )

    sched.update_state_after_alloc(
        request,
        _make_blocks(all_groups=([100, 101],)),
        num_external_tokens=0,
    )

    assert sched._reqs_need_save["req"][1] == ([100, 101],)
    assert sched._req_kv_params["req"] == request.kv_transfer_params


def test_session_build_rejects_per_layer_region_count_mismatch():
    worker = _FakeWorker(
        built_write_session={},
        layer_name_to_local_kv_cache_metadata={"kda.0": ["conv", "ssm"]},
        layer_name_to_remote_kv_cache_metadata={"prefill": {"kda.0": ["conv"]}},
    )

    with pytest.raises(moriio_common.MoRIIOError, match="registered 1 region"):
        worker._get_built_session("prefill")


def test_register_kv_caches_rejects_invalid_hybrid_write_state_layout():
    worker = _FakeWorker(
        mode=MoRIIOMode.WRITE,
        _transfer_layer_names={"kda.0"},
        layer_to_spec={"kda.0": _mamba_spec(1)},
    )
    worker._is_mamba_layer = lambda _layer_name: True

    with pytest.raises(moriio_common.MoRIIOError, match="exactly two Mamba states"):
        worker.register_kv_caches({"kda.0": object()})


def test_register_kv_caches_rejects_no_transfer_enabled_layers():
    worker = _FakeWorker(mode=MoRIIOMode.READ, _transfer_layer_names=set())

    with pytest.raises(moriio_common.MoRIIOError, match="no transfer-enabled"):
        worker.register_kv_caches({"disabled.0": object()})


def test_worker_rejects_incompatible_mamba_specs_before_registration():
    incompatible = _mamba_spec()
    object.__setattr__(incompatible, "page_size_padded", 4096)
    worker = _FakeWorker(
        mode=MoRIIOMode.READ,
        world_size=1,
        _transfer_layer_names={"kda.0", "kda.1"},
        layer_to_spec={"kda.0": _mamba_spec(), "kda.1": incompatible},
    )

    with pytest.raises(moriio_common.MoRIIOError, match="same cache spec"):
        worker.register_kv_caches({"kda.0": object(), "kda.1": object()})


def _make_register_worker(caches, geoms, *, disable_hma: bool = True):
    worker = _FakeWorker(
        mode=MoRIIOMode.READ,
        _transfer_layer_names=set(caches),
        block_size=16,
        engine_id="e0",
        dst_num_blocks={},
        block_lens={},
        layer_name_to_local_kv_cache_metadata={},
        kv_caches_base_addr={},
        kv_layer_mr_offset={},
        local_kv_cache_size=[],
        block_window_per_layer=[],
        moriio_wrapper=SimpleNamespace(
            register_local_tensor=lambda _t: b"m",
            get_agent_metadata=lambda: b"a",
            async_wait_reqid=lambda: None,
            shutdown=lambda: None,
        ),
        world_size=1,
        layer_to_spec={},
        backend_name="TRITON_ATTN",
        side_channel_port=6301,
        tp_rank=0,
        dp_rank=0,
        is_producer=False,
        dcp_size=1,
        cp_kv_cache_interleave_size=1,
        sliding_window_reaches=None,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="x")),
            scheduler_config=SimpleNamespace(
                disable_hybrid_kv_cache_manager=disable_hma
            ),
        ),
    )
    worker._is_mamba_layer = lambda _n: False
    worker._is_mla_cache_layer = lambda _n: False
    worker._get_layer_transfer_geometry = lambda n, remote_num_blocks=None: geoms[n]
    worker._iter_layer_registration_regions = lambda n: [(caches[n], caches[n].nbytes)]
    worker._moriio_handshake_listener = lambda _m, ready_event, *_a, **_k: (
        ready_event.set()
    )
    return worker


def test_register_kv_caches_allows_hybrid_divergent_block_len():
    """GLM-5.2 / MiniMax HMA: divergent per-layer block_len is allowed."""
    Geom = moriio_layout.LayerTransferGeometry
    caches = {
        "layer0": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
        "layer1": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
    }
    # Same tokens-per-block (16); different bytes-per-block (2112 vs 9216).
    geoms = {
        "layer0": Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False),
        "layer1": Geom(4, 16, 9216, 576, 9216, None, None, 1, 1, False),
    }
    worker = _make_register_worker(caches, geoms)
    worker.register_kv_caches(caches)

    assert worker.block_lens == {"layer0": 2112, "layer1": 9216}
    assert worker.block_len == 9216


@pytest.mark.cpu_test
def test_register_kv_caches_fails_when_notify_port_is_taken():
    """An occupied notify port must fail startup, not leave an instance that
    reports healthy and hangs its WRITE requests."""
    Geom = moriio_layout.LayerTransferGeometry
    # The shared MR needs a page-aligned backing, as GPU KV caches are; mmap
    # gives one on CPU.
    backing = torch.frombuffer(mmap.mmap(-1, 4096), dtype=torch.uint8)
    cache = backing[:2048].view(torch.float16).view(2, 4, 16, 1, 8)
    caches = {"layer0": cache}
    geoms = {"layer0": Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False)}
    worker = _make_register_worker(caches, geoms)
    wrapper = moriio_engine.MoRIIOWrapper(moriio_engine=object())
    wrapper.register_local_tensor = lambda _t: b"m"
    wrapper.get_agent_metadata = lambda: b"a"
    worker.moriio_wrapper = wrapper

    with socket.socket() as occupied:
        occupied.bind(("", 0))
        occupied.listen()
        wrapper.notify_port = occupied.getsockname()[1]
        with pytest.raises(moriio_common.HandshakeError, match="notification listener"):
            worker.register_kv_caches(caches)

    assert wrapper.notify_thread is None


@pytest.mark.cpu_test
def test_register_kv_caches_fails_when_handshake_port_is_taken():
    """The handshake listener dies before setting its ready event when its
    port is taken; startup must fail instead of waiting forever."""
    Geom = moriio_layout.LayerTransferGeometry
    backing = torch.frombuffer(mmap.mmap(-1, 4096), dtype=torch.uint8)
    caches = {"layer0": backing[:2048].view(torch.float16).view(2, 4, 16, 1, 8)}
    geoms = {"layer0": Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False)}
    worker = _make_register_worker(caches, geoms)
    bind_errors: list[zmq.ZMQError] = []

    def _listen(*args):
        try:
            moriio_connector.MoRIIOConnectorWorker._moriio_handshake_listener(*args)
        except zmq.ZMQError as error:
            if error.errno != zmq.EADDRINUSE:
                raise
            bind_errors.append(error)

    worker._moriio_handshake_listener = _listen
    raised: list[BaseException] = []

    def _register():
        try:
            worker.register_kv_caches(caches)
        except BaseException as e:
            raised.append(e)

    with socket.socket() as occupied:
        occupied.bind(("", 0))
        occupied.listen()
        worker.side_channel_port = occupied.getsockname()[1]
        t = threading.Thread(target=_register, daemon=True)
        t.start()
        t.join(10)

    assert not t.is_alive(), "register_kv_caches hung on a taken handshake port"
    assert len(raised) == 1
    assert isinstance(raised[0], moriio_common.HandshakeError)
    assert "handshake listener" in str(raised[0])
    assert len(bind_errors) == 1
    assert worker._moriio_handshake_listener_t is None


def test_register_kv_caches_advertises_where_each_layer_starts():
    """Peers holding other layers (pipeline stages) find a layer by name."""
    Geom = moriio_layout.LayerTransferGeometry
    caches = {
        "layer0": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
        "layer1": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
    }
    geoms = {
        name: Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False) for name in caches
    }
    worker = _make_register_worker(caches, geoms)
    advertised = []

    def _listener(metadata, ready_event, *_args, **_kwargs):
        advertised.append(metadata)
        ready_event.set()

    worker._moriio_handshake_listener = _listener
    worker.register_kv_caches(caches)

    assert advertised[0].layer_base_addr_index == {"layer0": 0, "layer1": 1}
    assert advertised[0].kv_caches_base_addr == [
        caches["layer0"].data_ptr(),
        caches["layer1"].data_ptr(),
    ]


def test_register_kv_caches_rejects_divergent_block_size():
    """Without HMA, block_size (tokens/page) must stay uniform."""
    Geom = moriio_layout.LayerTransferGeometry
    caches = {
        "layer0": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
        "layer1": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
    }
    geoms = {
        "layer0": Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False),
        "layer1": Geom(4, 32, 2112, 66, 2112, None, None, 1, 1, False),
    }
    worker = _make_register_worker(caches, geoms, disable_hma=True)
    with pytest.raises(ValueError, match="block size mismatch"):
        worker.register_kv_caches(caches)


def test_register_kv_caches_rejects_divergent_block_size_even_if_block_len_differs():
    """Without HMA, size+len both differing must still raise."""
    Geom = moriio_layout.LayerTransferGeometry
    caches = {
        "layer0": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
        "layer1": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
    }
    # Previously buggy: size+len both differ → registration continued.
    geoms = {
        "layer0": Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False),
        "layer1": Geom(4, 32, 9216, 288, 9216, None, None, 1, 1, False),
    }
    worker = _make_register_worker(caches, geoms, disable_hma=True)
    with pytest.raises(ValueError, match="block size mismatch"):
        worker.register_kv_caches(caches)


def test_register_kv_caches_allows_hma_divergent_block_size():
    """Gemma4 HMA (#53721): SWA vs full-attn may differ in tokens/page."""
    Geom = moriio_layout.LayerTransferGeometry
    caches = {
        "layer0": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
        "layer1": torch.zeros(2, 4, 16, 1, 8, dtype=torch.float16),
    }
    geoms = {
        "layer0": Geom(4, 16, 2112, 132, 2112, None, None, 1, 1, False),
        "layer1": Geom(4, 32, 4224, 132, 4224, None, None, 1, 1, False),
    }
    worker = _make_register_worker(caches, geoms, disable_hma=False)
    worker.register_kv_caches(caches)
    assert worker.block_lens == {"layer0": 2112, "layer1": 4224}
    assert worker.block_len == 4224


# --------------------------------------------------------------------------
# _truncate_mamba_request_for_prefill
# --------------------------------------------------------------------------
def _mk_request(prompt, max_tokens=64, params=None):
    return Request(
        "req",
        list(prompt),
        SamplingParams(
            max_tokens=max_tokens,
            extra_args={
                "kv_transfer_params": {} if params is None else params,
            },
        ),
        None,
    )


@pytest.mark.parametrize("lookahead", [0, 1])
def test_truncate_mamba_request_drops_hashes_of_the_last_token(lookahead):
    """Hashes that cover the dropped prompt token are dropped with it."""
    sched = _FakeScheduler(
        vllm_config=SimpleNamespace(num_hash_lookahead_tokens=lookahead)
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256, lookahead)

    def request(num_tokens: int) -> Request:
        return Request(
            "r",
            list(range(num_tokens)),
            SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {}}),
            None,
            block_hasher=hasher,
        )

    req = request(32 + lookahead)
    assert len(req.block_hashes) == 2
    sched._truncate_mamba_request_for_prefill(req)
    assert req.block_hashes == request(31 + lookahead).block_hashes


def test_truncate_mamba_request_pops_last_token_and_caps_tokens():
    sched = _FakeScheduler()
    req = _mk_request([10, 11, 12, 13, 14])
    sched._truncate_mamba_request_for_prefill(req)

    assert req.prompt_token_ids == [10, 11, 12, 13]  # last token popped
    assert req._all_token_ids == [10, 11, 12, 13]
    assert req.num_prompt_tokens == 4  # N-1 accounting
    assert req.max_tokens == 1
    assert req.kv_transfer_params["_p_side_truncated"] is True


def test_truncate_mamba_request_is_idempotent_across_reschedule():
    sched = _FakeScheduler()
    req = _mk_request([10, 11, 12])
    sched._truncate_mamba_request_for_prefill(req)
    assert req.num_prompt_tokens == 2
    # A second call (e.g. after a preemption) must not truncate again.
    sched._truncate_mamba_request_for_prefill(req)
    assert req.num_prompt_tokens == 2
    assert req.prompt_token_ids == [10, 11]


def test_truncate_mamba_request_noop_for_single_token_prompt():
    sched = _FakeScheduler()
    req = _mk_request([10])
    sched._truncate_mamba_request_for_prefill(req)
    assert req.num_prompt_tokens == 1
    assert req.prompt_token_ids == [10]
    assert "_p_side_truncated" not in req.kv_transfer_params


# --------------------------------------------------------------------------
# get_num_new_matched_tokens  (hybrid N-1 accounting)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "params,expected",
    [
        (None, (0, False)),
        ({}, (0, False)),
        ({"do_remote_prefill": False}, (0, False)),
        ({"do_remote_prefill": True}, (31, False)),
    ],
)
def test_read_matches_only_requests_with_pending_remote_prefill(params, expected):
    scheduler = _FakeScheduler(is_producer=False, mode=MoRIIOMode.READ)
    request = SimpleNamespace(num_prompt_tokens=32, kv_transfer_params=params)

    assert scheduler.get_num_new_matched_tokens(request, 0) == expected


@pytest.mark.parametrize(
    "has_mamba,expected", [(False, (32, True)), (True, (31, True))]
)
def test_write_consumer_matches_full_prompt_unless_hybrid(has_mamba, expected):
    """Without a mamba group (attention-only, or HMA disabled) prefill pushed
    KV for all N tokens; with one it pushed h(N-1)."""
    scheduler = _FakeScheduler(
        is_producer=False, mode=MoRIIOMode.WRITE, _has_mamba=has_mamba
    )
    request = SimpleNamespace(
        num_prompt_tokens=32, kv_transfer_params={"do_remote_prefill": True}
    )

    assert scheduler.get_num_new_matched_tokens(request, 0) == expected


@pytest.mark.parametrize(
    "is_producer,has_mamba,expected_prompt_len",
    [(True, True, 4), (True, False, 5), (False, True, 5)],
)
def test_on_new_request_truncates_only_hybrid_producers(
    is_producer, has_mamba, expected_prompt_len
):
    """Attention-only prefill (including models run with HMA disabled)
    computes all N prompt tokens; only a hybrid producer drops the last."""
    scheduler = _FakeScheduler(is_producer=is_producer, _has_mamba=has_mamba)
    request = _mk_request([10, 11, 12, 13, 14], params={"do_remote_decode": True})

    scheduler.on_new_request(request)

    assert request.num_prompt_tokens == expected_prompt_len
    assert len(request.prompt_token_ids) == expected_prompt_len


def test_read_rematch_after_alloc_keeps_queued_transfer():
    """Clearing the flag blocks another external hit, not the queued READ."""
    sched = _make_read_scheduler()
    request = _make_read_request([[10, 11], [91]])
    assert sched.get_num_new_matched_tokens(request, 0) == (256, False)

    sched.update_state_after_alloc(
        request, _make_blocks(all_groups=([100, 101], [200])), num_external_tokens=256
    )

    assert sched._reqs_need_recv["req"][1] == [[100, 101], [200]]
    assert request.kv_transfer_params["do_remote_prefill"] is False

    meta = sched.build_connector_meta(SchedulerOutput.make_empty())
    queued = meta.reqs_to_recv["req"]
    assert queued.transfer_id == "tx"
    assert queued.local_block_ids == [[100, 101], [200]]
    assert queued.remote_block_ids == [[10, 11], [91]]
    assert sched.get_num_new_matched_tokens(request, 0) == (0, False)


def test_get_num_new_matched_tokens_read_recomputes_last_token():
    sched = _FakeScheduler(is_producer=False, mode=MoRIIOMode.READ, _has_mamba=True)
    req = SimpleNamespace(
        num_prompt_tokens=10,
        prompt_token_ids=list(range(10)),
        kv_transfer_params={"do_remote_prefill": True},
    )
    n, is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    # READ always recomputes the final token locally: N-1 - computed.
    assert n == 9
    assert is_async is False


def test_get_num_new_matched_tokens_write_plain_keeps_all_tokens():
    sched = _FakeScheduler(is_producer=False, mode=MoRIIOMode.WRITE, _has_mamba=False)
    req = SimpleNamespace(
        num_prompt_tokens=10,
        prompt_token_ids=list(range(10)),
        kv_transfer_params={"do_remote_prefill": True},
    )
    n, is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=2)
    # Pure-attention WRITE: no N-1 drop; full length minus already-computed.
    assert n == 8
    assert is_async is True


@pytest.mark.parametrize("params", [None, {}, {"do_remote_prefill": False}])
def test_write_does_not_wait_again_after_receive_or_for_local_requests(params):
    sched = _FakeScheduler(is_producer=False, mode=MoRIIOMode.WRITE, _has_mamba=True)
    req = _mk_request(list(range(10)))
    req.kv_transfer_params = params
    assert sched.get_num_new_matched_tokens(req, 0) == (0, False)


def test_write_never_declares_an_empty_async_load():
    sched = _FakeScheduler(is_producer=False, mode=MoRIIOMode.WRITE, _has_mamba=False)
    req = _mk_request(list(range(10)), params={"do_remote_prefill": True})
    assert sched.get_num_new_matched_tokens(req, 10) == (0, False)


@pytest.mark.parametrize(
    "prompt_len,computed,expected", [(16, 0, 15), (17, 16, 0), (1, 0, 0)]
)
def test_hybrid_write_advertises_only_the_state_computed_by_prefill(
    prompt_len, computed, expected
):
    sched = _FakeScheduler(is_producer=False, mode=MoRIIOMode.WRITE, _has_mamba=True)
    req = _mk_request(list(range(prompt_len)), params={"do_remote_prefill": True})
    assert sched.get_num_new_matched_tokens(req, computed) == (expected, expected > 0)


@pytest.mark.parametrize(
    ("mode", "num_computed_tokens", "expected", "is_async"),
    [
        (MoRIIOMode.READ, 0, 9, False),
        (MoRIIOMode.READ, 10, 0, False),
        (MoRIIOMode.WRITE, 2, 7, True),
    ],
)
def test_get_num_new_matched_tokens_supports_embeds_only_prompts(
    mode, num_computed_tokens, expected, is_async
):
    sched = _FakeScheduler(is_producer=False, mode=mode, _has_mamba=True)
    req = SimpleNamespace(
        num_prompt_tokens=10,
        prompt_token_ids=None,
        prompt_embeds=object(),
        kv_transfer_params={"do_remote_prefill": True},
    )

    assert sched.get_num_new_matched_tokens(req, num_computed_tokens) == (
        expected,
        is_async,
    )


def test_get_num_new_matched_tokens_producer_returns_zero():
    sched = _FakeScheduler(is_producer=True, mode=MoRIIOMode.WRITE, _has_mamba=True)
    req = _mk_request(list(range(5)), params={"do_remote_decode": True})
    n, is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    assert (n, is_async) == (0, False)
    # The producer never truncates here: the scheduler has already measured the
    # prefix-cache hit against the full prompt by this point.
    assert req.num_prompt_tokens == 5


def test_on_new_request_truncates_producer_prompt():
    sched = _FakeScheduler(is_producer=True, mode=MoRIIOMode.WRITE, _has_mamba=True)
    req = _mk_request(list(range(5)), params={"do_remote_decode": True})
    sched.on_new_request(req)
    # Producer stops at h(N-1): the last prompt token was dropped.
    assert req.num_prompt_tokens == 4
    assert req.max_tokens == 1
    assert req.kv_transfer_params["_p_side_truncated"] is True


def test_on_new_request_is_noop_without_mamba_or_on_decode():
    plain = _FakeScheduler(is_producer=True, mode=MoRIIOMode.WRITE, _has_mamba=False)
    req = _mk_request(list(range(5)), params={"do_remote_decode": True})
    plain.on_new_request(req)
    assert req.num_prompt_tokens == 5

    decode_side = _FakeScheduler(
        is_producer=False, mode=MoRIIOMode.WRITE, _has_mamba=True
    )
    req2 = _mk_request(list(range(5)), params={"do_remote_prefill": True})
    decode_side.on_new_request(req2)
    assert req2.num_prompt_tokens == 5


# --------------------------------------------------------------------------
# Offset-template cache
# --------------------------------------------------------------------------
_SAMPLE_SLOT_SETS = [
    ([1, 2], [1, 2]),
    ([0], [3]),
    ([3, 0, 2], [3, 0, 2]),
    ([2, 2], [5, 5]),
    ([], []),
]


def test_worker_compute_mamba_offsets_caches_and_matches_template():
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv_shape = (conv_dim, split.conv_rows)
    ssm_shape = (2, 4, 4)
    page_bytes = 256
    pages = torch.zeros((8, 1, 1, page_bytes), dtype=torch.uint8)
    spec = moriio_connector.MambaSpec(
        block_size=1,
        shapes=(conv_shape, ssm_shape),
        dtypes=(torch.bfloat16, torch.bfloat16),
        page_size_padded=page_bytes,
    )
    conv, ssm = moriio_layout.kda_conv_ssm(pages, spec)

    worker = _FakeWorker(
        kv_caches={"kda.0": pages},
        layer_to_spec={"kda.0": spec},
        _conv_decomp=split,
        _mamba_offset_templates={},
        tp_rank=0,
        world_size=1,
    )

    cached_template = None
    for local_slots, remote_slots in _SAMPLE_SLOT_SETS:
        lo, ro, sz, n_conv = worker._compute_mamba_transfer_offsets(
            "kda.0", local_slots, remote_slots
        )
        template = moriio_layout.build_mamba_offset_template(
            conv, ssm, split, tp_ratio=1
        )
        expected = moriio_layout.apply_mamba_offset_template(
            template, local_slots, remote_slots
        )
        assert (lo, ro, sz) == expected
        assert n_conv == moriio_layout.compute_mamba_conv_split_count(
            local_slots, split
        )

        current_template = worker._mamba_offset_templates["kda.0"]
        if cached_template is None:
            cached_template = current_template
        else:
            assert current_template is cached_template

    assert "kda.0" in worker._mamba_offset_templates


def _kda_layer(page_bytes):
    """A KDA layer whose state slots are `page_bytes` apart, as in a
    block-outermost layout where a slot is a whole block row."""
    split = _gdn_split_info()
    spec = moriio_connector.MambaSpec(
        block_size=1,
        shapes=((sum(split.local_proj_dims), split.conv_rows), (2, 4, 4)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        page_size_padded=page_bytes,
    )
    pages = torch.zeros((8, 1, 1, page_bytes), dtype=torch.uint8)
    conv, ssm = moriio_layout.kda_conv_ssm(pages, spec)
    return pages, spec, moriio_layout.get_mamba_state_layout(conv, ssm, split)


def _kda_peer_meta(page_bytes):
    meta = moriio_common.MoRIIOAgentMetadata(
        engine_id="peer",
        agent_metadata=b"",
        kv_caches_base_addr=[],
        num_blocks=8,
        block_len=1,
        attn_backend_name="x",
        mamba_state_layouts={"kda.0": _kda_layer(page_bytes)[2].to_wire()},
    )
    return msgspec.msgpack.decode(
        msgspec.msgpack.encode(meta), type=moriio_common.MoRIIOAgentMetadata
    )


@pytest.mark.parametrize("pipeline_stage", [False, True])
@pytest.mark.parametrize("mode", ["read", "write"])
@pytest.mark.parametrize("peer_page_bytes", [256, 320])
def test_kda_state_is_addressed_by_the_peers_slot_stride(
    pipeline_stage, mode, peer_page_bytes
):
    """At equal TP the peer's slots may be farther apart than ours (a decode
    with an extra draft layer, or a pipeline stage holding fewer layers under
    a block-outermost layout): slot 5 starts at 5 * the peer's stride."""
    engine = importlib.import_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine"
    )
    pages, spec, layout = _kda_layer(256)
    worker = _FakeWorker(
        kv_caches={"kda.0": pages},
        layer_to_spec={"kda.0": spec},
        _conv_decomp=_gdn_split_info(),
        _mamba_offset_templates={},
        mamba_state_layouts={"kda.0": layout},
        world_size=1,
        _block_stride_differs_from_peer=pipeline_stage,
        _hybrid_payload_index_by_layer={"kda.0": 1},
        kv_region_mr_offsets={},
        _region_session_indices=lambda _: [0, 1],
    )
    meta = _kda_peer_meta(peer_page_bytes)
    if mode == "read":
        worker._post_read_with_backoff = Mock(return_value="done")
        worker._post_mamba_reads(
            "kda.0", ["conv", "ssm"], [0, 1], [1], [5], 1, "r", 99, meta, "peer"
        )
        offsets = [
            (call.args[2], call.args[3], call.args[1])
            for call in worker._post_read_with_backoff.call_args_list
        ]
    else:
        writer = object.__new__(engine.MoRIIOWriter)
        writer._worker_ref = lambda: worker
        task = SimpleNamespace(
            layer_name="kda.0",
            local_block_ids=[[], [1]],
            remote_tp_size=1,
            request_id="r",
            transfer_id="t",
        )
        plans = writer._prepare_mamba_transfer_plans(
            task, SimpleNamespace(block_ids=[[], [5]]), None, meta, "peer"
        )
        offsets = [
            (p.transfer_local_offsets, p.transfer_remote_offsets, p.transfer_sizes)
            for p in plans
        ]
    # Conv sub-projections Q, K, V (24, 24 and 48 bytes), then the SSM state.
    remote_base = 5 * peer_page_bytes
    assert offsets == [
        (
            [256, 280, 304],
            [remote_base, remote_base + 24, remote_base + 48],
            [24, 24, 48],
        ),
        ([256], [remote_base], [64]),
    ]
    # A peer strided like us keeps the cached template.
    assert ("kda.0" in worker._mamba_offset_templates) == (peer_page_bytes == 256)


@pytest.mark.parametrize("remote_tp_size", [1, None])
def test_mamba_tp_ratio_accepts_only_equal_tp(remote_tp_size):
    worker = _FakeWorker(world_size=1)
    assert worker._mamba_tp_ratio(remote_tp_size) == 1


@pytest.mark.parametrize("remote_tp_size", [2, 3])
def test_mamba_tp_ratio_rejects_heterogeneous_tp(remote_tp_size):
    worker = _FakeWorker(world_size=1)
    with pytest.raises(NotImplementedError, match="heterogeneous-TP"):
        worker._mamba_tp_ratio(remote_tp_size)


def test_worker_selects_each_mamba_layers_own_block_group():
    worker = _FakeWorker(_hybrid_payload_index_by_layer={"kda.0": 1, "kda.1": 2})
    groups = ([10], [40], [70])

    assert worker._mamba_blocks_for_layer("kda.0", groups) == [40]
    assert worker._mamba_blocks_for_layer("kda.1", groups) == [70]


def test_worker_rejects_missing_mamba_block_group():
    worker = _FakeWorker(_hybrid_payload_index_by_layer={"kda.0": 2})

    with pytest.raises(moriio_common.MoRIIOError, match="no block group"):
        worker._mamba_blocks_for_layer("kda.0", ([10], [40]))


@pytest.mark.parametrize("nbytes", [8192, 8175])
def test_shared_mr_includes_packed_kda_regions(nbytes):
    backing = torch.frombuffer(mmap.mmap(-1, nbytes), dtype=torch.uint8)
    attn = backing[128:256]
    conv = backing[512:640]
    ssm = backing[1024:1280]
    regions = {"attn": [(attn, 128)], "kda": [(conv, 128), (ssm, 256)]}
    worker = _FakeWorker(_iter_layer_registration_regions=regions.__getitem__)

    registered, offsets = worker._build_shared_kv_mr({"attn": attn, "kda": (conv, ssm)})

    assert registered.data_ptr() == backing.data_ptr()
    assert registered.numel() == nbytes
    assert offsets == {"attn": 128, "kda": 512}
    assert worker.kv_region_mr_offsets == {"attn": [128], "kda": [512, 1024]}
    assert registered.data_ptr() + 1024 == ssm.data_ptr()


@pytest.mark.parametrize("mode", ["read", "write"])
def test_packed_kda_rdma_uses_each_peers_region_offsets(mode):
    engine = importlib.import_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine"
    )
    worker = _FakeWorker(
        kv_layer_mr_offset={"kda": 512},
        kv_region_mr_offsets={"kda": [512, 1024]},
        layer_base_addr_index={"kda": 1},
        layer_name_to_remote_kv_cache_metadata={"peer": {"kda": [b"mr", b"mr"]}},
        moriio_wrapper=SimpleNamespace(
            get_unpack_memory_metadata=lambda _: SimpleNamespace(data=10000)
        ),
        _compute_mamba_transfer_offsets=lambda *a, **kw: (
            [16, 32],
            [48, 64],
            [8, 16],
            1,
        ),
        _region_session_indices=lambda _: [0, 1],
        _mamba_blocks_for_layer=lambda name, groups: groups[1],
    )
    metadata = SimpleNamespace(
        kv_caches_base_addr=[10000, 12048, 14096], layer_base_addr_index={"kda": 1}
    )
    if mode == "read":
        worker._post_read_with_backoff = Mock(return_value="done")
        worker._post_mamba_reads(
            "kda",
            ["conv", "ssm"],
            [0, 1],
            [1],
            [3],
            8,
            "request",
            99,
            metadata,
            "peer",
        )
        offsets = [
            (call.args[2], call.args[3])
            for call in worker._post_read_with_backoff.call_args_list
        ]
    else:
        writer = object.__new__(engine.MoRIIOWriter)
        writer._worker_ref = lambda: worker
        task = SimpleNamespace(
            layer_name="kda",
            local_block_ids=[[], [1]],
            remote_tp_size=8,
            request_id="request",
            transfer_id="transfer",
        )
        plans = writer._prepare_mamba_transfer_plans(
            task, SimpleNamespace(block_ids=[[], [3]]), None, metadata, "peer"
        )
        offsets = [
            (plan.transfer_local_offsets, plan.transfer_remote_offsets)
            for plan in plans
        ]
    assert offsets == [([528], [2096]), ([1056], [4160])]


def _hit_blocks(block_ids, num_cached):
    """D's table: null slots for id 0, the first `num_cached` real blocks hit."""
    table = [KVCacheBlock(i) for i in block_ids]
    for block in table:
        block.is_null = not block.block_id
    for block in [b for b in table if b.block_id][:num_cached]:
        block.set_block_hash(BlockHashWithGroupId(b"cached"))
    return table


def test_hybrid_write_skips_the_local_prefix_hit_of_each_group():
    """P skips D's local prefix hit per group: full attention up to the hit, a
    sliding window up to its hit blocks. The ring buffer is written whole."""
    sched = _FakeScheduler(_has_mamba=False, blocks_per_sw=[0, 2, 0])
    sched.kv_cache_config.kv_cache_groups = sched.kv_cache_config.transfer_groups = [
        SimpleNamespace(manager_cls=cls)
        for cls in (FullAttentionManager, SlidingWindowManager, CircularBufferManager)
    ]
    sched._group_block_sizes = [16, 16, 16]
    # A 16-token window: D's 32-token hit holds window blocks 2-3, and P owns
    # blocks 6-7 at the prompt end.
    window = [0, 0, 20, 21, 0, 0, 26, 27]
    blocks = KVCacheBlocks(
        (_hit_blocks([10, 11, 12, 13], 2), _hit_blocks(window, 2), _hit_blocks([40], 0))
    )
    notified = [[10, 11, 12, 13], window, [40]]
    req = SimpleNamespace(num_prompt_tokens=128)
    assert sched._local_hit_skip_blocks(req, blocks, notified) == [2, 6, 0]


def test_hybrid_write_skip_counts_from_the_window_span_start():
    """A sliding-window group is notified from its prompt span start
    (_prompt_block_span), so its skip counts from there, not from block 0."""
    sched = _FakeScheduler(
        _has_mamba=False,
        _is_hma_required=True,
        blocks_per_sw=[0, 4],
        _group_block_sizes=[16, 16],
        _group_window_reach=[0, 40],
        _write_load_backoff=1,
    )
    sched.kv_cache_config.kv_cache_groups = sched.kv_cache_config.transfer_groups = [
        SimpleNamespace(manager_cls=cls)
        for cls in (FullAttentionManager, SlidingWindowManager)
    ]
    # 128-token prompt, D loads 127: the window span starts at
    # (127 - 40) // 16 = 5. D's prefix cache holds window blocks 5-6.
    window = [0, 0, 0, 0, 0, 25, 26, 27]
    full = list(range(10, 18))
    blocks = KVCacheBlocks((_hit_blocks(full, 3), _hit_blocks(window, 2)))
    req = SimpleNamespace(num_prompt_tokens=128)
    notified = list(sched._clamp_to_prompt_blocks(req, blocks.get_block_ids()))
    assert notified == [full, [25, 26, 27]]
    assert sched._local_hit_skip_blocks(req, blocks, notified) == [3, 2]


def test_mamba_write_skips_the_local_prefix_hit_but_not_the_state():
    """P always sends the Mamba state, and at least the last attention block."""
    sched = _FakeScheduler(_has_mamba=True)
    sched.kv_cache_config.transfer_groups = (_attn_group(), _mamba_group())
    blocks = KVCacheBlocks((_hit_blocks([10, 11, 12, 13], 4), _hit_blocks([30], 1)))
    req = SimpleNamespace(num_prompt_tokens=64)
    assert sched._local_hit_skip_blocks(req, blocks, [[10, 11, 12, 13], [30]]) == [3, 0]


@pytest.mark.parametrize(
    "reach,window",
    [
        # Window starts at (127 - 40) // 16 = 5. From block 0, the skip
        # would be 0: P writes a block D holds.
        (40, [0, 0, 0, 0, 0, 25, 26, 27]),
        # Window starts at (127 - 72) // 16 = 3. From block 0, the skip
        # would be 4: P skips blocks 24-26, which D does not hold.
        (72, [0, 0, 0, 23, 24, 25, 26, 27]),
    ],
)
def test_mamba_write_window_skip_counts_from_the_window_start(reach, window):
    """A Mamba hybrid notifies a sliding-window group from its window start
    (_prompt_window_blocks), so D's skip counts from there, not from block 0,
    where the leading null slots would count too."""
    window_group = SimpleNamespace(
        manager_cls=SlidingWindowManager,
        manager_config=SimpleNamespace(params=None),
        block_size=16,
        dcp_sharded=False,
        sliding_window_reach=reach,
    )
    sched = _FakeScheduler(
        mode=MoRIIOMode.WRITE,
        _has_mamba=True,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
    )
    sched.kv_cache_config.transfer_groups = (
        _attn_group(),
        window_group,
        _mamba_group(),
    )
    # 128-token prompt, D computes 127. D's prefix cache holds the first
    # window block only.
    full = list(range(10, 18))
    blocks = KVCacheBlocks(
        (_hit_blocks(full, 6), _hit_blocks(window, 1), _hit_blocks([30], 1))
    )
    req = SimpleNamespace(num_prompt_tokens=128)
    notified = list(sched._clamp_to_prompt_blocks(req, blocks.get_block_ids()))
    assert notified == [full, [b for b in window if b], [30]]
    assert sched._local_hit_skip_blocks(req, blocks, notified) == [6, 1, 0]


@pytest.mark.parametrize(
    "attrs,transferred,expected",
    [
        ({}, True, True),
        ({"is_producer": True}, True, False),
        # A prefix-cached group that P does not write would stay empty.
        ({}, False, False),
    ],
)
def test_write_completes_divergent_hits(attrs, transferred, expected):
    sched = _FakeScheduler(
        **{"mode": MoRIIOMode.WRITE, "_has_mamba": False, "_is_hma_required": True}
        | attrs
    )
    sched.kv_cache_config.kv_cache_groups = [
        _attn_group(),
        SimpleNamespace(prefix_cacheable=True, enable_kv_transfer=transferred),
    ]
    connector = _FakeConnector(sched)
    connector.mode = sched.mode
    connector._transfers_mamba_state = False
    assert connector.supports_divergent_local_hybrid_hits is expected


def _range_connector(groups):
    return moriio_connector.MoRIIOConnector(
        _gate_vllm_config(read_mode=False),
        moriio_connector.KVConnectorRole.SCHEDULER,
        KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
    )


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("start,skip", [(112, 7), (127, 8)])
def test_write_range_restores_window_and_ring(start, skip, monkeypatch):
    """Even when another source owns the partial last block, P must still write."""
    swa = SlidingWindowManager.layer_config(_tail_spec(16), sliding_window=48)
    ring = CircularBufferManager.layer_config(_tail_spec(8))
    connector = _range_connector(
        [
            _attn_group(),
            KVCacheGroup.from_layers({"swa": swa}),
            KVCacheGroup.from_layers({"ring": ring}),
        ]
    )
    sock = Mock()
    monkeypatch.setattr(moriio_connector, "make_zmq_socket", lambda **kw: sock)
    req = create_request(num_tokens=128, do_remote_prefill=True)
    req.kv_transfer_params.update(remote_host="127.0.0.2", remote_notify_port=7000)
    assert connector.get_num_new_matched_tokens(req, 96) == (31, True)
    assert connector.get_loadable_window_group_ids(req, 126) == ()
    assert connector.get_loadable_window_group_ids(req, 127) == (1, 2)
    blocks = KVCacheBlocks(
        (
            _hit_blocks(range(10, 18), 6),
            _hit_blocks([0] * 5 + [25, 26, 27], 1),
            _hit_blocks([30], 0),
        )
    )
    connector.update_state_after_alloc_for_range(
        req, blocks, KVLoadRange(start, 127, (1, 2), 127)
    )
    notify = msgpack.loads(sock.send.call_args.args[0])
    assert notify["num_skip_blocks_per_group"] == [skip, 1, 0]
    assert notify["block_notify_list"][1:] == [[25, 26, 27], [30]]
    assert req.request_id in connector.connector_scheduler._write_recvs_in_flight
