# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import CacheConfig
from vllm.config.mamba import MambaBackendEnum, MambaConfig, MambaSSUAlgorithm
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    FlashInferSSUBackend,
    TritonSSUBackend,
    get_mamba_ssu_backend,
    initialize_mamba_ssu_backend,
    selective_state_update,
    selective_state_update_replayssm_flashinfer,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    MambaSpec,
)
from vllm.v1.worker.mamba_utils import _get_mamba_gpu_state_copy_funcs
from vllm.v1.worker.replayssm_utils import (
    ReplaySSMModelContext,
    _compact_replayssm_requests_kernel,
    _postprocess_replayssm_kernel,
)
from vllm.v1.worker.utils import allocate_kv_cache

try:
    import flashinfer.mamba  # noqa: F401

    HAS_FLASHINFER = True
except ImportError:
    HAS_FLASHINFER = False

DEVICE = current_platform.device_type
# The ring trackers are the last state of a ReplaySSM page:
# (conv, ssm, [ssm_scale,] x, B, dt, trackers).
TRACKERS_IDX = -1
requires_gpu = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires CUDA or XPU",
)


@pytest.fixture(autouse=True)
def restore_backend_state():
    import vllm.model_executor.layers.mamba.ops.ssu_dispatch as mod

    old_backend = mod._mamba_ssu_backend
    old_replayssm_kernel = mod._flashinfer_replayssm_kernel
    yield
    mod._mamba_ssu_backend = old_backend
    mod._flashinfer_replayssm_kernel = old_replayssm_kernel


def _kv_cache_config_with_ssu(
    mamba_type: MambaAttentionBackendEnum = MambaAttentionBackendEnum.MAMBA2,
) -> KVCacheConfig:
    spec = MambaSpec(
        block_size=16,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
        mamba_type=mamba_type,
    )
    return KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"l0": MambaManager.layer_config(spec)})
        ],
    )


def _device_ints(values):
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


def _replayssm_mixer(kv_cache, A, ring_start=None, committed=None):
    # The trackers page state holds each slot's (ring_start, num_committed).
    if ring_start is not None:
        kv_cache[TRACKERS_IDX][:, 0].copy_(ring_start)
        kv_cache[TRACKERS_IDX][:, 1].copy_(committed)
    mixer = MambaMixer2.__new__(MambaMixer2)
    torch.nn.Module.__init__(mixer)
    mixer.kv_cache = kv_cache
    mixer.prefix = "mixer"
    # 8-bit SSM state keeps its FP32 scale page right after it (state 2).
    mixer.ssm_state_quantized = kv_cache[1].dtype in (torch.int8, torch.float8_e4m3fn)
    mixer.replayssm_buffer_len = 16
    mixer.A = A
    mixer.mamba_config = MambaConfig(backend=MambaBackendEnum.FLASHINFER)
    mixer.use_flashinfer_replayssm = True
    return mixer


@pytest.mark.parametrize("checkpointed", [False, True], ids=["replay", "checkpoint"])
@pytest.mark.parametrize(
    ("post_step", "layout", "ssm_dtype"),
    [
        pytest.param(False, KVCacheLayout.LBNHC, torch.float16, id="v1-fp16-lbnhc"),
        pytest.param(True, KVCacheLayout.BLHNC, torch.float32, id="v2-fp32-blhnc"),
        pytest.param(False, KVCacheLayout.LBNHC, torch.int8, id="v1-int8-lbnhc"),
        pytest.param(True, KVCacheLayout.BLHNC, torch.float8_e4m3fn, id="v2-fp8-blhnc"),
    ],
)
def test_replayssm_materializes_only_accepted_boundary_with_compacted_rows(
    post_step, layout, ssm_dtype, checkpointed
):
    """Publish a boundary without modifying its live or cached-prefix sources."""
    try:
        from flashinfer.mamba.replayssm_materialize import (
            replayssm_materialize,  # noqa: F401
        )

        has_materializer = True
    except ImportError:
        has_materializer = False
    if not (torch.cuda.is_available() and has_materializer):
        reason = "requires CUDA and FlashInfer ReplaySSM materialization"
        if os.environ.get("VLLM_TEST_REQUIRE_REPLAYSSM") == "1":
            pytest.fail(reason)
        pytest.skip(reason)

    set_random_seed(42)
    slots, heads, dim, dstate, ring_len = 19, 8, 64, 128, 20
    quantized = ssm_dtype in (torch.int8, torch.float8_e4m3fn)
    spec = MambaSpec(
        block_size=16,
        shapes=(
            (heads, dim),
            (heads, dim, dstate),
            (heads, ring_len, dim),
            (1, ring_len, dstate),
            (heads, ring_len),
            (2,),
        ),
        dtypes=(
            torch.bfloat16,
            ssm_dtype,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            torch.int32,
        ),
        block_stride_alignment=16,
    )
    if quantized:
        # Production layout: (conv, ssm, ssm_scale, x, B, dt, trackers).
        spec = replace(
            spec,
            shapes=(*spec.shapes[:2], (heads, dim), *spec.shapes[2:]),
            dtypes=(*spec.dtypes[:2], torch.float32, *spec.dtypes[2:]),
        )
    # Hybrid models pad the Mamba page to the attention page, a multiple of 16.
    spec = replace(spec, page_size_padded=round_up(spec.page_size_bytes, 16) + 128)
    vllm_config = SimpleNamespace(
        cache_config=CacheConfig(),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    vllm_config.cache_config.kv_cache_layout = layout.name
    layer_names = [
        ["mixer", "neighbor"],
        ["other_group", "other_neighbor"],
        ["last_group"],
    ]
    config = get_kv_cache_config_from_groups(
        vllm_config,
        [
            KVCacheGroup.from_layers(
                {
                    name: MambaManager.layer_config(spec, enable_prefix_caching=True)
                    for name in names
                }
            )
            for names in layer_names
        ],
        num_blocks=slots,
    )
    pages = allocate_kv_cache(config, torch.device("cuda"), layout)
    caches = {}
    for name, page in pages.items():
        layer = SimpleNamespace(
            get_state_shape=lambda: spec.shapes,
            get_state_dtype=lambda: spec.dtypes,
        )
        MambaBase.bind_kv_cache(layer, page)
        caches[name] = layer.kv_cache
    rings = {name: states[-4:TRACKERS_IDX] for name, states in caches.items()}
    for name, states in caches.items():
        x, B, dt = rings[name]
        if quantized:
            qmax = 127 if ssm_dtype == torch.int8 else 448
            factors = torch.exp2(
                (
                    torch.arange(slots, device="cuda")[:, None, None]
                    + torch.arange(heads * dim, device="cuda").reshape(1, heads, dim)
                )
                % 3
                - 2
            )
            states[1].fill_(8)
            states[1][..., -1] = qmax
            states[2].copy_(factors)
            x.copy_((qmax * factors / 4)[:, :, None, :])
            dt.fill_(1)
            B.zero_()
            B[..., -1] = 1
        else:
            states[1].normal_(std=0.1)
            x.normal_()
            dt.fill_(0.01)
            B.normal_()
        assert (
            not x.is_contiguous() and not dt.is_contiguous() and not B.is_contiguous()
        )
    assert rings["mixer"][0].data_ptr() == rings["other_group"][0].data_ptr()
    assert rings["mixer"][0].data_ptr() == rings["last_group"][0].data_ptr()

    # Groups share backing pools, but own disjoint physical slots.
    # Each group's cached prefix remains immutable after copying to its live slot.
    for names, prefix, live in zip(layer_names, [1, 7, 13], [3, 9, 15], strict=True):
        for name in names:
            caches[name][1][live].copy_(caches[name][1][prefix])
            if quantized:
                caches[name][2][live].copy_(caches[name][2][prefix])
    original = {name: states[1].clone() for name, states in caches.items()}
    original_scales = (
        {name: states[2].clone() for name, states in caches.items()}
        if quantized
        else {}
    )
    ring_before = {
        name: [tensor.clone() for tensor in tensors] for name, tensors in rings.items()
    }
    A = torch.full((heads,), 0.0 if quantized else -1.0, device=DEVICE)
    null = NULL_BLOCK_ID
    block_tables = [
        [[null, 3], [null, 5], [4, 4], [null, null], [null, null]],
        [[8, 9], [null, 11], [10, 10], [null, null], [null, null]],
        [[14, 15], [null, 17], [16, 16], [null, null], [null, null]],
    ]
    histories = [
        {
            null: (11, 9),
            offset + 3: (7, 14 if checkpointed else 2),
            offset + 5: (2, 1),
            offset + 4: (6, 2),
        }
        for offset in (0, 6, 12)
    ]
    # Groups alias pages but own disjoint slots (the null slot agrees), so each
    # group's history goes into every one of its layers' in-page trackers.
    for states in caches.values():
        states[TRACKERS_IDX].zero_()
    grouped = []
    for names, table, history in zip(layer_names, block_tables, histories, strict=True):
        mixers = [_replayssm_mixer(caches[name], A) for name in names]
        for mixer in mixers:
            trackers = mixer.kv_cache[TRACKERS_IDX]
            for slot, (start, count) in history.items():
                trackers[slot] = torch.tensor([start, count])
        grouped.append((mixers, spec, _device_ints(table)))
    context = ReplaySSMModelContext.create(
        grouped, max_num_reqs=6, materialize_prefixes=True
    )
    # Row 0 crosses token 16, but only later groups have a destination.
    # Row 1 rejects all drafts and stops at 15.
    # Row 2 uses in-place replay; row 3 has null slots in every group.
    # Row 4 is a padded request, and row 5 is unused buffer capacity.
    mapping = _device_ints([2, 0, 1, 3, -1])
    src_cols, dst_cols = [0, 1, 1, 1], [1, 0, 0, 0]
    # The align pre-copy runs first: it copies a continuing source page,
    # trackers included, to its new slot in every layer.
    for (mixers, _, _), table in zip(grouped, block_tables, strict=True):
        for batch_idx, req_idx in enumerate([2, 0, 1, 3]):
            src = table[batch_idx][src_cols[req_idx]]
            dst = table[batch_idx][dst_cols[req_idx]]
            if null not in (src, dst) and src != dst:
                for mixer in mixers:
                    trackers = mixer.kv_cache[TRACKERS_IDX]
                    trackers[dst] = trackers[src]
    # Groups use different slots but preserve equal logical replay histories.
    context.reset_new_slots(
        idx_mapping=mapping,
        src_cols=_device_ints([0, 1, 1, 1]),
        dst_cols=_device_ints([1, 0, 0, 0]),
        num_reqs=5,
    )
    reset_histories = [
        {**histories[0], 5: (0, 0)},
        {**histories[1], 8: histories[1][9], 11: (0, 0)},
        {**histories[2], 14: histories[2][15], 17: (0, 0)},
    ]
    for (mixers, _, _), table, expected in zip(
        grouped, block_tables, reset_histories, strict=True
    ):
        group_slots = {slot for row in table for slot in row} | set(expected)
        for mixer in mixers:
            for slot in group_slots:
                assert mixer.kv_cache[TRACKERS_IDX][slot].tolist() == list(
                    expected.get(slot, (0, 0))
                ), (slot, mixer)
    metadata = dict(
        idx_mapping=mapping,
        query_metadata=_device_ints([0, 4, 8, 12, 16, 20])
        if post_step
        else _device_ints([4] * 5),
        query_metadata_is_cumulative=post_step,
        num_computed_tokens=_device_ints([15, 17, 17, 17])
        if post_step
        else _device_ints([14] * 4),
        num_computed_is_post_step=post_step,
        num_accepted_tokens=_device_ints([1, 3, 3, 3]),
        is_prefilling=torch.zeros(5, dtype=torch.bool, device=DEVICE),
        live_cols=_device_ints([1] * 4),
        num_reqs=5,
    )
    context.postprocess(**metadata)
    # After a checkpoint, the source state is canonical at the old ring end.
    # Only the two accepted tokens through the boundary remain to replay.
    plans = {0: (1, 2) if checkpointed else (7, 4), 2: (6, 4)}
    assert context.active_request_indices.tolist() == [0, 2, -1, -1, -1, -1]
    assert context.plan_ring_start.tolist() == [
        plans.get(row, (0, -1))[0] for row in range(6)
    ]
    assert context.plan_flush_count.tolist() == [
        plans.get(row, (0, -1))[1] for row in range(6)
    ]
    destinations: dict[int, set[int]] = {}
    for names, (mixers, _, _), table in zip(
        layer_names, grouped, block_tables, strict=True
    ):
        starts = mixers[0].kv_cache[TRACKERS_IDX][:, 0]
        committed = mixers[0].kv_cache[TRACKERS_IDX][:, 1]
        for row, (start, flush) in plans.items():
            dst, src = table[row]
            if dst == null:
                assert starts[src].item() == start
                assert committed[src].item() == flush + 1
                assert (starts[null].item(), committed[null].item()) == (11, 9)
                continue
            for name in names:
                destinations.setdefault(caches[name][1].data_ptr(), set()).add(dst)
                x, B, dt = rings[name]
                expected = original[name][src].float().clone()
                if quantized:
                    expected *= original_scales[name][src, ..., None]
                for offset in range(flush):
                    pos = (start + offset) % ring_len
                    delta = dt[src, :, pos]
                    expected *= torch.exp(delta * A)[:, None, None]
                    expected += (
                        delta[:, None, None]
                        * x[src, :, pos].float()[:, :, None]
                        * B[src, 0, pos].float()[None, None, :]
                    )
                if quantized:
                    _assert_rows(expected, caches[name][1][dst], caches[name][2][dst])
                else:
                    torch.testing.assert_close(
                        caches[name][1][dst].float(), expected, atol=2e-3, rtol=2e-3
                    )
            assert starts[dst].item() == 0
            assert committed[dst].item() == 0
            if src != dst:
                assert starts[src].item() == start
                assert committed[src].item() == flush + 1
    # Check all other slots, including immutable prefixes and each live tail.
    for name, states in caches.items():
        for slot in set(range(slots)) - destinations[states[1].data_ptr()]:
            assert torch.equal(_bytes(states[1][slot]), _bytes(original[name][slot]))
            if quantized:
                torch.testing.assert_close(
                    states[2][slot], original_scales[name][slot], atol=0, rtol=0
                )
        for tensor, before in zip(rings[name], ring_before[name], strict=True):
            torch.testing.assert_close(tensor, before, atol=0, rtol=0)

    # Old plans beyond the new batch must not replay a second time.
    before_shrink = {name: states[1].clone() for name, states in caches.items()}
    scales_before_shrink = (
        {name: states[2].clone() for name, states in caches.items()}
        if quantized
        else {}
    )
    mapping[:2].fill_(-1)
    metadata["num_reqs"] = 2
    context.postprocess(**metadata)
    assert context.active_request_indices.tolist() == [-1] * 6
    for name, states in caches.items():
        assert torch.equal(_bytes(states[1]), _bytes(before_shrink[name]))
        if quantized:
            torch.testing.assert_close(
                states[2], scales_before_shrink[name], atol=0, rtol=0
            )


@requires_gpu
@pytest.mark.parametrize("post_step", [False, True], ids=["v1", "v2"])
def test_replayssm_skips_canonical_self_copy_but_resets_prefill_trackers(post_step):
    """Skip prefill self-copies, reset trackers, and preserve in-place MTP replay."""
    mixer = _replayssm_mixer(
        kv_cache=(
            torch.empty(0, device=DEVICE),
            torch.empty(6, 1, 1, 4, device=DEVICE),
            torch.empty(6, 1, 20, 1, device=DEVICE),
            torch.empty(6, 1, 20, 1, device=DEVICE),
            torch.empty(6, 1, 20, device=DEVICE),
            torch.empty(6, 2, dtype=torch.int32, device=DEVICE),
        ),
        A=torch.empty(1, device=DEVICE),
        ring_start=_device_ints([3] * 6),
        committed=_device_ints([2] * 6),
    )
    spec = MambaSpec(
        block_size=16,
        shapes=tuple(tensor.shape[1:] for tensor in mixer.kv_cache),
        dtypes=tuple(tensor.dtype for tensor in mixer.kv_cache),
    )
    table = _device_ints(
        [
            [0, 1, 2],
            [3, 4, 5],
            [NULL_BLOCK_ID] * 3,
            [NULL_BLOCK_ID] * 3,
        ]
    )
    context = ReplaySSMModelContext.create(
        [([mixer], spec, table)], max_num_reqs=4, materialize_prefixes=True
    )
    # Reordered rows: canonical prefill in slot 2; in-place MTP replay in slot 4;
    # padded slot; padded request.
    _postprocess_replayssm_kernel[(4, 1)](
        _device_ints([1, 2, 0, -1]),
        _device_ints([0, 48, 52, 68, 68])
        if post_step
        else _device_ints([48, 4, 16, 0]),
        _device_ints([16, 48, 32]) if post_step else _device_ints([0, 0, 28]),
        _device_ints([1, 1, 4]),
        torch.tensor([True, False, True, True], device=DEVICE),
        _device_ints([0, 2, 1]),
        context.block_table_ptrs,
        context.tracker_ptrs,
        context.tracker_slot_strides,
        context.layer_offsets,
        context.src_slots_ptrs,
        context.dst_slots_ptrs,
        context.plan_ring_start,
        context.plan_flush_count,
        context.block_table_strides,
        context.num_layers,
        MAX_NUM_REQS=4,
        MAMBA_BLOCK_SIZE=16,
        LOGICAL_WINDOW=16,
        RING_BUFFER_LEN=20,
        PAD_SLOT_ID=NULL_BLOCK_ID,
        QUERY_METADATA_IS_CUMULATIVE=post_step,
        NUM_COMPUTED_IS_POST_STEP=post_step,
        HAS_IDX_MAPPING=True,
        MATERIALIZE_PREFIXES=True,
        LIVE_COL_IS_ZERO=False,
    )
    _compact_replayssm_requests_kernel[(1,)](
        context.plan_flush_count,
        context.active_request_indices,
        4,
        MAX_NUM_REQS=4,
        BLOCK_SIZE=4,
    )

    assert context.plan_flush_count.tolist() == [-1, 6, -1, -1]
    assert context.active_request_indices.tolist() == [1, -1, -1, -1]
    assert context.src_slots[0, 1].item() == 4
    assert context.dst_slots[0, 1].item() == 4
    assert mixer.kv_cache[TRACKERS_IDX][:, 0].tolist() == [3, 0, 0, 3, 0, 3]
    assert mixer.kv_cache[TRACKERS_IDX][:, 1].tolist() == [2, 0, 0, 2, 0, 2]


def test_default_backend_is_triton():
    initialize_mamba_ssu_backend(MambaConfig(), _kv_cache_config_with_ssu())
    backend = get_mamba_ssu_backend()
    assert isinstance(backend, TritonSSUBackend)
    assert backend.name == "triton"


def test_explicit_triton_backend():
    initialize_mamba_ssu_backend(
        MambaConfig(backend=MambaBackendEnum.TRITON), _kv_cache_config_with_ssu()
    )
    backend = get_mamba_ssu_backend()
    assert isinstance(backend, TritonSSUBackend)


@pytest.mark.skipif(not HAS_FLASHINFER, reason="flashinfer not installed")
def test_flashinfer_backend_init():
    initialize_mamba_ssu_backend(
        MambaConfig(backend=MambaBackendEnum.FLASHINFER), _kv_cache_config_with_ssu()
    )
    backend = get_mamba_ssu_backend()
    assert isinstance(backend, FlashInferSSUBackend)
    assert backend.name == "flashinfer"


@pytest.mark.skipif(not HAS_FLASHINFER, reason="flashinfer not installed")
@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        (None, "auto"),
        ("auto", "auto"),
        ("simple", "simple"),
        ("vertical", "vertical"),
        ("horizontal", "horizontal"),
    ],
)
def test_flashinfer_forwards_ssu_algorithm(
    algorithm: MambaSSUAlgorithm | None,
    expected: MambaSSUAlgorithm,
    monkeypatch,
):
    import flashinfer.mamba

    kernel = Mock()
    monkeypatch.setattr(flashinfer.mamba, "selective_state_update", kernel)
    backend = FlashInferSSUBackend(
        MambaConfig(
            backend=MambaBackendEnum.FLASHINFER,
            ssu_algorithm=algorithm,
        )
    )

    tensor = torch.empty(1)
    backend(
        tensor,
        tensor,
        tensor,
        tensor,
        tensor,
        tensor,
        tensor,
        tensor,
    )

    assert kernel.call_args.kwargs["algorithm"] == expected


def test_uninitialized_backend_raises():
    import vllm.model_executor.layers.mamba.ops.ssu_dispatch as mod

    # restore_backend_state (autouse) puts the global back afterwards.
    mod._mamba_ssu_backend = None
    with pytest.raises(RuntimeError, match="not been initialized"):
        get_mamba_ssu_backend()


@pytest.mark.parametrize(
    "mamba_type",
    [
        MambaAttentionBackendEnum.LINEAR,
        MambaAttentionBackendEnum.GDN_ATTN,
        MambaAttentionBackendEnum.SHORT_CONV,
    ],
)
def test_init_is_noop_for_non_ssu_mamba_type(mamba_type):
    import vllm.model_executor.layers.mamba.ops.ssu_dispatch as mod

    old = mod._mamba_ssu_backend
    mod._mamba_ssu_backend = None
    try:
        initialize_mamba_ssu_backend(
            MambaConfig(), _kv_cache_config_with_ssu(mamba_type)
        )
        assert mod._mamba_ssu_backend is None
        with pytest.raises(RuntimeError, match="not been initialized"):
            get_mamba_ssu_backend()
    finally:
        mod._mamba_ssu_backend = old


@pytest.mark.skipif(HAS_FLASHINFER, reason="flashinfer is installed")
def test_flashinfer_import_error():
    with pytest.raises(ImportError, match="FlashInfer is required"):
        FlashInferSSUBackend(MambaConfig())


@requires_gpu
def test_triton_basic_call():
    set_random_seed(0)
    initialize_mamba_ssu_backend(
        MambaConfig(backend=MambaBackendEnum.TRITON), _kv_cache_config_with_ssu()
    )
    device = DEVICE
    batch_size = 2
    dim = 64
    dstate = 16

    state = torch.randn(batch_size, dim, dstate, device=device)
    x = torch.randn(batch_size, dim, device=device)
    out = torch.empty_like(x)
    dt = torch.randn(batch_size, dim, device=device)
    dt_bias = torch.rand(dim, device=device) - 4.0
    A = -torch.rand(dim, dstate, device=device)
    B = torch.randn(batch_size, dstate, device=device)
    C = torch.randn(batch_size, dstate, device=device)
    D = torch.randn(dim, device=device)

    selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=True,
        out=out,
    )
    assert not torch.isnan(out).any()


@pytest.mark.parametrize(
    ("backend", "num_speculative_tokens", "expected_ring_len"),
    [
        (MambaBackendEnum.TRITON, 0, 16),
        (MambaBackendEnum.FLASHINFER, 0, 17),
        (MambaBackendEnum.FLASHINFER, 3, 20),
    ],
)
def test_replayssm_physical_ring_shape(
    backend, num_speculative_tokens, expected_ring_len
):
    base_shapes = ((8, 4), (8, 4, 16))
    shapes = MambaStateShapeCalculator.append_replayssm_ring(
        base_shapes,
        n_groups=4,
        tp_world_size=2,
        logical_window=16,
        backend=backend,
        num_speculative_tokens=num_speculative_tokens,
    )

    assert shapes == (
        *base_shapes,
        (8, expected_ring_len, 4),
        (2, expected_ring_len, 16),
        (8, expected_ring_len),
        (2,),
    )


@requires_gpu
@pytest.mark.parametrize("post_step", [False, True])
def test_replayssm_postprocess_commits_staged_transition(post_step):
    """Keep group histories equal across checkpoints without touching other slots."""
    ring_start = [_device_ints([11, 3, 7, 13]), _device_ints([11, 7, 3, 13])]
    committed = [_device_ints([9, 2, 9, 17]), _device_ints([9, 9, 2, 17])]
    # One page set per group: each holds its group's in-page trackers.
    caches = [
        (
            torch.empty(4, 1, device=DEVICE),
            torch.empty(4, 1, 1, 4, device=DEVICE),
            torch.empty(4, 1, 20, 1, device=DEVICE),
            torch.empty(4, 1, 20, 1, device=DEVICE),
            torch.empty(4, 1, 20, device=DEVICE),
            torch.empty(4, 2, dtype=torch.int32, device=DEVICE),
        )
        for _ in range(2)
    ]
    spec = MambaSpec(
        block_size=256,
        shapes=tuple(tensor.shape[1:] for tensor in caches[0]),
        dtypes=tuple(tensor.dtype for tensor in caches[0]),
    )
    # Neighboring request rows provide valid canary IDs, making erroneous
    # column reads deterministically corrupt another slot rather than crash.
    block_tables = [
        torch.full((256, 1), 3, dtype=torch.int32, device=DEVICE) for _ in range(2)
    ]
    grouped = []
    for group_idx, table in enumerate(block_tables):
        table[0, 0] = group_idx + 1
        mixer = _replayssm_mixer(
            caches[group_idx],
            torch.empty(1, device=DEVICE),
            ring_start[group_idx],
            committed[group_idx],
        )
        grouped.append(([mixer], spec, table))
    context = ReplaySSMModelContext.create(
        grouped, max_num_reqs=1, materialize_prefixes=False
    )
    ring_start = [cache[5][:, 0] for cache in caches]
    committed = [cache[5][:, 1] for cache in caches]
    computed = 50_000
    history_tokens = checkpoint_tokens = 0
    # Reset a later prefill chunk, then reject, partially accept, and fully accept.
    for step, accepted in enumerate([1] + [4, 1, 3, 2] * 5):
        prefilling = step == 0
        query_len = 4
        if not prefilling:
            if history_tokens - checkpoint_tokens + query_len > 16:
                checkpoint_tokens = history_tokens
            history_tokens += accepted
        computed_after = computed + (query_len if prefilling else accepted)
        context.postprocess(
            idx_mapping=_device_ints([0]) if post_step else None,
            query_metadata=_device_ints([0, query_len])
            if post_step
            else _device_ints([query_len]),
            query_metadata_is_cumulative=post_step,
            num_computed_tokens=_device_ints(
                [computed_after if post_step else computed]
            ),
            num_computed_is_post_step=post_step,
            num_accepted_tokens=_device_ints([accepted]),
            is_prefilling=torch.tensor([prefilling], device=DEVICE),
            live_cols=None,
            num_reqs=1,
        )
        expected_committed = history_tokens - checkpoint_tokens
        expected_start = checkpoint_tokens % 20
        for group_idx in range(2):
            expected_starts, expected_counts = [11, 7, 7, 13], [9, 9, 9, 17]
            expected_starts[group_idx + 1] = expected_start
            expected_counts[group_idx + 1] = expected_committed
            assert ring_start[group_idx].tolist() == expected_starts, step
            assert committed[group_idx].tolist() == expected_counts, step
        assert ring_start[0][1].item() == ring_start[1][2].item()
        assert committed[0][1].item() == committed[1][2].item()
        assert 0 <= expected_committed <= 16
        assert expected_committed + query_len <= 20
        assert context.plan_ring_start.item() == 0
        assert context.plan_flush_count.item() == -1
        computed = computed_after
    assert checkpoint_tokens >= 40  # Exercise more than one physical ring wrap.


@pytest.mark.parametrize(
    ("query_start_loc", "expected_x_shape", "expected_B_shape", "expected_max_seqlen"),
    [
        pytest.param([0, 4, 8], (2, 4, 2, 4), (2, 4, 1, 8), None, id="dense"),
        pytest.param([0, 4, 6], (1, 6, 2, 4), (1, 6, 1, 8), 4, id="packed"),
    ],
)
def test_replayssm_mixer_selects_mtp_layout(
    monkeypatch,
    query_start_loc,
    expected_x_shape,
    expected_B_shape,
    expected_max_seqlen,
):
    import vllm.model_executor.layers.mamba.mamba_mixer2 as mod
    import vllm.model_executor.layers.mamba.ops.ssu_dispatch as dispatch

    mixer = mod.MambaMixer2.__new__(mod.MambaMixer2)
    torch.nn.Module.__init__(mixer)
    mixer.prefix = "mixer"
    mixer.in_proj_groups = [mod.MAMBA2_IN_PROJ_SLICES]
    mixer.tped_intermediate_size = 0
    mixer.tped_conv_size = 1
    mixer.tped_dt_size = 2
    mixer.num_heads = 2
    mixer.head_dim = 4
    mixer.n_groups = mixer.tp_size = 1
    mixer.ssm_state_size = 8
    mixer.num_spec = 3
    mixer.use_replayssm = True
    mixer.use_flashinfer_replayssm = mixer.use_replayssm_trackers = True
    mixer.replayssm_buffer_len = 16
    mixer.ssm_state_quantized = False
    mixer.mamba_config = MambaConfig(backend=MambaBackendEnum.FLASHINFER)
    mixer.cache_config = SimpleNamespace(
        mamba_block_size=16, enable_prefix_caching=False
    )
    mixer.conv_weights = torch.empty(0)
    mixer.conv1d = SimpleNamespace(bias=None)
    mixer.activation = "silu"
    mixer.A = torch.empty(2)
    mixer.dt_bias = torch.empty(2)
    mixer.D = torch.empty(2)
    mixer._replayssm_rand_seed = None
    mixer._replayssm_rand_seeds = None
    mixer.kv_cache = (
        torch.empty(3, 1),
        torch.empty(3, 2, 4, 8),
        torch.empty(3, 2, 20, 4),
        torch.empty(3, 1, 20, 8),
        torch.empty(3, 2, 20),
        torch.zeros(3, 2, dtype=torch.int32),
    )

    num_decode_tokens = query_start_loc[-1]
    query_start_loc_d = torch.tensor(query_start_loc, dtype=torch.int32)
    metadata = Mamba2AttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=2,
        num_decode_tokens=num_decode_tokens,
        num_reqs=2,
        has_initial_states_p=None,
        query_start_loc_p=None,
        state_indices_tensor_p=None,
        state_indices_tensor_d=torch.tensor([[1], [2]], dtype=torch.int32),
        query_start_loc_d=query_start_loc_d,
        num_accepted_tokens=torch.tensor([4, 2], dtype=torch.int32),
        seq_lens=torch.tensor([104, 102], dtype=torch.int32),
        replayssm_scratch=(torch.empty(0), torch.empty(0), torch.empty(0)),
        replayssm_state_indices_d=torch.tensor([1, 2], dtype=torch.int32),
    )

    def split_hidden_states_B_C(values):
        tokens = values.size(0)
        return (
            torch.empty(tokens, 8),
            torch.empty(tokens, 8),
            torch.empty(tokens, 8),
        )

    mixer.split_hidden_states_B_C_fn = split_hidden_states_B_C
    kernel = Mock()
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={mixer.prefix: metadata}),
    )
    monkeypatch.setattr(
        mod, "causal_conv1d_update", lambda values, *args, **kwargs: values
    )
    monkeypatch.setattr(dispatch, "_flashinfer_replayssm_kernel", kernel)

    mixer.conv_ssm_forward(
        torch.empty(num_decode_tokens, 3), torch.empty(num_decode_tokens, 8)
    )

    args = kernel.call_args.args
    assert args[6].shape == expected_x_shape
    assert args[7].shape == expected_x_shape
    assert args[9].shape == expected_B_shape
    assert args[10].shape == expected_B_shape
    assert args[11].shape == expected_x_shape
    if expected_max_seqlen is None:
        assert kernel.call_args.kwargs["cu_seqlens"] is None
    else:
        assert kernel.call_args.kwargs["cu_seqlens"] is query_start_loc_d
    assert kernel.call_args.kwargs["max_seqlen"] == expected_max_seqlen


def test_replayssm_ring_shape_extends_groups_for_head_shards():
    """B_cache retains one replicated group on each head shard."""
    base_shapes = ((2, 64), (2, 64, 128))
    shapes = MambaStateShapeCalculator.append_replayssm_ring(
        base_shapes,
        n_groups=1,
        tp_world_size=2,
        logical_window=16,
        backend=MambaBackendEnum.TRITON,
    )

    assert shapes == (*base_shapes, (2, 16, 64), (1, 16, 128), (2, 16), (2,))


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        pytest.skip("requires the NVIDIA CUDA platform")


def _bytes(value):
    return value.contiguous().view(torch.uint8).cpu()


def _encode_rows(value, dtype):
    value = value.float().cpu()
    qmax = 127 if dtype == torch.int8 else 448
    amax = value.abs().amax(-1)
    multiplier = torch.where(amax == 0, 1.0, qmax / amax)
    scaled = value * multiplier[..., None]
    if dtype == torch.int8:
        scaled = scaled.round()
    return scaled.to(dtype), multiplier.reciprocal()


def _assert_rows(value, payload, scale):
    expected_payload, expected_scale = _encode_rows(value, payload.dtype)
    assert torch.equal(_bytes(payload), _bytes(expected_payload))
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)


def _source(dtype):
    qmax = 127 if dtype == torch.int8 else 448
    value = torch.ones(3, 16, 64, 128)
    value[..., -1] = qmax
    factors = torch.exp2(torch.arange(16 * 64).reshape(16, 64) % 3 - 2)
    return value * factors[None, ..., None], factors


def test_shared_int8_prefill_tiny_rows_keep_valid_scales():
    """INT8 prefill retains normal decode scales for tiny nonzero rows."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        quantize_ssm_state,
    )

    floor = 2.0**-126
    rows = torch.tensor([0.0, floor, 2 * floor, 64 * floor, 127.0], device="cuda")
    source = rows[None, None, :, None].expand(1, 1, 5, 128).contiguous()
    source[..., 1::2] = 0
    state = torch.zeros(2, 1, 5, 128, dtype=torch.int8, device="cuda")
    scales = torch.ones(2, 1, 5, device="cuda")
    quantize_ssm_state(
        source, state, scales, torch.tensor([1], device="cuda", dtype=torch.int32)
    )
    expected = torch.tensor([0, 1, 2, 64, 127], device="cuda", dtype=torch.int8)
    expected = expected[None, :, None].expand(1, 5, 128).clone()
    expected[..., 1::2] = 0
    torch.testing.assert_close(state[1], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        scales[1, 0],
        torch.tensor([1.0, floor, floor, floor, 1.0], device="cuda"),
        rtol=0,
        atol=0,
    )


def test_shared_fp8_prefill_tiny_rows_keep_valid_scales():
    """Tiny prefill rows must not overflow the encoder or produce zero scales."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        quantize_ssm_state,
    )

    floor = 2.0**-117
    rows = torch.tensor(
        [0.0, 2.0**-140, 2.0**-118, 448.0 * floor, 448.0, 2.0**-122], device="cuda"
    )
    source = rows[None, None, :, None].expand(1, 1, 6, 128).contiguous()
    # An unbounded encode scale, 448 / 2^-122, overflows FP32 at these zeros.
    source[0, 0, -1, 1::2] = 0
    state = torch.zeros(2, 1, 6, 128, dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.ones(2, 1, 6, device="cuda")
    quantize_ssm_state(
        source, state, scales, torch.tensor([1], device="cuda", dtype=torch.int32)
    )

    expected = torch.tensor([0.0, 0.0, 0.5, 448.0, 448.0, 2.0**-5], device="cuda")
    expected = expected[None, :, None].expand(1, 6, 128).clone()
    expected[0, -1, 1::2] = 0
    torch.testing.assert_close(state[1].float(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        scales[1, 0],
        torch.tensor([1.0, floor, floor, floor, 1.0, floor], device="cuda"),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_shared_prefill_selected_slots_and_reuse(dtype):
    """Pack, gather, and replace prefill states without touching padding."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        dequantize_ssm_state,
        quantize_ssm_state,
    )

    source, factors = _source(dtype)
    source[..., :8] = (
        torch.tensor([-2.5, -1.5, -1.0625, -0.3, 0.3, 1.0625, 1.5, 2.5])
        * factors[None, ..., None]
    )
    source[0, 0, 0].zero_()
    source[2] *= 2
    source = source.cuda()
    # A larger outer stride reproduces padded cache pages.
    payload_pages = torch.full((6, 16, 64, 128), 7, dtype=dtype, device="cuda")
    scale_pages = torch.full((6, 16, 64), 7.0, device="cuda")
    payload, scale = payload_pages[::2], scale_pages[::2]
    ids = torch.tensor([2, 0, 1], dtype=torch.int32, device="cuda")
    quantize_ssm_state(
        source,
        payload,
        scale,
        ids,
        source_indices=torch.tensor([2, -1, 0], device="cuda"),
    )
    _assert_rows(source[2], payload[2], scale[2])
    _assert_rows(source[0], payload[1], scale[1])
    assert torch.all(payload[0].float() == 7)
    assert torch.all(scale[0] == 7)
    decoded = dequantize_ssm_state(
        payload,
        scale,
        torch.tensor([2, 1, 1, -1], dtype=torch.int32, device="cuda"),
        torch.tensor([True, True, False, True], device="cuda"),
    )
    assert decoded.dtype == torch.float32
    expected = torch.zeros_like(decoded)
    expected_payload, expected_scale = _encode_rows(source[[2, 0]], dtype)
    expected[:2] = (expected_payload.float() * expected_scale[..., None]).cuda()
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    preserved_payload, preserved_scale = _bytes(payload[1]), scale[1].clone()

    source.mul_(4)
    ids.copy_(torch.tensor([2, -1, -1], dtype=torch.int32, device="cuda"))
    quantize_ssm_state(source, payload, scale, ids)
    _assert_rows(source[0], payload[2], scale[2])
    assert torch.equal(_bytes(payload[1]), preserved_payload)
    assert torch.equal(scale[1], preserved_scale)
    assert torch.all(payload_pages[1::2].float() == 7)
    assert torch.all(scale_pages[1::2] == 7)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("d_state", [48, 80, 96])
def test_quantize_dequantize_non_power_of_two_d_state(dtype, d_state):
    """Non-power-of-2 d_state rows quantize and dequantize without padded-lane leak."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        dequantize_ssm_state,
        quantize_ssm_state,
    )

    qmax = 127 if dtype == torch.int8 else 448
    factors = torch.exp2(torch.arange(6, device="cuda").reshape(2, 3) % 3 - 2)
    source = (
        torch.full((3, 2, 3, d_state), 0.25, device="cuda") * factors[None, ..., None]
    )
    source[..., -1] = qmax * factors
    source[0, 0, 0].zero_()
    source[1, 1, 2].fill_(-0.125)

    payload = torch.zeros(4, 2, 3, d_state, dtype=dtype, device="cuda")
    scale = torch.ones(4, 2, 3, device="cuda")
    ids = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")
    quantize_ssm_state(source, payload, scale, ids)

    for slot, src_idx in zip((1, 2, 3), (0, 1, 2)):
        _assert_rows(source[src_idx], payload[slot], scale[slot])

    decoded = dequantize_ssm_state(
        payload,
        scale,
        torch.tensor([3, 1, -1], dtype=torch.int32, device="cuda"),
        torch.tensor([True, False, True], device="cuda"),
    )
    expected = torch.zeros_like(decoded)
    expected_payload, expected_scale = _encode_rows(source[2], dtype)
    expected[0] = (expected_payload.float() * expected_scale[..., None]).cuda()
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 2, 3, 48), (2, 0, 3, 48), (2, 2, 3, 0)])
def test_quantize_dequantize_empty_dimensions(shape):
    """Empty batch or zero-sized inner/d_state dimensions return cleanly."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        dequantize_ssm_state,
        quantize_ssm_state,
    )

    batch = shape[0]
    source = torch.empty(shape, dtype=torch.float32, device="cuda")
    state = torch.empty((4, *shape[1:]), dtype=torch.int8, device="cuda")
    scale = torch.empty((4, *shape[1:3]), dtype=torch.float32, device="cuda")
    ids = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
    has_init = torch.ones(batch, dtype=torch.bool, device="cuda")

    quantize_ssm_state(source, state, scale, ids)
    out = dequantize_ssm_state(state, scale, ids, has_init)
    assert out.shape == shape
    assert out.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("d_state", [48, 64])
def test_quantize_dequantize_strided_views_preserve_gaps(dtype, d_state):
    """Strided views on dims 1..3 match contiguous output and leave gaps untouched."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        dequantize_ssm_state,
        quantize_ssm_state,
    )

    set_random_seed(0)
    states_backing = torch.full((4, 5, 7, d_state * 2 + 5), 999.0, device="cuda")
    states_view = states_backing[:, 1:5:2, 1:7:2, 1 : d_state * 2 : 2]
    states_view.copy_(torch.randn(4, 2, 3, d_state, device="cuda"))

    state_backing = torch.full(
        (6, 5, 7, d_state * 2 + 5), 42, dtype=torch.uint8, device="cuda"
    ).view(dtype)
    state_view = state_backing[:, 1:5:2, 1:7:2, 1 : d_state * 2 : 2]
    scale_backing = torch.full((6, 5, 7), 77.0, device="cuda")
    scale_view = scale_backing[:, 1:5:2, 1:7:2]

    dst_ids = torch.tensor([2, 0, -1, 4], dtype=torch.int32, device="cuda")
    src_ids = torch.tensor([3, -1, 1, 0], dtype=torch.int32, device="cuda")
    quantize_ssm_state(
        states_view, state_view, scale_view, dst_ids, source_indices=src_ids
    )

    active_state = torch.zeros_like(state_backing, dtype=torch.bool)
    active_state[[2, 4], 1:5:2, 1:7:2, 1 : d_state * 2 : 2] = True
    assert torch.all(state_backing[~active_state].view(torch.uint8) == 42)

    active_scale = torch.zeros_like(scale_backing, dtype=torch.bool)
    active_scale[[2, 4], 1:5:2, 1:7:2] = True
    assert torch.all(scale_backing[~active_scale] == 77.0)

    ref_state = torch.zeros(6, 2, 3, d_state, dtype=dtype, device="cuda")
    ref_scale = torch.ones(6, 2, 3, device="cuda")
    quantize_ssm_state(
        states_view.contiguous(),
        ref_state,
        ref_scale,
        dst_ids,
        source_indices=src_ids,
    )
    assert torch.equal(_bytes(state_view[[2, 4]]), _bytes(ref_state[[2, 4]]))
    assert torch.equal(scale_view[[2, 4]], ref_scale[[2, 4]])

    read_ids = torch.tensor([4, 2, -1, 4], dtype=torch.int32, device="cuda")
    has_init = torch.tensor([True, True, True, False], device="cuda")
    out_strided = dequantize_ssm_state(state_view, scale_view, read_ids, has_init)
    out_ref = dequantize_ssm_state(ref_state, ref_scale, read_ids, has_init)
    assert torch.equal(out_strided, out_ref)


@pytest.mark.parametrize(
    ("dtype", "philox_rounds"),
    [(torch.int8, 0), (torch.float8_e4m3fn, 0), (torch.int8, 5)],
)
@pytest.mark.skipif(not HAS_FLASHINFER, reason="flashinfer not installed")
def test_shared_graph_mixed_flush_checkpoint_bytes(dtype, philox_rounds):
    """Dispatch two graph flushes with changing scales and unchanged other slots."""
    _require_cuda()
    from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
        quantize_ssm_state,
    )

    initialize_mamba_ssu_backend(
        MambaConfig(backend=MambaBackendEnum.FLASHINFER),
        _kv_cache_config_with_ssu(),
        use_replayssm=True,
    )
    source, factors = _source(dtype)
    # Each flush adds qmax to the row maximum. Payloads 12 -> 6 -> 4 are exact.
    source[..., :-1] *= 12
    source[0].zero_()
    qmax = 127 if dtype == torch.int8 else 448
    payload = torch.zeros_like(source, dtype=dtype, device="cuda")
    scale = torch.ones(3, 16, 64, device="cuda")
    quantize_ssm_state(
        source.cuda(), payload, scale, torch.tensor([-1, 1, 2], device="cuda")
    )
    initial_payload, initial_scale = payload.clone(), scale.clone()
    x = (
        (qmax * factors / 16)
        .cuda()
        .to(torch.bfloat16)[None, None]
        .expand(3, 1, -1, -1)
        .contiguous()
    )
    b = torch.zeros(3, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    b[..., -1] = 1
    x_cache = x[:, 0, :, None].expand(-1, -1, 17, -1).contiguous()
    b_cache = b[:, 0, :, None].expand(-1, -1, 17, -1).contiguous()
    dt_cache = torch.ones(3, 16, 17, device="cuda")
    out = torch.empty_like(x)
    args = dict(
        state=payload,
        state_scale=scale,
        x_cache=x_cache,
        B_cache=b_cache,
        dt_cache=dt_cache,
        ring_start=torch.zeros(3, device="cuda", dtype=torch.int32),
        prev_num_accepted_tokens=torch.tensor(
            [0, 0, 16], device="cuda", dtype=torch.int32
        ),
        x=x,
        dt=torch.ones(3, 1, 16, 1, device="cuda", dtype=torch.bfloat16).expand(
            -1, -1, -1, 64
        ),
        A=torch.zeros(16, 1, 1, device="cuda").expand(-1, 64, 128),
        B=b,
        C=b,
        out=out,
        state_batch_indices=torch.tensor([2, 1, NULL_BLOCK_ID], device="cuda"),
        enable_stochastic_rounding=bool(philox_rounds),
        stochastic_rounding_philox_rounds=philox_rounds,
    )
    selective_state_update_replayssm_flashinfer(**args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selective_state_update_replayssm_flashinfer(**args)
    payload.copy_(initial_payload)
    scale.copy_(initial_scale)
    for iteration in range(1, 3):
        graph.replay()
        expected = source.clone()
        expected[2, ..., -1] += iteration * qmax * factors
        _assert_rows(expected, payload, scale)
        torch.testing.assert_close(
            scale[2].cpu(), (iteration + 1) * factors, rtol=0, atol=0
        )
        expected_out = torch.stack(
            (
                (1 + iteration + 1 / 16) * qmax * factors,
                (1 + 1 / 16) * qmax * factors,
            )
        ).to(torch.bfloat16)
        assert torch.equal(out[:2, 0].cpu(), expected_out)


@pytest.mark.parametrize("ssm_dtype", ["fp8", "int8"])
@pytest.mark.parametrize("use_replayssm_trackers", [False, True])
def test_mamba2_8bit_state_copies_scale_page(ssm_dtype, use_replayssm_trackers):
    """The FP32 scale page follows the 8-bit SSM state and moves with it."""
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
    from vllm.model_executor.layers.mamba.mamba_utils import (
        get_conv_copy_spec,
        get_temporal_copy_spec,
    )

    shapes = MambaStateShapeCalculator.mamba2_state_shape(
        tp_world_size=1,
        intermediate_size=16 * 64,
        n_groups=1,
        num_heads=16,
        head_dim=64,
        state_size=128,
        conv_kernel=4,
        mamba_ssm_cache_dtype=ssm_dtype,
    )
    dtypes = MambaStateDtypeCalculator.mamba2_state_dtype(
        torch.bfloat16, "auto", ssm_dtype
    )
    if use_replayssm_trackers:
        shapes = MambaStateShapeCalculator.append_replayssm_ring(
            base_shapes=shapes,
            n_groups=1,
            tp_world_size=1,
            logical_window=16,
            backend=MambaBackendEnum.FLASHINFER,
        )
        dtypes = MambaStateDtypeCalculator.append_replayssm_ring(dtypes, torch.bfloat16)
    spec = MambaSpec(block_size=16, shapes=shapes, dtypes=dtypes)
    layer = MambaMixer2.__new__(MambaMixer2)
    layer.use_replayssm_trackers = use_replayssm_trackers
    copy_funcs = {
        MambaAttentionBackendEnum.MAMBA2: (get_conv_copy_spec, get_temporal_copy_spec)
    }

    funcs = _get_mamba_gpu_state_copy_funcs(spec, layer, copy_funcs)
    assert len(funcs) == len(spec.shapes) == (7 if use_replayssm_trackers else 3)
    assert spec.dtypes[1].itemsize == 1
    assert spec.shapes[2] == (16, 64) and spec.dtypes[2] == torch.float32
    assert funcs[2] is get_temporal_copy_spec
