# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests: the trtllm-gen sparse MLA path's memory-profile reservation
and its LSE launches against the workspace's softmax-stats slab.

The profile run skips attention, and the metadata builders that allocate
trtllm-gen's workspace are created with the KV cache, after the profile. The
layers' profile pass (FlashInferMLASparseImpl.reserve_workspace) therefore
allocates the workspace and KV counters at their final size and claims one full
step's attention working set.

A launch that asks for LSE (the DCP path) runs in balanced row launches that
fit the slab; trtllm-gen carves the slab unchecked.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi

# A DCP prefill instance: 96 heads, TP4 = DCP4 (24 heads per rank),
# max_num_batched_tokens 32768, max_num_seqs 64, top-k 2048, fp8 cache.
_HEADS = 24
_TP = 4
_MNBT = 32768
_MNS = 64
_TOPK = 2048
# Per row of the kernel: bf16 output of 128 padded heads, int32 physical top-k.
_KERNEL_ROW = 128 * 512 * 2 + _TOPK * 4


def _impl(use_shardq: bool, dcp: int, num_heads: int = _HEADS):
    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=False,
        use_shardq=use_shardq,
        # Set by __init__: this layer's planner is not ShardQ v2.
        dcp_shardq_v2=False,
        dcp_path_max_rows=None,
        # Set by __init__: query heads other callers run prims_ts at.
        prims_ts_extra_heads=set(),
        num_heads=num_heads,
        dcp_world_size=dcp,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dtype="fp8",
        _topk_indices_buffer=SimpleNamespace(shape=(_MNBT + 1, _TOPK)),
    )
    return impl


def _config():
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=_MNBT, max_num_seqs=_MNS
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )


def _reserve(impl, tp: int = _TP):
    buffers, claims = [], []
    with (
        patch.object(fi, "get_current_vllm_config", return_value=_config()),
        patch.object(fi, "get_tensor_model_parallel_world_size", return_value=tp),
        patch.object(
            fi,
            "reserve_trtllm_gen_buffers",
            side_effect=lambda cfg, dev, dcp, *_: buffers.append(dcp),
        ),
        patch.object(fi.torch.accelerator, "current_device_index", return_value=0),
        patch.object(fi.torch, "empty", side_effect=lambda n, **_: claims.append(n)),
    ):
        impl.reserve_workspace()
    return buffers, claims


def _layer_query(heads: int) -> int:
    # bf16 (T, heads, 576) and its FP8 quantization.
    return _MNBT * heads * 576 * 3


def test_dcp_reserves_workspace_and_step_working_set():
    buffers, claims = _reserve(_impl(use_shardq=False, dcp=4))
    # The workspace (with the DCP softmax-stats slab) and the KV counters.
    assert buffers == [4]
    # A DCP-path step: output, top-k, the gathered (96 heads) and padded (128)
    # fp8 query, and the fp32 LSE.
    dcp = _MNBT * (_KERNEL_ROW + (96 + 128) * 576 + 128 * 4)
    assert claims == [_layer_query(_HEADS) + dcp]


def test_shardq_dcp_claims_the_larger_of_slice_and_dcp_step():
    """Without the DCP ShardQ step bound, a DCP step may take the DCP path
    whole, so the DCP-path step at max_num_batched_tokens rows dominates the
    rank's ShardQ token slice."""
    buffers, claims = _reserve(_impl(use_shardq=True, dcp=4))
    assert buffers == [4]
    shardq = (_MNBT // _TP + 2 * _MNS) * _KERNEL_ROW
    dcp = _MNBT * (_KERNEL_ROW + (96 + 128) * 576 + 128 * 4)
    assert dcp > shardq
    assert claims == [_layer_query(_HEADS) + dcp]


def test_tp_shardq_without_dcp_claims_rank_slice():
    """TP8 ShardQ at 12 heads per rank: a rank attends cdiv(T, 8) + 2 x 64
    tokens with all 96 heads (padded to 128); a head-sharded step attends T
    tokens with 12 heads (no padding, no LSE)."""
    buffers, claims = _reserve(_impl(use_shardq=True, dcp=1, num_heads=12), tp=8)
    assert buffers == [1]
    shardq = (_MNBT // 8 + 2 * _MNS) * _KERNEL_ROW
    head_sharded = _MNBT * (12 * 512 * 2 + _TOPK * 4)
    assert claims == [_layer_query(12) + max(shardq, head_sharded)]


def test_no_dcp_no_shardq_claims_one_step():
    buffers, claims = _reserve(_impl(use_shardq=False, dcp=1, num_heads=16))
    assert buffers == [1]
    assert claims == [_layer_query(16) + _MNBT * (16 * 512 * 2 + _TOPK * 4)]


def test_prims_ts_does_not_take_the_trtllm_gen_reservation():
    impl = _impl(use_shardq=False, dcp=1)
    with (
        patch.object(fi.FlashInferMLASparseImpl, "_reserve_trtllm_gen") as trtllm,
        patch.object(fi.FlashInferMLASparseImpl, "_get_prims_ts_plans"),
        patch.object(fi.torch, "empty"),
        patch.object(fi, "get_current_vllm_config", return_value=_config()),
        patch.object(fi, "get_tensor_model_parallel_world_size", return_value=_TP),
        patch.object(fi.torch.accelerator, "current_device_index", return_value=0),
    ):
        impl.use_prims_ts = True
        impl.prims_ts_buckets = (1024, 2048, 4096)
        impl.reserve_workspace()
    trtllm.assert_not_called()


def _buffers_config():
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=_MNBT),
        model_config=SimpleNamespace(get_num_attention_heads=lambda pc: _HEADS),
        parallel_config=None,
        # Stock DCP path (no row bound, no ShardQ v2): read by dcp_path_rows_bound.
        attention_config=SimpleNamespace(
            dcp_path_row_bound=False, dcp_prefill_layout="stock"
        ),
    )


def _allocate(monkeypatch, dcps):
    """Run reserve_trtllm_gen_buffers for each DCP size in `dcps` on a fresh
    workspace; returns the workspace allocations in bytes and the KV counter
    reservations."""
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    allocations, counters = [], []

    def zeros(n, **_):
        allocations.append(n)
        return SimpleNamespace(numel=lambda: n)

    monkeypatch.setattr(fi, "_fi_sparse_workspace", None)
    with (
        patch.object(fi.torch, "zeros", side_effect=zeros),
        patch.object(
            fi, "_reserve_kv_counters", side_effect=lambda *a: counters.append(a[1:])
        ),
    ):
        for dcp in dcps:
            fi.reserve_trtllm_gen_buffers(_buffers_config(), torch.device("cpu"), dcp)
    monkeypatch.setattr(fi, "_fi_sparse_workspace", None)
    return allocations, counters


def test_reserve_trtllm_gen_buffers_is_allocated_once(monkeypatch):
    """The profile pass sizes the workspace; the builders' later call reuses it."""
    allocations, counters = _allocate(monkeypatch, [4, 4])
    required = fi._required_workspace_bytes(4, _HEADS, _MNBT)
    assert allocations == [required]
    # 8 B x 128 padded heads x 32768 rows x 256 slots + 1 MiB + 394 MiB.
    assert required == 8 * 128 * _MNBT * 256 + (1 + 394) * 2**20
    # The KV counters cover every launch.
    assert counters == [(_MNBT, 128)] * 2


def test_reserve_trtllm_gen_buffers_without_dcp_reserves_counters_only(
    monkeypatch,
):
    allocations, counters = _allocate(monkeypatch, [1])
    assert allocations == []
    assert counters == [(_MNBT, _HEADS)]


@pytest.mark.parametrize("rows", [1, 255, 2048, 2303, 32768])
def test_lse_rows_capacity_inverts_the_workspace_size(rows, monkeypatch):
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    required = fi._required_workspace_bytes(4, _HEADS, rows)
    assert fi.trtllm_gen_lse_rows_capacity(required, 128) == rows
    assert fi.trtllm_gen_lse_rows_capacity(required - 1, 128) == rows - 1
    # No slab at all (no DCP): no LSE row fits.
    base = fi._DEFAULT_WORKSPACE_BUFFER_SIZE
    assert fi.trtllm_gen_lse_rows_capacity(base, 128) == 0


@pytest.mark.parametrize(
    "rows, cap, launches",
    [
        (1, 1024, [1]),
        (1024, 1024, [1024]),
        (1025, 1024, [513, 512]),
        (2047, 1024, [1024, 1023]),
        (2049, 1024, [683, 683, 683]),
        (8192, 1024, [1024] * 8),
        (8193, 1024, [911] * 8 + [905]),
        (70000, 65535, [35000, 35000]),
    ],
)
def test_lse_launch_rows_are_balanced(rows, cap, launches):
    step = fi.trtllm_gen_lse_launch_rows(rows, cap)
    sizes = [min(step, rows - s) for s in range(0, rows, step)]
    assert sizes == launches
    assert len(sizes) == -(-rows // cap)  # the fewest launches
    assert max(sizes) <= cap
    if len(sizes) > 1:
        # No small tail: every launch has about half the slab's rows or more.
        assert min(sizes) > cap // 2 - len(sizes)


class _Workspace:
    def __init__(self, nbytes: int):
        self.nbytes = nbytes

    def numel(self) -> int:
        return self.nbytes


def _mqa(rows: int, slab_rows: int, return_lse: bool):
    """Runs FlashInferMLASparseImpl._forward_mqa_kernel on CPU with the
    trtllm-gen launch faked, for `rows` query rows of 32 heads x DCP4 (128
    gathered heads, no padding) and a workspace whose slab holds `slab_rows`
    rows; returns the launches."""
    flashinfer_decode = pytest.importorskip("flashinfer.decode")

    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=False,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        is_nope_mla=False,
        need_to_return_lse_for_decode=return_lse,
        index_group=None,
        _workspace_buffer=_Workspace(fi._required_workspace_bytes(4, 32, slab_rows)),
        bmm1_scale=1.0,
        bmm2_scale=1.0,
    )
    launches = []
    q = torch.zeros(rows, 128, 576, dtype=torch.bfloat16)
    kv_cache = torch.zeros(4, 64, 576, dtype=torch.bfloat16)
    topk = torch.zeros(rows, _TOPK, dtype=torch.int32)
    seq_lens = torch.ones(rows, dtype=torch.int32)
    with (
        patch.object(fi, "_fi_sparse_kv_counters", None),
        patch.object(fi, "_finish_dcp_partials"),
        patch.object(
            flashinfer_decode,
            "trtllm_batch_decode_with_kv_cache_mla",
            side_effect=lambda **kw: launches.append(kw),
        ),
    ):
        impl._forward_mqa_kernel(
            q,
            kv_cache,
            topk,
            seq_lens,
            layer=None,
            block_size=64,
            is_decode=True,
        )
    return launches


def test_lse_launch_within_slab_runs_once(monkeypatch):
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    launches = _mqa(rows=16, slab_rows=16, return_lse=True)
    assert len(launches) == 1 and launches[0]["return_lse"]
    assert launches[0]["lse"].shape == (16, 128)


def test_lse_launch_beyond_slab_runs_in_balanced_slab_chunks(monkeypatch):
    """MQA rows beyond the slab launch in the fewest balanced row chunks that
    fit it, each writing its rows of the output and LSE."""
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    launches = _mqa(rows=40, slab_rows=16, return_lse=True)
    assert [len(kw["query"]) for kw in launches] == [14, 14, 12]
    assert all(kw["return_lse"] for kw in launches)
    out, lse = launches[0]["out"], launches[0]["lse"]
    for i, kw in enumerate(launches):
        assert kw["lse"].shape == (len(kw["query"]), 128)
        assert kw["lse"].data_ptr() == lse.data_ptr() + i * 14 * lse.stride(0) * 4
        assert kw["out"].data_ptr() == out.data_ptr() + i * 14 * out.stride(0) * 2
        assert kw["seq_lens"].shape == (len(kw["query"]),)
        assert kw["block_tables"].shape[0] == len(kw["query"])


def test_lse_launch_without_slab_raises(monkeypatch):
    """A workspace without a softmax-stats slab (not sized for DCP) cannot
    run any LSE launch."""
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    with pytest.raises(RuntimeError, match="no softmax-stats slab"):
        _mqa(rows=1, slab_rows=0, return_lse=True)


def test_launch_without_lse_ignores_slab(monkeypatch):
    """Launches without LSE use no slab, at any row count."""
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    launches = _mqa(rows=17, slab_rows=16, return_lse=False)
    assert len(launches) == 1 and not launches[0]["return_lse"]
