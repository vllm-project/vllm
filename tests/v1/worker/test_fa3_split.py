# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest
import torch

import vllm.envs as envs
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.attention import AttentionConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.usage.usage_lib import UsageContext
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends import flash_attn as flash_attn_mod
from vllm.v1.attention.backends.fa3_split import (
    FA3_MAX_DETERMINISTIC_SPLITS,
    FA3_MAX_DYNAMIC_SPLIT_REQUESTS,
    get_split_workspace,
    prepare_deterministic_split_workspace,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states import default as default_state_mod
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager


class _DummyPPGroup:
    is_first_rank = True
    is_last_rank = True


def _make_split_vllm_config(
    *,
    cudagraph_mode: CUDAGraphMode,
    max_model_len: int = 2048,
    stride: int | None = 512,
    decode_request_sizes: list[int] | None = None,
    prefill_token_sizes: list[int] | None = None,
    enable_jit_warmup: bool = True,
) -> VllmConfig:
    comp_kwargs: dict[str, object] = {
        "cudagraph_mode": cudagraph_mode,
        "max_cudagraph_capture_size": 8,
    }
    if decode_request_sizes is not None:
        comp_kwargs["max_decode_cudagraph_capture_requests"] = 4
        comp_kwargs["decode_cudagraph_capture_request_sizes"] = decode_request_sizes
    if prefill_token_sizes is not None:
        comp_kwargs["prefill_cudagraph_capture_token_sizes"] = prefill_token_sizes
    return VllmConfig(
        model_config=ModelConfig(
            max_model_len=max_model_len,
            skip_tokenizer_init=True,
        ),
        parallel_config=ParallelConfig(),
        cache_config=CacheConfig(),
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=16,
            max_model_len=max_model_len,
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(**comp_kwargs),
        attention_config=AttentionConfig(deterministic_attention_split_stride=stride),
        kernel_config=KernelConfig(enable_jit_warmup=enable_jit_warmup),
    )


def _make_common_attn_metadata(
    seq_lens: list[int],
    *,
    num_actual_tokens: int = 2,
    max_query_len: int = 1,
) -> CommonAttentionMetadata:
    return CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 1, num_actual_tokens], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, num_actual_tokens], dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=num_actual_tokens,
        max_query_len=max_query_len,
        max_seq_len=max(seq_lens),
        block_table_tensor=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.zeros(num_actual_tokens, dtype=torch.int64),
        causal=True,
    )


def test_get_split_workspace_shapes() -> None:
    init_workspace_manager(torch.device("cpu"))
    try:
        output, lse = get_split_workspace(
            num_splits=4, num_tokens=16, num_heads=4, head_size=128
        )
        assert output.shape == (4, 4, 16, 128)
        assert lse.shape == (4, 4, 16)
        assert output.dtype == torch.float32
        assert lse.dtype == torch.float32
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize(
    ("cg_mode", "varlen_decode", "dispatch_kwargs", "expect_full"),
    [
        (
            CUDAGraphMode.FULL_DECODE_ONLY,
            False,
            {"num_reqs": 2, "num_tokens": 2, "uniform_token_count": 1},
            True,
        ),
        (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            False,
            {"num_reqs": 2, "num_tokens": 2, "uniform_token_count": 1},
            True,
        ),
        (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            False,
            {"num_reqs": 2, "num_tokens": 4, "uniform_token_count": None},
            False,
        ),
        (
            CUDAGraphMode.FULL,
            False,
            {"num_reqs": 2, "num_tokens": 2, "uniform_token_count": 1},
            True,
        ),
        (
            CUDAGraphMode.FULL,
            False,
            {"num_reqs": 2, "num_tokens": 4, "uniform_token_count": None},
            True,
        ),
        (
            CUDAGraphMode.FULL_DECODE_ONLY,
            True,
            {
                "num_reqs": 2,
                "num_tokens": 2,
                "uniform_token_count": None,
                "max_query_len": 2,
            },
            True,
        ),
    ],
)
def test_cudagraph_manager_dual_capture_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    cg_mode: CUDAGraphMode,
    varlen_decode: bool,
    dispatch_kwargs: dict[str, int | None],
    expect_full: bool,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: _DummyPPGroup())
    monkeypatch.setattr(
        cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: None,
    )

    decode_lens = {1: 4, 2: 4} if varlen_decode else {1: 4}
    vllm_config = _make_split_vllm_config(
        cudagraph_mode=cg_mode,
        max_model_len=2048,
        stride=512,
        decode_request_sizes=[1, 2, 4],
        prefill_token_sizes=[1, 2, 4, 8],
    )

    manager = CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=cg_mode,
        decode_query_lens=decode_lens,
        varlen_decode=varlen_decode,
        decode_request_sizes=[1, 2, 4],
    )
    manager._graphs_captured = True

    full_descs = manager._capture_descs[CUDAGraphMode.FULL]
    unsplit_shapes = {
        (d.num_reqs, d.num_tokens, d.uniform_token_count, d.max_query_len)
        for d in full_descs
        if not d.split_attention
    }
    split_shapes = {
        (d.num_reqs, d.num_tokens, d.uniform_token_count, d.max_query_len)
        for d in full_descs
        if d.split_attention
    }
    assert unsplit_shapes and unsplit_shapes == split_shapes

    unsplit = manager.dispatch(
        num_active_loras=0, split_attention=False, **dispatch_kwargs
    )
    assert unsplit.split_attention is False
    expected_mode = CUDAGraphMode.FULL if expect_full else CUDAGraphMode.PIECEWISE
    assert unsplit.cg_mode == expected_mode

    split = manager.dispatch(
        num_active_loras=0, split_attention=True, **dispatch_kwargs
    )
    assert split.cg_mode == expected_mode
    assert split.split_attention is expect_full


def test_cudagraph_manager_skips_dual_graphs_when_max_model_len_within_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: _DummyPPGroup())
    monkeypatch.setattr(
        cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: None,
    )

    vllm_config = _make_split_vllm_config(
        cudagraph_mode=CUDAGraphMode.FULL,
        max_model_len=512,
        stride=512,
        decode_request_sizes=[1, 2, 4],
        prefill_token_sizes=[1, 2, 4, 8],
    )
    manager = CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
        decode_request_sizes=[1, 2, 4],
    )
    manager._graphs_captured = True

    assert not manager._dual_fa3_split_graphs
    assert all(
        not d.split_attention for d in manager._capture_descs[CUDAGraphMode.FULL]
    )
    desc = manager.dispatch(
        num_reqs=2,
        num_tokens=2,
        uniform_token_count=1,
        num_active_loras=0,
        split_attention=True,
    )
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.split_attention is False


@pytest.mark.parametrize("stride", [512, 1024, 2048])
def test_deterministic_split_stride_caps_default_max_num_seqs_and_validates(
    monkeypatch: pytest.MonkeyPatch, stride: int
) -> None:
    args = EngineArgs(deterministic_attention_split_stride=stride)
    monkeypatch.setattr(
        args,
        "get_batch_defaults",
        lambda _world_size: (
            {UsageContext.OPENAI_API_SERVER: 8192},
            {UsageContext.OPENAI_API_SERVER: 1024},
        ),
    )
    model_config = ModelConfig(max_model_len=2048, skip_tokenizer_init=True)
    args._set_default_max_num_seqs_and_batched_tokens_args(
        UsageContext.OPENAI_API_SERVER,
        model_config,
        ParallelConfig(),
    )
    assert args.max_num_seqs == FA3_MAX_DYNAMIC_SPLIT_REQUESTS

    with pytest.raises(ValueError, match="at most 992 padded requests"):
        VllmConfig(
            model_config=model_config,
            parallel_config=ParallelConfig(),
            cache_config=CacheConfig(),
            scheduler_config=SchedulerConfig(
                max_num_seqs=FA3_MAX_DYNAMIC_SPLIT_REQUESTS + 1,
                max_num_batched_tokens=2048,
                max_model_len=2048,
                is_encoder_decoder=False,
            ),
            attention_config=AttentionConfig(
                deterministic_attention_split_stride=stride
            ),
        )


def test_deterministic_split_stride_rejects_too_many_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    model_config = ModelConfig(max_model_len=200000, skip_tokenizer_init=True)
    with pytest.raises(ValueError, match="at most 256 splits"):
        VllmConfig(
            model_config=model_config,
            parallel_config=ParallelConfig(),
            cache_config=CacheConfig(),
            scheduler_config=SchedulerConfig(
                max_num_seqs=4,
                max_num_batched_tokens=2048,
                max_model_len=200000,
                is_encoder_decoder=False,
            ),
            attention_config=AttentionConfig(deterministic_attention_split_stride=512),
        )


def test_default_model_state_capture_caps_unsplit_max_seq_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    recorded_max_seq_lens: list[int] = []

    def fake_build_attn_metadata(**kwargs: Any) -> dict[str, Any]:
        recorded_max_seq_lens.append(kwargs["max_seq_len"])
        return {}

    monkeypatch.setattr(default_state_mod, "build_attn_metadata", fake_build_attn_metadata)

    vllm_config = _make_split_vllm_config(
        cudagraph_mode=CUDAGraphMode.FULL,
        max_model_len=2048,
        stride=512,
        enable_jit_warmup=False,
    )
    state = DefaultModelState.__new__(DefaultModelState)
    state.vllm_config = vllm_config
    state.model_config = vllm_config.model_config
    state.scheduler_config = vllm_config.scheduler_config
    state.mm_prefix_ranges = None

    buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    input_batch = InputBatch.make_dummy(2, 2, buffers, max_query_len=1)
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer.0"],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=2,
                    head_size=128,
                    dtype=torch.bfloat16,
                ),
            )
        ],
    )

    state.prepare_attn(
        input_batch,
        CUDAGraphMode.FULL,
        (torch.zeros((2, 4), dtype=torch.int32),),
        torch.zeros((1, 2), dtype=torch.int64),
        [],
        kv_cfg,
        for_capture=True,
        split_attention=False,
    )
    state.prepare_attn(
        input_batch,
        CUDAGraphMode.FULL,
        (torch.zeros((2, 4), dtype=torch.int32),),
        torch.zeros((1, 2), dtype=torch.int64),
        [],
        kv_cfg,
        for_capture=True,
        split_attention=True,
    )
    assert recorded_max_seq_lens == [512, 2048]


@pytest.mark.parametrize("head_size", [128, 256])
def test_flash_attn_metadata_builder_fixed_stride_splits(
    monkeypatch: pytest.MonkeyPatch, head_size: int
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(flash_attn_mod, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(
        flash_attn_mod,
        "get_dcp_world_size_and_rank",
        lambda _sharded: (1, 0),
    )
    monkeypatch.setattr(
        flash_attn_mod,
        "_get_sliding_window_configs",
        lambda _cfg: {(-1, -1)},
    )
    monkeypatch.setattr(
        flash_attn_mod,
        "get_num_attention_heads_from_layers",
        lambda _cfg, _layers: 4,
    )

    recorded_sched_calls: list[dict[str, object]] = []

    def fake_sched_meta(**kwargs: object) -> torch.Tensor:
        recorded_sched_calls.append(kwargs)
        return torch.ones(4, dtype=torch.int32)

    monkeypatch.setattr(
        flash_attn_mod,
        "get_scheduler_metadata",
        fake_sched_meta,
        raising=False,
    )
    init_workspace_manager(torch.device("cpu"))
    try:
        vllm_config = _make_split_vllm_config(
            cudagraph_mode=CUDAGraphMode.FULL,
            max_model_len=2048,
            stride=512,
            enable_jit_warmup=False,
        )
        # VllmConfig.__post_init__ clears cudagraph_mode when running on CPU;
        # restore FULL capture settings to exercise the CUDA-graph split branch.
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        vllm_config.compilation_config.max_cudagraph_capture_size = 8
        spec = AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        builder = flash_attn_mod.FlashAttentionMetadataBuilder(
            spec, ["layer.0"], vllm_config, torch.device("cpu")
        )

        # Short batch (kv <= stride): unsplit fast path, fixed_split_size still set.
        meta_short = builder.build(
            0, _make_common_attn_metadata([256, 256], num_actual_tokens=2)
        )
        assert meta_short.fixed_split_size == 512
        assert meta_short.max_num_splits == 1
        assert meta_short.max_seq_len == 512
        assert meta_short.split_workspace is None
        assert recorded_sched_calls == []

        # Long CG-eligible batch (kv > stride, tokens <= token_cap): AOT + persistent workspace.
        meta_cg_split = builder.build(
            0, _make_common_attn_metadata([256, 700], num_actual_tokens=2)
        )
        assert meta_cg_split.fixed_split_size == 512
        assert meta_cg_split.max_num_splits == 4
        assert meta_cg_split.max_seq_len == 2048
        assert meta_cg_split.split_workspace is not None
        assert meta_cg_split.split_workspace[0].shape == (4, 4, 8, head_size)
        assert len(recorded_sched_calls) == 1
        assert recorded_sched_calls[0]["fixed_split_size"] == 512

        # Eager prefill batch exceeding CG token_cap: transient split without CG workspace.
        meta_eager_split = builder.build(
            0,
            _make_common_attn_metadata(
                [256, 700], num_actual_tokens=16, max_query_len=16
            ),
        )
        assert meta_eager_split.fixed_split_size == 512
        assert meta_eager_split.max_num_splits == 2
        assert meta_eager_split.max_seq_len == 700
        assert meta_eager_split.split_workspace is None
        assert len(recorded_sched_calls) == 1
    finally:
        reset_workspace_manager()


def test_prepare_deterministic_split_workspace_validates_and_allocates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends import fa3_split as fa3_split_mod

    vllm_config = _make_split_vllm_config(
        cudagraph_mode=CUDAGraphMode.FULL,
        max_model_len=2048,
        stride=512,
        enable_jit_warmup=False,
    )
    vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    vllm_config.compilation_config.max_cudagraph_capture_size = 8

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    fake_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda cap: cap == (9, 0),
    )
    monkeypatch.setattr("vllm.platforms.current_platform", fake_platform)

    expected_num_heads = vllm_config.model_config.get_num_attention_heads(
        vllm_config.parallel_config
    )
    fake_impl = flash_attn_mod.FlashAttentionImpl.__new__(
        flash_attn_mod.FlashAttentionImpl
    )
    fake_impl.vllm_flash_attn_version = 3
    fake_impl.attn_type = AttentionType.DECODER
    fake_impl.head_size = 128
    fake_impl.num_heads = expected_num_heads
    fake_impl.sliding_window = (-1, -1)
    fake_impl.logits_soft_cap = 0
    fake_impl.sinks = None

    monkeypatch.setattr(
        "vllm.config.vllm.get_layers_from_vllm_config",
        lambda _cfg, _cls: {"layer.0": SimpleNamespace(impl=fake_impl)},
    )
    fake_schema = SimpleNamespace(
        arguments=[SimpleNamespace(name="fixed_split_size")]
    )
    fake_op = SimpleNamespace(default=SimpleNamespace(_schema=fake_schema))
    monkeypatch.setattr(
        torch.ops,
        "_vllm_fa3_C",
        SimpleNamespace(get_scheduler_metadata=fake_op, fwd=fake_op),
        raising=False,
    )

    recorded_allocs: list[tuple[int, int, int, int]] = []

    def fake_get_ws(
        num_splits: int, num_tokens: int, num_heads: int, head_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        recorded_allocs.append((num_splits, num_tokens, num_heads, head_size))
        return torch.empty(0), torch.empty(0)

    monkeypatch.setattr(fa3_split_mod, "get_split_workspace", fake_get_ws)

    prepare_deterministic_split_workspace(vllm_config)
    assert recorded_allocs == [(4, 8, expected_num_heads, 128)]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Requires Hopper SM90 CUDA GPU",
)
def test_fa3_split_fixed_stride_prefill_eq_decode_and_external_workspace() -> None:
    """Verify fixed-stride prefill == decode and external workspace on SM90."""
    from vllm.vllm_flash_attn import flash_attn_interface as fa

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_size = 32, 8, 128
    block_size = 64
    stride = 512
    seqlens = [200, 1400, 1700, 2200]
    max_seqlen_k = 4096

    torch.manual_seed(0)
    max_blocks_per_req = (max_seqlen_k + block_size - 1) // block_size
    num_blocks = len(seqlens) * max_blocks_per_req
    k_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_size), dtype=dtype, device=device
    )
    v_cache = torch.randn_like(k_cache)
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        len(seqlens), max_blocks_per_req
    )
    q = torch.randn((len(seqlens), num_heads, head_size), dtype=dtype, device=device)
    cu_seqlens_q = torch.arange(len(seqlens) + 1, dtype=torch.int32, device=device)
    seqused_k = torch.tensor(seqlens, dtype=torch.int32, device=device)

    def _run_fa3(
        q_in: torch.Tensor,
        cu_q: torch.Tensor,
        sk: torch.Tensor,
        bt: torch.Tensor,
        *,
        max_q: int = 1,
        max_k: int = max_seqlen_k,
        num_splits: int = 0,
        fixed_split_size: int = stride,
        split_workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        sched_meta = fa.get_scheduler_metadata(
            batch_size=int(sk.numel()),
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            num_heads_q=num_heads,
            num_heads_kv=num_kv_heads,
            headdim=head_size,
            cache_seqlens=sk,
            qkv_dtype=dtype,
            cu_seqlens_q=cu_q,
            page_size=block_size,
            causal=True,
            num_splits=num_splits,
            fixed_split_size=fixed_split_size,
        )
        return fa.flash_attn_varlen_func(
            q_in,
            k_cache,
            v_cache,
            max_seqlen_q=max_q,
            cu_seqlens_q=cu_q,
            max_seqlen_k=max_k,
            seqused_k=sk,
            causal=True,
            block_table=bt,
            scheduler_metadata=sched_meta,
            num_splits=num_splits,
            fa_version=3,
            split_workspace=split_workspace,
            fixed_split_size=fixed_split_size,
        )

    # 1. Poisoned large-capacity external workspace matches single-request replay bitwise.
    num_splits = max_seqlen_k // stride
    cap = 256
    out_accum = torch.full(
        (num_splits, num_heads, cap, head_size),
        1234.5,
        dtype=torch.float32,
        device=device,
    )
    lse_accum = torch.full(
        (num_splits, num_heads, cap),
        1234.5,
        dtype=torch.float32,
        device=device,
    )
    split_out = _run_fa3(
        q,
        cu_seqlens_q,
        seqused_k,
        block_table,
        num_splits=num_splits,
        split_workspace=(out_accum, lse_accum),
    )
    out_1 = _run_fa3(
        q[2:3],
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        seqused_k[2:3],
        block_table[2:3],
        num_splits=num_splits,
        split_workspace=(out_accum, lse_accum),
    )
    assert torch.equal(split_out[2:3], out_1)

    # 2. Unsplit (kv <= stride) matches split (num_splits > 1) bitwise including -0.0f.
    unsplit_short = _run_fa3(
        q[0:1],
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        seqused_k[0:1],
        block_table[0:1],
        max_k=stride,
        num_splits=1,
    )
    assert torch.equal(split_out[0:1].view(torch.uint16), unsplit_short.view(torch.uint16))

    # 3. Full prefill matches single-token decode at the same KV length bitwise.
    prefill_len = 1700
    q_full = torch.randn((prefill_len, num_heads, head_size), dtype=dtype, device=device)
    prefill_out = _run_fa3(
        q_full,
        torch.tensor([0, prefill_len], dtype=torch.int32, device=device),
        torch.tensor([prefill_len], dtype=torch.int32, device=device),
        block_table[2:3],
        max_q=prefill_len,
        max_k=prefill_len,
        num_splits=(prefill_len + stride - 1) // stride,
    )
    decode_last = _run_fa3(
        q_full[-1:],
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([prefill_len], dtype=torch.int32, device=device),
        block_table[2:3],
        max_q=1,
        max_k=prefill_len,
        num_splits=(prefill_len + stride - 1) // stride,
    )
    assert torch.equal(
        prefill_out[-1:].view(torch.uint16), decode_last.view(torch.uint16)
    )
