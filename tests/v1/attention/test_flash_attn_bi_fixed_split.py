# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm.envs as envs
import vllm.v1.attention.backends.flash_attn as fa_mod
import vllm.vllm_flash_attn.flash_attn_interface as fa_iface
from vllm.config import set_current_vllm_config
from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import KVQuantMode
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    init_workspace_manager,
    lock_workspace,
    reset_workspace_manager,
)


def _make_vllm_config(
    *,
    max_model_len: int = 32768,
    max_num_seqs: int = 512,
    max_cg_size: int = 512,
    full_cg: bool = True,
    num_heads: int = 32,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            dtype=torch.bfloat16,
            is_encoder_decoder=False,
            is_multimodal_model=False,
            is_mm_prefix_lm=False,
            rswa_window=None,
            get_num_attention_heads=lambda _pc: num_heads,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            decode_context_parallel_size=1,
            dcp_comm_backend="a2a",
        ),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max(max_cg_size, 512),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: full_cg),
            max_cudagraph_capture_size=max_cg_size,
            static_forward_context={},
        ),
        attention_config=SimpleNamespace(
            flash_attn_max_num_splits_for_cuda_graph=32,
        ),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        speculative_config=None,
    )


def _fake_op(arg_names: list[str]):
    args = [SimpleNamespace(name=n) for n in arg_names]
    return SimpleNamespace(
        default=SimpleNamespace(_schema=SimpleNamespace(arguments=args))
    )


def test_fa3_fixed_split_schema_and_kwargs_decoupled_from_231(monkeypatch) -> None:
    # 1. Schema probe rejects stock and #231-only, accepts #224 with or without #231.
    cases = [
        (["sm_margin"], ["cp_tot_seqused_k"], False),
        (
            ["sm_margin", "batch_invariant"],
            ["cp_tot_seqused_k", "batch_invariant"],
            False,
        ),
        (
            ["sm_margin", "fixed_split_size"],
            ["cp_tot_seqused_k", "out_accum", "softmax_lse_accum", "fixed_split_size"],
            True,
        ),
        (
            ["sm_margin", "batch_invariant", "fixed_split_size"],
            [
                "cp_tot_seqused_k",
                "batch_invariant",
                "out_accum",
                "softmax_lse_accum",
                "fixed_split_size",
            ],
            True,
        ),
    ]
    for meta_names, fwd_names, expected in cases:
        fake_fa3 = SimpleNamespace(
            get_scheduler_metadata=_fake_op(meta_names),
            fwd=_fake_op(fwd_names),
        )
        monkeypatch.setattr(torch.ops, "_vllm_fa3_C", fake_fa3, raising=False)
        assert fa_mod._fa3_supports_fixed_split() is expected

    # 2. Wrapper forwards fixed_split_size/split_workspace purely as kwargs,
    #    never coupling batch_invariant or positional tails.
    calls: list[tuple[str, int, dict]] = []

    def fake_meta(*args, **kwargs):
        calls.append(("meta", len(args), kwargs))
        return torch.zeros(1, dtype=torch.int32)

    def fake_fwd(*args, **kwargs):
        calls.append(("fwd", len(args), kwargs))
        return (args[6], torch.empty(1), None, None)

    monkeypatch.setattr(
        torch.ops,
        "_vllm_fa3_C",
        SimpleNamespace(get_scheduler_metadata=fake_meta, fwd=fake_fwd),
        raising=False,
    )
    seqlens = torch.tensor([16], dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    q = torch.empty(1, 2, 128, dtype=torch.bfloat16)
    out = torch.empty_like(q)

    fa_iface.get_scheduler_metadata(1, 1, 16, 2, 2, 128, seqlens)
    fa_iface.get_scheduler_metadata(1, 1, 16, 2, 2, 128, seqlens, fixed_split_size=1024)
    fa_iface.flash_attn_varlen_func(
        q, q, q, 1, cu_q, 16, seqused_k=seqlens, out=out, fa_version=3
    )
    ws = (torch.empty(2, 2, 1, 128), torch.empty(2, 2, 1))
    fa_iface.flash_attn_varlen_func(
        q,
        q,
        q,
        1,
        cu_q,
        16,
        seqused_k=seqlens,
        out=out,
        fa_version=3,
        split_workspace=ws,
        fixed_split_size=1024,
    )

    assert calls[0] == ("meta", 23, {})
    assert calls[1] == ("meta", 23, {"fixed_split_size": 1024})
    assert calls[2] == ("fwd", 37, {})
    assert calls[3][0] == "fwd" and calls[3][1] == 37
    assert calls[3][2] == {
        "out_accum": ws[0],
        "softmax_lse_accum": ws[1],
        "fixed_split_size": 1024,
    }


@pytest.mark.parametrize(
    (
        "max_model_len",
        "max_num_seqs",
        "max_cg_size",
        "num_heads",
        "headdim",
        "expected",
    ),
    [
        # Default max_num_seqs=1024 > 992 must disable engine-wide (no >992 flip).
        (32768, 1024, 512, 32, 128, (0, 0)),
        # Within batch limit and 512 MiB workspace cap (258 MiB).
        (32768, 512, 512, 32, 128, (1024, 32)),
        # Llama-3.1-8B 128K at cg=512 (~1.01 GiB > 512 MiB): fails closed.
        (131072, 512, 512, 32, 128, (0, 0)),
        # Ceiling 256 splits / head_size=256 (~8.0 GiB > 512 MiB): fails closed.
        (262144, 512, 512, 64, 256, (0, 0)),
        # 128K fits under 512 MiB when capture size is bounded (258 MiB at cg=128).
        (131072, 64, 128, 32, 128, (1024, 128)),
    ],
)
def test_bi_fixed_split_batch_and_workspace_caps(
    monkeypatch,
    max_model_len: int,
    max_num_seqs: int,
    max_cg_size: int,
    num_heads: int,
    headdim: int,
    expected: tuple[int, int],
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(fa_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        fa_mod.current_platform,
        "is_device_capability",
        lambda cap: cap == (9, 0),
    )
    monkeypatch.setattr(fa_mod, "_fa3_supports_fixed_split", lambda: True)

    cfg = _make_vllm_config(
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_cg_size=max_cg_size,
        num_heads=num_heads,
    )
    assert (
        fa_mod._resolve_bi_fixed_split(
            cfg,
            fa_versions={3},
            dcp_world_size=1,
            num_heads_q=num_heads,
            headdim=headdim,
            head_size_v=headdim,
            block_size=16,
            kv_cache_is_bf16=True,
        )
        == expected
    )


def test_bi_split_workspace_prereserved_in_profile_run_and_no_ws_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(fa_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        fa_mod.current_platform,
        "is_device_capability",
        lambda cap: cap == (9, 0),
    )
    monkeypatch.setattr(fa_mod, "_fa3_supports_fixed_split", lambda: True)
    monkeypatch.setattr(fa_mod, "get_flash_attn_version", lambda **_kw: 3)
    monkeypatch.setattr(
        fa_mod,
        "get_scheduler_metadata",
        lambda **_kw: torch.zeros(5, dtype=torch.int32),
        raising=False,
    )

    # Small shapes (~8 KiB) to exercise real CPU WorkspaceManager end-to-end.
    cfg = _make_vllm_config(
        max_model_len=2048, max_num_seqs=4, max_cg_size=4, full_cg=True, num_heads=2
    )
    kv_spec = SimpleNamespace(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        kv_quant_mode=KVQuantMode.NONE,
        dcp_sharded=False,
    )
    common_md = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([1500, 1500], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=1500,
        block_table_tensor=torch.zeros((2, 128), dtype=torch.int32),
        slot_mapping=torch.zeros(2, dtype=torch.int64),
        causal=True,
    )

    reset_workspace_manager()
    try:
        # 1. With WorkspaceManager initialized (2 DBO ubatches): profile_run()
        #    (attn_metadata=None) + reserve_ubatch_workspaces() pre-size before lock.
        init_workspace_manager(torch.device("cpu"), num_ubatches=2)
        with set_current_vllm_config(cfg):
            impl = fa_mod.FlashAttentionImpl(
                num_heads=2,
                head_size=128,
                scale=1.0,
                num_kv_heads=2,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
                attn_type=AttentionType.DECODER,
            )
        dummy = torch.zeros((2, 2, 128), dtype=torch.bfloat16)
        impl.forward(None, dummy, dummy, dummy, dummy, None, dummy)

        ws_mgr = current_workspace_manager()
        ws_mgr.reserve_ubatch_workspaces(lane=0)
        assert ws_mgr._workspace_size_bytes(ws_mgr._current_workspaces[0]) > 0
        assert ws_mgr._workspace_size_bytes(ws_mgr._current_workspaces[1]) == (
            ws_mgr._workspace_size_bytes(ws_mgr._current_workspaces[0])
        )

        # Lock workspace before building metadata: build() must not grow workspace.
        lock_workspace()
        with (
            patch.object(fa_mod, "get_layers_from_vllm_config", return_value={}),
            patch.object(fa_mod, "get_num_attention_heads_from_layers", return_value=2),
            patch.object(fa_mod, "_get_sliding_window_configs", return_value=set()),
        ):
            builder = fa_mod.FlashAttentionMetadataBuilder(
                kv_cache_spec=kv_spec,
                layer_names=[],
                vllm_config=cfg,
                device=torch.device("cpu"),
            )
            md = builder.build(0, common_md)
        assert md.fixed_split_size == 1024
        assert md.max_num_splits == 2
        assert md.split_workspace is not None
        assert md.split_workspace[0].shape == (2, 2, 4, 128)
        assert md.split_workspace[1].shape == (2, 2, 4)

        # 2. Without WorkspaceManager initialized: profile_run, __init__, and build()
        #    all succeed cleanly via direct allocation fallback.
        reset_workspace_manager()
        impl.forward(None, dummy, dummy, dummy, dummy, None, dummy)
        with (
            patch.object(fa_mod, "get_layers_from_vllm_config", return_value={}),
            patch.object(fa_mod, "get_num_attention_heads_from_layers", return_value=2),
            patch.object(fa_mod, "_get_sliding_window_configs", return_value=set()),
        ):
            builder2 = fa_mod.FlashAttentionMetadataBuilder(
                kv_cache_spec=kv_spec,
                layer_names=[],
                vllm_config=cfg,
                device=torch.device("cpu"),
            )
            md2 = builder2.build(0, common_md)
        assert md2.split_workspace is not None
        assert md2.split_workspace[0].shape == (2, 2, 4, 128)
    finally:
        reset_workspace_manager()
