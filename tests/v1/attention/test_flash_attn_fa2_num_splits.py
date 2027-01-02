# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config.compilation import CUDAGraphMode as CG
from vllm.v1.attention.backends import flash_attn as fa


def test_fa2_batch_aware_num_splits(monkeypatch):
    import vllm.envs as envs

    mp, z, t, bf16 = monkeypatch.setattr, torch.zeros, torch.tensor, torch.bfloat16
    mp(fa.torch.cuda, "is_available", lambda: True)
    mp(fa.torch, "zeros", lambda *a, **k: z(*a, **{**k, "device": "cpu"}))
    mp(fa.torch, "tensor", lambda *a, **k: t(*a, **{**k, "device": "cpu"}))
    mp(fa, "current_platform", NS(is_cuda=lambda: True, is_xpu=lambda: False))

    def _b(**kw):
        g = kw.get
        kv, hd = g("kv", 2), g("hd", 128)
        spec = NS(
            block_size=16, num_kv_heads=kv, head_size=hd, dtype=bf16, dcp_sharded=0
        )
        cfg = MagicMock()
        cfg.model_config = NS(
            max_model_len=16384, rswa_window=g("rswa"), is_mm_prefix_lm=0
        )
        cfg.compilation_config.cudagraph_mode = g("cg", CG.FULL_AND_PIECEWISE)
        cfg.compilation_config.max_cudagraph_capture_size = g("max_cg", 64)
        cfg.attention_config = NS(flash_attn_max_num_splits_for_cuda_graph=g("cap", 32))
        cfg.scheduler_config.max_num_seqs = 64
        cfg.kernel_config.enable_jit_warmup = False
        sw, al = g("sw", (-1, -1)), g("alibi")
        impl = NS(
            vllm_flash_attn_version=g("fa", 2), sliding_window=sw, alibi_slopes=al
        )
        layer = NS(impl=impl, doc_range_segments=g("doc", False), replicates_q=0)
        mp(fa, "get_num_attention_heads_from_layers", lambda *_: g("q", 16))
        mp(fa, "get_layers_from_vllm_config", lambda *_: {"0": layer})
        mp(fa, "find_attention_impl_variant", lambda *_: impl)
        mp(fa, "get_dcp_world_size_and_rank", lambda *_: (g("dcp", 1), 0))
        props = NS(multi_processor_count=g("sm", 58))
        mp(fa.torch.cuda, "get_device_properties", lambda *_: props)
        return fa.FlashAttentionMetadataBuilder(spec, ["0"], cfg, torch.device("cuda"))

    def _m(n, qlen=1):
        spec = BatchSpec([16384] * n, [qlen] * n)
        return create_common_attn_metadata(spec, 16, torch.device("cpu"))

    for sm, exp in [
        (58, {1: 16, 2: 15, 4: 7, 8: 4, 16: 2, 24: 1, 32: 1}),
        (72, {1: 16, 2: 16, 4: 9, 8: 5, 16: 2, 24: 2, 32: 1}),
    ]:
        b = _b(sm=sm)
        assert {n: b.build(0, _m(n)).max_num_splits for n in exp} == exp
    assert _b(sm=72, cap=8).build(0, _m(1)).max_num_splits == 8
    assert _b(sm=72, cap=0).build(0, _m(1)).max_num_splits == 16
    assert _b().build(0, _m(2, 4)).max_num_splits == 0
    assert _b(max_cg=16).build(0, _m(32)).max_num_splits == 0
    fb = ({"q": 8, "kv": 8}, {"hd": 124}, {"sw": (127, 0)}, {"alibi": torch.zeros(16)})
    fb += ({"doc": True}, {"cg": CG.PIECEWISE}, {"rswa": 128})
    assert all(_b(**k).build(0, _m(1)).max_num_splits == 0 for k in fb)
    assert _b(fa=3)._fa2_num_sm == 0 and _b(dcp=2)._fa2_num_sm == 0
    mp(envs, "VLLM_BATCH_INVARIANT", True)
    assert _b(sm=72).build(0, _m(1)).max_num_splits == 1
