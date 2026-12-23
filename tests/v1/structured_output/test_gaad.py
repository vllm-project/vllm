# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and real-grammar tests for native Grammar-as-a-Drafter (GaaD)."""

from __future__ import annotations

import dataclasses
import json
import pickle
from collections.abc import Sequence
from contextlib import nullcontext
from types import SimpleNamespace as NS
from typing import Any, Literal

import numpy as np
import pytest
import torch

from vllm.config import DeviceConfig, SchedulerConfig, VllmConfig
from vllm.config import vllm as vllm_cfg_mod
from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import SpeculativeConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output import grammar_drafter as gd
from vllm.v1.structured_output.backend_guidance import GuidanceGrammar
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar
from vllm.v1.structured_output.utils import allocate_token_bitmask
from vllm.v1.worker.gpu import model_runner as mr_mod
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode import speculator_config as spec_cfg_mod
from vllm.v1.worker.gpu.spec_decode.autoregressive import cudagraph_utils as cg_mod
from vllm.v1.worker.gpu.spec_decode.gemma4.config import Gemma4MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramGPUSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]
E, M, G = gd.DRAFT_FLAG_EMPTY, gd.DRAFT_FLAG_MODEL, gd.DRAFT_FLAG_GRAMMAR
CHAR_TOK: Any = NS(
    encode=lambda s, add_special_tokens=False: [ord(c) for c in s],
    decode=lambda ids, skip_special_tokens=False: "".join(chr(t) for t in ids),
)


def _ids(s: str) -> list[int]:
    return [ord(c) for c in s]


def _allowed(row: np.ndarray) -> list[int]:
    w: Any = row.view(np.uint32)
    return [t for t in range(w.size * 32) if (int(w[t >> 5]) >> (t & 31)) & 1]


def _inst(cls: type, d: dict[str, Any] | None = None, **attrs: Any) -> Any:
    obj: Any = object.__new__(cls)
    obj.__dict__.update((d or {}) | attrs)
    return obj


class _StubGrammar(StructuredOutputGrammar):
    """Minimal stub only for backend edge cases (no-jump / invalid tokens)."""

    def __init__(self, jump: list[int], vocab: int = 100, jump_ok: bool = True):
        self._jump, self.vocab_size, self._jump_ok = jump, vocab, jump_ok

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        return []

    def rollback(self, num_tokens: int) -> None: ...
    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None: ...
    def is_terminated(self) -> bool:
        return False

    def reset(self) -> None: ...
    def supports_jump_forward(self) -> bool:
        return self._jump_ok

    def find_jump_forward_tokens(self, tokenizer: Any) -> list[int]:
        return list(self._jump)


def _xgr_setup():
    xgr = pytest.importorskip("xgrammar")
    vocab = [chr(i) for i in range(128)]
    eos = len(vocab)
    vocab.append("<eos>")
    ti = xgr.TokenizerInfo(
        vocab, xgr.VocabType.RAW, vocab_size=len(vocab), stop_token_ids=[eos]
    )
    schema = (
        '{"type":"object","properties":{"name":{"type":"string"},'
        '"age":{"type":"integer"}},"required":["name","age"],'
        '"additionalProperties":false}'
    )
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)
    ctx = compiler.compile_json_schema(
        schema, any_whitespace=False, separators=(",", ":")
    )
    space_ctx = compiler.compile_regex(r" +a")
    dec = lambda ids, skip_special_tokens=False: "".join(vocab[t] for t in ids)
    tok: Any = NS(encode=lambda t, add_special_tokens=False: _ids(t), decode=dec)
    bpe_vocab = [chr(i) for i in range(128)] + [
        '{"',
        "name",
        '":"',
        '","',
        "age",
        '":',
        "<eos>",
    ]
    bpe_ti = xgr.TokenizerInfo(
        bpe_vocab,
        xgr.VocabType.RAW,
        vocab_size=len(bpe_vocab),
        stop_token_ids=[len(bpe_vocab) - 1],
    )
    bpe_ctx = xgr.GrammarCompiler(bpe_ti, cache_enabled=False).compile_json_schema(
        schema, any_whitespace=False, separators=(",", ":")
    )
    bpe_dec = lambda ids, skip_special_tokens=False: "".join(bpe_vocab[t] for t in ids)
    return xgr, vocab, eos, ctx, space_ctx, tok, dec, bpe_vocab, bpe_ctx, bpe_dec


def _mgr(w: int = 4, vocab: int = 256, tok: Any = CHAR_TOK, masked: Any = None) -> Any:
    mc = NS(is_diffusion=False, get_vocab_size=lambda: vocab, masked_token_ids=masked)
    vc = NS(
        num_speculative_tokens=w,
        num_spec_tokens_for_verification=w,
        model_config=mc,
        scheduler_config=NS(max_num_seqs=8),
    )
    return _inst(
        StructuredOutputManager,
        vllm_config=vc,
        _grammar_bitmask=allocate_token_bitmask(8 * (w + 1), vocab),
        _full_mask=torch.tensor(-1, dtype=torch.int32),
        fill_bitmask_parallel_threshold=128,
        tokenizer=tok,
        reasoner_cls=None,
        enable_in_reasoning=False,
    )


def _req(
    grammar: Any, spec: str | Sequence[int] = "", sp_kw: Any = None, **kw: Any
) -> Any:
    sp = None
    if not kw.pop("_none_sp", False):
        args = dict(sp_kw or {})
        bad, stop = args.pop("_bad", None), args.pop("_stop", None)
        sp = SamplingParams(max_tokens=100, temperature=0.0, **args)
        if bad is not None:
            sp._bad_words_token_ids = bad
        if stop is not None:
            sp._all_stop_token_ids.update(stop)
    d: dict[str, Any] = {
        "request_id": kw.pop("req_id", "r"),
        "status": kw.pop("status", RequestStatus.RUNNING),
        "use_structured_output": kw.pop("structured", True),
        "is_finished": lambda: False,
        "is_prefill_chunk": False,
        "num_output_placeholders": 0,
        "max_tokens": 100,
        "num_output_tokens": 1,
        "structured_output_request": NS(grammar=grammar, reasoning_ended=True),
        "sampling_params": sp,
        "spec_token_ids": _ids(spec) if isinstance(spec, str) else list(spec),
        "all_token_ids": _ids(" "),
    }
    return NS(**(d | kw))


def _spec(**kw: Any) -> SpeculativeConfig:
    sc = SpeculativeConfig(method="ngram", num_speculative_tokens=8)
    sc.__dict__.update({"method": "mtp", **kw})
    return sc


def _cpu_vc(spec: SpeculativeConfig, async_s: bool | None = False) -> VllmConfig:
    return VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        speculative_config=spec,
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
            async_scheduling=async_s,
            max_num_seqs=16,
        ),
    )


def test_plan_pad_eligibility_and_pre_publish_validation():
    assert (E, M, G) == (0, 1, 2)
    assert SchedulerOutput.make_empty().scheduled_spec_decode_flags is None
    assert dataclasses.fields(SchedulerOutput)[-1].name == "scheduled_spec_decode_flags"
    xgr, vocab, eos, ctx, _, tok, _, _, _, _ = _xgr_setup()
    n_vocab = len(vocab)

    def _mk_g(prefix: str = "") -> XgrammarGrammar:
        g = XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx)
        if prefix:
            assert g.accept_tokens("r", _ids(prefix))
        return g

    def _plan(r: Any, w: int = 4, fast: bool = True, masked: Any = None) -> bool:
        m = _mgr(w, n_vocab, tok, masked=masked)
        return gd.GrammarDrafter(w, fast, m).plan(r)

    # plan_draft_row: jump-forward, free-slot+jump, sentinel -1, rollback.
    g0 = _mk_g('{"name":"B')
    c0 = gd.GrammarCursor(g0, tok, "r")
    try:
        planned = gd.plan_draft_row([ord('"'), -1], c0, 6)
        assert planned == (_ids('","age'), [M] + [G] * 5)
    finally:
        c0.rollback()
    assert g0.num_processed_tokens == len('{"name":"B')

    # Short free-text rows stay unpadded (no filler tokens up to width K).
    r_free = _req(_mk_g('{"name":"'), spec="ab")
    assert _plan(r_free, w=8) and r_free.spec_token_ids == _ids("ab")
    r_empty = _req(_mk_g('{"name":"a","age":'), spec="x", all_token_ids=[])
    assert _plan(r_empty, w=8) and r_empty.spec_token_ids == []

    # max_tokens cap/None, min_tokens, fast vs lossless.
    r_cap = _req(_mk_g(), max_tokens=4, num_output_tokens=1)
    assert _plan(r_cap, w=8) and r_cap.spec_token_ids == _ids('{"')
    ok_cases: tuple[dict[str, Any], ...] = ({"max_tokens": None}, {"all_token_ids": []})
    for kw in ok_cases:
        r_ok = _req(_mk_g(), **kw)
        assert _plan(r_ok) and r_ok.spec_token_ids == _ids('{"na')
    r_term = _mk_g('{"name":"a","age":1}')
    assert r_term.accept_tokens("r", [eos]) and r_term.is_terminated()
    assert not _plan(_req(_mk_g(), sp_kw={"min_tokens": 5}, num_output_tokens=2))
    assert _plan(_req(_mk_g(), sp_kw={"min_tokens": 5}, num_output_tokens=5))
    for fo in ({"logprobs": 1}, {"logprob_token_ids": [1]}, {"logit_bias": {123: 1.0}}):
        assert not _plan(_req(_mk_g(), sp_kw=fo), fast=True)
        assert _plan(_req(_mk_g(), sp_kw=fo), fast=False)

    # Ineligible request & sampling guards skip without mutating spec_token_ids.
    for kw in (
        {"num_output_placeholders": 1},
        {"grammar": None},
        {"grammar": _StubGrammar([65], jump_ok=False)},
        {"grammar": r_term},
        {"_none_sp": True},
        {"max_tokens": 2, "num_output_tokens": 1},
    ):
        d_kw = dict(kw)
        rx = _req(d_kw.pop("grammar", _mk_g()), spec="{", **d_kw)
        assert not _plan(rx) and rx.spec_token_ids == _ids("{")
    for sp_bad in (
        {"repetition_penalty": 1.1},
        {"bad_words": ["a"]},
        {"_bad": [[97]]},
        {"thinking_token_budget": 0},
    ):
        rx = _req(_mk_g(), spec="{", sp_kw=sp_bad)
        assert not _plan(rx) and rx.spec_token_ids == _ids("{")
    m_cs = _mgr(4, n_vocab, tok)
    b1 = NS(grammar_start=1, constraint_start=1)
    m_cs._get_constraint_bounds = lambda *a, **k: b1
    assert not gd.GrammarDrafter(4, True, m_cs).plan(_req(_mk_g(), spec="{"))

    for bad in ([58, -1, 50, 60], [58, 256, 50, 60], [True, 2, 3, 4]):
        rb = _req(_StubGrammar(bad, vocab=100), spec=[123])
        d = gd.GrammarDrafter(4, True, _mgr(vocab=100))
        assert not d.plan(rb) and rb.spec_token_ids == [123]
        mask: Any = np.full((5, 4), -1, np.int32)
        assert d.force_grammar_slots(mask, ["r"], {"r": [123]}) == 0
    assert not _plan(_req(_mk_g(), sp_kw={"_stop": {ord('"')}}), w=4)
    assert not _plan(_req(_mk_g()), w=4, masked=[ord('"')])


def test_config_validation_and_cudagraph_sizes(monkeypatch):
    monkeypatch.setattr(
        vllm_cfg_mod.current_platform,
        "uses_standalone_cpu_model_runner",
        lambda: False,
    )
    base = SpeculativeConfig(method="ngram", num_speculative_tokens=8)
    fast = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=8,
        grammar_drafter_mode="fast",
        drafter_num_speculative_tokens=3,
    )
    ll = SpeculativeConfig(
        method="ngram", num_speculative_tokens=8, grammar_drafter_mode="lossless"
    )
    assert not base.use_grammar_drafter
    assert base.resolved_drafter_num_speculative_tokens == 8
    assert fast.use_grammar_drafter
    assert fast.resolved_drafter_num_speculative_tokens == 3
    assert fast.compile_factors() == base.compile_factors() == ll.compile_factors()

    for bad in (
        {"drafter_num_speculative_tokens": 2},
        {"grammar_drafter_mode": "x"},
        {"grammar_drafter_mode": "fast", "drafter_num_speculative_tokens": 0},
        {"grammar_drafter_mode": "fast", "drafter_num_speculative_tokens": True},
        {"grammar_drafter_mode": "fast", "drafter_num_speculative_tokens": 9},
    ):
        with pytest.raises(ValueError):
            SpeculativeConfig(method="ngram", num_speculative_tokens=8, **bad)
    gpu_supported = ("eagle", "eagle3", "mtp", "ngram", "ngram_gpu", "suffix")
    for m in gpu_supported:
        sc_m = _spec(
            method=m, grammar_drafter_mode="fast", drafter_num_speculative_tokens=3
        )
        sc_m._verify_grammar_drafter()
        assert (
            type(sc_m.speculator_config).__dict__.get("supports_grammar_drafter")
            is True
        )
    assert Gemma4MTPSpeculatorConfig.__dict__.get("supports_grammar_drafter") is True

    # Shared SpeculativeConfig allows non-GPU-supported methods (e.g., dflash,
    # draft_model, multi-module MTP, and custom_method such as standalone
    # grammar-only GaaD on TPU); GPUModelRunner / init_speculator rejects them.
    mm = _spec(
        method="mtp",
        num_speculative_tokens=4,
        grammar_drafter_mode="fast",
        draft_model_config=NS(hf_config=NS(n_predict=2, model_type="deepseek_mtp")),
    )
    mm._verify_grammar_drafter()
    assert not mm.speculator_config.supports_grammar_drafter

    for m in ("dflash", "draft_model", "dspark"):
        sc_other = _spec(method=m, grammar_drafter_mode="fast")
        sc_other._verify_grammar_drafter()
        assert not sc_other.speculator_config.supports_grammar_drafter

    monkeypatch.setattr(spec_cfg_mod, "_CUSTOM_CONFIGS", {})

    class _DummySpec(BaseSpeculator):
        def __init__(self, vllm_config: Any, device: Any):
            self.vllm_config = vllm_config
            self.device = device

        def init_cudagraph_manager(self, *args: Any, **kwargs: Any) -> None: ...
        def capture(self, *args: Any, **kwargs: Any) -> None: ...
        def propose(self, *args: Any, **kwargs: Any) -> Any:
            return None

    class _GrammarOnlyConfig(spec_cfg_mod.SpeculatorConfig):
        speculator_class = f"{__name__}._DummySpec"

    class _InheritedNgramConfig(NgramGPUSpeculatorConfig):
        # Inherits supports_grammar_drafter = True from NgramSpeculatorConfig
        # without explicitly opting in on the custom subclass itself.
        speculator_class = f"{__name__}._DummySpec"

    class _OptInNgramConfig(NgramGPUSpeculatorConfig):
        speculator_class = f"{__name__}._DummySpec"
        supports_grammar_drafter = True

    class _OptInGPUSpecConfig(spec_cfg_mod.SpeculatorConfig):
        speculator_class = f"{__name__}._DummySpec"
        supports_grammar_drafter = True

    class _DeclaredMTPConfig(MTPSpeculatorConfig):
        # Model-declared subclass (custom_method is None) that inherits
        # supports_grammar_drafter = True without explicitly opting in.
        speculator_class = f"{__name__}._DummySpec"

    class _OptInDeclaredMTPConfig(MTPSpeculatorConfig):
        speculator_class = f"{__name__}._DummySpec"
        supports_grammar_drafter = True

    # Make local classes resolvable for init_speculator & model-declared checks.
    monkeypatch.setitem(globals(), "_DummySpec", _DummySpec)
    monkeypatch.setitem(globals(), "_DeclaredMTPConfig", _DeclaredMTPConfig)
    monkeypatch.setitem(globals(), "_OptInDeclaredMTPConfig", _OptInDeclaredMTPConfig)
    spec_cfg_mod.register_speculative_method("grammar_only", _GrammarOnlyConfig)
    spec_cfg_mod.register_speculative_method("my_ngram", _InheritedNgramConfig)
    spec_cfg_mod.register_speculative_method("my_ngram_gaad", _OptInNgramConfig)
    spec_cfg_mod.register_speculative_method("gpu_opt_in_gaad", _OptInGPUSpecConfig)

    custom_sc = SpeculativeConfig(
        method="grammar_only", num_speculative_tokens=4, grammar_drafter_mode="fast"
    )
    assert custom_sc.custom_method == "grammar_only"
    assert custom_sc.method is None
    assert not custom_sc.speculator_config.supports_grammar_drafter

    inherited_sc = SpeculativeConfig(
        method="my_ngram", num_speculative_tokens=4, grammar_drafter_mode="fast"
    )
    assert inherited_sc.custom_method == "my_ngram"
    assert inherited_sc.method == "ngram_gpu"
    assert inherited_sc.speculator_config.supports_grammar_drafter

    declared_mtp_sc = _spec(
        method="mtp",
        grammar_drafter_mode="fast",
        draft_model_config=NS(
            hf_config=NS(n_predict=1, model_type="deepseek_mtp"),
            speculator_config_class=f"{__name__}._DeclaredMTPConfig",
        ),
    )
    assert declared_mtp_sc.custom_method is None
    assert type(declared_mtp_sc.speculator_config) is _DeclaredMTPConfig

    for gpu_bad in (
        _spec(method="dflash", grammar_drafter_mode="fast"),
        _spec(method="draft_model", grammar_drafter_mode="lossless"),
        mm,
        custom_sc,
        inherited_sc,
        declared_mtp_sc,
    ):
        with pytest.raises(ValueError, match="not supported on GPUModelRunner"):
            init_speculator(
                NS(speculative_config=gpu_bad),  # type: ignore[arg-type]
                torch.device("cpu"),
                NS(),  # type: ignore[arg-type]
            )

    declared_opt_in_sc = _spec(
        method="mtp",
        grammar_drafter_mode="fast",
        draft_model_config=NS(
            hf_config=NS(n_predict=1, model_type="deepseek_mtp"),
            speculator_config_class=f"{__name__}._OptInDeclaredMTPConfig",
        ),
    )
    for opt_in_sc in (
        SpeculativeConfig(
            method="gpu_opt_in_gaad",
            num_speculative_tokens=4,
            grammar_drafter_mode="fast",
        ),
        SpeculativeConfig(
            method="my_ngram_gaad",
            num_speculative_tokens=4,
            grammar_drafter_mode="fast",
        ),
        declared_opt_in_sc,
    ):
        built = init_speculator(
            NS(speculative_config=opt_in_sc),  # type: ignore[arg-type]
            torch.device("cpu"),
            NS(),  # type: ignore[arg-type]
        )
        assert isinstance(built, _DummySpec)

    bad_pairs: list[tuple[str, Any]] = [
        ("method", "extract_hidden_states"),
        *(("rejection_sample_method", r) for r in ("synthetic", "block", "fly")),
        ("draft_sample_method", "probabilistic"),
        ("num_speculative_tokens_per_batch_size", [(1, 16, 3)]),
        ("enable_adaptive_verification", True),
        ("prefill_skip_draft_verification", True),
        ("prefill_context_kv_only", True),
    ]
    for key, val in bad_pairs:
        with pytest.raises(ValueError):
            _spec(grammar_drafter_mode="fast", **{key: val})._verify_grammar_drafter()

    mc0: dict[str, Any] = dict.fromkeys(
        ["is_diffusion", "skip_tokenizer_init", "return_sampling_mask"], False
    ) | {"enable_trace_replay": False, "logits_processors": None}

    def _vc(mode: Literal["fast", "lossless"] = "fast", **kw: Any) -> VllmConfig:
        sc = _spec(
            grammar_drafter_mode=mode, drafter_num_speculative_tokens=kw.pop("k", None)
        )
        vc = _cpu_vc(sc)
        vc.compilation_config.decode_cudagraph_capture_request_sizes = [1, 4, 8]
        vc.parallel_config.pipeline_parallel_size = kw.pop("pp", 1)
        vc.watermark_config = kw.pop("wm", None)
        vc.model_config = NS(**(mc0 | kw))  # type: ignore[assignment]
        return vc

    for bad_vc, pat in (
        (_vc(pp=2), "pipeline parallelism"),
        (_vc(is_diffusion=True), "diffusion"),
        (_vc(skip_tokenizer_init=True), "tokenizer"),
        (_vc(logits_processors=["p"]), "logits_processors"),
        (_vc(return_sampling_mask=True), "return_sampling_mask"),
        (_vc(enable_trace_replay=True), "enable_trace_replay"),
        (_vc("fast", wm=object()), "watermarking"),
        (_vc("lossless", wm=object()), "watermarking"),
    ):
        with pytest.raises(ValueError, match=pat):
            bad_vc._verify_grammar_drafter_config()
    _vc(
        "lossless", logits_processors=["p"], return_sampling_mask=True
    )._verify_grammar_drafter_config()
    assert _vc("fast", k=3).get_decode_cudagraph_query_lens(9) == {4: 16, 9: 16}
    assert _vc("fast", k=1).get_draft_decode_cudagraph_request_sizes() == []

    sf = SpeculativeConfig(
        method="ngram", num_speculative_tokens=4, grammar_drafter_mode="fast"
    )
    with pytest.raises(ValueError, match="Async scheduling"):
        _cpu_vc(sf, async_s=True)
    assert _cpu_vc(sf, async_s=None).scheduler_config.async_scheduling is False


def test_scheduler_xgrammar_edge_cases_multireq_bitmask_and_e2e(monkeypatch):
    monkeypatch.setattr(
        vllm_cfg_mod.current_platform,
        "uses_standalone_cpu_model_runner",
        lambda: False,
    )
    xgr, vocab, eos, ctx, space_ctx, tok, _dec, bpe_vocab, bpe_ctx, bpe_dec = (
        _xgr_setup()
    )
    n_vocab = len(vocab)

    # 1. XgrammarGrammar string-fallback edge cases (works on both xgrammar
    #    0.2.8 without native jump tokens and 0.2.9+ with native jump tokens).
    def _fallback_matcher(m: Any) -> Any:
        return NS(
            is_terminated=m.is_terminated,
            find_jump_forward_string=m.find_jump_forward_string,
            fork=m.fork,
        )

    g_edge = XgrammarGrammar(
        len(bpe_vocab), _fallback_matcher(xgr.GrammarMatcher(bpe_ctx)), bpe_ctx
    )
    g_space = XgrammarGrammar(
        n_vocab, _fallback_matcher(xgr.GrammarMatcher(space_ctx)), space_ctx
    )
    assert g_edge.supports_jump_forward()
    p_tok = NS(encode=lambda t, **k: [32] + _ids(t), decode=_dec)
    e_tok = NS(
        encode=lambda *a, **k: (_ for _ in ()).throw(ValueError("bad")), decode=bpe_dec
    )
    bpe = [128, 129, 130]
    b_tok = NS(
        encode=lambda t, **k: bpe if t == '{"name":"' else _ids(t), decode=bpe_dec
    )
    assert g_space.find_jump_forward_tokens(p_tok) == []
    assert g_edge.find_jump_forward_tokens(e_tok) == []
    assert g_edge.find_jump_forward_tokens(b_tok) == bpe

    def _fail(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("matcher failure")

    for bad_fb in (
        NS(is_terminated=lambda: False, find_jump_forward_string=_fail, fork=_fail),
        NS(
            is_terminated=lambda: False,
            find_jump_forward_string=lambda: '{"',
            fork=_fail,
        ),
        NS(
            is_terminated=lambda: False,
            find_jump_forward_string=lambda: '{"',
            fork=lambda: NS(accept_token=_fail),
        ),
    ):
        assert XgrammarGrammar(n_vocab, bad_fb, ctx).find_jump_forward_tokens(tok) == []

    if hasattr(xgr.GrammarMatcher, "find_jump_forward_tokens"):
        g_real_native = XgrammarGrammar(
            len(bpe_vocab), xgr.GrammarMatcher(bpe_ctx), bpe_ctx
        )
        native_ids = g_real_native.find_jump_forward_tokens(e_tok)
        assert native_ids and bpe_dec(native_ids) == '{"name":"'
        assert len(native_ids) < len('{"name":"')

    # Prefer native matcher.find_jump_forward_tokens() without calling
    # find_jump_forward_string(), tokenizer.encode(), or matcher.fork().
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("fallback path must not run when native tokens exist")

    native_m: Any = NS(
        is_terminated=lambda: False,
        find_jump_forward_tokens=lambda: [10, 11],
        find_jump_forward_string=_boom,
        fork=_boom,
    )
    g_native = XgrammarGrammar(n_vocab, native_m, ctx)
    assert g_native.supports_jump_forward()
    assert g_native.find_jump_forward_tokens(e_tok) == [10, 11]
    native_m.find_jump_forward_tokens = lambda: []
    assert g_native.find_jump_forward_tokens(e_tok) == []
    for bad_native in (lambda: [n_vocab], lambda: [True], lambda: _boom()):
        native_m.find_jump_forward_tokens = bad_native
        assert g_native.find_jump_forward_tokens(e_tok) == []

    # 2. Real Scheduler wiring + K_draft cap + async guard + multi-request bitmask.
    attn = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16
    )
    grp = KVCacheGroup({"l0": attn}, FullAttentionManager.config(), 16, False)
    kv = KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[grp])
    sc = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=8,
        grammar_drafter_mode="fast",
        drafter_num_speculative_tokens=2,
    )
    vc = _cpu_vc(sc)
    mc_false = dict.fromkeys(
        ["uses_mrope", "is_encoder_decoder", "is_mm_encoder_only", "is_diffusion"]
        + ["is_multimodal_model", "supports_multimodal_inputs", "enable_prompt_embeds"]
        + ["return_sampling_mask"],
        False,
    )
    vc.model_config = NS(  # type: ignore[assignment]
        **(mc_false | {"multimodal_config": None, "masked_token_ids": None}),
        runner_type="generate",
        max_model_len=128,
        get_vocab_size=lambda: n_vocab,
    )
    vc.cache_config.num_gpu_blocks = 16
    mgr = _mgr(8, n_vocab, tok)
    sched = Scheduler(vc, kv, mgr, block_size=16)
    assert sched.grammar_drafter is not None and sched.num_spec_tokens == 8
    assert sched.drafter_num_spec_tokens == 2
    idle_out = sched.schedule()
    assert idle_out.num_spec_tokens_to_schedule == 2
    assert idle_out.scheduled_spec_decode_flags is None

    # Non-GaaD scheduler leaves scheduled_spec_decode_flags as None.
    vc_off = _cpu_vc(SpeculativeConfig(method="ngram", num_speculative_tokens=8))
    vc_off.model_config = vc.model_config
    vc_off.cache_config.num_gpu_blocks = 16
    sched_off = Scheduler(vc_off, kv, _mgr(8, n_vocab, tok), block_size=16)
    assert sched_off.schedule().scheduled_spec_decode_flags is None

    vc.scheduler_config.async_scheduling = True
    with pytest.raises(ValueError, match="async_scheduling=False"):
        Scheduler(vc, kv, mgr, block_size=16)
    vc.scheduler_config.async_scheduling = False

    g_inel = XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx)
    g_s = XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx)
    reqs = {
        "inel": _req(g_inel, req_id="inel", sp_kw={"allowed_token_ids": [ord("{")]}),
        "s": _req(g_s, req_id="s", num_output_tokens=0),
        "plain": _req(None, req_id="plain", structured=False),
        "chunk": _req(None, req_id="chunk", is_prefill_chunk=True, spec=[1, 2]),
    }
    sched.requests = reqs
    sched.update_draft_token_ids(
        DraftTokenIds(
            ["inel", "s", "plain", "chunk"],
            [[ord("{"), ord("x")], [ord("{"), ord("z")], [10, 11], [9]],
        )
    )
    assert reqs["inel"].spec_token_ids == [ord("{"), ord("x")]
    assert reqs["s"].spec_token_ids == _ids('{"name":')
    assert g_s.num_processed_tokens == 0
    # Shared scheduler preserves concrete host-provided plain drafts verbatim
    # (for non-GPU backends such as TorchTPU); GPU MRV2 skips non-GaaD rows via
    # scheduled_spec_decode_flags.
    assert reqs["plain"].spec_token_ids == [10, 11]
    assert reqs["chunk"].spec_token_ids == []

    def _so(
        ns: dict[str, int],
        sd: dict[str, list[int]],
        flags: dict[str, list[int]] | None = None,
    ) -> Any:
        return NS(
            has_structured_output_requests=True,
            num_scheduled_tokens=ns,
            scheduled_spec_decode_tokens=sd,
            scheduled_spec_decode_flags=flags,
        )

    # Real 2-request StructuredOutputManager.grammar_bitmask (stride = 9).
    sd = {
        "inel": reqs["inel"].spec_token_ids,
        "plain": [-1, -1],
        "s": _ids('{"name'),
    }
    gm = sched.get_grammar_bitmask(_so({"inel": 3, "plain": 3, "s": 7}, sd))
    assert gm is not None and gm.grammar_bitmask is not None
    assert gm.structured_output_request_ids == ["inel", "s"]
    assert gm.grammar_bitmask.shape[0] == 18
    assert ord("{") in _allowed(gm.grammar_bitmask[0])
    assert [_allowed(gm.grammar_bitmask[9 + i]) for i in range(6)] == [
        [t] for t in _ids('{"name')
    ]
    sched.grammar_drafter.begin_round()
    forced = sched.grammar_drafter.force_grammar_slots(
        gm.grammar_bitmask, ["inel", "s"], {"s": _ids('{"name')}
    )
    assert forced == 0
    assert sched.grammar_drafter.get_scheduled_flags({"s": _ids('{"name')}) is None

    # 2b. Real Scheduler.schedule() exposes aligned scheduled_spec_decode_flags
    #     for GaaD-planned rows (including budget-truncated prefixes) while
    #     omitting plain/ineligible rows and returning None when no GaaD rows
    #     are scheduled.
    def _mk_real_req(
        rid: str,
        grammar: Any | None,
        sp: SamplingParams,
    ) -> Request:
        req = Request(
            request_id=rid,
            prompt_token_ids=[1, 2],
            sampling_params=sp,
            pooling_params=None,
        )
        if grammar is not None:
            req.structured_output_request = NS(  # type: ignore[assignment]
                grammar=grammar, reasoning_ended=True
            )
        req.status = RequestStatus.RUNNING
        req.append_output_token_ids(3)
        req.num_computed_tokens = 2
        return req

    vc_sched = _cpu_vc(sc)
    vc_sched.model_config = vc.model_config
    vc_sched.cache_config.num_gpu_blocks = 16
    vc_sched.scheduler_config.max_num_batched_tokens = 20
    sched_live = Scheduler(vc_sched, kv, _mgr(8, n_vocab, tok), block_size=16)

    g_mix = XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx)
    assert g_mix.accept_tokens("mix", _ids('{"name":"B'))
    g_trunc = XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx)
    g_inel2 = XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx)

    r_plain = _mk_real_req("plain", None, SamplingParams(max_tokens=32, temperature=0))
    r_plain_dev = _mk_real_req(
        "plain_dev", None, SamplingParams(max_tokens=32, temperature=0)
    )
    r_inel2 = _mk_real_req(
        "inel",
        g_inel2,
        SamplingParams(max_tokens=32, temperature=0, allowed_token_ids=[ord("{")]),
    )
    r_mix = _mk_real_req("mix", g_mix, SamplingParams(max_tokens=32, temperature=0))
    r_trunc = _mk_real_req(
        "trunc", g_trunc, SamplingParams(max_tokens=32, temperature=0)
    )
    for r in (r_plain, r_plain_dev, r_inel2, r_mix, r_trunc):
        sched_live.requests[r.request_id] = r
        sched_live.running.append(r)

    # First verify plain-only draft step emits scheduled_spec_decode_flags=None.
    sched_live.update_draft_token_ids(
        DraftTokenIds(["plain", "plain_dev"], [[10, 11], [-1, -1]])
    )
    assert (
        sched_live.grammar_drafter is not None
        and sched_live.grammar_drafter.get_scheduled_flags(
            {"plain": [10, 11], "plain_dev": [-1, -1]}
        )
        is None
    )

    # Mixed batch: plain (1+2=3), plain_dev (1+2=3), inel (1+1=2),
    # mix (1+8=9) -> 17 tokens, leaving budget 3 for trunc (1 + 2 truncated
    # spec tokens = 3).
    sched_live.update_draft_token_ids(
        DraftTokenIds(
            ["plain", "plain_dev", "inel", "mix", "trunc"],
            [[10, 11], [-1, -1], [ord("{")], [ord('"'), -1], [ord("{")]],
        )
    )
    # Allocate KV blocks for pre-existing tokens before calling schedule().
    for r in (r_plain, r_plain_dev, r_inel2, r_mix, r_trunc):
        assert sched_live.kv_cache_manager.allocate_slots(r, 2) is not None
    out = sched_live.schedule()
    assert out.scheduled_spec_decode_tokens["plain"] == [10, 11]
    assert out.scheduled_spec_decode_tokens["plain_dev"] == [-1, -1]
    assert out.scheduled_spec_decode_tokens["inel"] == [ord("{")]
    assert out.scheduled_spec_decode_tokens["mix"] == _ids('","age":')
    assert out.scheduled_spec_decode_tokens["trunc"] == _ids('{"')
    assert out.scheduled_spec_decode_flags == {
        "mix": [M] + [G] * 7,
        "trunc": [G, G],
    }
    for rid, flags in out.scheduled_spec_decode_flags.items():
        assert len(flags) == len(out.scheduled_spec_decode_tokens[rid])
    assert "plain" not in out.scheduled_spec_decode_flags
    assert "plain_dev" not in out.scheduled_spec_decode_flags
    assert "inel" not in out.scheduled_spec_decode_flags
    assert (
        pickle.loads(pickle.dumps(out)).scheduled_spec_decode_flags
        == out.scheduled_spec_decode_flags
    )
    assert sched_live.grammar_drafter.get_scheduled_flags({"mix": [999]}) is None

    # 2c. Deferred request preserves planned flags across a round whose
    #     DraftTokenIds only contains the previously scheduled request (e.g.,
    #     TorchTPU synchronous delivery), and preemption/stop/free discards
    #     plans and ignores late stale drafts for non-RUNNING requests.
    #     Uses BPE vocab so raw grammar rows have >1 valid tokenization before
    #     forcing, proving 1-hot forcing runs and leaves the bonus row intact.
    n_bpe = len(bpe_vocab)
    vc_def = _cpu_vc(sc)
    vc_def.model_config = NS(  # type: ignore[assignment]
        **(mc_false | {"multimodal_config": None, "masked_token_ids": None}),
        runner_type="generate",
        max_model_len=128,
        get_vocab_size=lambda: n_bpe,
    )
    vc_def.cache_config.num_gpu_blocks = 16
    vc_def.scheduler_config.max_num_batched_tokens = 1 + len(bpe)
    sched_def = Scheduler(vc_def, kv, _mgr(8, n_bpe, b_tok), block_size=16)
    g_a = XgrammarGrammar(n_bpe, xgr.GrammarMatcher(bpe_ctx), bpe_ctx)
    g_b = XgrammarGrammar(n_bpe, xgr.GrammarMatcher(bpe_ctx), bpe_ctx)
    g_c = XgrammarGrammar(n_bpe, xgr.GrammarMatcher(bpe_ctx), bpe_ctx)
    r_a = _mk_real_req("A", g_a, SamplingParams(max_tokens=32, temperature=0))
    r_b = _mk_real_req("B", g_b, SamplingParams(max_tokens=32, temperature=0))
    r_c = _mk_real_req("C", g_c, SamplingParams(max_tokens=32, temperature=0))
    for r in (r_a, r_b, r_c):
        sched_def.requests[r.request_id] = r
        sched_def.running.append(r)
        assert sched_def.kv_cache_manager.allocate_slots(r, 2) is not None

    sched_def.update_draft_token_ids(
        DraftTokenIds(["A", "B", "C"], [[ord("{")], [ord("{")], [ord("{")]])
    )
    planned_bpe = list(r_b.spec_token_ids)
    assert planned_bpe and bpe_dec(planned_bpe) == '{"name":"'
    # Verify raw unforced BPE bitmask allows >1 token at every planned slot
    # (multi-char BPE token plus single-char fallback) and at the bonus slot.
    raw_b = _mk_real_req(
        "B",
        XgrammarGrammar(n_bpe, xgr.GrammarMatcher(bpe_ctx), bpe_ctx),
        SamplingParams(max_tokens=32, temperature=0),
    )
    raw_mask = _mgr(8, n_bpe, b_tok).grammar_bitmask(
        {"B": raw_b}, ["B"], {"B": planned_bpe}
    )
    assert raw_mask is not None
    assert all(len(_allowed(raw_mask[i])) > 1 for i in range(len(planned_bpe)))
    raw_bonus = _allowed(raw_mask[len(planned_bpe)])
    assert len(raw_bonus) > 1

    # Step 1: A consumes full budget (1 + len(planned_bpe)); B and C are deferred.
    vc_def.scheduler_config.max_num_batched_tokens = 1 + len(planned_bpe)
    sched_def.max_num_scheduled_tokens = 1 + len(planned_bpe)
    out1 = sched_def.schedule()
    assert list(out1.num_scheduled_tokens) == ["A"]
    assert out1.scheduled_spec_decode_flags == {"A": [G] * len(planned_bpe)}
    gm1 = sched_def.get_grammar_bitmask(out1)
    assert gm1 is not None and gm1.grammar_bitmask is not None
    assert [_allowed(gm1.grammar_bitmask[i]) for i in range(len(planned_bpe))] == [
        [t] for t in planned_bpe
    ]

    # Preempt C -> C's deferred plan is discarded, and late stale drafts
    # arriving while C is PREEMPTED or WAITING must not recreate a plan.
    sched_def.running.remove(r_c)
    sched_def._preempt_request(r_c, timestamp=0.0)
    assert sched_def.grammar_drafter is not None
    assert "C" not in sched_def.grammar_drafter._rows
    for non_running in (RequestStatus.PREEMPTED, RequestStatus.WAITING):
        r_c.status = non_running
        sched_def.update_draft_token_ids(DraftTokenIds(["C"], [[ord("{")]]))
        assert "C" not in sched_def.grammar_drafter._rows
        assert r_c.spec_token_ids == []

    # Next draft update delivers ONLY A (B is absent); then A finishes.
    sched_def.update_draft_token_ids(DraftTokenIds(["A"], [[ord("{")]]))
    sched_def.running.remove(r_a)
    r_a.status = RequestStatus.FINISHED_STOPPED
    sched_def._free_request(r_a)
    assert "A" not in sched_def.grammar_drafter._rows

    # Step 2: B is finally scheduled with its preserved deferred tokens & flags.
    out2 = sched_def.schedule()
    assert list(out2.num_scheduled_tokens) == ["B"]
    assert out2.scheduled_spec_decode_tokens["B"] == planned_bpe
    assert out2.scheduled_spec_decode_flags == {"B": [G] * len(planned_bpe)}
    gm2 = sched_def.get_grammar_bitmask(out2)
    assert gm2 is not None and gm2.grammar_bitmask is not None
    assert [_allowed(gm2.grammar_bitmask[i]) for i in range(len(planned_bpe))] == [
        [t] for t in planned_bpe
    ]
    assert _allowed(gm2.grammar_bitmask[len(planned_bpe)]) == raw_bonus
    assert not sched_def.grammar_drafter._rows
    assert not sched_def.grammar_drafter._scheduled_rows

    # 3. Multi-step partial rejection E2E -> valid JSON + EOS; lossless parity.
    gen: list[int] = []
    for chunk, draft, expect in (
        (_ids('{"n'), [-1, -1, -1], _ids('ame":"')),
        (_ids('ame":"Bob'), [ord('"'), ord(",")], _ids('","age":')),
    ):
        assert mgr.accept_tokens(reqs["s"], chunk)
        gen.extend(chunk)
        reqs["s"].num_output_tokens += len(chunk)
        sched.update_draft_token_ids(DraftTokenIds(["s"], [draft]))
        assert reqs["s"].spec_token_ids == expect
    for chunk in (_ids('","age":'), _ids("42}")):
        assert mgr.accept_tokens(reqs["s"], chunk)
        gen.extend(chunk)
    assert json.loads(_dec(gen)) == {"name": "Bob", "age": 42}
    assert mgr.accept_tokens(reqs["s"], [eos]) and g_s.is_terminated()

    r_ll = _req(XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx), req_id="x")
    r_off = _req(XgrammarGrammar(n_vocab, xgr.GrammarMatcher(ctx), ctx), req_id="x")
    sched.requests = {"x": r_ll}
    sched.grammar_drafter = gd.GrammarDrafter(8, False, mgr)
    sched.update_draft_token_ids(DraftTokenIds(["x"], [[ord("{")]]))
    planned = list(r_ll.spec_token_ids)
    assert sched.grammar_drafter.get_scheduled_flags({"x": planned}) == {
        "x": [G] * len(planned)
    }
    out_ll = sched.get_grammar_bitmask(_so({"x": 1 + len(planned)}, {"x": planned}))
    base = _mgr(8, n_vocab, tok).grammar_bitmask({"x": r_off}, ["x"], {"x": planned})
    assert out_ll is not None and out_ll.grammar_bitmask is not None
    assert base is not None and np.array_equal(out_ll.grammar_bitmask, base)


def test_runner_draft_writes_caps_processors_and_speculators(monkeypatch):
    from vllm.utils import torch_utils

    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    h2d: list[tuple[tuple[int, ...], torch.dtype | None]] = []
    real_h2d = mr_mod.async_tensor_h2d

    def spy_h2d(data: Any, device: Any = None, dtype: Any = None, out: Any = None):
        shp = tuple(data.shape) if hasattr(data, "shape") else (len(data),)
        h2d.append((shp, dtype))
        return real_h2d(data, device=device, dtype=dtype, out=out)

    monkeypatch.setattr(mr_mod, "async_tensor_h2d", spy_h2d)
    write = mr_mod.GPUModelRunner._write_scheduled_draft_tokens
    idx4, np4 = torch.tensor([2, 0, 3, 1]), np.array([2, 0, 3, 1], dtype=np.intp)
    idx2, np2 = torch.tensor([2, 3]), np.array([2, 3], dtype=np.intp)
    idx1, np1 = torch.tensor([2]), np.array([2], dtype=np.intp)
    drafts = {"a": [1, 2, 3], "b": [], "c": [5, -1, -1], "u": [-1, -1, -1]}
    for dt in (torch.int64, torch.int32):
        h2d.clear()
        buf = torch.full((4, 3), 7, dtype=dt)
        rn: Any = NS(vocab_size=128, req_states=NS(draft_tokens=buf))
        write(rn, ["a", "b", "c", "u"], idx4, np4, drafts)
        assert buf.tolist() == [[7, 7, 7], [7, 7, 7], [1, 2, 3], [5, -1, -1]]
        assert h2d == [((2,), torch.int64), ((2, 3), dt)]
        h2d.clear()
        write(rn, ["a", "c"], idx2, np2, {"a": [9, 8, 7], "c": [6, 5]})
        assert h2d == [((2, 3), dt)]
        # With scheduled_spec_decode_flags, concrete plain/non-GaaD rows stay
        # untouched on-device while only GaaD-planned rows are H2D-overwritten.
        h2d.clear()
        buf_mixed = torch.full((4, 3), 7, dtype=dt)
        rn_mixed: Any = NS(vocab_size=128, req_states=NS(draft_tokens=buf_mixed))
        write(
            rn_mixed,
            ["a", "plain", "inel", "u"],
            idx4,
            np4,
            {"a": [1, 2, 3], "plain": [10, 11], "inel": [20], "u": [-1, -1, -1]},
            {"a": [G, G, G]},
        )
        assert buf_mixed.tolist() == [[7, 7, 7], [7, 7, 7], [1, 2, 3], [7, 7, 7]]
        assert h2d == [((1,), torch.int64), ((1, 3), dt)]
    bad_rows: tuple[list[Any], ...] = ([5, -1, 7], [-2], [128], [True], [1, 2, 3, 4])
    for row in bad_rows:
        with pytest.raises(ValueError):
            write(rn, ["a"], idx1, np1, {"a": row})
    bbuf = torch.full((1, 2), -1, dtype=torch.int64)
    br: Any = NS(vocab_size=True, req_states=NS(draft_tokens=bbuf))
    write(br, ["a"], torch.tensor([0]), np.array([0], dtype=np.intp), {"a": [5, 6]})
    assert bbuf[0].tolist() == [5, 6]

    # Entry-point custom logits processors rejected in fast mode.
    noop = lambda *a, **k: None
    lp_r = _inst(
        mr_mod.GPUModelRunner,
        dict.fromkeys(["pp_handler", "speculator"], None),
        vllm_config=NS(num_spec_tokens_for_verification=4),
        model=object(),
        encoder_cache={},
        device=torch.device("cpu"),
        parallel_config=NS(enable_batch_sharded_sampling=False),
        model_config=NS(logits_processors=None),
        req_states=object(),
        is_pooling_model=False,
        speculative_config=_spec(grammar_drafter_mode="fast"),
    )
    st = NS(num_new_sampled_tokens_per_step=1)
    monkeypatch.setattr(mr_mod, "init_model_state", lambda *a, **k: st)
    monkeypatch.setattr(
        mr_mod, "build_custom_logits_processors", lambda *a, **k: [object()]
    )
    with pytest.raises(ValueError, match="custom logits processors"):
        lp_r._init_runtime_state(eplb_models_added=False, load_dummy_weights=False)

    # _dummy_run honors gaad_draft_tokens when not profiling.
    seen_k: list[int] = []
    dr = _inst(
        mr_mod.GPUModelRunner,
        dict.fromkeys(["lora_config", "speculator"], None),
        max_num_reqs=4,
        max_num_tokens=64,
        max_model_len=128,
        decode_query_len=9,
        num_speculative_steps=8,
        gaad_draft_tokens=3,
        is_first_pp_rank=True,
        is_last_pp_rank=False,
        eplb=NS(suppress=nullcontext),
        kv_connector=NS(set_disabled=noop),
        maybe_dummy_run_with_lora=lambda *a, **k: nullcontext(),
        execute_model=lambda so, **k: seen_k.append(so.num_spec_tokens_to_schedule),
    )
    dr._dummy_run(num_tokens=8, is_profile=False, skip_attn=False, skip_eplb=True)
    dr._dummy_run(num_tokens=8, is_profile=True, skip_attn=True, skip_eplb=True)
    assert seen_k == [3, 8]

    # SpeculatorCudaGraphManager & K_draft == 1 skip paths (capture + compact_topk).
    cap_k: list[int] = []
    sc3 = _spec(grammar_drafter_mode="fast", drafter_num_speculative_tokens=3)
    cg_vc = NS(
        speculative_config=sc3,
        parallel_config=NS(data_parallel_size=1),
        num_speculative_tokens=8,
        num_spec_tokens_for_verification=8,
    )
    cg = _inst(
        cg_mod.SpeculatorCudaGraphManager,
        vllm_config=cg_vc,
        max_num_reqs=4,
        decode_query_len=1,
    )
    monkeypatch.setattr(cg_mod, "prepare_inputs_to_capture", lambda *a, **k: ({}, {}))
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 1, 1)
    monkeypatch.setattr(
        cg_mod.CudaGraphManager, "capture", lambda s, f, _d: f(desc)(CUDAGraphMode.FULL)
    )
    fwd = lambda *a, **k: cap_k.append(k["num_speculative_steps"])
    cg.capture(fwd, NS(), NS(), NS(), [], NS())
    assert cap_k == [3]

    compacted: list[int] = []
    z2 = torch.zeros(2, dtype=torch.int64)
    mtp_model = NS(
        set_skip_topk=noop, compact_topk_indices=lambda x: compacted.append(len(x))
    )
    mtp = _inst(
        MTPSpeculator,
        dict.fromkeys(["model_state", "block_tables", "kv_cache_config"], NS())
        | dict.fromkeys(["_prefill", "_prefill_capture_slot_mappings"], noop),
        speculative_config=_spec(
            grammar_drafter_mode="fast", drafter_num_speculative_tokens=1
        ),
        supports_decode_metadata_update=True,
        share_mtp_topk_indices=True,
        vllm_config=NS(num_spec_tokens_for_verification=8),
        max_num_reqs=2,
        last_token_indices=z2,
        idx_mapping=z2.clone(),
        current_draft_step=torch.zeros(1, dtype=torch.int32),
        prefill_cudagraph_manager=NS(use_breakable_cg=False, capture=noop),
        decode_cudagraph_manager=NS(
            capture=lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected"))
        ),
        _prefill_capture_inputs=lambda: (NS(), []),
        model=NS(model=mtp_model),
    )
    mtp._configure_decode_metadata_update()
    assert mtp.supports_decode_metadata_update is False
    mtp.capture()
    assert compacted == []


def test_real_llguidance_jump_forward_and_error_handling():
    llg = pytest.importorskip("llguidance")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = {chr(i): i - 32 for i in range(32, 127)}
    eos = len(vocab)
    vocab["<eos>"] = eos
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    ll_tok = llg.LLTokenizer(tok.to_str(), n_vocab=len(vocab), eos_token=eos)
    schema = (
        '{"type":"object","properties":{"id":{"type":"integer"}},'
        '"required":["id"],"additionalProperties":false}'
    )
    gr_spec = llg.LLMatcher.grammar_from_json_schema(
        schema, defaults={"whitespace_flexible": False}
    )
    g = GuidanceGrammar(llg.LLMatcher(ll_tok, gr_spec), ll_tok, len(vocab))
    assert g.supports_jump_forward()
    ff = g.find_jump_forward_tokens(CHAR_TOK)
    assert ff == [vocab[c] for c in '{"id":']

    req = _req(g, req_id="llg", all_token_ids=[0])
    d = gd.GrammarDrafter(6, True, _mgr(6, vocab=len(vocab)))
    assert d.plan(req) and req.spec_token_ids == ff
    assert g.find_jump_forward_tokens(CHAR_TOK) == ff
    mask: Any = np.full((7, (len(vocab) + 31) // 32), -1, dtype=np.int32)
    assert d.force_grammar_slots(mask, ["llg"], {"llg": ff}) == 6
    assert [_allowed(mask[i]) for i in range(6)] == [[t] for t in ff]

    checked: list[bool] = []
    bad_m = NS(
        is_stopped=lambda: False,
        is_error=lambda: False,
        compute_ff_tokens=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        get_error=lambda: "err",
    )
    bad_g = GuidanceGrammar(bad_m, ll_tok, len(vocab))
    bad_g.check_error = lambda: checked.append(True)  # type: ignore[method-assign]
    assert bad_g.find_jump_forward_tokens(CHAR_TOK) == [] and checked == [True]
