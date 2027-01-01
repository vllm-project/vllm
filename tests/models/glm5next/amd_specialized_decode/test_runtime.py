# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the GLM-5.3-Flash specialized decode: config and model refusals per
arch, the per-step plan, cache binding and the fail-stop. The layer builders are the
kit's fakes."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.models.glm5next.amd.specialized_decode.runtime import (
    decode,
    failstop,
    guards,
    spec,
)
from vllm.models.glm5next.amd.specialized_decode.runtime.decode import (
    SpecializedDecode,
)
from vllm.platforms import current_platform

from . import kit

STAGES = ("a", "b")
PLATFORM = ("needs ROCm", "needs a gfx950 or gfx942 GPU")
ARCHS = ("gfx950", "gfx942")


def _on(monkeypatch, name: str | None) -> None:
    monkeypatch.setattr(spec, "device_arch", lambda: name)
    monkeypatch.setattr(guards, "device_arch", lambda: name)


@pytest.fixture(autouse=True)
def gfx950(monkeypatch):
    """gfx950's row unless a test picks another, whichever GPU runs the tests."""
    _on(monkeypatch, "gfx950")


def _reasons(cfg) -> list[str]:
    return [r for r in spec.refusal_reasons(cfg) if r not in PLATFORM]


def test_supported_config_passes():
    assert _reasons(kit.make_vllm_config()) == []


def test_refusals_read_a_real_vllm_config():
    """The kit's fake config keeps a field vLLM drops; a real VllmConfig does not.
    Only the model config stays the kit's (a real one loads the checkpoint), so its
    fields are checked on ModelConfig itself."""
    import dataclasses

    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        VllmConfig,
    )

    cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(tensor_parallel_size=4),
        cache_config=CacheConfig(cache_dtype="fp8_e4m3"),
        compilation_config=CompilationConfig(),
    )
    model = kit.make_vllm_config().model_config
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    assert {"enable_sleep_mode", "enable_prompt_embeds", "hf_text_config"} <= fields
    object.__setattr__(cfg, "model_config", model)
    # without a model or a GPU VllmConfig turns graphs off: set them back, so the
    # graph checks read a real CompilationConfig in graph mode
    cc = cfg.compilation_config
    cc.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    cc.cudagraph_capture_sizes = [1, 2, 4, 8, 16, 32]
    assert _reasons(cfg) == []
    cc.cudagraph_capture_sizes = [1, 3]
    assert any("capture sizes [3]" in r for r in _reasons(cfg)), _reasons(cfg)


def test_dcp_of_the_indexer_alone_is_refused():
    """`-dcp.indexer` shards the indexer's caches; the model-wide size stays 1."""
    from vllm.config import ParallelConfig

    parallel = ParallelConfig(
        tensor_parallel_size=4, decode_context_parallel_group_sizes={"indexer": 4}
    )
    assert parallel.decode_context_parallel_size == 1
    cfg = kit.make_vllm_config(parallel_config=parallel)
    dcp = [r for r in _reasons(cfg) if "decode context" in r]
    assert dcp == ["decode context parallel of the indexer group (-dcp.indexer 4)"]


def test_model_wide_dcp_keeps_its_reason():
    """The model-wide size is refused in the feature's words, also beside a group's."""
    from vllm.config import ParallelConfig

    parallel = ParallelConfig(
        tensor_parallel_size=4,
        decode_context_parallel_size=2,
        decode_context_parallel_group_sizes={"indexer": 2},
    )
    cfg = kit.make_vllm_config(parallel_config=parallel)
    dcp = [r for r in _reasons(cfg) if "decode context" in r]
    assert dcp == ["decode context parallel"]


def test_every_reason_is_reported_at_once():
    cfg = kit.make_vllm_config(
        parallel=dict(
            pipeline_parallel_size=2, enable_eplb=True, tensor_parallel_size=16
        ),
        compilation=dict(cudagraph_capture_sizes=[1, 2, 3, 4, 8]),
        cache=dict(cache_dtype="fp8_e5m2", mamba_ssm_cache_dtype="bfloat16"),
        hf=dict(hidden_size=2048, hc_mult=2),
        lora_config=object(),
        speculative_config=object(),
        quant_config=SimpleNamespace(online_quantization_config=object()),
    )
    reasons = _reasons(cfg)
    for expected in (
        "pipeline parallel",
        "EPLB",
        "LoRA",
        "speculative decoding",
        "online quantization",
        "capture sizes [3]",
        "needs hidden_size 4096",
        "needs hc_mult 4",
        "tensor parallel size",
        "fp8_e5m2 KV cache",
        "bfloat16 KDA recurrent state",
    ):
        assert any(expected in r for r in reasons), (expected, reasons)


@pytest.mark.parametrize("cache", ["auto", "bfloat16", "fp8", "fp8_e4m3"])
def test_bf16_and_e4m3_kv_caches_pass(cache):
    assert _reasons(kit.make_vllm_config(cache=dict(cache_dtype=cache))) == []


@pytest.mark.parametrize(
    "compilation, ok",
    [
        (dict(cudagraph_mode=CUDAGraphMode.PIECEWISE), False),
        (dict(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY), True),
        (dict(cudagraph_mode=CUDAGraphMode.NONE), True),
    ],
)
def test_graph_modes(compilation, ok):
    assert (_reasons(kit.make_vllm_config(compilation=compilation)) == []) is ok


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("drafts", [0, 5])
def test_breakable_cuda_graphs_per_arch(monkeypatch, name, drafts):
    """Breakable CUDA graphs are vLLM's piecewise graphs without torch.compile:
    their steps run vLLM's layers. gfx942's MTP verify steps are served beside
    them; its plain decode and gfx950 refuse."""
    _on(monkeypatch, name)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    mtp = SimpleNamespace(method="mtp", num_speculative_tokens=drafts)
    cfg = kit.make_vllm_config(
        compilation=dict(mode=CompilationMode.NONE, use_breakable_cudagraph=True),
        speculative_config=mtp if drafts else None,
    )
    served = name == "gfx942" and drafts > 0
    assert _reasons(cfg) == ([] if served else ["breakable CUDA graphs"])


def test_switch_off_is_none_and_on_raises_with_every_reason():
    off = kit.make_vllm_config()
    off.kernel_config.monokernel = False
    assert spec.specialized_decode_config(off) is None
    cfg = kit.make_vllm_config(lora_config=object(), speculative_config=object())
    with pytest.raises(ValueError, match="LoRA.*speculative decoding"):
        spec.specialized_decode_config(cfg)


@pytest.mark.parametrize(
    ("monokernel", "backend", "on"),
    [
        (False, None, False),
        (False, "auto", False),
        (False, "stock", False),
        (True, None, True),
        (True, "latency_specialized", True),
    ],
)
def test_monokernel_turns_it_on(monkeypatch, monokernel, backend, on):
    """`VllmConfig` sets `kernel_config.monokernel` for
    `decode_backend=latency_specialized` too, so only the flag is read."""
    monkeypatch.setattr(spec, "refusal_reasons", lambda cfg: [])
    cfg = kit.make_vllm_config()
    cfg.kernel_config.monokernel = monokernel
    if backend is not None:
        cfg.additional_config = {"decode_backend": backend}
    assert (spec.specialized_decode_config(cfg) is not None) is on


@pytest.mark.parametrize("name", [*ARCHS, None])
def test_only_built_archs_run(monkeypatch, name):
    """gfx950 and gfx942 run; any other GPU is refused."""
    _on(monkeypatch, name)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    reasons = spec.refusal_reasons(kit.make_vllm_config())
    assert ("needs a gfx950 or gfx942 GPU" in reasons) == (name is None), reasons


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_tp_sizes_per_arch(monkeypatch, name, tp):
    _on(monkeypatch, name)
    cfg = kit.make_vllm_config(parallel=dict(tensor_parallel_size=tp))
    refused = any("tensor parallel size" in r for r in _reasons(cfg))
    assert refused == (tp not in spec.ARCHS[name].tp_sizes)


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("cache", ["auto", "bfloat16", "fp8", "fp8_e4m3"])
def test_kv_cache_per_arch(monkeypatch, name, cache):
    """gfx942 serves the bf16 cache only."""
    _on(monkeypatch, name)
    ok = name == "gfx950" or not cache.startswith("fp8")
    assert (_reasons(kit.make_vllm_config(cache=dict(cache_dtype=cache))) == []) is ok


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("requant", [None, "none", "NONE", "mxfp4"])
def test_moe_requant_per_arch(monkeypatch, name, requant):
    """gfx942 reads the block-FP8 experts in place, so refuses re-quantized ones."""
    _on(monkeypatch, name)
    if requant is None:
        monkeypatch.delenv("VLLM_FP8_MOE_REQUANT", raising=False)
    else:
        monkeypatch.setenv("VLLM_FP8_MOE_REQUANT", requant)
    refused = any("VLLM_FP8_MOE_REQUANT" in r for r in _reasons(kit.make_vllm_config()))
    assert refused == (name == "gfx942" and requant == "mxfp4")


@pytest.mark.parametrize("name", ARCHS)
def test_decode_config_takes_the_archs_widths(monkeypatch, name):
    _on(monkeypatch, name)
    monkeypatch.setattr(spec, "refusal_reasons", lambda cfg: [])
    cfg = spec.specialized_decode_config(kit.make_vllm_config())
    arch = spec.ARCHS[name]
    assert (cfg.widths, cfg.tokens) == (arch.widths, arch.tokens)


@pytest.mark.parametrize(
    "name, drafts, tokens, reason",
    [
        ("gfx950", 5, (6,), None),
        ("gfx942", 5, (6, 12, 18), None),
        (
            "gfx942",
            3,
            None,
            "MTP with 3 drafts on gfx942 (its launches are built for 5)",
        ),
    ],
)
def test_mtp_per_arch(monkeypatch, name, drafts, tokens, reason):
    """gfx942's launches take the verify steps of one to three requests of five
    drafts, 6 to 18 rows. Wider steps are not refused: they run vLLM's layers."""
    _on(monkeypatch, name)
    mtp = SimpleNamespace(method="mtp", num_speculative_tokens=drafts)
    cfg = kit.make_vllm_config(speculative_config=mtp)
    assert _reasons(cfg) == ([reason] if reason else [])
    if reason is None:
        monkeypatch.setattr(spec, "refusal_reasons", lambda cfg: [])
        got = spec.specialized_decode_config(cfg)
        assert (got.widths, got.tokens, got.tpr) == (tokens, tokens, 6)


def test_an_arch_without_verify_launches_refuses_mtp(monkeypatch):
    arch = replace(spec.ARCHS["gfx942"], verify_requests=())
    monkeypatch.setitem(spec.ARCHS, "gfx942", arch)
    _on(monkeypatch, "gfx942")
    mtp = SimpleNamespace(method="mtp", num_speculative_tokens=5)
    reasons = _reasons(kit.make_vllm_config(speculative_config=mtp))
    assert reasons == ["MTP verify steps on gfx942"]


def test_fp8_max_is_the_archs_fp8_format():
    assert spec.ARCHS["gfx950"].fp8_max == torch.finfo(torch.float8_e4m3fn).max
    assert spec.ARCHS["gfx942"].fp8_max == torch.finfo(torch.float8_e4m3fnuz).max


EXPERTS = {
    "mxfp4": SimpleNamespace(mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4),
    "fp8_block": SimpleNamespace(fp8_backend=Fp8MoeBackend.AITER, block_quant=True),
}


def _model_refusals(
    monkeypatch,
    name,
    experts=None,
    fused=False,
    proj=torch.bfloat16,
    target=None,
    cus=256,
    shardq=False,
    kv="auto",
):
    """`guards.model_refusals` on a KDA and a sparse kernel layer, FlyDSL compiling
    for `target` (default: the device)."""
    _on(monkeypatch, name)
    arch = SimpleNamespace(target_arch=lambda: target or name)
    monkeypatch.setitem(sys.modules, "flydsl", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "aiter.ops.flydsl.kernels", SimpleNamespace(buffer_ops=None)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.models.glm5next.amd.specialized_decode.mono.arch", arch
    )
    monkeypatch.setattr(current_platform, "num_compute_units", lambda i: cus)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

    def layer(kind):
        weight = SimpleNamespace(weight=torch.empty(0, dtype=proj))
        attn = SimpleNamespace(
            o_proj=weight, fused_qkv_a_proj=weight, q_b_proj=weight, indexer=object()
        )
        mla = SimpleNamespace(use_shardq=shardq, kv_cache_dtype=kv)
        attn.mla_attn = SimpleNamespace(mla_attn=mla)
        method = EXPERTS[experts or spec.ARCHS[name].experts]
        mlp = SimpleNamespace(
            is_fused_shared_expert_enabled=fused,
            shared_experts=None if fused else object(),
            experts=SimpleNamespace(
                routed_experts=SimpleNamespace(quant_method=method)
            ),
        )
        return SimpleNamespace(layer_kind=kind, mhc=True, self_attn=attn, mlp=mlp)

    backbone = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=4, mlp_layer_types=["dense", "sparse", "sparse", "sparse"]
        ),
        layers=[None, layer("kda"), layer("mla"), None],
    )
    return guards.model_refusals(backbone)


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("experts", ["mxfp4", "fp8_block"])
@pytest.mark.parametrize("fused", [False, True])
def test_expert_format_per_arch(monkeypatch, name, experts, fused):
    """MXFP4 experts on gfx950, block-FP8 on gfx942; the shared expert fused or
    apart on both."""
    reasons = _model_refusals(monkeypatch, name, experts=experts, fused=fused)
    assert (reasons == []) == (experts == spec.ARCHS[name].experts), reasons
    assert all("MoE backend" in r for r in reasons), reasons


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("proj", [torch.bfloat16, torch.float8_e4m3fn])
def test_fp8_attention_projections_per_arch(monkeypatch, name, proj):
    reasons = _model_refusals(monkeypatch, name, proj=proj)
    refused = any("FP8 attention projections" in r for r in reasons)
    assert refused == (name == "gfx942" and proj != torch.bfloat16), reasons


@pytest.mark.parametrize("name", ARCHS)
def test_shardq_layers_are_refused(monkeypatch, name):
    """A sparse layer whose prefill is split across the TP ranks (ShardQ)."""
    reasons = _model_refusals(monkeypatch, name, shardq=True)
    assert reasons == ["layer 2: ShardQ prefill (set -pcp.attention 1)"]


@pytest.mark.parametrize("name", ARCHS)
def test_a_layers_own_kv_cache_dtype_is_refused(monkeypatch, name):
    """`--kv-cache-dtype-per-layer` packs one layer's KV cache; the deployment's
    `cache_dtype`, which the config's refusal reads, stays as it is."""
    kinds = spec.ARCHS[name].kv_dtypes
    assert all(_model_refusals(monkeypatch, name, kv=kv) == [] for kv in kinds)
    reasons = _model_refusals(monkeypatch, name, kv="fp8_ds_mla")
    assert reasons == [f"layer 2: fp8_ds_mla KV cache (needs {' or '.join(kinds)})"]


@pytest.mark.parametrize("name", ARCHS)
@pytest.mark.parametrize("target", ARCHS)
def test_flydsl_compiles_for_the_device(monkeypatch, name, target):
    mismatch = f"FlyDSL compiles for {target}, the device is {name}"
    reasons = _model_refusals(monkeypatch, name, target=target)
    assert reasons == ([] if target == name else [mismatch])


@pytest.mark.parametrize(
    "name, cus, ok",
    [
        ("gfx950", 256, True),
        ("gfx950", 64, False),
        ("gfx942", 304, True),
        ("gfx942", 80, False),
    ],
)
def test_every_cta_resident(monkeypatch, name, cus, ok):
    """A partitioned GPU (CPX) has fewer compute units than the 256-CTA grid."""
    assert (_model_refusals(monkeypatch, name, cus=cus) == []) is ok


def _decode(monkeypatch, log=None, rank=0, cfg=None, **fakes):
    log = [] if log is None else log
    kit.patch_layers(monkeypatch, log, rank=rank, **fakes)
    backbone = kit.FakeBackbone()
    cfg = cfg or spec.DecodeConfig(tp_size=4, vllm_config=kit.make_vllm_config())
    d = SpecializedDecode(backbone, cfg)
    d.prepare_kv()
    return d, backbone, log


def _plan(monkeypatch, d, fc, tokens):
    monkeypatch.setattr(decode, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(decode, "get_forward_context", lambda: fc)
    return d.plan(torch.zeros(tokens, dtype=torch.long), None)


def _names(backbone):
    return [backbone.layers[i].attn_name for i in kit.KERNEL_LAYERS]


@pytest.mark.parametrize("tokens, width", [(1, 2), (2, 2), (4, 4), (8, 8)])
def test_decode_step_runs_the_kernel_layers(monkeypatch, tokens, width):
    d, backbone, log = _decode(monkeypatch)
    fc = kit.forward_context(kit.decode_metadata(_names(backbone)))
    step = _plan(monkeypatch, d, fc, tokens)
    assert step is not None and step.step.width == width
    hidden = d.run(step, torch.zeros(tokens, dtype=torch.long), None)
    assert backbone.layers[0].calls == backbone.layers[4].calls == 1
    assert all(backbone.layers[i].calls == 0 for i in kit.KERNEL_LAYERS)
    assert [k.launches for k in d.kernels[width].values()] == [
        [(i, tokens, width)] for i in kit.KERNEL_LAYERS
    ]
    assert torch.equal(hidden, torch.full((tokens, 4), 5.0))
    assert ("pack",) in log and sum(e[0] == "build" for e in log) == 9


@pytest.mark.parametrize(
    "case",
    [
        dict(tokens=3),
        dict(tokens=16),
        dict(metadata=dict(num_prefills=1)),
        dict(metadata=dict(max_query_len=2)),
        dict(mode=CUDAGraphMode.PIECEWISE),
        dict(no_metadata=True),
        dict(micro_batched=True),
    ],
)
def test_other_steps_run_vllm_layers(monkeypatch, case):
    d, backbone, _ = _decode(monkeypatch)
    md = kit.decode_metadata(_names(backbone), **case.get("metadata", {}))
    if case.get("no_metadata"):
        md = None
    if case.get("micro_batched"):
        md = [md, md]
    fc = kit.forward_context(md, case.get("mode", CUDAGraphMode.FULL))
    tokens = case.get("tokens", 2)
    assert _plan(monkeypatch, d, fc, tokens) is None
    ids = torch.zeros(tokens, dtype=torch.long)
    backbone(ids, ids, None)
    assert all(layer.calls == 1 for layer in backbone.layers)


def test_pipeline_inputs_run_vllm_layers(monkeypatch):
    d, backbone, _ = _decode(monkeypatch)
    monkeypatch.setattr(decode, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        decode,
        "get_forward_context",
        lambda: kit.forward_context(kit.decode_metadata(_names(backbone))),
    )
    assert d.plan(torch.zeros(2, dtype=torch.long), object()) is None


def test_layer_eligibility_can_decline(monkeypatch):
    d, backbone, _ = _decode(monkeypatch, eligible_reason="long context")
    fc = kit.forward_context(kit.decode_metadata(_names(backbone)))
    assert _plan(monkeypatch, d, fc, 2) is None
    assert failstop.counters["vllm_path:long context"] >= 1


def test_a_verify_step_of_two_requests_runs_vllm_layers(monkeypatch):
    """Where the launches take one request's verify step, a step of two requests
    is not refused: it runs vLLM's layers, counted under its token count."""
    tpr = 6
    cfg = spec.DecodeConfig(
        tp_size=4,
        vllm_config=kit.make_vllm_config(),
        widths=(tpr,),
        tokens=(tpr,),
        tpr=tpr,
    )
    d, backbone, _ = _decode(monkeypatch, cfg=cfg)
    md = kit.decode_metadata(_names(backbone), max_query_len=tpr)
    fc = kit.forward_context(md)
    step = _plan(monkeypatch, d, fc, tpr)
    assert step is not None and step.step.width == tpr
    key = f"vllm_path:{2 * tpr} tokens"
    before = failstop.counters[key]
    assert _plan(monkeypatch, d, fc, 2 * tpr) is None
    assert failstop.counters[key] == before + 1


@pytest.mark.parametrize("requests", [1, 2, 4])
def test_a_verify_step_runs_the_launches_of_its_own_width(monkeypatch, requests):
    """Where launches are built for verify steps of one, two and four requests, a
    step runs the launches of exactly its rows (a verify step is not padded up),
    and a step of three requests, which has none, vLLM's layers."""
    cfg = spec.DecodeConfig(
        tp_size=4,
        vllm_config=kit.make_vllm_config(),
        widths=(6, 12, 24),
        tokens=(6, 12, 24),
        tpr=6,
    )
    d, backbone, _ = _decode(monkeypatch, cfg=cfg)
    fc = kit.forward_context(kit.decode_metadata(_names(backbone), max_query_len=6))
    step = _plan(monkeypatch, d, fc, 6 * requests)
    assert step is not None and step.kernels is d.kernels[6 * requests]
    assert _plan(monkeypatch, d, fc, 18) is None


def test_decision_matches_on_every_rank(monkeypatch):
    per_rank = []
    for rank in range(4):
        d, backbone, _ = _decode(monkeypatch, rank=rank)
        names = _names(backbone)
        steps = [
            (kit.decode_metadata(names), 4),
            (kit.decode_metadata(names, num_prefills=1), 4),
            (kit.decode_metadata(names), 3),
        ]
        per_rank.append(
            [
                _plan(monkeypatch, d, kit.forward_context(md), n) is not None
                for md, n in steps
            ]
        )
    assert per_rank == [[True, False, False]] * 4


def test_moved_caches_are_rebound_and_rechecked(monkeypatch):
    d, backbone, log = _decode(monkeypatch)
    fc = kit.forward_context(kit.decode_metadata(_names(backbone)))
    for _ in range(2):
        _plan(monkeypatch, d, fc, 2)
    d.prepare_kv()
    assert sum(e[0] == "bind" for e in log) == 1
    backbone.layers[2].cache = torch.zeros(16, 4)
    _plan(monkeypatch, d, fc, 2)
    assert sum(e[0] == "bind" for e in log) == 2
    backbone.layers[3].cache = torch.zeros(8, 4, dtype=torch.float16)
    with pytest.raises(ValueError, match="3.kv: dtype torch.float16"):
        _plan(monkeypatch, d, fc, 2)


def test_caches_index_into_tuples_and_skip_other_layers(monkeypatch):
    from vllm.models.glm5next.amd.specialized_decode.runtime import layers

    log: list = []
    kit.patch_layers(monkeypatch, log)
    when = lambda layer: layer.idx != 2  # noqa: E731
    monkeypatch.setattr(layers, "CACHES", {"rec": ("pair[1]", (torch.float32,), when)})
    backbone = kit.FakeBackbone()
    for i in (1, 3):
        backbone.layers[i].pair = (torch.zeros(2), torch.zeros(3))
    d = SpecializedDecode(
        backbone, spec.DecodeConfig(tp_size=4, vllm_config=kit.make_vllm_config())
    )
    d.prepare_kv()
    assert ("bind", ("1.rec", "3.rec")) in log
    assert d.caches()["3.rec"].numel() == 3


def test_bind_reasons_raise(monkeypatch):
    with pytest.raises(ValueError, match="bad layout"):
        _decode(monkeypatch, bind_reasons=("bad layout",))


def test_model_reasons_raise_all_at_once(monkeypatch):
    with pytest.raises(ValueError, match="x; y"):
        _decode(monkeypatch, model_reasons=("x", "y"))


def test_health_words_cover_every_stage(monkeypatch):
    d, _, _ = _decode(monkeypatch)
    assert d.health().tolist() == [0] * len(spec.STAGES)


def _watch(monkeypatch, rank, flags=True):
    words = [torch.zeros(2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32)]
    f = torch.zeros(4, dtype=torch.int32) if flags else None
    return failstop.HealthWatch("fake", words, STAGES, rank, f), words, f


def test_clean_words_pass(monkeypatch):
    watch, _, _ = _watch(monkeypatch, 0)
    watch.check([[0, 0], [0, 0], [0, 0, 0, 0]])
    assert watch.health().tolist() == [0] * 8


def test_output_rank_raises_and_schedules_exit(monkeypatch):
    armed = []
    monkeypatch.setattr(
        failstop.faulthandler, "dump_traceback_later", lambda *a, **k: armed.append(k)
    )
    watch, words, _ = _watch(monkeypatch, 0)
    with pytest.raises(
        RuntimeError, match=r"expired waits in b; ranks flagging an expiry: \[2\]"
    ):
        watch.check([[0, 0], [0, 1], [0, 0, 1, 0]])
    assert armed == [{"exit": True}]


def test_other_ranks_exit_their_worker(monkeypatch):
    def exit_(code):
        raise SystemExit(code)

    monkeypatch.setattr(failstop.os, "_exit", exit_)
    watch, _, _ = _watch(monkeypatch, 2, flags=False)
    with pytest.raises(SystemExit) as exited:
        watch.check([[1, 0], [0, 0]])
    assert exited.value.code == failstop.WORKER_EXIT_CODE


class _LateEvent:
    """Lands two steps after it is recorded, as when async scheduling keeps the
    host a step ahead of the GPU."""

    now = 0

    def record(self):
        self.at = _LateEvent.now

    def query(self):
        return _LateEvent.now - self.at >= 2


def test_after_step_checks_a_copy_before_starting_the_next(monkeypatch):
    monkeypatch.setattr(failstop.torch.cuda, "Event", _LateEvent)
    monkeypatch.setattr(_LateEvent, "now", 0)
    watch, words, _ = _watch(monkeypatch, 0)
    checked: list[list[list[int]]] = []
    monkeypatch.setattr(watch, "check", checked.append)
    words[1][0] = 1  # an expiry before the first step's copy
    for _ in range(3):
        _LateEvent.now += 1
        watch.after_step()
    # step 2 found the copy in flight and left it; step 3 checked it
    assert checked == [[[0, 0], [1, 0], [0, 0, 0, 0]]]


def test_fault_spec_needs_a_stall():
    from vllm.models.glm5next.amd.specialized_decode.mono import abi

    assert abi.FaultSpec(1, 5, 2000).us == 2000
    with pytest.raises(ValueError, match="us > 0"):
        abi.FaultSpec(0, 0, 0)


@pytest.mark.parametrize(
    "widths, tokens, max_query_len, runs",
    [
        ((4, 8), 8, 4, True),  # two requests, each its token and three drafts
        ((4, 8), 4, 4, True),
        ((4, 8), 6, 4, False),  # not whole requests
        ((4, 8), 8, 5, False),  # a query longer than a request's rows
        ((6,), 6, 6, True),  # gfx942: one request, its token and five drafts
        ((6,), 12, 6, False),  # two requests: no launch that wide
        ((6,), 1, 1, False),  # the request decodes one token without drafts
    ],
)
def test_verify_steps_route_by_whole_requests(widths, tokens, max_query_len, runs):
    from vllm.models.glm5next.amd.specialized_decode.runtime import routing

    cfg = spec.DecodeConfig(
        tp_size=4,
        vllm_config=kit.make_vllm_config(),
        widths=widths,
        tokens=widths,
        tpr=widths[0],
    )
    md = kit.decode_metadata(["a", "b"], max_query_len=max_query_len)
    reason = routing.step_reason(kit.forward_context(md), tokens, cfg, ["a", "b"])
    assert (reason is None) == runs, reason
