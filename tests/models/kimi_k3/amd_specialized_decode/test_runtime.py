# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's specialized decode on CPU: the switch, its widths and layers, its
refusals (config, loaded weights, caches) and plan() routing."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from vllm.config import (
    CompilationMode,
    CUDAGraphMode,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.models.kimi_k3.amd.specialized_decode import runtime
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    FFN,
    WHOLE,
    DecodeConfig,
    layer_kinds,
    specialized_decode_config,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime import decode as decode_mod
from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import (
    SpecializedDecode,
    step_reason,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.guards import (
    cache_reasons,
    mla_weight_reasons,
    weight_reasons,
)
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def test_dsa_layers_use_k2_after_sparse_attention():
    """Sparse attention supplies gated pre-o_proj activations to K2."""
    config = KimiLinearConfig(
        num_hidden_layers=16,
        num_experts=896,
        first_k_dense_replace=1,
        attn_res_block_size=12,
        linear_attn_config={
            "kda_layers": [i for i in range(1, 17) if i % 4],
            "full_attn_layers": [4, 8, 12, 16],
        },
        dsa_config={"dsa_layers": [4, 8, 12, 16]},
    )
    kinds = layer_kinds(config)
    assert kinds == {i: WHOLE if config.is_kda_layer(i) else FFN for i in range(1, 16)}
    assert runtime.dsa_model(config)


def _vllm_config(**over) -> SimpleNamespace:
    """A supported config: TP8, DCP8 (interleave 1), 7 speculative tokens,
    max_num_seqs 1, an fp8 KV cache, FULL graphs, MRV2. ``dsa_config`` on the text
    config makes it Kimi-K3.1's (DSA layers).
    ``over`` sets dotted paths, e.g. ``{"parallel_config.data_parallel_size": 2}``."""
    spec = SimpleNamespace(
        num_speculative_tokens=7,
        enable_adaptive_verification=False,
        dynamic=False,
    )
    spec.uses_dynamic_speculative_decoding = lambda: spec.dynamic
    c = SimpleNamespace(
        additional_config={"decode_backend": "latency_specialized"},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enable_sleep_mode=False,
            hf_text_config=SimpleNamespace(
                hidden_size=7168,
                num_experts=896,
                attn_res_block_size=12,
                linear_attn_config={
                    "num_heads": 96,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                },
            ),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="fp8",
            mamba_cache_dtype="auto",
            use_replayssm=False,
            use_kda_recoverssm=False,
        ),
        lora_config=None,
        kv_transfer_config=None,
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        weight_transfer_config=None,
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        attention_config=SimpleNamespace(backend=None),
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_cudagraph_capture_request_sizes=None,
        ),
    )
    for path, v in over.items():
        obj = c
        *head, last = path.split(".")
        for h in head:
            obj = getattr(obj, h)
        setattr(obj, last, v)
    return c


@pytest.fixture(autouse=True)
def fp4_bmm(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FP4BMM", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MLA", "1")


@pytest.fixture
def on_mi355x(monkeypatch):
    monkeypatch.setattr(runtime, "platform_reasons", lambda: [])


@pytest.mark.parametrize(
    "seqs, k, want",
    [
        (1, 7, (8,)),
        (2, 7, (8, 16)),
        (1, 3, (4,)),
        (2, 3, (4, 8)),
        (4, 3, (4, 8, 12, 16)),
        (1, 1, (2,)),
        (8, 1, tuple(range(2, 17, 2))),
        (1, 15, (16,)),
    ],
)
def test_widths_are_whole_requests_up_to_max_num_seqs(seqs, k, want):
    """No width wider than a full step: vLLM captures no uniform decode graph
    wider than max_num_seqs x q, and wider eager steps are not uniform."""
    assert DecodeConfig(q=k + 1, max_num_seqs=seqs).widths == want


def test_decode_config_carries_max_num_seqs(on_mi355x):
    cfg = _step(8, 2, 3)
    assert specialized_decode_config(cfg) == DecodeConfig(q=4, max_num_seqs=2)


def _k3_text_config():
    """Kimi-K3's layer pattern: 93 layers, MLA every 4th, AttnRes blocks of 12,
    layer 0 dense."""
    mla = {i for i in range(93) if i % 4 == 3} | {92}
    return KimiLinearConfig(
        num_hidden_layers=93,
        attn_res_block_size=12,
        num_experts=896,
        first_k_dense_replace=1,
        linear_attn_config={
            "kda_layers": [i + 1 for i in range(93) if i not in mla],
            "full_attn_layers": [i + 1 for i in sorted(mla)],
        },
    )


def test_kernel_layers_follow_the_k3_pattern():
    kinds = layer_kinds(_k3_text_config())
    assert list(kinds) == list(range(1, 93))
    assert kinds[1] == WHOLE and kinds[12] == WHOLE
    assert kinds[3] == FFN and kinds[92] == FFN


def test_auto_runs_the_stock_decode():
    """Without the switch nothing is checked, even on an unsupported deployment."""
    cfg = _vllm_config(
        additional_config={}, **{"parallel_config.tensor_parallel_size": 4}
    )
    assert specialized_decode_config(cfg) is None
    cfg.additional_config = {"decode_backend": "auto"}
    assert specialized_decode_config(cfg) is None


def test_an_unknown_backend_is_refused():
    cfg = _vllm_config(additional_config={"decode_backend": "fast"})
    with pytest.raises(ValueError, match="decode_backend must be"):
        specialized_decode_config(cfg)


def test_supported_config_is_accepted(supported_vllm_config):
    assert specialized_decode_config(supported_vllm_config) == DecodeConfig(q=8)


@pytest.fixture
def supported_vllm_config(tmp_path, monkeypatch, on_mi355x):
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    # CUDA must not auto-enable a process-wide setting in this ROCm fixture.
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        hidden_size=7168,
        num_experts=896,
        attn_res_block_size=12,
        linear_attn_config={
            "kda_layers": [1],
            "full_attn_layers": [2],
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
        },
    ).save_pretrained(tmp_path)
    cfg = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype=torch.bfloat16, max_model_len=1024, seed=0
        ),
        # Config-only tests do not need executor auto-detection of local GPUs.
        parallel_config=ParallelConfig(
            tensor_parallel_size=8, distributed_executor_backend="mp"
        ),
        additional_config={"decode_backend": "latency_specialized"},
        speculative_config=SpeculativeConfig(method="ngram", num_speculative_tokens=7),
    )
    # a served DCP1 step: one request, an fp8 KV cache (M1c)
    cfg.scheduler_config.max_num_seqs = 1
    cfg.cache_config.cache_dtype = "fp8"
    return cfg


@pytest.mark.parametrize("read_mode", [False, True])
@pytest.mark.parametrize("backend", ["rdma", "xgmi"])
def test_moriio_consumer_is_supported(supported_vllm_config, read_mode, backend):
    supported_vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="MoRIIOConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"read_mode": read_mode, "backend": backend},
    )
    assert specialized_decode_config(supported_vllm_config) == DecodeConfig(q=8)


def test_mooncake_consumer_is_supported(supported_vllm_config):
    supported_vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"mooncake_protocol": "rdma"},
    )
    assert specialized_decode_config(supported_vllm_config) == DecodeConfig(q=8)


@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_connector": "NixlConnector"},
        {"kv_connector": "MultiConnector"},
        {"kv_connector_module_path": "custom.connector"},
        {"kv_role": "kv_producer"},
        {"kv_role": "kv_both"},
        {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"},
        {"kv_connector": "MooncakeConnector", "kv_role": "kv_both"},
    ],
)
def test_unsupported_kv_transfer_is_refused(supported_vllm_config, overrides):
    supported_vllm_config.kv_transfer_config = KVTransferConfig(
        **(
            {
                "kv_connector": "MoRIIOConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {"read_mode": True},
            }
            | overrides
        )
    )
    with pytest.raises(ValueError, match="KV transfer connectors"):
        specialized_decode_config(supported_vllm_config)


@pytest.mark.parametrize("dcp", [1, 8])
@pytest.mark.parametrize("interleave", [1, 16])
def test_any_interleave_is_accepted(on_mi355x, dcp, interleave):
    """M1a writes the slots vLLM maps, M1b masks a request's empty shards."""
    cfg = _vllm_config(
        **{
            "parallel_config.decode_context_parallel_size": dcp,
            "parallel_config.cp_kv_cache_interleave_size": interleave,
        }
    )
    assert specialized_decode_config(cfg) == DecodeConfig(q=8, interleave=interleave)


_NO_AITER_MLA = [
    # ROCm then offers only TRITON_MLA
    ({}, {"VLLM_ROCM_USE_AITER_MLA": "0"}),
    ({"attention_config.backend": AttentionBackendEnum.TRITON_MLA}, {}),
    ({"attention_config.backend": AttentionBackendEnum.ROCM_AITER_TRITON_MLA}, {}),
]


@pytest.mark.parametrize(
    "over, env, why",
    [
        ({"cache_config.cache_dtype": "auto"}, {}, "an fp8 (E4M3) KV cache"),
        ({"cache_config.cache_dtype": "fp8_e5m2"}, {}, "an fp8 (E4M3) KV cache"),
        (
            {},
            {"VLLM_ROCM_USE_AITER_FP4BMM": "0"},
            "VLLM_ROCM_USE_AITER_FP4BMM=1",
        ),
        *((o, e, "the ROCM_AITER_MLA attention backend") for o, e in _NO_AITER_MLA),
    ],
)
def test_mla_without_m1_runs_vllm_ops(on_mi355x, monkeypatch, over, env, why):
    """What only M1 needs is no refusal: the MLA layers run vLLM's ops, K2."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cfg = _vllm_config(**over)
    assert runtime.unsupported(cfg) == []
    reasons = runtime.m1_reasons(cfg)
    assert len(reasons) == 1 and why in reasons[0]
    assert specialized_decode_config(cfg) == DecodeConfig(q=8, m1=False)


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"parallel_config.tensor_parallel_size": 4}, "TP 4"),
        ({"parallel_config.pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"parallel_config.decode_context_parallel_size": 2}, "other than 1 or 8"),
        ({"parallel_config.decode_context_parallel_size": 4}, "other than 1 or 8"),
        (
            {
                "kv_transfer_config": KVTransferConfig(
                    kv_connector="NixlConnector", kv_role="kv_consumer"
                )
            },
            "KV transfer connectors",
        ),
        ({"speculative_config": None}, "without speculative decoding"),
        ({"speculative_config.num_speculative_tokens": 16}, "more than 15"),
        ({"use_v2_model_runner": False}, "V1 model runner"),
        ({"speculative_config.enable_adaptive_verification": True}, "adaptive"),
        ({"speculative_config.dynamic": True}, "dynamic speculative"),
        ({"cache_config.mamba_cache_dtype": "float32"}, "KDA cache dtypes"),
        ({"cache_config.use_replayssm": True}, "ReplaySSM"),
        (
            {"compilation_config.mode": CompilationMode.STOCK_TORCH_COMPILE},
            "torch.compile",
        ),
        ({"model_config.hf_text_config.hidden_size": 4096}, "model shapes"),
    ],
)
def test_refusals(on_mi355x, over, reason):
    reasons = runtime.unsupported(_vllm_config(**over))
    assert len(reasons) == 1 and reason in reasons[0], reasons


@pytest.mark.parametrize("env", ["VLLM_ROCM_USE_AITER", "VLLM_ROCM_USE_AITER_MOE"])
@pytest.mark.parametrize("dcp", [1, 8])
def test_aiter_off_is_refused(on_mi355x, monkeypatch, env, dcp):
    """K2's MoE needs AITER's: refused at config time, before the weight load."""
    monkeypatch.setenv(env, "0")
    reasons = runtime.unsupported(
        _vllm_config(**{"parallel_config.decode_context_parallel_size": dcp})
    )
    assert reasons and "VLLM_ROCM_USE_AITER=1" in reasons[0], reasons


def _step(dcp: int, seqs: int, k: int) -> SimpleNamespace:
    return _vllm_config(
        **{
            "parallel_config.decode_context_parallel_size": dcp,
            "scheduler_config.max_num_seqs": seqs,
            "speculative_config.num_speculative_tokens": k,
        }
    )


@pytest.mark.parametrize(
    "dcp, seqs, k",
    [
        *[(8, s, k) for s, k in [(1, 1), (1, 3), (1, 7), (1, 15), (2, 1), (2, 3)]],
        *[(8, s, k) for s, k in [(2, 7), (4, 1), (4, 3), (8, 1)]],
        *[(1, s, k) for s, k in [(1, 3), (1, 7), (2, 3), (2, 7)]],
    ],
)
def test_served_steps_are_accepted(on_mi355x, dcp, seqs, k):
    assert runtime.unsupported(_step(dcp, seqs, k)) == []


@pytest.mark.parametrize(
    "dcp, seqs, k, reason",
    [
        (8, 3, 1, "max_num_seqs 3 at 1"),
        (8, 16, 1, "max_num_seqs 16 at 1"),
        (8, 4, 7, "max_num_seqs 4 at 7"),
        (8, 8, 3, "max_num_seqs 8 at 3"),
        (8, 256, 7, "max_num_seqs 256 at 7"),
        (1, 2, 15, "max_num_seqs 2 at 15"),
        # 3 requests at qlen 4 (12 rows): M1c's 80 splits do not share out
        (1, 4, 3, "DCP1 runs M1c only"),
        # no M1c at qlen 2 / 16 (AITER's asm decode is not served at DCP1)
        (1, 1, 1, "DCP1 runs M1c only"),
        (1, 8, 1, "DCP1 runs M1c only"),
        (1, 1, 15, "DCP1 runs M1c only"),
    ],
)
def test_unserved_steps_are_refused(on_mi355x, dcp, seqs, k, reason):
    reasons = runtime.unsupported(_step(dcp, seqs, k))
    assert len(reasons) == 1 and reason in reasons[0], reasons


def _dsa_step(dcp: int, seqs: int, k: int) -> SimpleNamespace:
    """Kimi-K3.1: DSA layers, the fp8_ds_mla cache vLLM forces for them."""
    cfg = _step(dcp, seqs, k)
    cfg.model_config.hf_text_config.dsa_config = {"dsa_layers": [4, 8]}
    cfg.cache_config.cache_dtype = "fp8_ds_mla"
    return cfg


@pytest.mark.parametrize("dcp", [1, 8])
def test_dsa_layers_run_vllm_ops_at_any_dcp(on_mi355x, dcp):
    """DSA layers never run M1: DCP1 is no "DCP1 without M1" refusal."""
    cfg = _dsa_step(dcp, 1, 7)
    assert runtime.unsupported(cfg) == []
    assert "dense MLA layers (not DSA)" in runtime.m1_reasons(cfg)
    assert specialized_decode_config(cfg) == DecodeConfig(q=8, m1=False)


@pytest.mark.parametrize(
    "dcp, seqs, k, want",
    [
        # served pairs: upstream's widths (no M1c split constraint)
        (1, 1, 7, (8,)),
        (1, 2, 7, (8, 16)),
        (1, 4, 3, (4, 8, 12, 16)),
        (1, 1, 1, (2,)),
        # any other max_num_seqs: steps up to 8 rows, wider ones run vLLM's decode
        (1, 48, 5, (6,)),
        (8, 48, 5, (6,)),
        (1, 48, 3, (4, 8)),
        (1, 3, 1, (2, 4, 6)),
        (1, 4, 7, (8,)),
    ],
)
def test_dsa_unserved_max_num_seqs_fall_back(
    on_mi355x, monkeypatch, dcp, seqs, k, want
):
    """A DSA model's max_num_seqs is no refusal (e.g. c48): the kernels serve the
    narrow steps, vLLM the rest (without the wide steps)."""
    monkeypatch.setenv("VLLM_KIMI_SD_WIDE", "0")
    cfg = _dsa_step(dcp, seqs, k)
    assert runtime.unsupported(cfg) == []
    assert specialized_decode_config(cfg).widths == want


@pytest.mark.parametrize(
    "dcp, seqs, k, want, wide",
    [
        (1, 4, 7, (8, 16), (24, 32)),
        (1, 8, 7, (8, 16), (24, 32, 40, 48, 56, 64)),
        (8, 8, 7, (8, 16), (24, 32, 40, 48, 56, 64)),
        (1, 4, 5, (6, 12), (18, 24)),
        (1, 2, 7, (8, 16), ()),
        # any other max_num_seqs: the wide steps up to max_num_seqs requests
        (1, 3, 7, (8, 16), (24,)),
        (8, 5, 7, (8, 16), (24, 32, 40)),
        (1, 6, 7, (8, 16), (24, 32, 40, 48)),
        (8, 7, 7, (8, 16), (24, 32, 40, 48, 56)),
        (8, 6, 5, (6, 12), (18, 24, 30, 36)),
        # more than 8 requests: their steps run vLLM's decode
        (8, 16, 7, (8, 16), (24, 32, 40, 48, 56, 64)),
        (1, 48, 5, (6, 12), (18, 24, 30, 36, 42, 48)),
        # 5 rows a request (DSpark k = 4)
        (8, 8, 4, (5, 10, 15), (20, 25, 30, 35, 40)),
        (8, 4, 4, (5, 10, 15), (20,)),
        (8, 3, 4, (5,), ()),
        (8, 16, 4, (5, 10, 15), (20, 25, 30, 35, 40)),
        # no wide launch at 4 rows a request: the FALLBACK_ROWS steps
        (8, 8, 3, (4, 8), ()),
        (8, 48, 3, (4, 8), ()),
    ],
)
def test_dsa_wide_steps_keep_narrow_steps_up_to_max_rows(
    on_mi355x, dcp, seqs, k, want, wide
):
    """Kimi-K3.1 at 5, 6 or 8 rows a request serves wide steps past MAX_ROWS (2
    .. 8 requests, up to max_num_seqs, at any max_num_seqs) and its narrow steps
    up to MAX_ROWS."""
    cfg = _dsa_step(dcp, seqs, k)
    assert runtime.unsupported(cfg) == []
    dc = specialized_decode_config(cfg)
    assert (dc.widths, dc.wide) == (want, wide)


@pytest.mark.parametrize("replayssm", [False, True])
def test_wide_steps_are_served_with_replayssm(on_mi355x, replayssm):
    """The wide KDA launches write per-position states or (ReplaySSM, [R, 1]
    slots) the layers' rings: steps past MAX_ROWS run them either way."""
    cfg = _dsa_step(1, 8, 7)
    cfg.cache_config.use_replayssm = replayssm
    cfg.cache_config.use_kda_recoverssm = replayssm
    assert runtime.unsupported(cfg) == []
    assert runtime.wide_capable(cfg)
    assert specialized_decode_config(cfg).wide == (24, 32, 40, 48, 56, 64)


def test_dsa_fallback_needs_one_request_to_fit():
    """More rows a request than FALLBACK_ROWS: no width serves it."""
    reasons = runtime.step_reasons(_dsa_step(1, 2, 15))
    assert len(reasons) == 1 and "max_num_seqs 2 at 15" in reasons[0], reasons


@pytest.mark.parametrize("over, env", _NO_AITER_MLA)
def test_dcp1_without_aiter_mla_is_refused(on_mi355x, monkeypatch, over, env):
    """M1 reads AITER MLA's decode metadata: DCP1 without it is refused at
    startup, not an AttributeError at the first verify step."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cfg = _vllm_config(**over, **{"parallel_config.decode_context_parallel_size": 1})
    reasons = runtime.unsupported(cfg)
    assert len(reasons) == 1, reasons
    assert "DCP1 without M1 (the ROCM_AITER_MLA attention backend)" in reasons[0]


def test_aiter_mla_backend_is_served(on_mi355x):
    cfg = _vllm_config(
        **{"attention_config.backend": AttentionBackendEnum.ROCM_AITER_MLA}
    )
    assert runtime.m1_reasons(cfg) == []


def test_dcp1_without_m1_is_refused(on_mi355x):
    """DCP1 runs M1c, which needs M1 (at DCP8 vLLM's ops run instead)."""
    cfg = _vllm_config(
        **{
            "parallel_config.decode_context_parallel_size": 1,
            "cache_config.cache_dtype": "auto",
        }
    )
    reasons = runtime.unsupported(cfg)
    assert (
        len(reasons) == 1 and "DCP1 without M1 (an fp8 (E4M3) KV cache)" in reasons[0]
    )


def test_every_refusal_is_reported_at_once(monkeypatch):
    monkeypatch.setattr(
        runtime, "platform_reasons", lambda: ["this GPU (gfx950 / MI355X only)"]
    )
    cfg = _vllm_config(
        **{"parallel_config.tensor_parallel_size": 4, "use_v2_model_runner": False}
    )
    with pytest.raises(ValueError) as e:
        specialized_decode_config(cfg)
    for reason in ("TP 4", "V1 model runner", "this GPU", "decode_backend=auto"):
        assert reason in str(e.value)


def test_piecewise_graphs_only_warn(on_mi355x):
    """They are not refused: plan() runs every PIECEWISE step stock."""
    cfg = _vllm_config(**{"compilation_config.cudagraph_mode": CUDAGraphMode.PIECEWISE})
    assert runtime.piecewise_graphs_only(cfg)
    assert specialized_decode_config(cfg) is not None


def test_cache_refusal_names_the_cache():
    pytest.importorskip("flydsl")
    conv = torch.zeros(2, 4, 3, dtype=torch.float32)
    rstate = torch.zeros(2, 12, 128, 128, dtype=torch.bfloat16)
    reasons = cache_reasons({"layers.5.attn": (conv, rstate)})
    assert len(reasons) == 2 and all(r.startswith("layers.5.attn:") for r in reasons)


def test_cache_refusal_checks_the_mla_cache():
    pytest.importorskip("flydsl")
    ok = torch.zeros(4, 16, 576, dtype=torch.uint8)
    assert cache_reasons({"layers.3.attn": ok}) == []
    strided = torch.zeros(4, 32, 576, dtype=torch.uint8)[:, ::2]
    bf16 = torch.zeros(4, 16, 576, dtype=torch.bfloat16)
    for bad in (strided, bf16):
        reasons = cache_reasons({"layers.3.attn": bad})
        assert len(reasons) == 1 and reasons[0].startswith("layers.3.attn:")


def _kda_metadata(**md):
    """One request of 4 tokens unless overridden."""
    m = SimpleNamespace(
        spec_sequence_masks=torch.ones(1, dtype=torch.bool),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=1,
        spec_state_indices_tensor=torch.zeros(1, 4, dtype=torch.int32),
        uniform_spec_sequence_length=4,
    )
    for k, v in md.items():
        setattr(m, k, v)
    return {"kda": m}


@pytest.mark.parametrize(
    "width, md, why",
    [
        (4, {}, None),
        (8, {"num_spec_decodes": 2}, None),
        (4, {"num_prefills": 1}, "not pure decode"),
        (4, {"num_decodes": 1}, "not pure decode"),
        (4, {"spec_sequence_masks": None}, "not spec-verify"),
        (8, {}, "not uniform"),
        (4, {"uniform_spec_sequence_length": None}, "not uniform"),
    ],
)
def test_steps_must_be_pure_uniform_spec_verify(width, md, why):
    assert step_reason(_kda_metadata(**md), "kda", width) == why


def test_steps_need_metadata():
    assert step_reason(None, "kda", 4) == "no metadata"


@pytest.mark.parametrize("width, uniform, why", [(8, 4, None), (8, 2, "not uniform")])
def test_replayssm_steps_take_rows_from_the_window(width, uniform, why):
    """A ReplaySSM step's state indices are [R, 1]: its q is the window's."""
    md = _kda_metadata(
        num_spec_decodes=2,
        spec_state_indices_tensor=torch.zeros(2, 1, dtype=torch.int32),
        uniform_spec_sequence_length=uniform,
        replayssm_commit=object(),
    )
    assert step_reason(md, "kda", width, q=4) == why


def test_replayssm_with_speculation_is_served(on_mi355x):
    reasons = runtime.unsupported(
        _vllm_config(
            **{
                "cache_config.use_replayssm": True,
                "cache_config.use_kda_recoverssm": True,
            }
        )
    )
    assert reasons == [], reasons


def test_recoverssm_records_are_refused(on_mi355x, monkeypatch):
    """The kernels keep the ReplaySSM ring, not K3's RecoverSSM records."""
    monkeypatch.setenv("VLLM_ROCM_KDA_REPLAYSSM", "recoverssm")
    reasons = runtime.unsupported(
        _vllm_config(
            **{
                "cache_config.use_replayssm": True,
                "cache_config.use_kda_recoverssm": True,
            }
        )
    )
    assert any("RecoverSSM records" in r for r in reasons), reasons


@pytest.mark.parametrize(
    "q, seqs, requests, want",
    [
        (8, 8, None, (24, 32, 40, 48, 56, 64)),
        (8, 8, (1, 2, 4, 8), (32, 64)),
        (8, 8, (1, 2, 4, 6, 8), (32, 48, 64)),
        (8, 8, (1, 2, 4, 6, 7, 8), (32, 48, 56, 64)),
        (8, 8, (1, 2, 3, 4, 5, 6, 7, 8), (24, 32, 40, 48, 56, 64)),
        (8, 8, (3,), (24,)),
        (8, 8, (5,), (40,)),
        (8, 8, (6,), (48,)),
        (8, 8, (7,), (56,)),
        (8, 7, None, (24, 32, 40, 48, 56)),
        (8, 6, None, (24, 32, 40, 48)),
        (8, 4, None, (24, 32)),
        (8, 4, (1, 2, 4), (32,)),
        (8, 2, None, ()),
        (6, 8, None, (18, 24, 30, 36, 42, 48)),
        (6, 8, (1, 2, 4, 6, 7, 8), (24, 36, 42, 48)),
        (5, 8, None, (20, 25, 30, 35, 40)),
        (5, 8, (1, 2, 4, 8), (20, 40)),
        (5, 8, (1, 2, 3, 4, 5, 6, 7, 8), (20, 25, 30, 35, 40)),
        (5, 6, None, (20, 25, 30)),
        (5, 3, None, ()),
        (5, 16, None, (20, 25, 30, 35, 40)),
        (8, 16, None, (24, 32, 40, 48, 56, 64)),
        (8, 16, tuple(range(1, 17)), (24, 32, 40, 48, 56, 64)),
        (4, 8, None, ()),
    ],
)
def test_wide_widths_are_the_captured_request_buckets(q, seqs, requests, want):
    """2 .. 8 requests of q rows past MAX_ROWS, up to max_num_seqs, of the
    request counts a FULL decode graph is captured for."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide

    assert wide.wide_widths(q, seqs, requests) == want


@pytest.mark.parametrize(
    "rows, tile",
    [(18, 32), (24, 32), (30, 32), (32, 32), (36, 64), (40, 64), (48, 64), (64, 64)],
)
def test_wide_width_takes_one_row_tile(rows, tile):
    """A wide width's GEMM configs: the smallest row tile that holds its rows
    (the widths of before keep theirs: 32 rows 32's, 36 .. 64 rows 64's)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide

    assert wide.row_tile(rows) == tile
    assert sorted(wide.CFGS) == [16, 32, 64]
    for t, cfgs in wide.CFGS.items():
        assert {int(c.split(":")[0]) for c in cfgs} == {t}


@pytest.mark.parametrize(
    "sizes, want",
    [
        (None, (24, 32, 40, 48, 56, 64)),
        ([1, 2, 4, 8], (32, 64)),
        ([1, 2, 4, 6, 8], (32, 48, 64)),
        ([1, 2, 4, 6, 7, 8], (32, 48, 56, 64)),
        ([1, 2, 3, 4, 5, 6, 7, 8], (24, 32, 40, 48, 56, 64)),
    ],
)
def test_wide_widths_follow_the_decode_graphs(on_mi355x, sizes, want):
    """A Kimi-K3.1 deployment at 8 requests builds the wide widths of its FULL
    decode graphs (every one without a request-count list)."""
    cfg = _dsa_step(1, 8, 7)
    cfg.compilation_config.decode_cudagraph_capture_request_sizes = sizes
    assert runtime.unsupported(cfg) == []
    dc = specialized_decode_config(cfg)
    assert dc is not None and dc.wide == want and dc.widths == (8, 16)


@pytest.mark.parametrize(
    "seqs, sizes, want",
    [
        (8, list(range(1, 9)), (20, 25, 30, 35, 40)),
        (8, [1, 2, 4, 8], (20, 40)),
        (6, [1, 2, 3, 4, 5, 6], (20, 25, 30)),
        (6, [1, 2, 4, 6], (20, 30)),
    ],
)
def test_q5_wide_widths_follow_the_decode_graphs(on_mi355x, seqs, sizes, want):
    """DSpark k = 4 at DCP8 (the loop's nst 4): the wide widths of its captured
    request counts, 5-row requests, at max_num_seqs 8 and 6 alike."""
    cfg = _dsa_step(8, seqs, 4)
    cfg.compilation_config.decode_cudagraph_capture_request_sizes = sizes
    assert runtime.unsupported(cfg) == []
    assert runtime.wide_capable(cfg)
    dc = specialized_decode_config(cfg)
    assert dc is not None and dc.wide == want and dc.widths == (5, 10, 15)


def test_wide_needs_its_q():
    """No wide launch at 4 or 16 rows a request, nor with VLLM_KIMI_SD_WIDE=0."""
    assert not runtime.wide_capable(_dsa_step(8, 8, 3))
    assert not runtime.wide_capable(_dsa_step(8, 1, 15))
    assert runtime.wide_capable(_dsa_step(8, 5, 4))


@pytest.mark.parametrize(
    "mla, why",
    [
        ({}, None),
        (None, "no MLA decode metadata"),
        ({"decode": None}, "no MLA decode metadata"),
        ({"num_prefills": 1}, "MLA: not pure decode"),
        ({"num_decode_tokens": 2}, "MLA: not pure decode"),
        ({"decode": SimpleNamespace(max_qo_len=2)}, "MLA: not uniform"),
        (
            {"decode": SimpleNamespace(max_qo_len=4, use_gluon_verify=True)},
            "MLA: Gluon decode",
        ),
        (
            {"decode": SimpleNamespace(max_qo_len=4, use_gluon_decode=True)},
            "MLA: Gluon decode",
        ),
    ],
)
def test_steps_check_the_mla_decode(mla, why):
    """One request of 4 tokens: the MLA layers' metadata must agree."""
    md = _kda_metadata()
    if mla is not None:
        a = SimpleNamespace(
            decode=SimpleNamespace(max_qo_len=4), num_prefills=0, num_decode_tokens=4
        )
        for k, v in mla.items():
            setattr(a, k, v)
        md["mla"] = a
    assert step_reason(md, "kda", 4, "mla") == why


class _Kernel:
    def launch(self, step, positions, hidden_states, residual, prefix_delta):
        return "kernel", step.width


def _decode(monkeypatch, mode=CUDAGraphMode.FULL, md=None):
    """An executor with kernels on layers 1 and 2 at widths 4 and 8, bound to a
    KV cache, under a forward context of ``mode``."""
    decode = object.__new__(SpecializedDecode)
    decode.config = DecodeConfig(q=4)
    decode.runner = SimpleNamespace(kda_prefix="kda", mla_prefix="")
    # Launch-only stand-ins for the GPU kernels.
    decode.kernels = {
        w: {1: _Kernel(), 2: _Kernel()}  # type: ignore[dict-item]
        for w in (4, 8)
    }
    decode._kv = (1, 2)
    monkeypatch.setattr(SpecializedDecode, "_kv_key", lambda self: (1, 2))
    context = SimpleNamespace(
        cudagraph_runtime_mode=mode,
        attn_metadata=_kda_metadata() if md is None else md,
    )
    monkeypatch.setattr(decode_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(decode_mod, "get_forward_context", lambda: context)
    return decode


def test_plan_runs_the_kernels_of_its_width(monkeypatch):
    step = _decode(monkeypatch).plan(torch.zeros(4), None)
    assert step is not None and step.width == 4
    assert step.layer(1)(None, None, None, None) == ("kernel", 4)
    assert step.layer(0) is None and step.layer(3) is None


@pytest.mark.parametrize(
    "mode, tokens, md, intermediate",
    [
        (CUDAGraphMode.PIECEWISE, 4, None, None),
        (CUDAGraphMode.FULL, 16, None, None),  # no kernels that wide
        (CUDAGraphMode.FULL, 4, _kda_metadata(num_prefills=1), None),
        (CUDAGraphMode.FULL, 4, None, object()),  # a pipeline stage's input
    ],
)
def test_plan_runs_other_steps_stock(monkeypatch, mode, tokens, md, intermediate):
    decode = _decode(monkeypatch, mode, md)
    assert decode.plan(torch.zeros(tokens), intermediate) is None


def _q5_metadata(requests: int):
    """``requests`` uniform spec-verify requests of 5 rows."""
    return _kda_metadata(
        spec_sequence_masks=torch.ones(requests, dtype=torch.bool),
        num_spec_decodes=requests,
        spec_state_indices_tensor=torch.zeros(requests, 5, dtype=torch.int32),
        uniform_spec_sequence_length=5,
    )


@pytest.mark.parametrize(
    "requests, served",
    [(1, True), (3, True), (4, True), (5, False), (6, True), (7, False), (8, False)],
)
def test_plan_serves_the_built_widths_only(monkeypatch, requests, served):
    """max_num_seqs 6 at 5 rows a request, FULL graphs of 1, 2, 3, 4 and 6
    requests: kernels at 5, 10, 15 (narrow), 20 and 30 rows (wide); a step of 5
    requests (an uncaptured count, as eager) or past max_num_seqs runs vLLM's
    layers."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.wide import wide_widths

    decode = _decode(monkeypatch, md=_q5_metadata(requests))
    decode.config = DecodeConfig(
        q=5, max_num_seqs=6, wide=wide_widths(5, 6, (1, 2, 3, 4, 6))
    )
    assert (decode.config.widths, decode.config.wide) == ((5, 10, 15), (20, 30))
    decode.kernels = {
        w: {1: _Kernel()}  # type: ignore[dict-item]
        for w in decode.config.widths + decode.config.wide
    }
    step = decode.plan(torch.zeros(5 * requests), None)
    assert (step is not None) is served
    if served:
        assert step.layer(1)(None, None, None, None) == ("kernel", 5 * requests)


def test_plan_runs_stock_before_a_kv_cache_is_bound(monkeypatch):
    decode = _decode(monkeypatch)
    decode._kv = None
    assert decode.plan(torch.zeros(4), None) is None


def test_plan_refuses_a_kv_cache_bound_behind_its_back(monkeypatch):
    decode = _decode(monkeypatch)
    monkeypatch.setattr(SpecializedDecode, "_kv_key", lambda self: (3, 4))
    with pytest.raises(RuntimeError, match="without prepare_kv"):
        decode.plan(torch.zeros(4), None)


def test_weight_views_reject_every_mismatch():
    """weight_reasons names each layer whose weights the kernels cannot read as
    they are, and a MoE backend that lays them out otherwise."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    bad_moe = SimpleNamespace(
        use_latent_moe=True,
        shared_experts=object(),
        routed_scaling_factor=2.0,
        experts=SimpleNamespace(quant_method=SimpleNamespace()),
    )
    no_latent = SimpleNamespace(use_latent_moe=False, shared_experts=None)
    layers = [None] + [SimpleNamespace(mlp=no_latent)] * 92
    layers[5] = SimpleNamespace(mlp=bad_moe)
    model = SimpleNamespace(
        config=_k3_text_config(), layers=layers, start_layer=0, end_layer=93
    )
    reasons = weight_reasons(model)
    assert "layer 1: needs a latent MoE with shared experts" in reasons
    assert "layer 5: routed_scaling_factor 2.0" in reasons
    assert any(r.startswith("layer 5: MoE backend must be") for r in reasons)
    assert moe.E == 896


def test_attend_hands_m1a_padded_query_to_forward_mqa():
    """forward_mqa gets M1a's padded query's real heads, and AITER's pad of
    them is M1a's buffer itself (no copy)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import mla
    from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

    pad = AiterMLAHelper.get_mla_padded_q
    q = torch.randn(4, 96, 8)
    padded = pad(96, q, target_heads=128)  # what M1a writes
    seen = {}

    def forward_mqa(q, kv, md, attn):
        assert q.shape[1] == 96
        seen["q"] = pad(96, q, target_heads=128)
        return None, None

    impl = SimpleNamespace(_decode_num_heads=96, forward_mqa=forward_mqa)
    wrapper = SimpleNamespace(mla_attn=SimpleNamespace(impl=impl))
    mla.attend(wrapper, padded, torch.zeros(4, dtype=torch.uint8), None)
    got = seen["q"]
    assert got.data_ptr() == padded.data_ptr()  # no copy
    assert got.shape == padded.shape and got.stride() == padded.stride()


def test_qkv_gate_weights_split_the_merged_gate():
    """KimiK3MergedQKVGateLinear (vLLM's) stacks [q_a | kv_a | gate]: M1a
    reads the two row slices in place."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import mla

    w = torch.randn(2112 + 1536, 8)
    wrapper = SimpleNamespace(
        fused_qkv_a_proj=SimpleNamespace(weight=w), g_proj=None,
        _qkv_gate_fused=True, q_lora_rank=1536, qk_rope_head_dim=64,
        mla_attn=SimpleNamespace(kv_lora_rank=512),
    )  # fmt: skip
    qkv, g = mla.qkv_gate_weights(wrapper)
    assert qkv.shape == (2112, 8) and g.shape == (1536, 8)
    assert qkv.is_contiguous() and g.is_contiguous()
    assert g.data_ptr() == w[2112:].data_ptr()
    wrapper._qkv_gate_fused = False
    assert mla.qkv_gate_weights(wrapper) == (w, None)
    gw = torch.randn(1536, 8)
    wrapper.g_proj = SimpleNamespace(weight=gw)
    assert mla.qkv_gate_weights(wrapper) == (w, gw)


def test_m1c_runs_where_its_splits_share_out():
    """M1c's KV splits share out evenly over a width's requests: qlen 4's 80
    splits over 12 rows (3 requests) don't (DCP1 refuses that step,
    ``test_unserved_steps_are_refused``)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        m1c_at,
        m1c_splits,
    )

    k3 = SimpleNamespace(m1c=True, num_spec=3)
    assert [w for w in (4, 8, 12, 16) if m1c_at(k3, w)] == [4, 8, 16]
    assert m1c_splits(k3, 8) == 80 and m1c_splits(k3, 12) == 0
    k7 = SimpleNamespace(m1c=True, num_spec=7)
    assert all(m1c_at(k7, w) for w in (8, 16))
    off = SimpleNamespace(m1c=False, num_spec=3)
    assert not m1c_at(off, 4) and m1c_splits(off, 4) == 0


def test_mla_weight_views_fall_back_per_model():
    """An MLA layer M1 cannot read is no weight refusal: mla_weight_reasons
    names it, and the MLA layers run vLLM's ops."""
    pytest.importorskip("flydsl")
    no_latent = SimpleNamespace(use_latent_moe=False, shared_experts=None)
    config = _k3_text_config()
    ffn = [i for i, kind in runtime.layer_kinds(config).items() if kind == "ffn"]
    w = SimpleNamespace(
        num_heads=16, q_lora_rank=1536, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128, mla_attn=SimpleNamespace(kv_lora_rank=512),
    )  # fmt: skip
    layers = [
        SimpleNamespace(mlp=no_latent, self_attn=SimpleNamespace(mla_attn=w))
    ] * 93
    model = SimpleNamespace(config=config, layers=layers, start_layer=0, end_layer=93)
    assert not any("MLA" in r for r in weight_reasons(model))
    reasons = mla_weight_reasons(model)
    assert ffn and len(reasons) == len(ffn)
    assert (
        reasons[0] == f"layer {ffn[0]}: MLA heads/q_lora/kv_lora/nope/rope/v "
        "(16, 1536, 512, 128, 64, 128)"
    )


def _dsa_impl(topk=0):
    """A DSA layer's MLA impl as ``dsa.dsa_reasons`` sees it (by default its
    top-k buffer [8, 2048] int32)."""
    if isinstance(topk, int):
        topk = torch.empty(8, 2048, dtype=torch.int32)
    return SimpleNamespace(
        get_fp8_ds_mla_row_bytes=lambda: 656, sinks=None, topk_indices_buffer=topk
    )


def _dsa_layer(**over):
    """A Kimi-K3.1 DSA layer as ``dsa.dsa_reasons`` sees it (TP8, DCP1)."""
    a = SimpleNamespace(
        impl=_dsa_impl(), num_heads=12, kv_lora_rank=512, qk_rope_head_dim=64,
        qk_nope_head_dim=128, v_head_dim=128, kv_cache_dtype="fp8_ds_mla",
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False, q_pad_num_heads=None,
        hisparse_cache=None, use_pcp=False, dcp_manager=None,
    )  # fmt: skip
    w = SimpleNamespace(
        mla_attn=a, indexer=object(), is_sparse=True, topk_tokens=2048,
        q_lora_rank=1536, g_proj=object(), dcp_q_replicate=False,
    )  # fmt: skip
    for k, v in over.items():
        setattr(a if hasattr(a, k) else w, k, v)
    return SimpleNamespace(self_attn=SimpleNamespace(mla_attn=w))


@pytest.mark.parametrize(
    "env, dcp, over, why",
    [
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {}, None),
        ({"VLLM_KIMI_SD_DSA": "auto"}, 1, {}, None),
        ({}, 1, {}, None),
        ({"VLLM_KIMI_SD_DSA": "off"}, 1, {}, "VLLM_KIMI_SD_DSA=off"),
        (
            {"VLLM_KIMI_SD_DSA": "split"},
            8,
            {},
            "DCP without the MLA wrapper's query gather",
        ),
        ({"VLLM_KIMI_SD_DSA": "split"}, 4, {}, "DCP4 (DCP1 or 8 only)"),
        ({"VLLM_KIMI_SD_DSA": "fused"}, 1, {}, None),
        ({"VLLM_KIMI_SD_DSA": "fused", "VLLM_KIMI_SD_DSA_FOLD": "1"}, 1, {}, None),
        # the fold reads the top-k rows as they are: TOPK wide
        (
            {"VLLM_KIMI_SD_DSA": "auto", "VLLM_KIMI_SD_DSA_FOLD": "1"},
            1,
            {"impl": _dsa_impl(torch.empty(8, 4096, dtype=torch.int32))},
            "not [tokens, 2048] dense int32",
        ),
        # the defaults: auto, the fold
        (
            {},
            1,
            {"impl": _dsa_impl(torch.empty(8, 4096, dtype=torch.int32))},
            "not [tokens, 2048] dense int32",
        ),
        # no buffer, a strided view or int64: the fold refuses, FOLD=0 converts
        ({}, 1, {"impl": _dsa_impl(None)}, "top-k buffer (none)"),
        (
            {},
            1,
            {"impl": _dsa_impl(torch.empty(8, 4096, dtype=torch.int32)[:, :2048])},
            "not [tokens, 2048] dense int32",
        ),
        (
            {"VLLM_KIMI_SD_DSA": "fused"},
            1,
            {"impl": _dsa_impl(torch.empty(8, 2048, dtype=torch.int64))},
            "not [tokens, 2048] dense int32",
        ),
        (
            {"VLLM_KIMI_SD_DSA": "fused", "VLLM_KIMI_SD_DSA_FOLD": "0"},
            1,
            {"impl": _dsa_impl(None)},
            None,
        ),
        # split converts the indices regardless
        (
            {"VLLM_KIMI_SD_DSA": "split", "VLLM_KIMI_SD_DSA_FOLD": "1"},
            1,
            {"impl": _dsa_impl(torch.empty(8, 4096, dtype=torch.int32))},
            None,
        ),
        (
            {"VLLM_KIMI_SD_DSA": "split", "VLLM_KIMI_SD_DSA_SPLITS": "8"},
            1,
            {},
            "VLLM_KIMI_SD_DSA_SPLITS=8",
        ),
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {"kv_cache_dtype": "auto"}, "auto KV"),
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {"num_heads": 16}, "DSA shapes"),
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {"topk_tokens": 1024}, "DSA shapes"),
        (
            {"VLLM_KIMI_SD_DSA": "split"},
            1,
            {"is_aiter_triton_fp4_bmm_enabled": True},
            "FP4 / FP8 MLA bmms",
        ),
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {"g_proj": None}, "output gate"),
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {"dcp_q_replicate": True}, "replication"),
        ({"VLLM_KIMI_SD_DSA": "split"}, 1, {"indexer": None}, "without DSA"),
    ],
)
def test_dsa_reasons_fallbacks(monkeypatch, env, dcp, over, why):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    for k in ("VLLM_KIMI_SD_DSA", "VLLM_KIMI_SD_DSA_FOLD", "VLLM_KIMI_SD_DSA_SPLITS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    reasons = dsa.dsa_reasons(SimpleNamespace(dcp=dcp, num_spec=7), _dsa_layer(**over))
    if why is None:
        assert reasons == []
    else:
        assert any(why in r for r in reasons), reasons


def _pre_layer(fix=None):
    """A DSA layer as ``dsa.prologue_reasons`` sees it: the loaded weights'
    shapes and dtypes (meta tensors), W_UK_T as vLLM's MLA views it."""
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAIndexerKNorm

    def lin(n, k, dtype=torch.bfloat16):
        return SimpleNamespace(weight=torch.empty(n, k, dtype=dtype, device="meta"))

    def norm(n):
        return SimpleNamespace(weight=torch.empty(n, dtype=torch.bfloat16))

    kv_b = torch.empty(12 * 256, 512, dtype=torch.bfloat16, device="meta")
    ind = SimpleNamespace(
        use_fp4=True, k_index_norm=KimiK3DSAIndexerKNorm(128, 1e-5),
        wk_index=lin(128, 7168), wv_index=lin(32, 7168), wq_index=lin(4096, 1536),
    )  # fmt: skip
    a = SimpleNamespace(W_UK_T=kv_b.T.view(512, 12, 256)[..., :128].permute(1, 2, 0))
    w = SimpleNamespace(
        mla_attn=a, indexer=ind, rotary_emb=None, indexer_rope_emb=None,
        g_proj=lin(1536, 7168), fused_qkv_a_proj=lin(2112, 7168),
        q_b_proj=lin(2304, 1536), q_a_layernorm=norm(1536), kv_a_layernorm=norm(512),
    )  # fmt: skip
    if fix is not None:
        fix(w)
    return SimpleNamespace(self_attn=SimpleNamespace(mla_attn=w))


@pytest.mark.parametrize(
    "fix, why",
    [
        (None, None),
        (lambda w: setattr(w.indexer, "use_fp4", False), "FP8 indexer"),
        (
            lambda w: setattr(w.indexer, "k_index_norm", SimpleNamespace()),
            "key norm other than the LayerNorm",
        ),
        (lambda w: setattr(w, "rotary_emb", object()), "NoPE only"),
        (lambda w: setattr(w, "g_proj", None), "no output gate"),
        (
            lambda w: setattr(
                w.indexer.wq_index,
                "weight",
                torch.empty(4096, 1536, dtype=torch.float8_e4m3fn, device="meta"),
            ),
            "w_iq",
        ),
        (
            lambda w: setattr(
                w.mla_attn,
                "W_UK_T",
                torch.empty(12, 512, 128, dtype=torch.bfloat16).transpose(1, 2),
            ),
            "W_UK_T",
        ),
    ],
)
def test_dsa_prologue_reasons(fix, why):
    """VLLM_KIMI_SD_DSA_PROLOGUE: D1a serves the MXFP4 indexer with its key
    LayerNorm, NoPE, the output gate, dense bf16 weights and W_UK_T latent
    contiguous; anything else is a reason (DsaM1Layer raises on it)."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    reasons = dsa.prologue_reasons(_pre_layer(fix))
    if why is None:
        assert reasons == []
    else:
        assert any(why in r for r in reasons), reasons


@pytest.mark.parametrize(
    "over, why",
    [
        ({}, None),
        ({"requires_padding": True}, "padded decode rows"),
        ({"width": 40}, "a block table past max_model_len"),
        ({"rows": 4}, "indexer rows other than the step's decode rows"),
        ({"reqs": 2}, "indexer requests other than the step's"),
        ({"q": 4}, "indexer requests other than the step's"),
        ({"q": 4, "reqs": 2, "bt_rows": 2}, None),
    ],
)
def test_dsa_front_steps_fall_back_to_vllm_ops(over, why):
    """A step the front cannot serve runs vLLM's prologue (fixed at capture)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaFront

    s = 8
    front = object.__new__(DsaFront)
    front.pages = 32
    front.q = over.get("q", s)
    dec = SimpleNamespace(
        query_start_loc=torch.tensor([0, s], dtype=torch.int32),
        requires_padding=over.get("requires_padding", False),
        seq_lens=torch.arange(s, dtype=torch.int32),
    )
    im = SimpleNamespace(
        decode=dec,
        block_table=torch.zeros(
            over.get("bt_rows", 1), over.get("width", 32), dtype=torch.int32
        ),
        num_prefills=0,
        num_decodes=over.get("reqs", 1),
        num_decode_tokens=over.get("rows", s),
        slot_mapping=torch.zeros(s, dtype=torch.int64),
    )
    ix = SimpleNamespace(
        k_cache=SimpleNamespace(kv_cache=torch.zeros(4, 64, 68, dtype=torch.uint8))
    )
    kv = torch.zeros(4, 64, 656, dtype=torch.uint8)
    got = front.step_reasons(ix, im, kv, s)
    assert got == ([] if why is None else [why])


def test_wide_dsa_pre_slots_are_distinct():
    """VLLM_KIMI_SD_WIDE_DSA_PRE: a DSA layer's chunked D1a launches take its own
    slot, then slots below K2's no DSA layer takes, distinct over the layers."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    layers = (*range(3, 92, 4), 92)
    runner = SimpleNamespace(dsa_layers=layers)
    rows = dsa.pre_rows()
    taken = set()
    for i in layers:
        for width in (32, 48, 56, 64):
            slots = dsa.pre_slots(runner, SimpleNamespace(layer_idx=i), width)
            assert slots[0] == i and len(slots) == -(-width // rows)
        extra = set(dsa.pre_slots(runner, SimpleNamespace(layer_idx=i), 64)[1:])
        assert not extra & set(layers) and not extra & taken and max(extra) < 128
        taken |= extra


def _dsa_decode(monkeypatch, mode: str, agree: bool = True):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    monkeypatch.setenv("VLLM_KIMI_SD_DSA", mode)
    monkeypatch.setattr(
        decode_mod, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(decode_mod, "tp_agree", lambda ok, group: ok and agree)
    decode = object.__new__(SpecializedDecode)
    decode.runner = SimpleNamespace(dcp=1, num_spec=7)
    config = SimpleNamespace(dsa_config={"dsa_layers": [4]})
    decode.backbone = SimpleNamespace(config=config, layers={4: _dsa_layer()})
    return decode, dsa


def test_dsa_layers_use_dsa_m1_when_eligible(monkeypatch):
    """VLLM_KIMI_SD_DSA=split: the DSA layers run DsaM1Layer at the widths of
    whole requests whose slices fit the grid (others run vLLM's ops); off:
    none."""
    pytest.importorskip("flydsl")
    decode, _ = _dsa_decode(monkeypatch, "split")
    assert decode._dsa_widths([4], (8, 12, 16)) == [8, 16]
    decode, _ = _dsa_decode(monkeypatch, "auto")
    assert decode._dsa_widths([4], (8,)) == [8]
    decode, _ = _dsa_decode(monkeypatch, "off")
    assert decode._dsa_widths([4], (8,)) == []
    decode, _ = _dsa_decode(monkeypatch, "split")
    assert decode._dsa_widths([], (8,)) == []
    # 64 rows take 4 slices a row (256 items); 128 rows x 4 slices: more items
    # than CTAs
    decode.runner.num_spec = 63
    assert decode._dsa_widths([4], (64,)) == [64]
    decode.runner.num_spec = 127
    with pytest.raises(ValueError, match="whole requests of 128 rows"):
        decode._dsa_widths([4], (128,))
    decode, _ = _dsa_decode(monkeypatch, "auto")
    decode.runner.num_spec = 127
    assert decode._dsa_widths([4], (128,)) == []


def test_dsa_refusal_auto_falls_back_explicit_raises(monkeypatch):
    """A rank's reasons (here another rank's): auto runs vLLM's ops, split
    raises at startup."""
    decode, _ = _dsa_decode(monkeypatch, "auto", agree=False)
    assert decode._dsa_widths([4], (8,)) == []
    decode, _ = _dsa_decode(monkeypatch, "split", agree=False)
    with pytest.raises(ValueError, match="another TP rank's DSA layers"):
        decode._dsa_widths([4], (8,))
    monkeypatch.setenv("VLLM_KIMI_SD_DSA", "split")
    decode.runner.dcp = 4
    monkeypatch.setattr(decode_mod, "tp_agree", lambda ok, group: ok)
    with pytest.raises(ValueError, match="DCP4"):
        decode._dsa_widths([4], (8,))


@pytest.mark.parametrize(
    "dcp, gather, lse_on_e, why",
    [
        (1, False, True, None),
        (8, True, True, None),
        (8, False, True, "DCP without the MLA wrapper's query gather"),
        (8, True, False, "a base-2 attention LSE at DCP"),
        (4, True, True, "DCP4 (DCP1 or 8 only)"),
    ],
)
def test_dsa_layers_run_k2_at_dcp8(monkeypatch, dcp, gather, lse_on_e, why):
    """At DCP8 the DSA layers run vLLM's sparse attention on the rank's KV
    shard, then K2's M1b combines the ranks' partials: served whenever the MLA
    wrapper gathers the query and the LSE is natural-log; any width of whole
    requests (no K2 attention stage to fit). Their wide widths default as at
    DCP1: aiter at 32 rows, vLLM's layers at 64."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    for k in ("VLLM_KIMI_SD_DSA", "VLLM_KIMI_SD_DSA_FOLD", "VLLM_KIMI_SD_DSA_SPLITS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("VLLM_KIMI_SD_WIDE_DSA", raising=False)
    impl = _dsa_impl()
    impl.lse_base_on_e = lse_on_e
    layer = _dsa_layer(
        impl=impl,
        dcp_manager=SimpleNamespace(query_gather=(lambda q: q) if gather else None),
    )
    runner = SimpleNamespace(dcp=dcp, num_spec=7)
    got = dsa.dsa_reasons(runner, layer)
    assert got == ([] if why is None else [why])
    if dcp == 8:
        served = [w for w in (8, 12, 16, 24, 32) if dsa.width_served(runner, w)]
        assert served == [8, 16, 24, 32]
    assert dsa.wide_dsa_modes((32, 64), "0") == {}
    assert dsa.wide_dsa_modes((32, 64)) == {32: "aiter"}


@pytest.mark.parametrize("width, ok", [(8, True), (16, True), (32, True), (64, False)])
def test_k2_dcp8_attention_takes_a_cta_a_token_and_head_group(width, ok):
    """K2's DCP8 attention stage (``VLLM_KIMI_SD_DSA_DCP_ATTN=k2``): 8 head
    groups of 12 a token, one split each over the rank's CSR, a CTA an item:
    up to 32 rows; it merges the indexer's scores, so it needs the buffer."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    runner = SimpleNamespace(dcp=8, num_spec=7)
    layer = _dsa_layer()
    impl = layer.self_attn.mla_attn.mla_attn.impl
    impl.dcp_scores = torch.zeros(4, 2048)
    assert (dsa.dcp_attn_reasons(layer, runner, width) == []) is ok
    impl.dcp_scores = None
    assert "no indexer scores to merge (`dcp_scores`)" in dsa.dcp_attn_reasons(
        layer, runner, width
    )
    key = dsa.dcp_key(width, 8)
    assert (key.groups, key.splits, key.chunk, key.fold) == (8, 1, 2048, False)


def test_k2build_dsa_asserts(monkeypatch):
    """A DSA layer's K2 key: M1b over the dsa_attn slices (no M1c), W_UV bf16;
    K2Build refuses DSA fields that don't fit."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key

    eps = SimpleNamespace(variance_epsilon=1e-5)
    mlp = SimpleNamespace(routed_expert_norm=eps)
    layer = SimpleNamespace(
        mlp=mlp, prev_valid_blocks=3, mlp_res_norm=eps, post_attention_layernorm=eps
    )
    runner = SimpleNamespace(
        num_spec=7, dcp=1, mla_post_off=0, m1c=False, fault={}, fuse_m1b=True
    )
    for part_fp32 in (False, True):
        dk = dsa_attn.DsaAttnBuild(tokens=8, splits=32, chunk=64, part_fp32=part_fp32)
        key = _k2_key(layer, runner, 8, False, True, dk)
        assert (key.m1b_qlen, key.m1b_ranks, key.m1b_splits) == (8, 1, 32)
        assert (key.dsa, key.dsa_p, key.uv_bf16) == (1, 32, True)
        assert not key.m1c and key.part_fp32 == part_fp32
        post = k2.m1b_post(key)
        assert (post.src, post.uv, post.splits) == ("stream", "bf16", 32)
    base = k2.K2Build(tokens=8, nblocks=3, m1b_qlen=8, m1b_ranks=1, m1b_splits=16)
    bad = (
        dict(dsa=1, dsa_p=32),  # M1b's splits are the slices
        dict(dsa=1, dsa_p=16, m1c=True),
        dict(dsa=2, dsa_p=32),
        dict(dsa=1, dsa_p=16, dsa_fold=True),  # the fold: fused only
        dict(dsa=0, part_fp32=True),
        dict(dsa=1, dsa_p=16, m1b_ranks=8),
    )
    for over in bad:
        with pytest.raises(AssertionError):
            k2.build(dataclasses.replace(base, **over))
    with pytest.raises(AssertionError):  # 16 rows: M1b over 8-row requests
        k2.build(dataclasses.replace(base, tokens=16, dsa=1, dsa_p=16))
    with pytest.raises(AssertionError):  # the fold's request rows: fused only
        k2.build(dataclasses.replace(base, dsa=1, dsa_p=16, dsa_qlen=8))


@pytest.mark.parametrize(
    "width, q, env, splits, ok",
    [
        (8, 8, {}, 16, True),
        (16, 8, {}, 16, True),
        (12, 4, {}, 16, True),
        (16, 4, {}, 16, True),
        (12, 8, {}, 16, False),
        (24, 8, {}, 8, True),
        (32, 8, {}, 8, True),
        (64, 8, {}, 4, True),
        (64, 4, {}, 4, True),
        (128, 8, {}, 4, False),
        (8, 8, {"VLLM_KIMI_SD_DSA_SPLITS": "32"}, 32, True),
        (16, 8, {"VLLM_KIMI_SD_DSA_SPLITS": "32"}, 16, True),
        (16, 8, {"VLLM_KIMI_SD_DSA": "split"}, 16, True),
    ],
)
def test_dsa_widths_of_whole_requests_are_served(
    monkeypatch, width, q, env, splits, ok
):
    """K2's sparse attention serves ``width`` rows of ``width // q`` requests: a
    (token, slice) work item a CTA, past 16 rows 8, then 4 slices a token of
    several tiles each; the fold reads every token's request's table row
    (``qlen``) past one request, the converter (``split``) needs none."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    for k in ("VLLM_KIMI_SD_DSA", "VLLM_KIMI_SD_DSA_FOLD", "VLLM_KIMI_SD_DSA_SPLITS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    runner = SimpleNamespace(num_spec=q - 1, dcp=1)
    assert dsa.width_served(runner, width) is ok
    key = dsa.dsa_key(runner, width)
    assert key.tokens == width
    assert key.qlen == (q if key.fold and width > q else 0)
    assert key.splits == splits and key.chunk * splits == 2048


@pytest.mark.parametrize(
    "width, q, ok",
    [
        (8, 8, True),
        (16, 8, True),
        (16, 4, True),
        (12, 4, True),
        (16, 2, True),
        (24, 8, True),
        (32, 8, True),
        (64, 8, True),
        (12, 8, False),
        (128, 8, False),
    ],
)
def test_dsa_front_serves_whole_requests_up_to_64_rows(width, q, ok):
    """``dsa_front`` runs the prologue of ``width // q`` whole requests a step up
    to 64 rows, a request a block-table row (``qlen``) past one request; past 16
    rows the select CTAs take split slices too."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    assert dsa.front_fits(width, q) is ok
    assert dsa.front_qlen(width, q) == (0 if width == q else q)
    if ok:
        key = dsa_front.DsaFrontBuild(
            tokens=width, nblocks=4, delta=True, qlen=dsa.front_qlen(width, q)
        )
        assert dsa_front.requests(key) == (width // q, q)
        nsl = dsa_front.slices(width)
        assert nsl % 4 == 0 and width * nsl <= 256 - (width if width <= 16 else 0)
        assert nsl == {8: 16, 12: 16, 16: 12, 24: 8, 32: 8, 64: 4}[width]


def test_dsa_attn_folds_a_request_a_block_table_row():
    """``host_args`` takes a 2-D table at qlen > 0: its row stride, and bounds
    covering the step's requests' rows."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    key = dsa_attn.DsaAttnBuild(tokens=16, splits=16, fold=True, qlen=8)
    bt = torch.zeros(4, 40, dtype=torch.int32)[:, :32]
    a = dsa_attn.host_args(
        key,
        q=torch.zeros(16, dsa_attn.NH, dsa_attn.ENTRY, dtype=torch.bfloat16),
        kv=torch.zeros(64, dsa_attn.RECORD_BYTES, dtype=torch.uint8),
        iptr=torch.zeros(17, dtype=torch.int32),
        scale=0.1,
        topk=torch.zeros(16, dsa_attn.TOPK, dtype=torch.int32),
        bt=bt,
        bsr=64,
        bs=64,
    )
    assert a["bt_st"] == 40 and a["idx_bytes"] == (40 + 32) * 4


@pytest.mark.parametrize(
    "bs", [1, 2, 3, 7, 48, 64, 96, 576, 1000, 1152, 2048, 2304, 4095, (1 << 26) - 1]
)
def test_dsa_fold_index_math(bs):
    """``dsa_attn``'s fold divides by ``fold_word``'s magic: every token's
    block and row are // and %'s (the converter's), at any block size, over a
    block's edges, the table's end, int32's ends and random tokens; negative and
    out-of-table tokens the invalid slot."""
    import random

    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.dsa_fold import (
        fold_slot,
        fold_unpack,
        fold_word,
    )

    word = fold_word(bs)
    assert 0 <= word < 1 << 63 and fold_unpack(word)[1] == bs
    m, _, s = fold_unpack(word)
    rng = random.Random(bs)
    i32 = (1 << 31) - 1
    toks = [0, 1, bs - 1, bs, bs + 1, i32, i32 - 1, i32 - bs, i32 // bs * bs]
    toks += [k * bs + d for k in (2, 3, 1000, i32 // bs) for d in (-1, 0, 1)]
    toks += [rng.randrange(0, i32 + 1) for _ in range(2000)]
    for tok in toks:
        if 0 <= tok <= i32:
            assert (tok * m) >> s == tok // bs, (bs, tok)
    nblk = max(1, min(64, 5000 // bs))
    bt = rng.sample(range(4 * nblk), nblk)
    bsr = bs + rng.randrange(0, 100)
    end = nblk * bs
    table = [0, bs - 1, bs, end - 1, end, end + 5, -1, -2, -i32 - 1, i32]
    table += [rng.randrange(-bs, end + bs) for _ in range(500)]
    for tok in table:
        want = bt[tok // bs] * bsr + tok % bs if 0 <= tok < end else None
        for invalid in (0, -1):
            got = fold_slot(tok, bt, bsr, word, invalid)
            assert got == (invalid if want is None else want), (bs, tok)


def test_wide_kda_tables_follow_the_kv_cache_groups() -> None:
    """The wide launches read each KDA layer's metadata by its KV cache group:
    vLLM's ``KVCacheGroupSpec`` names the group's layers (``layer_names``)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.wide import WideRuntime
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    def name(i):
        return f"model.layers.{i}.self_attn"

    rt = object.__new__(WideRuntime)
    attn = [SimpleNamespace(prefix=name(i)) for i in range(6)]
    rt.backbone = SimpleNamespace(layers=[SimpleNamespace(self_attn=a) for a in attn])
    rt.weights = dict.fromkeys((1, 2, 4, 5))
    rt.widths = ()
    groups = [
        KVCacheGroupSpec(layer_names=[name(3)], kv_cache_spec=None),
        KVCacheGroupSpec(layer_names=[name(1), name(4)], kv_cache_spec=None),
        KVCacheGroupSpec(layer_names=[name(2), name(5)], kv_cache_spec=None),
    ]
    rt.prepare_kv(SimpleNamespace(kv_cache_groups=groups))
    assert rt.group_of == {1: 0, 2: 1, 4: 0, 5: 1}
    assert rt.reps == [1, 2]
    rt.prepare_kv()
    assert rt.group_of == dict.fromkeys((1, 2, 4, 5), 0) and rt.reps == [1]
