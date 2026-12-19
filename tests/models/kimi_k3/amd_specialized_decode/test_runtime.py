# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's specialized decode without running a model: the switch, its widths
and layers, its refusals (config, loaded weights, caches) and plan() routing.
Only the bf16-copy marking tests need a visible GPU (they use dist_init)."""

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
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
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
from vllm.platforms import current_platform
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


def _vllm_config(**over) -> SimpleNamespace:
    """A supported config: TP8, DCP8 (interleave 1), 7 speculative tokens,
    max_num_seqs 1, an fp8 KV cache, FULL graphs, MRV2.
    `over` sets dotted paths, e.g. `{"parallel_config.data_parallel_size": 2}`."""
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
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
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


@pytest.mark.parametrize(
    "seqs, want",
    [
        (1, (1,)),
        (3, (1, 2, 3)),
        (4, (1, 2, 3, 4)),
        (16, tuple(range(1, 17))),
        (17, tuple(range(1, 17))),
        (32, tuple(range(1, 17))),
    ],
)
def test_regular_decode_widths_follow_max_num_seqs_up_to_max_rows(seqs, want):
    assert DecodeConfig(q=1, max_num_seqs=seqs).widths == want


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


def test_bf16_copies_need_the_specialized_decode():
    cfg = _vllm_config(additional_config={runtime.BF16_COPIES: True})
    with pytest.raises(ValueError, match="needs decode_backend=latency_specialized"):
        specialized_decode_config(cfg)


def test_bf16_copies_are_carried(on_mi355x):
    cfg = _vllm_config(
        additional_config={
            "decode_backend": "latency_specialized",
            runtime.BF16_COPIES: True,
        }
    )
    assert specialized_decode_config(cfg) == DecodeConfig(q=8, bf16_copies=True)


def _linear(quant_config: OnlineQuantizationConfig | None) -> ReplicatedLinear:
    """A linear before load; online FP8 linears hold a meta weight."""
    return ReplicatedLinear(
        8, 4, bias=False, params_dtype=torch.bfloat16, quant_config=quant_config
    )


def _k3_layer_before_load() -> SimpleNamespace:
    """The linears of a Kimi-K3 decoder layer under online FP8 per channel; as
    in the model, up_proj has no quant config."""
    fp8 = OnlineQuantizationConfig(QuantizationConfigArgs(linear="fp8_per_channel"))
    shared = SimpleNamespace(gate_up_proj=_linear(fp8), down_proj=_linear(fp8))
    mlp = SimpleNamespace(
        routed_expert_down_proj=_linear(fp8),
        routed_expert_up_proj=_linear(None),
        shared_experts=shared,
    )
    attn = SimpleNamespace(
        o_proj=_linear(fp8), in_proj_qkvgfab=_linear(fp8), f_b_proj=_linear(fp8)
    )
    return SimpleNamespace(mlp=mlp, self_attn=attn)


def _marked(linear) -> bool:
    return runtime.has_bf16_copy(linear)


def test_bf16_copies_mark_the_online_fp8_linears_the_kernels_read(
    default_vllm_config, dist_init
):
    """Only this rank's kernel layers, and in them only the online-FP8 linears
    K1 / K2 read: KDA layers also keep in_proj and f_b_proj."""
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    config = _k3_text_config()
    layers = [_k3_layer_before_load() for _ in range(93)]
    model = SimpleNamespace(config=config, layers=layers, start_layer=0, end_layer=47)

    nbytes = runtime.mark_bf16_copies(model)

    kinds = {i: k for i, k in layer_kinds(config).items() if i < 47}
    whole = sum(kind == WHOLE for kind in kinds.values())
    assert nbytes == (6 * whole + 4 * (len(kinds) - whole)) * 4 * 8 * 2
    kda, mla = layers[1], layers[3]
    assert kinds[1] == WHOLE and kinds[3] == FFN
    assert all(
        _marked(linear)
        for linear in (
            kda.self_attn.o_proj,
            kda.self_attn.in_proj_qkvgfab,
            kda.self_attn.f_b_proj,
            kda.mlp.routed_expert_down_proj,
            kda.mlp.shared_experts.gate_up_proj,
            kda.mlp.shared_experts.down_proj,
        )
    )
    assert not _marked(kda.mlp.routed_expert_up_proj)
    assert _marked(mla.self_attn.o_proj)
    assert not _marked(mla.self_attn.in_proj_qkvgfab)
    assert not _marked(layers[0].self_attn.o_proj)  # dense, no kernel
    assert not _marked(layers[50].self_attn.o_proj)  # another PP rank's


@pytest.mark.parametrize(
    "linear", ["fp8_per_tensor", "fp8_per_block", "fp8_per_channel"]
)
def test_bf16_copy_keeps_the_loaded_weight_beside_the_fp8_one(
    default_vllm_config, dist_init, workspace_init, linear
):
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    quant_config = OnlineQuantizationConfig(QuantizationConfigArgs(linear=linear))
    torch.manual_seed(0)
    loaded = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")

    def load(keep: bool):
        with torch.device("cuda"):
            layer = ReplicatedLinear(
                256, 256, bias=False, params_dtype=torch.bfloat16,
                quant_config=quant_config,
            )  # fmt: skip
        if keep:
            runtime.keep_bf16_copy(layer)
            runtime.keep_bf16_copy(layer)  # idempotent
        layer.weight.weight_loader(layer.weight, loaded)
        return layer

    kept = load(keep=True)
    assert kept.weight.dtype == current_platform.fp8_dtype()
    assert torch.equal(kept.unquantized_weight, loaded)
    assert runtime.dense_weight(kept) is kept.unquantized_weight
    assert not hasattr(load(keep=False), "unquantized_weight")


class _QuantizedCheckpointMethod:
    """Stands in for the linear method of a quantized checkpoint, the source of
    an online linear's requantization."""


def test_bf16_copies_refuse_linears_that_requantize_a_checkpoint(
    default_vllm_config, dist_init
):
    """One requantized linear refuses the whole key, before any linear is marked,
    and the message names the layer, the source and the key."""
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    config = _k3_text_config()
    layers = [_k3_layer_before_load() for _ in range(93)]
    layers[3].self_attn.o_proj.quant_method.set_requantization_source(
        _QuantizedCheckpointMethod()
    )
    model = SimpleNamespace(config=config, layers=layers, start_layer=0, end_layer=47)

    with pytest.raises(ValueError) as error:
        runtime.mark_bf16_copies(model)

    message = str(error.value)
    assert "layer 3 self_attn.o_proj" in message
    assert "_QuantizedCheckpointMethod" in message
    assert runtime.BF16_COPIES in message
    # layer 1 (KDA) precedes the refused layer: its linears were not marked
    assert not _marked(layers[1].self_attn.o_proj)
    assert not _marked(layers[3].mlp.shared_experts.down_proj)


def test_supported_config_is_accepted(supported_vllm_config):
    assert specialized_decode_config(supported_vllm_config) == DecodeConfig(q=8)


@pytest.fixture
def supported_vllm_config(tmp_path, monkeypatch, on_mi355x):
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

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
@pytest.mark.parametrize(
    "cache_dtype, m1",
    [("fp8", True), ("auto", False)],
    ids=["m1", "vllm-mla-ops"],
)
def test_regular_decode_config_is_accepted(on_mi355x, dcp, cache_dtype, m1):
    """Ordinary decode retains DCP1 and DCP8 support, with or without M1."""
    cfg = _vllm_config(
        speculative_config=None,
        **{
            "parallel_config.decode_context_parallel_size": dcp,
            "cache_config.cache_dtype": cache_dtype,
        },
    )
    assert specialized_decode_config(cfg) == DecodeConfig(q=1, m1=m1)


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
        ({"speculative_config.num_speculative_tokens": 16}, "more than 15"),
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
    cfg = _vllm_config(**{"parallel_config.tensor_parallel_size": 4})
    with pytest.raises(ValueError) as e:
        specialized_decode_config(cfg)
    for reason in ("TP 4", "this GPU", "decode_backend=auto"):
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
        non_spec_state_indices_tensor=None,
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
    assert step_reason(_kda_metadata(**md), "kda", width, q=4) == why


def test_steps_need_metadata():
    assert step_reason(None, "kda", 4, q=4) == "no metadata"


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_steps_accept_pure_regular_decode(width):
    md = _kda_metadata(
        spec_sequence_masks=None,
        num_decodes=width,
        num_spec_decodes=0,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.arange(width, dtype=torch.int32),
        uniform_spec_sequence_length=None,
    )
    assert step_reason(md, "kda", width, q=1) is None


def test_regular_decode_falls_back_when_speculation_is_configured():
    md = _kda_metadata(
        spec_sequence_masks=None,
        num_decodes=4,
        num_spec_decodes=0,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.arange(4, dtype=torch.int32),
        uniform_spec_sequence_length=None,
    )
    assert step_reason(md, "kda", 4, q=4) == "not spec-verify"


@pytest.mark.parametrize(
    "width, state_indices",
    [
        (4, torch.arange(3, dtype=torch.int32)),
        (4, torch.arange(4, dtype=torch.int32).view(2, 2)),
        (4, None),
    ],
)
def test_regular_decode_requires_one_state_slot_per_row(width, state_indices):
    md = _kda_metadata(
        spec_sequence_masks=None,
        num_decodes=width,
        num_spec_decodes=0,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=state_indices,
        uniform_spec_sequence_length=None,
    )
    assert step_reason(md, "kda", width, q=1) == "not uniform"


def test_regular_decode_k1_metadata_uses_one_accepted_token_per_row():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k1_metadata

    state_indices = torch.tensor([7, 11, 13, 17], dtype=torch.int32)
    accepted = torch.ones(8, dtype=torch.int32)
    m = SimpleNamespace(
        num_spec_decodes=0,
        non_spec_state_indices_tensor=state_indices,
    )
    qlen, state_view, num_accepted = _k1_metadata(
        m, SimpleNamespace(regular_num_accepted=accepted)
    )
    assert qlen == 1
    assert state_view.shape == (4, 1)
    assert state_view[:, 0].tolist() == state_indices.tolist()
    assert num_accepted.data_ptr() == accepted.data_ptr()
    assert num_accepted.tolist() == [1, 1, 1, 1]


def test_spec_decode_k1_metadata_is_unchanged():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k1_metadata

    state_indices = torch.arange(8, dtype=torch.int32).view(2, 4)
    accepted = torch.tensor([2, 4], dtype=torch.int32)
    m = SimpleNamespace(
        num_spec_decodes=2,
        spec_state_indices_tensor=state_indices,
        num_accepted_tokens=accepted,
    )
    qlen, state_view, num_accepted = _k1_metadata(m, SimpleNamespace())
    assert qlen == 4
    assert state_view is state_indices
    assert num_accepted is accepted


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
    assert step_reason(md, "kda", 4, q=4, mla_prefix="mla") == why


class _Kernel:
    def launch(self, step, positions, hidden_states, residual, prefix_delta):
        return "kernel", step.width


def _decode(monkeypatch, mode=CUDAGraphMode.FULL, md=None, q=4, mla_prefix=""):
    """An executor with kernels on layers 1 and 2 at widths 4 and 8, bound to a
    KV cache, under a forward context of `mode`."""
    decode = object.__new__(SpecializedDecode)
    decode.config = DecodeConfig(q=q)
    decode.runner = SimpleNamespace(kda_prefix="kda", mla_prefix=mla_prefix)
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


@pytest.mark.parametrize("mla_prefix", ["", "mla"], ids=["vllm-mla-ops", "m1"])
def test_plan_runs_regular_decode(monkeypatch, mla_prefix):
    md = _kda_metadata(
        spec_sequence_masks=None,
        num_decodes=4,
        num_spec_decodes=0,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.arange(4, dtype=torch.int32),
        uniform_spec_sequence_length=None,
    )
    if mla_prefix:
        md[mla_prefix] = SimpleNamespace(
            decode=SimpleNamespace(max_qo_len=1),
            num_prefills=0,
            num_decode_tokens=4,
        )
    step = _decode(monkeypatch, md=md, q=1, mla_prefix=mla_prefix).plan(
        torch.zeros(4), None
    )
    assert step is not None and step.width == 4


def test_plan_runs_regular_decode_above_max_rows_stock(monkeypatch):
    width = 17
    md = _kda_metadata(
        spec_sequence_masks=None,
        num_decodes=width,
        num_spec_decodes=0,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.arange(width, dtype=torch.int32),
        uniform_spec_sequence_length=None,
    )
    assert _decode(monkeypatch, md=md, q=1).plan(torch.zeros(width), None) is None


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


def test_plan_runs_stock_before_a_kv_cache_is_bound(monkeypatch):
    decode = _decode(monkeypatch)
    decode._kv = None
    assert decode.plan(torch.zeros(4), None) is None


def test_plan_refuses_a_kv_cache_bound_behind_its_back(monkeypatch):
    decode = _decode(monkeypatch)
    monkeypatch.setattr(SpecializedDecode, "_kv_key", lambda self: (3, 4))
    with pytest.raises(RuntimeError, match="without prepare_kv"):
        decode.plan(torch.zeros(4), None)


def test_plan_accepts_the_cache_rebound_at_another_block_count(monkeypatch):
    """An extensible KV cache re-binds its views at the same addresses with the
    final block count; any other change still needs prepare_kv."""
    kv_key = SpecializedDecode._kv_key
    decode = _decode(monkeypatch)
    monkeypatch.setattr(SpecializedDecode, "_kv_key", kv_key)
    pool = torch.zeros(8, 2, 3)
    attn = SimpleNamespace(kv_cache=(None, pool))
    decode.kda = [SimpleNamespace(layer=SimpleNamespace(self_attn=attn))]
    decode._kv = decode._kv_key()
    attn.kv_cache = (None, pool[:5])
    assert decode.plan(torch.zeros(4), None) is not None
    attn.kv_cache = (None, pool.view(8, 3, 2))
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
    `test_unserved_steps_are_refused`)."""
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
