# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of the Muse Spark monokernel (`--monokernel`).

The guards run on real vLLM configs and on a tiny real Muse Spark model
(Quark MXFP4 experts, ROCm AITER FA, a bf16 LBHNC KV cache). The FlyDSL
launches build only for the TEP8 checkpoint shapes, so the step tests run
them as the stock layer pieces they replace: from layer i's attention output
to layer i+1's q, o-gate and KV insert, reading and writing the device
memory at the pointers the host passes. A mono step must then match the
stock layer loop: hidden states, aux hidden states and KV caches.
"""

import dataclasses
import inspect
import json
from typing import Any

import pytest
import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CUDAGraphMode,
    KernelConfig,
    KVTransferConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    WeightTransferConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.models.muse_spark.amd import fp8_dense
from vllm.models.muse_spark.amd.model import norm_residual_then_norm
from vllm.models.muse_spark.amd.mono import requests_option, ring1_option
from vllm.models.muse_spark.amd.mono.decoder import (
    FIRST_LAYER,
    K3_ROWS,
    K5_ROWS,
    LAST_LAYER,
    HealthWords,
    MonoDims,
    MonoKernels,
    MuseSparkMono,
    bucket_of,
    built_buckets,
    collect_layer_weights,
    config_refusals,
    deployment_refusals,
    fused_attention_layers,
    kv_cache_refusal,
    layer_refusals,
    mono_rows,
    ring1_shared,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.muse_spark import MuseSparkTextConfig

# The GPU tests share one tiny model and its single-rank parallel state.
pytestmark = pytest.mark.skip_global_cleanup

NUM_LAYERS = 62
ROWS_PER_REQUEST = 8
# The request count the largest build serves, and every build size.
MAX_MONO_REQUESTS = K5_ROWS[-1] // ROWS_PER_REQUEST
ALL_BUILDS = sorted({*K3_ROWS, *K5_ROWS})

# The text config of Muse-Spark-Open-816B-A42B (the shape the kernels build).
CHECKPOINT_TEXT: dict[str, Any] = {
    "model_type": "muse_spark_text",
    "attention_bias": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "final_logit_softcapping": 20.0,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 8192,
    "intermediate_size": 16384,
    "max_position_embeddings": 1048576,
    "moe_hidden_size": 4096,
    "moe_intermediate_size": 4096,
    "num_attention_heads": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": NUM_LAYERS,
    "num_key_value_heads": 16,
    "num_local_experts": 256,
    "num_shared_experts": 0,
    "output_multiplier": 0.17677669529663687,
    "post_norm_eps": 1e-08,
    "qk_scale_factor": 5.4730064863875,
    "residual_gate_temperature": 0.3,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "routed_scaling_factor": 1.0,
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "vocab_size": 202048,
    # Full attention (and no RoPE) every 4th layer from layer 1.
    "layer_types": [
        "full_attention" if i % 4 == 1 else "sliding_attention"
        for i in range(NUM_LAYERS)
    ],
    "layer_rope_theta": [0 if i % 4 == 1 else 500000.0 for i in range(NUM_LAYERS)],
    "mlp_layer_types": ["sparse"] * NUM_LAYERS,
}
# One TP rank of the checkpoint's layout at TP = EP = 1.
TINY_TEXT = CHECKPOINT_TEXT | {
    "hidden_size": 512,
    "intermediate_size": 512,
    "moe_hidden_size": 256,
    "moe_intermediate_size": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "num_local_experts": 8,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
}
_MX_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "round_method": "half_even",
    "scale_type": "float",
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
    "observer_cls": "PerBlockMXObserver",
    "is_scale_quant": False,
}


def _quark_exclude(num_experts: int) -> list[str]:
    """The checkpoint's exclusions: everything but the experts of layers 1-60."""
    names = ["lm_head"]
    for i in range(NUM_LAYERS):
        layer = f"model.language_model.layers.{i}"
        names += [f"{layer}.self_attn.{p}_proj" for p in ("q", "k", "v", "o", "gate")]
        names += [f"{layer}.mlp.{p}" for p in ("gate", "pre_expert_proj")]
        names.append(f"{layer}.mlp.post_expert_proj")
        if i in (0, NUM_LAYERS - 1):
            names += [
                f"{layer}.mlp.experts.{e}.{p}_proj"
                for e in range(num_experts)
                for p in ("gate", "up", "down")
            ]
    return names


def _checkpoint_config(text: dict[str, Any]) -> dict[str, Any]:
    return {
        "architectures": ["MuseSparkForConditionalGeneration"],
        "model_type": "muse_spark",
        "dtype": "bfloat16",
        "image_token_id": 500,
        "audio_token_id": 501,
        "video_token_id": 502,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 64,
        "out_hidden_size": 256,
        "text_config": text,
        "vision_config": {
            "model_type": "muse_spark_vision",
            "hidden_act": "gelu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_norm_eps": 1e-05,
            "layer_types": ["full_attention"],
            "max_position_embeddings": 64,
            "merge_size": 2,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
        },
        "audio_config": {
            "model_type": "muse_spark_audio",
            "conv_kernel_size": 7,
            "depths": [1],
            "hidden_act": "gelu",
            "hidden_sizes": [64],
            "mlp_ratio": 4.0,
            "num_hidden_layers": 1,
            "out_hidden_size": text["hidden_size"],
            "patch_sizes": [16],
            "rms_norm_eps": 1e-06,
        },
        "quantization_config": {
            "quant_method": "quark",
            "global_quant_config": {
                "input_tensors": _MX_FP4 | {"is_dynamic": True},
                "weight": _MX_FP4 | {"is_dynamic": False},
                "output_tensors": None,
                "bias": None,
            },
            "exclude": _quark_exclude(text["num_local_experts"]),
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "kv_cache_quant_config": {},
            "export": {"kv_cache_group": [], "pack_method": "reorder"},
        },
    }


# The target_layer_ids of Muse-Spark-Open-DSpark.
DSPARK_TARGETS = [13, 29, 45, 57, 61]
DSPARK = {
    "model_type": "muse_spark_dspark",
    "num_hidden_layers": 2,
    "moe": {"is_enabled": False},
    "global_attn_cfg": [2048],
    "layer_types": ["sliding_attention"] * 2,
    "target_layer_ids": DSPARK_TARGETS,
    "num_target_layers": len(DSPARK_TARGETS),
    "markov_rank": 8,
    "markov_head_type": "vanilla",
    "dflash_config": {"causal": True, "target_layer_ids": DSPARK_TARGETS},
}


# The online FP8 dense linears of the Muse Spark docs (qkv_proj, pooler, unpooler).
FP8_DENSE = {"linear": "fp8_per_channel", "ignore": ["*o_proj"]}


def _vllm_config(
    target,
    draft=None,
    tp: int = 1,
    cache_dtype: str = "auto",
    fp8_dense: bool = False,
    cache: dict[str, Any] | None = None,
    monokernel: bool = False,
    **parallel,
) -> VllmConfig:
    from vllm.config.quantization import QuantizationConfigArgs

    cache_args = {"block_size": 16, "cache_dtype": cache_dtype, **(cache or {})}
    model_config = ModelConfig(
        model=str(target),
        tokenizer_mode="skip",
        dtype="bfloat16",
        max_model_len=4096,
        language_model_only=True,
        enforce_eager=True,
        quantization_config=(
            QuantizationConfigArgs(**FP8_DENSE) if fp8_dense else None
        ),
    )
    # Config-only: "mp" skips the executor's local GPU count check.
    parallel_config = ParallelConfig(
        tensor_parallel_size=tp,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        **parallel,
    )
    speculative_config = None
    if draft is not None:
        speculative_config = SpeculativeConfig(
            model=str(draft),
            method="dspark",
            num_speculative_tokens=ROWS_PER_REQUEST - 1,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    return VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        speculative_config=speculative_config,
        cache_config=CacheConfig(**cache_args),
        attention_config=AttentionConfig(backend="ROCM_AITER_FA"),
        kernel_config=KernelConfig(monokernel=monokernel),
    )


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("muse_spark")
    for name, config in (("tiny", _checkpoint_config(TINY_TEXT)), ("dspark", DSPARK)):
        (root / name).mkdir()
        (root / name / "config.json").write_text(json.dumps(config))
    return root


# ---------------------------------------------------------------- host guards


def test_buckets_pad_rows_up_to_the_next_build() -> None:
    assert [bucket_of(r) for r in (8, 16, 24, 32, 40, 64, 72, 96, 104, 128)] == [
        8, 16, 32, 32, 64, 64, 96, 96, 128, 128,
    ]  # fmt: skip
    assert [bucket_of(r) for r in (0, 4, 12, 136)] == [None] * 4
    assert built_buckets(mono_rows(1, None)) == [8]
    assert built_buckets(mono_rows(3, None)) == [8, 16, 32]
    assert built_buckets(mono_rows(128, None)) == ALL_BUILDS
    assert mono_rows(128, None) == mono_rows(MAX_MONO_REQUESTS, None)


@pytest.mark.parametrize(
    ("extra", "max_num_seqs", "rows", "buckets"),
    [
        (
            {},
            MAX_MONO_REQUESTS,
            [ROWS_PER_REQUEST * n for n in range(1, MAX_MONO_REQUESTS + 1)],
            ALL_BUILDS,
        ),
        ({"monokernel_requests": [1, 2]}, 16, [8, 16], [8, 16]),
        ({"monokernel_requests": [3]}, 16, [24], [32]),
        ({"monokernel_requests": [2, 5, 16]}, 4, [16], [16]),
        ({"monokernel_requests": [4]}, 2, [], []),
    ],
)
def test_requests_option_selects_the_steps_and_builds(
    extra, max_num_seqs, rows, buckets
) -> None:
    config = SimpleNamespace(additional_config=extra)
    assert mono_rows(max_num_seqs, requests_option(config)) == rows
    assert built_buckets(rows) == buckets


def _ring1_config(extra, placement="hot"):
    replicas = SimpleNamespace(placement=placement)
    return SimpleNamespace(
        additional_config=extra,
        parallel_config=SimpleNamespace(expert_replica_config=replicas),
    )


@pytest.mark.parametrize("value", [1, "true", None])
def test_ring1_option_takes_a_bool(checkpoints, value) -> None:
    config = _vllm_config(checkpoints / "tiny")
    config.additional_config = {"monokernel_ep_ring1": value}
    with pytest.raises(ValueError, match="monokernel_ep_ring1"):
        ring1_option(config)

@pytest.mark.parametrize(
    ("extra", "placement", "want"),
    [
        ({}, "hot", False),
        ({}, "ring1", True),
        ({"monokernel_ep_ring1": True}, "hot", True),
        ({"monokernel_ep_ring1": True}, "ring1", True),
        ({"monokernel_ep_ring1": False}, "hot", False),
        ({"monokernel_ep_ring1": False}, "ring1", False),
    ],
)
def test_ring1_option_follows_the_ring1_placement_unless_set(
    extra, placement, want
) -> None:
    assert ring1_option(_ring1_config(extra, placement)) is want


@dataclasses.dataclass
class _ExpertWeights:
    w13: torch.Tensor
    w2: torch.Tensor
    w13s: torch.Tensor
    w2s: torch.Tensor
    ring1: tuple[torch.Tensor, ...] | None = None


def _ring1_layers(shapes, ring1=True, own_first=True, dtypes=(torch.uint8,) * 4):
    """Fake kernel layers whose expert tensors are uint8 views of the first (or,
    own_first False, second) halves of `[local + local]` storages of `dtypes`
    holding a known copy."""
    weights, layers, copies = {}, {}, {}
    for i in (FIRST_LAYER, LAST_LAYER):
        storages, own, copy = [], [], []
        for n, (shape, dtype) in enumerate(zip(shapes, dtypes, strict=True)):
            raw = torch.arange(2 * shape[0] * shape[1], dtype=torch.uint8).view(
                2 * shape[0], shape[1]
            ) + (i + n)
            st = raw.view(dtype)
            half = st[: shape[0]] if own_first else st[shape[0] :]
            storages.append(st)
            own.append(half.view(torch.uint8))
            copy.append(raw[shape[0] :].clone())
        w13, w2, w13s, w2s = own
        weights[i] = _ExpertWeights(w13, w2, w13s, w2s)
        rep = SimpleNamespace(ring1=ring1, storages=tuple(storages))
        layers[i] = SimpleNamespace(feed_forward=SimpleNamespace(expert_replicas=rep))
        copies[i] = copy
    return layers, weights, copies


# The expert parameters' storage dtypes: MXFP4 weights and E8M0 scales, either
# typed or as raw bytes.
_EXPERT_STORAGE_DTYPES = [
    pytest.param((torch.uint8,) * 4, id="uint8"),
    pytest.param(
        (torch.float4_e2m1fn_x2,) * 2 + (torch.float8_e8m0fnu,) * 2, id="fp4_e8m0"
    ),
]


@pytest.mark.parametrize("dtypes", _EXPERT_STORAGE_DTYPES)
def test_ring1_shared_views_the_ring1_placement_copies(dtypes) -> None:
    """The kernels' ring1 copies are the second halves of the placement's
    storages, viewed (no copy) in the own tensors' shapes and order, whatever
    the storages' dtype."""
    shapes = [(4, 6), (4, 3), (4, 2), (4, 1)]  # w13, w2, w13 scales, w2 scales
    layers, weights, copies = _ring1_layers(shapes, dtypes=dtypes)
    out = ring1_shared(layers, weights)
    assert out is not None and out.keys() == weights.keys()
    for i, lw in out.items():
        assert lw.ring1 is not None
        w13, w13s, w2, w2s = lw.ring1
        st = layers[i].feed_forward.expert_replicas.storages
        for got, want, storage in zip((w13, w2, w13s, w2s), copies[i], st, strict=True):
            assert torch.equal(got, want)
            assert got.untyped_storage().data_ptr() == storage.data_ptr()


@pytest.mark.parametrize("case", ["hot", "not_first_half"])
def test_ring1_shared_refuses_other_storages(case) -> None:
    """Without the ring1 placement, or where the kernels' tensors are not the
    storages' first halves, the kernels receive their own copies."""
    shapes = [(4, 6), (4, 3), (4, 2), (4, 1)]
    layers, weights, _ = _ring1_layers(
        shapes, ring1=case != "hot", own_first=case != "not_first_half"
    )
    assert ring1_shared(layers, weights) is None


@pytest.mark.parametrize(
    "value", [[], [0], [MAX_MONO_REQUESTS + 1], [True], [1.0], "1,2", 2]
)
def test_requests_option_rejects_bad_values(value) -> None:
    config = SimpleNamespace(additional_config={"monokernel_requests": value})
    with pytest.raises(ValueError, match="monokernel_requests"):
        requests_option(config)


def test_kv_cache_guard_accepts_only_dense_lbhnc_of_the_configured_dtype() -> None:
    lbhnc = torch.empty(10, 2, 16, 128, dtype=torch.bfloat16, device="meta")
    assert kv_cache_refusal(lbhnc, 2, kv_fp8=False) is None
    assert kv_cache_refusal(lbhnc, 2, kv_fp8=True) == "kv:torch.bfloat16"
    lhbnc = torch.empty(2, 10, 16, 128, dtype=torch.bfloat16, device="meta")
    assert str(kv_cache_refusal(lhbnc.transpose(0, 1), 2, False)).startswith(
        "kv:stride"
    )
    # vLLM allocates an fp8 cache as uint8; the backend views it as e4m3.
    for dtype in (torch.uint8, torch.float8_e4m3fn):
        fp8 = torch.empty(10, 2, 16, 128, dtype=dtype, device="meta")
        assert kv_cache_refusal(fp8, 2, kv_fp8=True) is None
        assert kv_cache_refusal(fp8, 2, kv_fp8=False) == f"kv:{dtype}"
    e5m2 = torch.empty(10, 2, 16, 128, dtype=torch.float8_e5m2, device="meta")
    assert kv_cache_refusal(e5m2, 2, kv_fp8=True) == "kv:torch.float8_e5m2"
    block32 = torch.empty(10, 2, 32, 128, dtype=torch.bfloat16, device="meta")
    assert str(kv_cache_refusal(block32, 2, False)).startswith("kv:shape")
    unbound = torch.empty(0, dtype=torch.bfloat16)
    assert kv_cache_refusal(unbound, 2, False) == "kv:unbound"


def test_config_guard_accepts_only_the_checkpoint_shape() -> None:
    assert config_refusals(MuseSparkTextConfig(**CHECKPOINT_TEXT)) == []
    assert config_refusals(MuseSparkTextConfig(**TINY_TEXT)) == [
        "config.hidden_size=512 (kernel: 8192)",
        "config.moe_hidden_size=256 (kernel: 4096)",
        "config.moe_intermediate_size=256 (kernel: 4096)",
        "config.num_local_experts=8 (kernel: 256)",
        "config.num_attention_heads=16 (kernel: 128)",
        "config.num_key_value_heads=2 (kernel: 16)",
    ]


def _moe_parallel(use_ep: bool = True, ep_size: int = 8, ep_rank: int = 3):
    return FusedMoEParallelConfig(
        tp_size=1 if use_ep else ep_size,
        pcp_size=1,
        dp_size=1,
        ep_size=ep_size if use_ep else 1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=ep_rank if use_ep else 0,
        sp_size=1,
        use_ep=use_ep,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )


def test_deployment_guard_accepts_only_tep8_with_dspark(checkpoints) -> None:
    tiny, dspark = checkpoints / "tiny", checkpoints / "dspark"
    tep8 = _vllm_config(tiny, dspark, tp=8)
    assert deployment_refusals(tep8, 3, 8, _moe_parallel()) == []
    for cache_dtype in ("fp8", "fp8_e4m3"):
        fp8 = _vllm_config(tiny, dspark, tp=8, cache_dtype=cache_dtype)
        assert deployment_refusals(fp8, 3, 8, _moe_parallel()) == []

    tp4 = _vllm_config(tiny, dspark, tp=4, expert_placement_strategy="round_robin")
    tp4.parallel_config.enable_expert_parallel = False
    assert deployment_refusals(tp4, 3, 4, _moe_parallel(use_ep=False)) == [
        "tensor_parallel_size=4 (kernel: 8)",
        "expert parallelism off (needs --enable-expert-parallel)",
        "expert placement round_robin",
        "MoE layers not expert parallel",
    ]

    no_draft = _vllm_config(tiny, tp=8, cache_dtype="fp8_e5m2")
    no_draft.lora_config = LoRAConfig()
    no_draft.model_config.enable_sleep_mode = True
    no_draft.weight_transfer_config = WeightTransferConfig()
    assert deployment_refusals(no_draft, 3, 8, _moe_parallel()) == [
        "needs speculative decoding with 7 draft tokens",
        "LoRA on",
        "sleep mode on",
        "weight transfer on",
        "kv_cache_dtype=fp8_e5m2 (kernel: bf16, fp8_e4m3)",
    ]


# The connectors that need no per-layer KV hooks (wait_for_layer_load /
# save_kv_layer), which the kernels never call.
STEP_LEVEL_CONNECTORS = (
    "OffloadingConnector",
    "SimpleCPUOffloadConnector",
    "UMBPStoreConnector",
)


def _connector(name: str, **extra) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector=name, kv_role="kv_both", kv_connector_extra_config=extra
    )


def _multi(*children: dict[str, Any]) -> KVTransferConfig:
    return _connector("MultiConnector", connectors=list(children))


def _child(name: str, **fields) -> dict[str, Any]:
    return {"kv_connector": name, "kv_role": "kv_both", **fields}


def _refused(name: str) -> list[str]:
    return [f"KV connector {name} (not known to run without per-layer KV hooks)"]


@pytest.mark.parametrize(
    "name", sorted(KVConnectorFactory._registry.keys() - {"MultiConnector"})
)
def test_deployment_guard_takes_only_connectors_without_layer_hooks(
    checkpoints, name
) -> None:
    """Every registered connector, alone or in a MultiConnector beside a
    step-level one: the step-level ones run beside the kernels, and every
    other one, including one registered later, refuses until it is known to
    need no per-layer hooks."""
    tep8 = _vllm_config(checkpoints / "tiny", checkpoints / "dspark", tp=8)
    for config in (
        _connector(name),
        _multi(_child("OffloadingConnector"), _child(name)),
    ):
        tep8.kv_transfer_config = config
        want = [] if name in STEP_LEVEL_CONNECTORS else _refused(name)
        assert deployment_refusals(tep8, 3, 8, _moe_parallel()) == want


@pytest.mark.parametrize(
    ("config", "refused"),
    [
        (_multi(*(_child(n) for n in STEP_LEVEL_CONNECTORS)), None),
        (_multi(), "MultiConnector"),
        (
            _multi(_child("OffloadingConnector", kv_connector_module_path="my.kv")),
            "OffloadingConnector",
        ),
        (
            KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_module_path="my.kv",
            ),
            "OffloadingConnector",
        ),
    ],
    ids=["step-level", "empty", "child-module-path", "module-path"],
)
def test_deployment_guard_on_composed_connectors(checkpoints, config, refused) -> None:
    """A MultiConnector runs beside the kernels only when it holds connectors
    and every one is a known step-level one; one loaded from another module
    refuses."""
    tep8 = _vllm_config(checkpoints / "tiny", checkpoints / "dspark", tp=8)
    tep8.kv_transfer_config = config
    want = [] if refused is None else _refused(refused)
    assert deployment_refusals(tep8, 3, 8, _moe_parallel()) == want


@pytest.mark.parametrize("simple", [False, True])
def test_deployment_guard_takes_kv_offloading(checkpoints, monkeypatch, simple) -> None:
    """`--kv-offloading-size` configures a step-level connector."""
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "1" if simple else "0")
    tep8 = _vllm_config(
        checkpoints / "tiny",
        checkpoints / "dspark",
        tp=8,
        cache={"kv_offloading_size": 4},
    )
    assert tep8.kv_transfer_config.kv_connector in STEP_LEVEL_CONNECTORS
    assert deployment_refusals(tep8, 3, 8, _moe_parallel()) == []


@pytest.mark.parametrize("block_size", [32, 64])
def test_deployment_guard_needs_16_token_kv_blocks(checkpoints, block_size) -> None:
    tep8 = _vllm_config(
        checkpoints / "tiny",
        checkpoints / "dspark",
        tp=8,
        cache={"block_size": block_size},
    )
    assert deployment_refusals(tep8, 3, 8, _moe_parallel()) == [
        f"block_size={block_size} (kernel: 16)"
    ]


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm monokernel default")
@pytest.mark.parametrize(
    ("monokernel", "block_size", "want"),
    [(True, None, 16), (True, 32, 32), (False, None, CacheConfig.DEFAULT_BLOCK_SIZE)],
)
def test_monokernel_defaults_to_16_token_kv_blocks(
    checkpoints, monokernel, block_size, want
) -> None:
    """--monokernel without --block-size takes the kernels' 16-token blocks;
    a block size the user chose is kept (and the deployment guard refuses it)."""
    config = _vllm_config(
        checkpoints / "tiny",
        checkpoints / "dspark",
        tp=8,
        cache={"block_size": block_size},
        monokernel=monokernel,
    )
    assert config.cache_config.block_size == want


# ------------------------------------------------- the tiny model on one GPU


def _on_gfx950() -> bool:
    if not (current_platform.is_rocm() and torch.cuda.is_available()):
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="Muse Spark on ROCm needs AITER's gfx950 kernels"
)


@dataclasses.dataclass(slots=True)
class TinyModel:
    lm: Any
    vllm_config: VllmConfig
    dims: MonoDims
    refusals_before_finalize: list[str]
    kv_specs: dict[str, Any]

    @property
    def model(self):
        return self.lm.model

    @property
    def layers(self):
        return self.lm.model.layers


@pytest.fixture(scope="module")
def tiny_model(request, checkpoints):
    """The tiny model; `indirect` param True: with FP8 dense linears."""
    from vllm.config.load import LoadConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.muse_spark.amd.multimodal import MuseSparkForConditionalGeneration
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.workspace import init_workspace_manager

    with pytest.MonkeyPatch.context() as env:
        env.setenv("VLLM_ROCM_USE_AITER", "1")
        env.setenv("VLLM_KV_CACHE_LAYOUT", "LBHNC")
        from vllm._aiter_ops import rocm_aiter_ops

        rocm_aiter_ops.refresh_env_variables()
        device = torch.device("cuda", 0)
        torch.accelerator.set_device_index(device)
        vllm_config = _vllm_config(
            checkpoints / "tiny",
            checkpoints / "dspark",
            fp8_dense=getattr(request, "param", False),
        )
        store = checkpoints / "dist_store"
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method=f"file://{store}",
                backend="nccl",
            )
            ensure_model_parallel_initialized(1, 1)
            init_workspace_manager(device)
            with set_default_torch_dtype(torch.bfloat16), device:
                lm = MuseSparkForConditionalGeneration(vllm_config=vllm_config)
            model_config = vllm_config.model_config
            text_config = model_config.hf_text_config
            dims = MonoDims.from_config(text_config, 1)
            before = layer_refusals(lm.model, dims)
            DummyModelLoader(LoadConfig(load_format="dummy")).load_weights(
                lm, model_config
            )
            lm.load_weights([])
            process_weights_after_loading(lm, model_config, device)
            # A preceding CPU test may have populated the shared RoPE cache.
            lm.to(device)
            kv = dict(
                block_size=16,
                num_kv_heads=dims.local_kv_heads,
                head_size=dims.head_dim,
                dtype=torch.bfloat16,
            )
            specs = {
                "full": AttentionSpec(**kv),
                "swa": AttentionSpec(**kv),
            }
            yield TinyModel(lm, vllm_config, dims, before, specs)
        cleanup_dist_env_and_memory()


@requires_gfx950
def test_layer_guards_follow_the_weight_finalize(tiny_model) -> None:
    """Refused until load_weights and the quant finalize produced the kernel
    layouts (folded router, materialized gates, shuffled experts)."""
    before = tiny_model.refusals_before_finalize
    for reason in (
        "layer 1: add_attn coefficients not materialized",
        "layer 1: router multiplier not folded",
        "layer 1: expert weights not shuffled",
    ):
        assert reason in before
    assert layer_refusals(tiny_model.model, tiny_model.dims) == []


@requires_gfx950
def test_pooler_uses_the_default_gemm_dispatch_on_the_tiny_model(tiny_model) -> None:
    """The model as built on this GPU (CDNA4) keeps no PyTorch-linear pin."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.muse_spark.amd.model import MuseSparkTorchLinearMethod

    moe = tiny_model.layers[1].feed_forward
    # MuseSparkTorchLinearMethod subclasses UnquantizedLinearMethod, so rule it out.
    for projection in (moe.pooler, moe.unpooler):
        assert isinstance(projection.quant_method, UnquantizedLinearMethod)
        assert not isinstance(projection.quant_method, MuseSparkTorchLinearMethod)


@requires_gfx950
def test_weight_views_alias_the_rank_slices(tiny_model) -> None:
    """The launches read vLLM's parameters in place; only the norm
    multipliers are copies. Rank 1 of 2 reads the second row half."""
    dims = dataclasses.replace(tiny_model.dims, world_size=2)
    layer, nxt = tiny_model.layers[1], tiny_model.layers[2]
    w = collect_layer_weights(tiny_model.layers, 1, 1, dims)
    moe = layer.feed_forward
    experts = moe.experts.routed_experts

    assert w.w_r.shape == (dims.num_experts // 2, dims.hidden_size)
    for view, base, row0 in (
        (w.w_r, moe.router.weight, dims.num_experts // 2),
        (w.w_pre, moe.pooler.weight, dims.pooled_size // 2),
        (w.w_pp, moe.unpooler.weight, dims.hidden_size // 2),
        (w.w_o, layer.self_attn.o_proj.weight, 0),
        (w.w13, experts.w13_weight, 0),
        (w.w13s, experts.w13_weight_scale, 0),
        (w.w2, experts.w2_weight, 0),
        (w.w2s, experts.w2_weight_scale, 0),
        (w.bias, moe.expert_bias, 0),
        (w.alpha_a, layer.add_attn.alpha, 0),
        (w.beta_a, layer.add_attn.beta, 0),
        (w.alpha, layer.add_ffn.alpha, 0),
        (w.beta, layer.add_ffn.beta, 0),
        (w.w_qkvg, nxt.self_attn.qkv_proj.weight, 0),
    ):
        assert view.is_contiguous()
        offset = row0 * base.stride(0) * base.element_size()
        assert view.data_ptr() == base.data_ptr() + offset
    for copy, norm in (
        (w.w_pffn, layer.pre_ffn_norm),
        (w.w_pren, moe.pre_expert_norm),
        (w.w_post, moe.post_expert_norm),
        (w.w_pff, layer.post_ffn_norm),
        (w.w_in, nxt.self_attn.pre_qkv_proj_norm),
    ):
        assert torch.equal(copy, (norm.weight.float() + norm.gain_center).bfloat16())
    # Layer 2 is a sliding-window layer (RoPE), layer 5 a full one (none).
    assert w.next_rope
    assert not collect_layer_weights(tiny_model.layers, 4, 0, dims).next_rope


@requires_gfx950
@pytest.mark.parametrize("tiny_model", [True], indirect=True)
def test_fp8_dense_weights_are_read_in_place_with_their_row_scales(
    tiny_model,
) -> None:
    """With online `fp8_per_channel` qkv / pooler / unpooler, the guards accept
    the model and the launches read the e4m3 weights and the fp32 row scales
    of this rank's rows in place."""
    assert layer_refusals(tiny_model.model, tiny_model.dims) == []
    dims = dataclasses.replace(tiny_model.dims, world_size=2)
    layer, nxt = tiny_model.layers[1], tiny_model.layers[2]
    w = collect_layer_weights(tiny_model.layers, 1, 1, dims)
    moe, qkv = layer.feed_forward, nxt.self_attn.qkv_proj
    nk = fp8_dense.nk_weight
    for view, base, row0 in (
        (w.w_pre, nk(moe.pooler), dims.pooled_size // 2),
        (w.w_pp, nk(moe.unpooler), dims.hidden_size // 2),
        (w.w_qkvg, nk(qkv), 0),
    ):
        assert view.dtype == torch.float8_e4m3fn and view.is_contiguous()
        offset = row0 * base.stride(0) * base.element_size()
        assert view.data_ptr() == base.data_ptr() + offset
    # The launches' row scales: this rank's pooler / unpooler rows, all qkvg rows.
    rows = (dims.pooled_size // 2, dims.hidden_size // 2, 0)
    scales = (moe.pooler.weight_scale, moe.unpooler.weight_scale, qkv.weight_scale)
    assert w.scales == tuple(
        s.data_ptr() + r * s.element_size() for s, r in zip(scales, rows)
    )


@requires_gfx950
def test_fused_attention_layers_follow_the_window(tiny_model) -> None:
    layers = tiny_model.layers
    fused = fused_attention_layers(layers, 4096, 1 << 20)
    assert sorted(fused) == list(range(FIRST_LAYER + 1, LAST_LAYER + 1))
    assert [i for i, t in fused.items() if t == "full"] == list(range(5, 61, 4))
    assert fused_attention_layers(layers, (1 << 20) + 1, 1 << 20) == {}


# ------------------------------------------- the launches, as the stock pieces

# The launch signatures of the FlyDSL sources, up to the peer pointers.
_K3_HEAD = (
    "attn_o attn_g stream_pre w_o alpha_a beta_a w_pffn w_r bias w_pre w_pren "
    "w13 w13s w2 w2s w_post w_pp w_pff alpha beta w_in w_qkvg stream_out xn_out "
    "part_out q_out g_out k_cache v_cache slots cos_sin pos k_scale v_scale scratch "
    "epoch health tl"
)
_HA_HEAD = (
    "attn_o attn_g stream_in w_o alpha_a beta_a w_pffn w_r bias w_pre w_pren "
    "h_out ids_out sc_out scratch epoch health tl"
)
_HM_HEAD = "h ids sc w13 w13s w2 w2s w_post part_out scratch epoch health tl"
_HB_HEAD = (
    "part w_pp w_pff alpha beta w_in w_qkvg stream_out sfull_out q_out g_out "
    "k_cache v_cache slots cos_sin pos k_scale v_scale scratch epoch health tl"
)
_REPLICAS = " w13r w13sr w2r w2sr eptab"
_K3_SCALES = " w_pre_s w_pp_s w_qkvg_s"
_DESC_WORDS = 12


def _params(head: str, world_size: int, tail: str) -> list[str]:
    """A launch's parameters in order."""
    return head.split() + [f"peer{r}" for r in range(world_size)] + tail.split()


def _device_view(ptr: int, shape, dtype: torch.dtype, strides=None) -> torch.Tensor:
    """The device memory at `ptr` as a tensor, as a launch reads it."""
    strides = strides or torch.empty(shape, device="meta").stride()
    extent = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    nbytes = extent * torch.empty((), dtype=dtype).element_size()

    class _Memory:
        __cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }

    raw = torch.as_tensor(_Memory(), device="cuda")
    return raw.view(dtype).as_strided(shape, strides)


class StockLaunches:
    """The FlyDSL monokernel sources, with each launch running the stock layer
    pieces it replaces on the memory at its arguments' pointers."""

    def __init__(self, model, dims: MonoDims, bnd: int) -> None:
        self.model, self.dims, self.bnd = model, dims, bnd
        self.calls: list[tuple[str, dict]] = []
        self.pending: dict[int, dict] = {}
        self.kernels = MonoKernels(  # type: ignore[call-arg]
            *(_Kernel(self, name) for name in ("k3", "k5", "k5m")), _AttnFrag()
        )

    def launcher(self, name: str, params: list[str], run):
        signature = inspect.Signature(
            [inspect.Parameter(p, inspect.Parameter.POSITIONAL_ONLY) for p in params]
            + [inspect.Parameter("stream", inspect.Parameter.KEYWORD_ONLY)]
        )

        def launch(*args, **kwargs):
            bound = dict(signature.bind(*args, **kwargs).arguments)
            self.calls.append((name, bound))
            run(bound)

        return launch

    def _attention(
        self, i: int, attn_o: int, rows: int, nreq: int, fused: bool
    ) -> torch.Tensor:
        """Layer i's attention output: at `attn_o`, or, for a fused build,
        run here from the descriptor row at `attn_o`."""
        layer = self.model.layers[i]
        d = self.dims
        if not fused:
            return _device_view(attn_o, (rows, d.q_rows), torch.bfloat16)
        words = _device_view(attn_o, (_DESC_WORDS,), torch.int64).tolist()
        md, attn, kv_cache, _ = _attention_context(layer)
        assert words[1:5] == [
            kv_cache.data_ptr(),
            kv_cache.stride(0),
            md.block_table.data_ptr(),
            md.seq_lens.data_ptr(),
        ]
        assert words[10:] == [attn._k_scale.data_ptr(), attn._v_scale.data_ptr()]
        assert words[8] == nreq
        q = _device_view(words[0], (rows, d.q_rows), torch.bfloat16)
        out = _device_view(words[5], (rows, d.q_rows), torch.bfloat16)
        out.copy_(layer.self_attn.attn(q, None, None))
        return out

    def run_layer(self, rows: int, a: dict, b: dict) -> None:
        """Layer i from its attention output (launch `a`) to layer i+1's q,
        o-gate and stream (launch `b`)."""
        i, nreq = a["layer"], rows // ROWS_PER_REQUEST
        d, layer, nxt = self.dims, self.model.layers[i], self.model.layers[i + 1]
        o = self._attention(i, a["attn_o"], rows, nreq, a["fused"])
        g = _device_view(
            a["attn_g"], (rows, d.q_rows), torch.bfloat16, (a["g_stride"], 1)
        )
        stream = _device_view(a["stream"], (rows, d.hidden_size), torch.float32)
        positions = _device_view(b["pos"], (rows,), torch.int64)
        _, attn, kv_cache, slots = _attention_context(nxt)
        assert b["k_cache"] == kv_cache.data_ptr()
        assert b["v_cache"] == kv_cache.stride(0)
        assert b["slots"] == slots.data_ptr()
        assert b["k_scale"] == attn._k_scale.data_ptr()
        assert b["v_scale"] == attn._v_scale.data_ptr()
        rope = nxt.self_attn.rotary_emb
        if rope is not None:
            assert b["cos_sin"] == rope.cos_sin_cache.data_ptr()

        y = layer.after_attention(stream, layer.self_attn.back(o, g))
        qkv_proj = nxt.self_attn.qkv_proj
        if fp8_dense.takes_fp8_input(qkv_proj):
            xq, xs, stream_next = nxt._pre_attention_fp8(y)
            qkv, _ = qkv_proj(fp8_dense.fp8_input(xq, xs, torch.bfloat16))
        else:
            attn_input, stream_next = norm_residual_then_norm(
                y, nxt.self_attn.pre_qkv_proj_norm, out_dtype=nxt.default_dtype
            )
            qkv, _ = qkv_proj(attn_input)
        q, _, _, g_next = nxt.self_attn._qk_norm_rope_kv_insert(qkv, positions)
        streams = ["stream_out"] + (["sfull_out"] if b.get("gather") else [])
        for names, t in ((streams, stream_next), (["q_out"], q), (["g_out"], g_next)):
            for name in names:
                _device_view(b[name], t.shape, t.dtype).copy_(t)


@dataclasses.dataclass(frozen=True, slots=True)
class _Key:
    S: int
    W: int
    next_rope: bool = True
    attn: str = ""
    bnd: int = 0
    kv_fp8: bool = False
    ring1: int = 0


class _Kernel:
    """One FlyDSL source module: its layouts and builds."""

    BLOCKS = 4
    HEALTH_WORDS = 8 + 8 * BLOCKS
    TL_POINTS = 4

    def __init__(self, owner: StockLaunches, name: str) -> None:
        self.owner, self.name = owner, name

    def peer_layout(self, S, W, bnd=0):
        return {}, 4096

    def scratch_layout(self, S, W=1, bnd=0):
        return {}, 4096

    def build_vllm(
        self, S, W, next_rope=True, attn="", fp8=False, kv_fp8=False, ring1=0
    ):
        bnd = self.owner.bnd if self.name == "k5" else 0
        return _Key(S, W, next_rope, attn, bnd, kv_fp8, ring1)

    def build(self, key: _Key):
        o, w = self.owner, key.W
        if self.name == "k3":
            params = _params(
                _K3_HEAD, w, "layer rank g_stride" + _REPLICAS + _K3_SCALES
            )
            return o.launcher("k3", params, lambda a: _run_k3(o, key, a))
        if self.name == "k5m":
            params = _params(_HM_HEAD, w, "layer rank nrows" + _REPLICAS)
            return o.launcher("hm", params, lambda a: None)
        ha = _params(_HA_HEAD, w, "layer rank g_stride s_full nrows w_pre_s")
        hb = _params(
            _HB_HEAD, w, "layer rank so_stride so_off gather nrows w_pp_s w_qkvg_s"
        )

        def run_ha(a):
            o.pending[a["layer"]] = a | {"fused": bool(key.attn)}

        return (
            o.launcher("ha", ha, run_ha),
            o.launcher("hb", hb, lambda a: _run_hb(o, key, a)),
        )


class _AttnFrag:
    TABLE_ROWS = 64
    DESC_WORDS = _DESC_WORDS
    VLLM_MAX_KEYS = 1 << 20

    @staticmethod
    def part_bytes() -> int:
        return 4096

    @staticmethod
    def vllm_desc(
        q, kv_cache, block_table, seq_lens, out, part, nreq, scale, k_scale, v_scale
    ):
        return [
            q.data_ptr(),
            kv_cache.data_ptr(),
            kv_cache.stride(0),
            block_table.data_ptr(),
            seq_lens.data_ptr(),
            out.data_ptr(),
            part.data_ptr(),
            block_table.stride(0),
            nreq,
            0,
            k_scale.data_ptr(),
            v_scale.data_ptr(),
        ]


def _run_k3(o: StockLaunches, key: _Key, a: dict) -> None:
    o.run_layer(key.S, a | {"stream": a["stream_pre"], "fused": bool(key.attn)}, a)


def _run_hb(o: StockLaunches, key: _Key, b: dict) -> None:
    a = o.pending.pop(b["layer"])
    assert a["nrows"] == b["nrows"]
    o.run_layer(b["nrows"], a | {"stream": a["stream_in"]}, b)


def _attention_context(layer):
    return get_attention_context(layer.self_attn.attn.layer_name)


class Step:
    """One verify step's real attention metadata and KV caches."""

    def __init__(self, tiny: TinyModel, query_lens: list[int], seed: int) -> None:
        from tests.v1.attention.utils import (
            BatchSpec,
            create_common_attn_metadata,
            dense_kv_cache_views,
        )
        from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend
        from vllm.v1.kv_cache_layout import KVCacheLayout

        device = torch.device("cuda", 0)
        generator = torch.Generator().manual_seed(seed)
        seq_lens = [
            int(torch.randint(40, 300, (), generator=generator)) + q for q in query_lens
        ]
        self.common = create_common_attn_metadata(
            BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
            16,
            device,
            arange_block_indices=True,
        )
        num_blocks = int(self.common.block_table_tensor.max()) + 1
        builder_cls = AiterFlashAttentionBackend.get_builder_cls()
        self.names = [layer.self_attn.attn.layer_name for layer in tiny.layers]
        self.metadata: dict[str, Any] = {}
        self.kv_caches: dict[str, torch.Tensor] = {}
        for kind, spec in tiny.kv_specs.items():
            names = [
                n
                for n, layer in zip(self.names, tiny.layers)
                if (layer.self_attn.attn.impl.sliding_window == (2047, 0))
                == (kind == "swa")
            ]
            builder = builder_cls(spec, names, tiny.vllm_config, device)
            metadata = builder.build(0, self.common)
            for name in names:
                raw = torch.zeros(
                    num_blocks * spec.page_size_bytes, dtype=torch.int8, device=device
                )
                (view,) = dense_kv_cache_views(
                    raw, spec, num_blocks, 1, KVCacheLayout.LBHNC
                )
                self.metadata[name] = metadata
                self.kv_caches[name] = view
        self.tokens = sum(query_lens)
        self.input_ids = torch.randint(
            0, TINY_TEXT["vocab_size"], (self.tokens,), generator=generator
        ).to(device)
        self.positions = torch.cat(
            [torch.arange(s - q, s) for s, q in zip(seq_lens, query_lens)]
        ).to(device)

    def run(self, tiny: TinyModel, mode=CUDAGraphMode.NONE):
        """MuseSparkModel.forward on zeroed KV caches; returns the hidden
        states, the aux hidden states and the KV caches after the step."""
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.utils import bind_kv_cache

        for cache in self.kv_caches.values():
            cache.zero_()
        context = tiny.vllm_config.compilation_config.static_forward_context
        bind_kv_cache(self.kv_caches, context, [])
        slots = dict.fromkeys(self.names, self.common.slot_mapping)
        with (
            set_current_vllm_config(tiny.vllm_config),
            set_forward_context(
                self.metadata,
                tiny.vllm_config,
                num_tokens=self.tokens,
                cudagraph_runtime_mode=mode,
                slot_mapping=slots,
            ),
        ):
            out = tiny.model(self.input_ids, self.positions, None)
        hidden, aux = out if isinstance(out, tuple) else (out, [])
        kv = {name: cache.clone() for name, cache in self.kv_caches.items()}
        return hidden.clone(), [a.clone() for a in aux], kv


def _run_mono(
    tiny: TinyModel,
    step: Step,
    bnd: int,
    rows: list[int],
    mode=CUDAGraphMode.NONE,
    ring1_group=None,
    inspect_mono=None,
    ring1_exchange=True,
):
    """The step with the monokernel attached, on the stock launches;
    `inspect_mono(mono, launches)` runs before it is detached."""
    from vllm.distributed import get_tp_group

    launches = StockLaunches(tiny.model, tiny.dims, bnd)
    tiny.model.mono = MuseSparkMono(
        tiny.model,
        launches.kernels,
        rank=0,
        group=get_tp_group().cpu_group,
        device=torch.device("cuda", 0),
        dims=tiny.dims,
        rows=rows,
        fused_attention=fused_attention_layers(
            tiny.layers, 4096, _AttnFrag.VLLM_MAX_KEYS
        ),
        ring1_group=ring1_group,
        ring1_exchange=ring1_exchange,
    )
    try:
        out = step.run(tiny, mode)
        if inspect_mono is not None:
            inspect_mono(tiny.model.mono, launches)
        return launches, out
    finally:
        tiny.model.mono.close()
        tiny.model.mono = None


def _assert_same_step(stock, mono) -> None:
    (hidden_s, aux_s, kv_s), (hidden_m, aux_m, kv_m) = stock, mono
    torch.testing.assert_close(hidden_m, hidden_s, rtol=0, atol=0)
    for name in kv_s:
        torch.testing.assert_close(kv_m[name], kv_s[name], rtol=0, atol=0)
    assert len(aux_m) == len(aux_s)
    # The stock loop blends an aux state on its own, the mono path takes the
    # blend the next layer's input norm makes: fp32 rounding apart.
    for a_m, a_s in zip(aux_m, aux_s):
        torch.testing.assert_close(a_m, a_s, rtol=1e-5, atol=1e-6)


@requires_gfx950
@pytest.mark.parametrize(
    "aux_layers",
    # vLLM's aux ids (L = the output of layer L - 1) for the target_layer_ids of
    # Muse-Spark-Open-DSpark, of Muse-Spark-Open-DFlash2, and of the embedding
    # and every stock / mono seam (0, 1, 59, 60, 61).
    [(14, 30, 46, 58, 62), (2, 17, 31, 45, 60), (1, 2, 60, 61, 62)],
    ids=["dspark", "dflash2", "seams"],
)
@pytest.mark.parametrize(
    ("num_reqs", "bnd"),
    [(1, 0), (2, 0), (3, 0), (3, 3), (4, 3), (5, 0), (7, 0)],
)
def test_mono_step_matches_the_stock_loop(
    tiny_model, aux_layers, num_reqs, bnd
) -> None:
    """8 / 16 rows: K3 with fused attention; 24-32 rows: HA + HM + HB on the
    32-row build (fused attention, replicated (bnd 3) or token-owner (bnd 0)
    stream); 40-56 rows: the 64-row build with vLLM's attention op between
    the launches. Same hidden states, aux states and KV caches as stock."""
    tiny_model.lm.set_aux_hidden_state_layers(aux_layers)
    step = Step(tiny_model, [ROWS_PER_REQUEST] * num_reqs, seed=num_reqs)
    stock = step.run(tiny_model)
    launches, mono = _run_mono(tiny_model, step, bnd, mono_rows(8, None))

    kernels = {name for name, _ in launches.calls}
    assert kernels == ({"k3"} if num_reqs <= 2 else {"ha", "hm", "hb"})
    assert [a["layer"] for name, a in launches.calls if name in ("k3", "hb")] == list(
        range(FIRST_LAYER, LAST_LAYER + 1)
    )
    _assert_same_step(stock, mono)


@requires_gfx950
@pytest.mark.parametrize("tiny_model", [True], indirect=True)
@pytest.mark.parametrize("num_reqs", [2, 4, 5])
def test_fp8_dense_mono_step_matches_the_stock_loop(tiny_model, num_reqs) -> None:
    """With FP8 dense linears, 8-32 rows run the launches (layer 1 takes the
    stock FP8 input) and 40+ rows the stock FP8 layers."""
    tiny_model.lm.set_aux_hidden_state_layers((14, 30, 46, 58, 62))
    step = Step(tiny_model, [ROWS_PER_REQUEST] * num_reqs, seed=num_reqs)
    stock = step.run(tiny_model)
    rows = mono_rows(16, None, fp8=True)
    launches, mono = _run_mono(tiny_model, step, 3, rows)

    kernels = {name for name, _ in launches.calls}
    assert kernels == (
        {"k3"} if num_reqs <= 2 else {"ha", "hm", "hb"} if num_reqs <= 4 else set()
    )
    _assert_same_step(stock, mono)


@requires_gfx950
@pytest.mark.parametrize(
    ("query_lens", "mode"),
    [
        ([20], CUDAGraphMode.NONE),  # prefill
        ([8, 20], CUDAGraphMode.NONE),  # mixed
        ([4, 4], CUDAGraphMode.NONE),  # shorter verify
        ([8] * 17, CUDAGraphMode.NONE),  # 136 rows: above the largest build
        ([8], CUDAGraphMode.PIECEWISE),
    ],
    ids=["prefill", "mixed", "query-len-4", "136-rows", "piecewise"],
)
def test_other_steps_run_stock(tiny_model, query_lens, mode) -> None:
    tiny_model.lm.set_aux_hidden_state_layers((14, 30, 46, 58, 62))
    step = Step(tiny_model, query_lens, seed=len(query_lens))
    stock = step.run(tiny_model, mode)
    launches, mono = _run_mono(tiny_model, step, 0, mono_rows(16, None), mode)
    assert launches.calls == []
    _assert_same_step(stock, mono)


@requires_gfx950
@pytest.mark.parametrize("requests", [[1, 2], [1, 4]])
@pytest.mark.parametrize("num_reqs", [1, 2, 3, 4])
def test_monokernel_requests_pick_the_steps(tiny_model, requests, num_reqs) -> None:
    """Steps of the listed request counts run the launches, the others stock
    (3 requests under [1, 4]: stock, though the 32-row build serves 4)."""
    tiny_model.lm.set_aux_hidden_state_layers((14, 30, 46, 58, 62))
    step = Step(tiny_model, [ROWS_PER_REQUEST] * num_reqs, seed=num_reqs)
    stock = step.run(tiny_model)
    launches, mono = _run_mono(tiny_model, step, 0, mono_rows(16, requests))
    assert bool(launches.calls) == (num_reqs in requests)
    _assert_same_step(stock, mono)


# ------------------------------------------------- health words and launchers


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("wait", [False, True])
def test_health_poll_raises_after_a_timeout(wait) -> None:
    """A launch's timeout record raises at the poll that reads it: the next
    poll, or the same one with `wait`."""
    health = HealthWords("mono", 3, {8: 24, 32: 40}, torch.device("cuda", 0))
    for _ in range(3):
        health.poll()
        torch.accelerator.synchronize()
    # What a launch of the 32-row build writes when a peer wait times out:
    # the sticky word, then the CTA's record.
    record = [1, 13, 0, 194, 188, 5, 77, 0]
    health.rows[32][8:16] = torch.tensor(record, dtype=torch.int32)
    health.rows[32][0] = 1
    if not wait:
        health.poll()
        torch.accelerator.synchronize()
    with pytest.raises(RuntimeError, match="rank 3, S=32") as error:
        health.poll(wait)
    assert str(record) in str(error.value)


@requires_gfx950
def test_compiled_once_traces_the_launcher_once() -> None:
    """A launcher through `compiled_once` traces on its first call only and
    matches the plain `@flyc.jit` launch, whose every call traces."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import T

    from vllm.models.muse_spark.amd.mono.kernels import compiled_once

    traces: list[None] = []

    @flyc.kernel(name="test_compiled_once_fill", known_block_size=[64, 1, 1])
    def fill(out: fx.Int64, value: fx.Int32):
        i32 = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        fx.inttoptr(i32, out)[fx.thread_idx.x] = value + fx.Int32(fx.thread_idx.x)

    @flyc.jit
    def launch(out: fx.Int64, value: fx.Int32, stream: fx.Stream):
        traces.append(None)
        fill(out, value).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    def run(launcher, value: int) -> torch.Tensor:
        out = torch.zeros(64, dtype=torch.int32, device="cuda")
        launcher(out.data_ptr(), value, stream=torch.cuda.current_stream())
        return out

    values = (3, 7, 11)
    plain = [run(launch, v) for v in values]
    assert len(traces) == len(values)
    once = compiled_once(launch)
    for v, want in zip(values, plain):
        torch.testing.assert_close(run(once, v), want)
    assert len(traces) == len(values) + 1


@requires_gfx950
@pytest.mark.parametrize("case", ["random", "ties", "nan", "saturated"])
def test_register_top8_matches_the_reference_top8(case) -> None:
    """The kernels' register top-8 (`route_token_reg`) picks the experts of
    the eight highest sigmoid + bias scores in rank order (ties to the lower
    expert id, NaN scores last) and renormalizes their sigmoid weights."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import gpu
    from flydsl.expr.typing import Int64

    from vllm.models.muse_spark.amd.mono.kernels import k3
    from vllm.models.muse_spark.amd.mono.kernels.dev import ld_f32, ld_i32, rsrc

    E, TOPK, N = k3.E, k3.TOPK, 32

    def build(route):
        @fx.struct
        class Lds:
            rid: fx.Array[fx.Int32, TOPK, 16]
            rw: fx.Array[fx.Float32, TOPK, 16]
            sel: fx.Array[fx.Int32, 3 * TOPK, 16]

        @flyc.kernel(name=f"test_{route.__name__}", known_block_size=[64, 1, 1])
        def kern(logits: Int64, bias: Int64, ids: Int64, weights: Int64):
            lane = fx.thread_idx.x
            t = fx.block_idx.x
            lds = fx.SharedAllocator().allocate(Lds).peek()
            rt = {"rid": lds.rid.ptr, "rw": lds.rw.ptr, "sel": lds.sel.ptr}
            bias_v = [ld_f32(bias, lane + 64 * i) for i in range(4)]
            lgs = [ld_i32(logits, t * E + lane + 64 * i) for i in range(4)]
            route([0], bias_v, [lgs], lane, lane, rt)
            gpu.barrier()
            if lane < TOPK:
                o = t * TOPK + lane
                bo.buffer_store(fx.ptr_load(rt["rid"] + lane), rsrc(ids), o)
                bo.buffer_store(fx.ptr_load(rt["rw"] + lane), rsrc(weights), o)

        @flyc.jit
        def launch(logits: Int64, bias: Int64, ids: Int64, weights: Int64):
            kern(logits, bias, ids, weights).launch(grid=(N,), block=(64,))

        def run(logits: torch.Tensor, bias: torch.Tensor):
            ids = torch.zeros(N, TOPK, dtype=torch.int32, device="cuda")
            weights = torch.zeros(N, TOPK, dtype=torch.float32, device="cuda")
            launch(
                logits.data_ptr(), bias.data_ptr(), ids.data_ptr(), weights.data_ptr()
            )
            torch.accelerator.synchronize()
            return ids, weights

        return run

    g = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn(N, E, device="cuda", generator=g)
    bias = 0.1 * torch.randn(E, device="cuda", generator=g)
    if case == "ties":
        # few distinct scores: equal scores straddle the eighth place
        logits = logits.round()
        bias = torch.zeros_like(bias)
        scores = torch.sigmoid(logits)
        eighth = scores.topk(TOPK).values[:, -1:]
        assert ((scores >= eighth).sum(dim=1) > TOPK).all()
    elif case == "nan":
        # NaN scores rank last; some tokens have fewer than 8 others
        logits[torch.rand(N, E, device="cuda", generator=g) < 0.3] = float("nan")
        logits[: N // 4, 3:] = float("nan")
    elif case == "saturated":
        # sigmoid saturates to exactly 0 / 1: many-way ties at the max
        logits = 40.0 * logits
        logits[:, ::37] = float("inf")
        logits[:, 5::41] = float("-inf")
        bias = torch.zeros_like(bias)
    ids, weights = build(k3.route_token_reg)(logits, bias)
    sig = torch.sigmoid(logits)
    key = (sig + bias).nan_to_num(nan=-3.0e38)
    # a stable descending sort keeps equal scores in expert id order
    want_ids = key.sort(dim=1, descending=True, stable=True).indices[:, :TOPK]
    picked = sig.nan_to_num(nan=0.0).gather(1, want_ids)
    want_weights = picked / (picked.sum(dim=1, keepdim=True) + k3.ROUTE_EPS)
    assert torch.equal(ids, want_ids.to(torch.int32))
    torch.testing.assert_close(weights, want_weights)


@requires_gfx950
def test_ep_ring1_off_where_the_placement_copies_cannot_be_viewed(
    tiny_model,
) -> None:
    """Ring1 turned on by the ring1 expert placement alone: where the regular
    path's copies cannot be viewed (here it has none), the kernels run without
    ring1 rather than receive a second set of experts."""
    from vllm.distributed import get_tp_group

    tiny_model.lm.set_aux_hidden_state_layers((14, 30, 46, 58, 62))
    step = Step(tiny_model, [ROWS_PER_REQUEST], seed=11)
    stock = step.run(tiny_model)

    def check(mono, launches) -> None:
        assert mono.ring1_group is None
        assert all(lw.ring1 is None for lw in mono.weights.values())
        # No K3 build places experts on copies it does not have.
        k3 = [b for b in mono.buckets.values() if hasattr(b, "ring1")]
        assert k3 and not any(b.ring1 for b in k3)

    _, mono = _run_mono(
        tiny_model,
        step,
        0,
        mono_rows(2, None),
        ring1_group=get_tp_group(),
        ring1_exchange=False,
        inspect_mono=check,
    )
    _assert_same_step(stock, mono)


@requires_gfx950
def test_ep_ring1_k3_step_matches_stock(tiny_model) -> None:
    """Smoke: the ring1 build (copies of rank r + 1's experts over the TP group,
    here rank 0's own) launches K3 in every layer and equals the stock step."""
    from vllm.distributed import get_tp_group

    tiny_model.lm.set_aux_hidden_state_layers((14, 30, 46, 58, 62))
    step = Step(tiny_model, [ROWS_PER_REQUEST], seed=11)
    stock = step.run(tiny_model)
    k3_layers = []

    def check(mono, launches) -> None:
        for name, a in launches.calls:
            assert name == "k3"
            k3_layers.append(a["layer"])

    _, mono = _run_mono(
        tiny_model,
        step,
        0,
        mono_rows(2, None),
        ring1_group=get_tp_group(),
        inspect_mono=check,
    )
    assert k3_layers == list(range(FIRST_LAYER, LAST_LAYER + 1))
    _assert_same_step(stock, mono)
