# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of --monokernel: config and weight refusals, per-step routing,
the per-forward plan, cache binding and the fail-stop gate."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
    AiterW4A16ExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.models.minimax_m3.amd.specialized_decode.runtime import decode as runtime
from vllm.models.minimax_m3.amd.specialized_decode.runtime import guards
from vllm.models.minimax_m3.amd.specialized_decode.runtime import (
    weights as mono_weights,
)
from vllm.models.minimax_m3.amd.specialized_decode.runtime.caches import CacheBinding
from vllm.models.minimax_m3.amd.specialized_decode.runtime.executor import (
    FfnExecutor,
)
from vllm.models.minimax_m3.amd.specialized_decode.runtime.routing import decide_step
from vllm.models.minimax_m3.amd.specialized_decode.runtime.spec import (
    DECODE_CONFIG,
    DecodeConfig,
    specialized_decode_config,
)
from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
    EXPERTS,
    HIDDEN,
    INTER,
    MonoLayerWeights,
)
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseDecodeMetadata,
    MiniMaxM3SparseMetadata,
)
from vllm.platforms import current_platform

MI300X = "AMD_Instinct_MI300X"


@pytest.fixture(autouse=True)
def gfx950(monkeypatch):
    """The cases describe a gfx950 deployment wherever the file runs, unless
    they pick another GPU themselves (`_gpu`). `launch_arch` answers once a
    process: every case starts and ends without its answer."""
    monkeypatch.setattr("vllm.platforms.rocm.get_cdna_version", lambda: 4)
    guards.launch_arch.cache_clear()
    yield
    guards.launch_arch.cache_clear()


def _gpu(monkeypatch, cdna, names=(MI300X,) * 4, cus=304, target=None, assigned=None):
    """Another GPU than the file's default: its CDNA version, the visible
    devices' names, the physical ids of the deployment's GPUs among them
    (`assigned`; None: all of them), the CU count and FlyDSL's compile
    target."""

    def name(index=0):
        # by the platform's logical id, as `RocmPlatform.get_device_name`
        if assigned is None:
            return names[index]
        if index >= len(assigned):
            raise IndexError(f"device_id {index} is out of range")
        return names[assigned[index]]

    monkeypatch.setattr("vllm.platforms.rocm.get_cdna_version", lambda: cdna)
    monkeypatch.setattr(
        "vllm.platforms.interface.get_assigned_physical_gpu_ids", lambda: assigned
    )
    monkeypatch.setattr(
        current_platform, "device_count", lambda: len(names), raising=False
    )
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: len(names))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "get_device_name", name)
    monkeypatch.setattr(current_platform, "num_compute_units", lambda index=0: cus)
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.amd.mono.common.arch.target_arch",
        lambda: target or {3: "gfx942", 4: "gfx950"}.get(cdna, "gfx90a"),
    )
    guards.launch_arch.cache_clear()


@pytest.mark.parametrize(
    "cdna, names, arch",
    [
        (4, ("AMD_Instinct_MI355X",) * 4, "gfx950"),
        (3, (MI300X,) * 4, "gfx942"),
        (3, (MI300X,), "gfx942"),
        (3, (MI300X, MI300X, "AMD_Instinct_MI325X", MI300X), None),
        (3, ("AMD_Instinct_MI325X",) * 4, None),
        (3, ("AMD_Instinct_MI300X_HF",) * 4, None),
        (2, (MI300X,) * 4, None),
    ],
)
def test_launch_runs_on_gfx950_and_on_mi300x_only(monkeypatch, cdna, names, arch):
    """CDNA4 is gfx950 whatever the device is called; of the CDNA3 GPUs only
    a set of MI300X is gfx942."""
    _gpu(monkeypatch, cdna, names)
    assert guards.launch_arch() == arch


def test_launch_arch_names_the_gpus_once_a_process(monkeypatch):
    """Every layer's checks ask `launch_arch`; the GPUs are named for the
    first call only."""
    calls = []
    _gpu(monkeypatch, 3)
    name = current_platform.get_device_name
    monkeypatch.setattr(
        current_platform, "get_device_name", lambda i=0: calls.append(i) or name(i)
    )
    assert [guards.launch_arch() for _ in range(116)] == ["gfx942"] * 116
    assert calls == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "assigned, arch",
    [
        ([0, 1, 2, 3], "gfx942"),
        ([4, 5, 6, 7], None),
        ([2, 3, 4, 5], None),
        ([0], "gfx942"),
        ([], None),
    ],
)
def test_gfx942_judges_the_gpus_the_deployment_is_given(monkeypatch, assigned, arch):
    """A deployment's GPUs can be fewer than the visible ones (--device-ids
    on an 8-GPU node): the names are read by the platform's logical ids,
    which end at the assigned GPUs, and only those are judged."""
    names = (MI300X,) * 4 + ("AMD_Instinct_MI325X",) * 4
    _gpu(monkeypatch, 3, names, assigned=assigned)
    assert guards.launch_arch() == arch


def test_gfx942_is_not_assumed_when_the_gpus_cannot_be_named(monkeypatch, caplog_vllm):
    def fails(index=0):
        raise RuntimeError("amdsmi")

    _gpu(monkeypatch, 3)
    monkeypatch.setattr(current_platform, "get_device_name", fails)
    assert guards.launch_arch() is None
    assert "cannot name this deployment's 4 GPU(s)" in caplog_vllm.text
    assert "amdsmi" in caplog_vllm.text
    reasons = guards.model_refusals(SimpleNamespace(layers=[]), DECODE_CONFIG)
    assert any("requires AMD_Instinct_MI300X GPUs" in reason for reason in reasons)


def _metadata(rows, *, decode_tokens=None, prefills=0, query_len=1, padded=0):
    """A decode-first step: `decode_tokens` rows of requests `query_len`
    rows each (an EAGLE3 verify step: 1 + num_speculative_tokens)."""
    decode_tokens = rows if decode_tokens is None else decode_tokens
    requests = decode_tokens // query_len
    metadata = MiniMaxM3SparseMetadata(
        seq_lens=torch.ones(requests, dtype=torch.int32),
        max_seq_len=1,
        slot_mapping=torch.arange(rows),
        num_actual_tokens=decode_tokens,
        num_decodes=requests,
        num_decode_tokens=decode_tokens,
        num_prefills=prefills,
        num_prefill_tokens=prefills,
        decode=MiniMaxM3SparseDecodeMetadata(
            seq_lens=torch.ones(requests, dtype=torch.int32),
            block_table=torch.zeros(requests, 1, dtype=torch.int32),
            decode_query_len=query_len,
        ),
    )
    if padded:
        metadata.slot_mapping[rows - padded :] = -1
    return metadata


NONE, FULL = CUDAGraphMode.NONE, CUDAGraphMode.FULL


@pytest.mark.parametrize(
    "rows, mode, metadata, mono",
    [
        (1, NONE, _metadata(1), True),
        (16, NONE, _metadata(16), True),
        (2, FULL, _metadata(2), True),
        (4, NONE, _metadata(4, decode_tokens=2, padded=2), True),
        (17, NONE, _metadata(1), False),
        (1, CUDAGraphMode.PIECEWISE, _metadata(1), False),
        (1, NONE, None, False),
        (1, NONE, _metadata(1, prefills=1), False),
        (1, NONE, _metadata(1, decode_tokens=2), False),
        # EAGLE3 verify steps (4 rows a request): rows like any other
        (4, FULL, _metadata(4, query_len=4), True),
        (8, NONE, _metadata(8, query_len=4), True),
        (12, FULL, _metadata(12, query_len=4), True),
        (16, FULL, _metadata(16, query_len=4), True),
        (16, FULL, _metadata(16, decode_tokens=12, query_len=4, padded=4), True),
        (20, FULL, _metadata(20, query_len=4), False),
        (8, NONE, _metadata(8, prefills=1, query_len=4), False),
        (8, CUDAGraphMode.PIECEWISE, _metadata(8, query_len=4), False),
    ],
)
def test_step_routing(rows, mode, metadata, mono):
    assert decide_step(DECODE_CONFIG, rows, mode, metadata).use_mono is mono


def _vllm_config(layers=60, **parallel):
    values = dict(
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        use_ubatching=False,
    )
    values.update(parallel)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**values),
        cache_config=SimpleNamespace(
            cache_dtype="fp8",
            block_size=128,
            enable_prefix_caching=False,
            kv_offloading_size=None,
        ),
        attention_config=SimpleNamespace(
            resolve_indexer_kv_dtype=lambda _default: "fp8"
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        kernel_config=SimpleNamespace(moe_backend="aiter", monokernel=True),
        lora_config=None,
        kv_transfer_config=SimpleNamespace(kv_connector=None),
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        speculative_config=None,
        weight_transfer_config=None,
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        model_config=SimpleNamespace(
            enable_sleep_mode=False,
            hf_text_config=SimpleNamespace(
                use_index_cache=False,
                num_hidden_layers=layers,
                layer_types=["full_attention"] * 3 + ["minimax_m3_sparse"] * 57,
            ),
        ),
    )


def test_config_refusals_report_every_reason():
    full_config = specialized_decode_config(_vllm_config())
    assert full_config is not None
    assert full_config.last_layer == 59
    # a truncated checkpoint: the sparse layers end at its last layer
    truncated_config = specialized_decode_config(_vllm_config(layers=5))
    assert truncated_config is not None
    assert truncated_config.last_layer == 4

    config = _vllm_config(tensor_parallel_size=2, enable_expert_parallel=True)
    config.cache_config.block_size = 64
    config.aux_output_config.enable_return_routed_experts = True
    config.model_config.hf_text_config.layer_types[2] = "minimax_m3_sparse"
    with pytest.raises(ValueError) as error:
        specialized_decode_config(config)
    for reason in (
        "tensor parallel",
        "expert parallelism",
        "block size",
        "routed-expert capture",
        "sparse attention on layers 3",
    ):
        assert reason in str(error.value)
    with pytest.raises(ValueError, match="sparse attention on layers 3"):
        specialized_decode_config(_vllm_config(layers=3))


@pytest.mark.parametrize("method", ["eagle3", "ngram", "mtp", "draft_model"])
def test_only_eagle3_speculation_is_accepted(method):
    config = _vllm_config()
    config.speculative_config = SimpleNamespace(method=method)
    if method == "eagle3":
        assert specialized_decode_config(config) is not None
    else:
        with pytest.raises(ValueError, match="only EAGLE3"):
            specialized_decode_config(config)


def test_speculative_decoding_is_refused_on_gfx942(monkeypatch):
    config = _vllm_config()
    config.speculative_config = SimpleNamespace(method="eagle3")
    _gpu(monkeypatch, 3)
    with pytest.raises(ValueError, match="speculative decoding on gfx942"):
        specialized_decode_config(config)
    with pytest.raises(ValueError, match="weight transfer or updates"):
        plain = _vllm_config()
        plain.weight_transfer_config = SimpleNamespace()
        specialized_decode_config(plain)
    assert specialized_decode_config(_vllm_config()) is not None


def _parameter(shape, dtype, *, meta=True):
    return torch.empty(shape, dtype=dtype, device="meta" if meta else "cpu")


def _layer():
    w13 = _parameter((EXPERTS, 2 * INTER, HIDDEN // 2), torch.float4_e2m1fn_x2)
    w2 = _parameter((EXPERTS, HIDDEN, INTER // 2), torch.float4_e2m1fn_x2)
    w13.is_shuffled = True
    w2.is_shuffled = True
    fused_experts = object.__new__(AiterMxfp4Experts)
    fused_experts.moe_config = SimpleNamespace(
        use_mori_epv1_kernels=False,
        use_mxfp4_w4a4_dsv4=False,
    )
    experts = SimpleNamespace(
        top_k=4,
        renormalize=True,
        scoring_func="sigmoid",
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
        quant_method=SimpleNamespace(
            mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
            moe_kernel=SimpleNamespace(fused_experts=fused_experts),
        ),
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=_parameter((EXPERTS, 2 * INTER, HIDDEN // 32), torch.uint8),
        w2_weight_scale=_parameter((EXPERTS, HIDDEN, INTER // 32), torch.uint8),
    )
    moe = SimpleNamespace(
        is_fused_shared_expert_enabled=True,
        use_aiter_moe_fse=True,
        experts=SimpleNamespace(routed_experts=experts),
        gate=SimpleNamespace(weight=_parameter((128, HIDDEN), torch.float32)),
        e_score_correction_bias=_parameter((128,), torch.float32),
        routed_scaling_factor=2.0,
        n_shared_experts=1,
    )
    qkv = type("MinimaxM3QKVParallelLinearWithIndexer", (), {})()
    qkv.weight = _parameter((2560, HIDDEN), torch.bfloat16, meta=False)
    output = type("RowParallelLinear", (), {})()
    output.weight = _parameter((HIDDEN, 2048), torch.bfloat16, meta=False)
    head_norm = SimpleNamespace(weight=_parameter((128,), torch.bfloat16))
    attn = SimpleNamespace(
        qkv_proj=qkv,
        o_proj=output,
        q_norm=head_norm,
        k_norm=head_norm,
        index_q_norm=head_norm,
        index_k_norm=head_norm,
    )
    norms = []
    for _ in range(2):
        norm = type("MiniMAXGemmaRMSNorm", (), {})()
        norm.weight = _parameter((HIDDEN,), torch.bfloat16)
        norm.variance_epsilon = 1e-6
        norms.append(norm)
    return SimpleNamespace(
        layer_id=3,
        self_attn=attn,
        block_sparse_moe=moe,
        input_layernorm=norms[0],
        post_attention_layernorm=norms[1],
    )


def test_weight_views_are_zero_copy():
    layer = _layer()
    moe = layer.block_sparse_moe
    moe.gate.weight = _parameter((128, HIDDEN), torch.float32, meta=False)
    weights = MonoLayerWeights.from_layer(layer, require_cuda=False)
    assert weights.qkv.data_ptr() == layer.self_attn.qkv_proj.weight.data_ptr()
    assert weights.output.data_ptr() == layer.self_attn.o_proj.weight.data_ptr()
    assert weights.router.data_ptr() == moe.gate.weight.data_ptr()
    assert weights.router.dtype == torch.float32
    assert weights.w13.dtype == torch.float4_e2m1fn_x2


def _experts(layer):
    return layer.block_sparse_moe.experts.routed_experts


WEIGHT_REFUSALS = {
    "AITER_MXFP4_MXFP4": lambda x: setattr(
        _experts(x).quant_method, "mxfp4_backend", Mxfp4MoeBackend.AITER_MXFP4_BF16
    ),
    "effective BF16": lambda x: setattr(
        _experts(x).quant_method.moe_kernel.fused_experts.moe_config,
        "use_mori_epv1_kernels",
        True,
    ),
    "router": lambda x: setattr(
        x.block_sparse_moe.gate, "weight", _parameter((128, HIDDEN), torch.bfloat16)
    ),
    "routed scale": lambda x: setattr(x.block_sparse_moe, "routed_scaling_factor", 1),
}


@pytest.mark.parametrize("match", WEIGHT_REFUSALS)
def test_weight_refusals(match):
    layer = _layer()
    WEIGHT_REFUSALS[match](layer)
    with pytest.raises(ValueError, match=match):
        MonoLayerWeights.from_layer(layer, require_cuda=False)


def _layer_gfx942():
    """The layer as vLLM builds it on an MI300X for --monokernel: the routed
    experts in its Triton kernel's layout, a separate shared expert on BF16
    activations, and the launch's copy made at load."""
    layer = _layer()
    moe = layer.block_sparse_moe
    experts = _experts(layer)
    experts.quant_method = SimpleNamespace(
        mxfp4_backend=Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
        moe_kernel=SimpleNamespace(
            fused_experts=object.__new__(AiterW4A16ExpertsMonolithic)
        ),
    )
    experts.w13_weight = _parameter((128, HIDDEN // 2, 2 * INTER), torch.uint8)
    experts.w2_weight = _parameter((128, INTER // 2, HIDDEN), torch.uint8)

    def linear():
        kernel = SimpleNamespace(config=SimpleNamespace(activation_quant_key=None))
        return SimpleNamespace(scheme=SimpleNamespace(ocp_mx_linear=kernel))

    moe.is_fused_shared_expert_enabled = False
    moe.use_aiter_moe_fse = False
    moe.shared_experts = SimpleNamespace(gate_up_proj=linear(), down_proj=linear())
    w13 = _parameter((EXPERTS, 2 * INTER, HIDDEN // 2), torch.float4_e2m1fn_x2)
    w2 = _parameter((EXPERTS, HIDDEN, INTER // 2), torch.float4_e2m1fn_x2)
    w13.is_shuffled = w2.is_shuffled = True
    moe.mono_gfx942 = mono_weights.Gfx942ExpertCopy(
        w13=w13,
        s13=_parameter((EXPERTS, 2 * INTER, HIDDEN // 32), torch.uint8),
        w2=w2,
        s2=_parameter((EXPERTS, HIDDEN, INTER // 32), torch.uint8),
    )
    return layer


def test_gfx942_weight_views_come_from_the_load_copy(monkeypatch):
    """On an MI300X the expert views are the copy's (vLLM's own tensors have
    its Triton layout there); the gfx950 layer is refused, and the other way."""
    _gpu(monkeypatch, 3)
    layer = _layer_gfx942()
    weights = MonoLayerWeights.from_layer(layer, require_cuda=False)
    copy = layer.block_sparse_moe.mono_gfx942
    assert weights.w13.shape == copy.w13.shape and weights.w13.dtype == copy.w13.dtype
    assert weights.s2.shape == copy.s2.shape and weights.s2.dtype == torch.uint8
    with pytest.raises(ValueError, match="separate shared expert"):
        MonoLayerWeights.from_layer(_layer(), require_cuda=False)
    _gpu(monkeypatch, 4)
    with pytest.raises(ValueError, match="AITER fused shared expert"):
        MonoLayerWeights.from_layer(layer, require_cuda=False)


def _shared_kernel(layer):
    return layer.block_sparse_moe.shared_experts.gate_up_proj.scheme.ocp_mx_linear


GFX942_WEIGHT_REFUSALS = {
    "separate shared expert": lambda x: setattr(
        x.block_sparse_moe, "is_fused_shared_expert_enabled", True
    ),
    "AITER_TRITON_MXFP4_BF16": lambda x: setattr(
        _experts(x).quant_method, "mxfp4_backend", Mxfp4MoeBackend.AITER_MXFP4_BF16
    ),
    "linear.activation null": lambda x: setattr(
        _shared_kernel(x).config, "activation_quant_key", kMxfp4Dynamic
    ),
    "no gfx942 copy": lambda x: delattr(x.block_sparse_moe, "mono_gfx942"),
    "scale codes 1 through 247": lambda x: setattr(
        x.block_sparse_moe,
        "mono_gfx942",
        "--monokernel on gfx942 requires E8M0 expert scale codes 1 through 247; "
        "the w13 scales hold 0 through 120.",
    ),
}


@pytest.mark.parametrize("match", GFX942_WEIGHT_REFUSALS)
def test_gfx942_weight_refusals(monkeypatch, match):
    _gpu(monkeypatch, 3)
    layer = _layer_gfx942()
    GFX942_WEIGHT_REFUSALS[match](layer)
    with pytest.raises(ValueError, match=match):
        MonoLayerWeights.from_layer(layer, require_cuda=False)


def _refusals(monkeypatch, layer):
    """`model_refusals` of a one-layer model (its tensors are not on a GPU)."""
    from_layer = MonoLayerWeights.from_layer
    monkeypatch.setattr(
        guards,
        "MonoLayerWeights",
        SimpleNamespace(from_layer=lambda x: from_layer(x, require_cuda=False)),
    )
    layer.is_moe_layer = True
    layer.self_attn.indexer = object()
    model = SimpleNamespace(layers=[layer])
    return guards.model_refusals(model, DecodeConfig(last_layer=3))


@pytest.mark.parametrize(
    "gpu, reason",
    [
        (dict(cdna=3), None),
        (dict(cdna=3, names=("AMD_Instinct_MI325X",) * 4), "requires " + MI300X),
        (dict(cdna=3, cus=256), "requires 304 compute units, found 256"),
        (dict(cdna=3, target="gfx950"), "FlyDSL compiles for gfx950, not for"),
        (dict(cdna=4, cus=256), None),
        (dict(cdna=4, cus=256, target="gfx942"), "FlyDSL compiles for gfx942, not for"),
        (dict(cdna=4, cus=304), "requires 256 compute units, found 304"),
        (dict(cdna=2, cus=256), "requires CDNA4/gfx950"),
    ],
)
def test_device_refusals(monkeypatch, gpu, reason):
    """A set of unpartitioned MI300X (304 CUs) or gfx950 with 256 CUs; the
    other gfx942 GPUs and a partitioned MI300X are refused, and on both
    architectures a FlyDSL target (the ARCH environment variable) whose
    gfx942 paths the GPU's weights are not made for. gfx950's two checks
    are as they were."""
    _gpu(monkeypatch, **gpu)
    reasons = _refusals(monkeypatch, _layer_gfx942() if gpu["cdna"] == 3 else _layer())
    if reason is None:
        assert reasons == []
    else:
        assert any(reason in r for r in reasons), reasons


class _PostLoad:
    """A quant method whose post-load processing overwrites the checkpoint
    tensors in place, as vLLM's conversion on gfx942 does."""

    def __init__(self):
        self.processed = []

    def process_weights_after_loading(self, layer):
        self.processed.append(layer)
        for name in ("w13_weight", "w2_weight", "weight"):
            if hasattr(layer, name):
                getattr(layer, name).data.fill_(0xEE)


def _loaded_layer(seed, layer_id=3):
    g = torch.Generator().manual_seed(seed)

    def codes(*shape):
        data = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
        return torch.nn.Parameter(data, requires_grad=False)

    experts = SimpleNamespace(
        quant_method=_PostLoad(),
        w13_weight=codes(2, 4, 8),
        w13_weight_scale=codes(2, 4, 1),
        w2_weight=codes(2, 8, 2),
        w2_weight_scale=codes(2, 8, 1),
    )
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            quant_method=_PostLoad(), weight=codes(4, 8), weight_scale=codes(4, 1)
        ),
        down_proj=SimpleNamespace(
            quant_method=_PostLoad(), weight=codes(8, 2), weight_scale=codes(8, 1)
        ),
    )
    moe = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=experts), shared_experts=shared
    )
    return SimpleNamespace(layer_id=layer_id, block_sparse_moe=moe)


def _modules(layer):
    moe = layer.block_sparse_moe
    shared = moe.shared_experts
    return [shared.gate_up_proj, shared.down_proj, moe.experts.routed_experts]


def _fake_copy(w13, s13, w2, s2, shared):
    """`gfx942_expert_copy`'s inputs, the shared expert appended, unconverted."""
    cat = [torch.cat([t, last[None]]) for t, last in zip((w13, s13, w2, s2), shared)]
    return mono_weights.Gfx942ExpertCopy(*cat)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_gfx942_copy_is_made_at_load_before_vllm_converts(monkeypatch, order):
    """The load hook hands the checkpoint-order tensors of the routed experts
    and of the separate shared expert (as expert 128) to the copy before the
    stock processing overwrites them, in whatever order the modules are
    processed; a reload rewrites the first copy in place."""
    _gpu(monkeypatch, 3)
    monkeypatch.setattr(mono_weights, "gfx942_expert_copy", _fake_copy)
    layer = _loaded_layer(0)
    moe = layer.block_sparse_moe
    modules = _modules(layer)
    mono_weights.capture_gfx942_copies([layer], 3, 3)

    def load(seed):
        """New checkpoint tensors into the modules, then their processing."""
        fresh = _modules(_loaded_layer(seed))
        gate_up, down, experts = fresh
        want = _fake_copy(
            experts.w13_weight.data.clone(),
            experts.w13_weight_scale.data.clone(),
            experts.w2_weight.data.clone(),
            experts.w2_weight_scale.data.clone(),
            [
                gate_up.weight.data.clone(),
                gate_up.weight_scale.data.clone(),
                down.weight.data.clone(),
                down.weight_scale.data.clone(),
            ],
        )
        for module, source in zip(modules, fresh):
            for name, value in vars(source).items():
                if name != "quant_method":
                    getattr(module, name).data.copy_(value.data)
        for i in order:
            modules[i].quant_method.process_weights_after_loading(modules[i])
        return want

    want = load(1)
    copy = moe.mono_gfx942
    assert isinstance(copy, mono_weights.Gfx942ExpertCopy)
    for name in ("w13", "s13", "w2", "s2"):
        assert torch.equal(getattr(copy, name), getattr(want, name)), name
    assert copy.w13.shape[0] == 3 and not (copy.w13 == 0xEE).all()
    assert all(m.quant_method.processed == [m] for m in modules)
    assert (modules[2].w13_weight == 0xEE).all()

    first = copy.w13
    want = load(2)
    assert moe.mono_gfx942 is copy and copy.w13 is first
    assert torch.equal(copy.w13, want.w13) and torch.equal(copy.s2, want.s2)


def test_gfx942_copy_refusal_waits_for_the_startup_checks(monkeypatch):
    """A layer the copy refuses loads; the reason is kept for the refusals."""

    def refuse(*_):
        raise ValueError("--monokernel on gfx942 requires E8M0 expert scale codes.")

    _gpu(monkeypatch, 3)
    monkeypatch.setattr(mono_weights, "gfx942_expert_copy", refuse)
    layer = _loaded_layer(0)
    mono_weights.capture_gfx942_copies([layer], 3, 3)
    for module in _modules(layer):
        module.quant_method.process_weights_after_loading(module)
    assert "scale codes" in layer.block_sparse_moe.mono_gfx942
    assert all(m.quant_method.processed == [m] for m in _modules(layer))


@pytest.mark.parametrize("missing", ["w13_weight_scale", "weight_scale", "shape"])
def test_gfx942_copy_of_another_checkpoint_format_is_a_refusal(monkeypatch, missing):
    """Experts or shared linears that are not the checkpoint's MXFP4 tensors
    (no scales, other shapes) still load; what the copy failed on is kept as
    a refusal instead of raising inside the weight loading."""
    _gpu(monkeypatch, 3)
    monkeypatch.setattr(mono_weights, "gfx942_expert_copy", _fake_copy)
    layer = _loaded_layer(0)
    moe = layer.block_sparse_moe
    gate_up, _, experts = _modules(layer)
    if missing == "shape":
        gate_up.weight = torch.nn.Parameter(
            torch.zeros(5, 8, dtype=torch.uint8), requires_grad=False
        )
    else:
        delattr(experts if missing.startswith("w13") else gate_up, missing)
    mono_weights.capture_gfx942_copies([layer], 3, 3)
    for module in _modules(layer):
        module.quant_method.process_weights_after_loading(module)
    assert isinstance(moe.mono_gfx942, str)
    assert "cannot copy the experts for gfx942" in moe.mono_gfx942
    assert all(m.quant_method.processed == [m] for m in _modules(layer))


def test_gfx942_copy_is_not_made_from_processed_weights(monkeypatch):
    """Weights that arrive already in vLLM's kernel format at the first load
    (a weight cache) are not the checkpoint tensors the copy is made from: a
    refusal, and nothing for the MoE's own hook to raise on."""
    from vllm.model_executor.utils import weights_already_processed

    _gpu(monkeypatch, 3)
    monkeypatch.setattr(mono_weights, "gfx942_expert_copy", _fake_copy)
    layer = _loaded_layer(0)
    mono_weights.capture_gfx942_copies([layer], 3, 3)
    with weights_already_processed():
        for module in _modules(layer):
            module.quant_method.process_weights_after_loading(module)
        layer.block_sparse_moe.process_weights_after_loading()
    reason = layer.block_sparse_moe.mono_gfx942
    assert reason.startswith("--monokernel on gfx942 copies the experts from")
    assert "already processed" in reason
    assert all(m.quant_method.processed == [m] for m in _modules(layer))


@pytest.mark.parametrize("failure", ["scale codes", "other tensors", "processed"])
def test_gfx942_copy_failure_on_a_reload_raises(monkeypatch, failure):
    """Once the launches read a layer's copy, a reload whose copy cannot be
    made fails the load (at the first load it is a refusal for the startup
    checks, which nothing reads later) and leaves the copy as it was."""
    from vllm.model_executor.utils import weights_already_processed

    def refuse(*_):
        raise ValueError("--monokernel on gfx942 requires E8M0 expert scale codes.")

    _gpu(monkeypatch, 3)
    monkeypatch.setattr(mono_weights, "gfx942_expert_copy", _fake_copy)
    layer = _loaded_layer(0)
    moe = layer.block_sparse_moe
    modules = _modules(layer)
    mono_weights.capture_gfx942_copies([layer], 3, 3)
    for module in modules:
        module.quant_method.process_weights_after_loading(module)
    copy = moe.mono_gfx942
    first = [getattr(copy, name).clone() for name in ("w13", "s13", "w2", "s2")]
    if failure == "scale codes":
        monkeypatch.setattr(mono_weights, "gfx942_expert_copy", refuse)
    elif failure == "other tensors":
        delattr(modules[2], "w13_weight_scale")
    with pytest.raises(RuntimeError, match="reloaded experts cannot be copied"):
        if failure == "processed":
            with weights_already_processed():
                modules[0].quant_method.process_weights_after_loading(modules[0])
        for module in modules:
            module.quant_method.process_weights_after_loading(module)
    assert moe.mono_gfx942 is copy
    for name, kept in zip(("w13", "s13", "w2", "s2"), first):
        assert torch.equal(getattr(copy, name), kept), name


class _Quant(_PostLoad, QuantizeMethodBase):
    """`_PostLoad` as a vLLM quant method: `finalize_model_weights` passes
    over it and over the layer it belongs to, as over the real ones."""

    def create_weights(self, layer, *args, **kwargs):
        raise NotImplementedError

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError


class _Moe(torch.nn.Module):
    """`_loaded_layer`'s MoE as modules, for the paths that walk the model:
    quantized experts and shared linears, and a post-load hook of its own
    (as `MiniMaxM3MoE` has)."""

    def __init__(self, seed):
        super().__init__()

        def module(source):
            quantized = torch.nn.Module()
            for name, value in vars(source).items():
                if name != "quant_method":
                    quantized.register_parameter(name, value)
            quantized.quant_method = _Quant()
            return quantized

        gate_up, down, experts = _modules(_loaded_layer(seed))
        self.experts = module(experts)
        self.shared_experts = torch.nn.Module()
        self.shared_experts.gate_up_proj = module(gate_up)
        self.shared_experts.down_proj = module(down)
        self.finalized = 0

    def process_weights_after_loading(self):
        self.finalized += 1


def test_gfx942_kernel_format_reload_raises(monkeypatch):
    """A reload of weights that are already in vLLM's kernel format writes
    the tensors and runs no quant method (`reload_weights`), so the copy
    cannot follow: the reload raises where every load ends, in the MoE's own
    post-load hook. The cold start and a checkpoint-format reload pass it."""
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    _gpu(monkeypatch, 3)
    monkeypatch.setattr(mono_weights, "gfx942_expert_copy", _fake_copy)
    layer = torch.nn.Module()
    layer.layer_id = 3
    layer.block_sparse_moe = moe = _Moe(0)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    shared = moe.shared_experts
    quantized = [shared.gate_up_proj, shared.down_proj, moe.experts]
    mono_weights.capture_gfx942_copies(model.layers, 3, 3)

    def load():
        """What a loader runs once the checkpoint tensors are in place: the
        quant methods, then every module's own hook."""
        for module in quantized:
            module.quant_method.process_weights_after_loading(module)
        finalize_model_weights(model)

    load()
    copy = moe.mono_gfx942
    assert isinstance(copy, mono_weights.Gfx942ExpertCopy)
    load()  # a checkpoint-format reload
    assert moe.mono_gfx942 is copy and moe.finalized == 2
    names = ("w13", "s13", "w2", "s2")
    kept = [getattr(copy, name).clone() for name in names]

    config = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(quantization="mxfp4"),
        load_config=SimpleNamespace(device="cpu"),
    )
    kernel_format = [
        (name, torch.full_like(param, 0x11)) for name, param in model.named_parameters()
    ]
    with pytest.raises(RuntimeError, match="reloaded in vLLM's kernel format"):
        reload_weights(config, model, kernel_format, None, False)
    # what the error reports: vLLM's tensors are the new ones, the copy is not
    assert (moe.experts.w13_weight == 0x11).all()
    assert moe.mono_gfx942 is copy
    for name, old in zip(names, kept):
        assert torch.equal(getattr(copy, name), old), name
    assert all(len(m.quant_method.processed) == 2 for m in quantized)
    assert moe.finalized == 2


def test_load_hook_is_installed_on_gfx942_fused_layers_only(monkeypatch):
    def hooked(layer):
        return [
            "process_weights_after_loading" in vars(m.quant_method)
            for m in _modules(layer)
        ]

    def moe_hooked(layer):
        return "process_weights_after_loading" in vars(layer.block_sparse_moe)

    layer = _loaded_layer(0)
    mono_weights.capture_gfx942_copies([layer], 3, 3)  # gfx950: nothing
    assert hooked(layer) == [False] * 3 and not moe_hooked(layer)
    _gpu(monkeypatch, 3)
    dense, fused_shared = _loaded_layer(0, layer_id=2), _loaded_layer(0)
    fused_shared.block_sparse_moe.shared_experts = None
    routed = fused_shared.block_sparse_moe.experts.routed_experts
    mono_weights.capture_gfx942_copies([dense, layer, fused_shared], 3, 3)
    assert hooked(dense) == [False] * 3 and hooked(layer) == [True] * 3
    assert moe_hooked(layer) and not moe_hooked(dense)
    assert not moe_hooked(fused_shared)
    # a fused shared expert is refused at startup; nothing is copied for it
    assert "process_weights_after_loading" not in vars(routed.quant_method)


def test_gfx942_copy_checks_scale_codes():
    """The copy refuses E8M0 codes its FP4 conversion does not reproduce,
    before converting anything."""
    weight = torch.zeros(2, 32, 32, dtype=torch.uint8)
    good = torch.full((2, 32, 2), 120, dtype=torch.uint8)
    for bad_code in (0, 248, 255):
        bad = good.clone()
        bad[1, 3, 1] = bad_code
        with pytest.raises(ValueError, match="scale codes 1 through 247"):
            mono_weights.gfx942_expert_copy(weight, bad, weight, good)
        with pytest.raises(ValueError, match="the w2 scales hold"):
            mono_weights.gfx942_expert_copy(weight, good, weight, bad)


class _Executor:
    uses_caches = True

    def __init__(self):
        self.fault_word = torch.zeros(4, dtype=torch.int32)
        self.slots: torch.Tensor | None = None
        self.binds: list[int] = []
        self.bind_failure: Exception | None = None
        self.calls: Counter = Counter()

    def layer(self, layer_id):
        return lambda _positions, hidden, residual: (hidden, residual)

    def bind(self, layer_id, binding):
        if self.bind_failure is not None:
            raise self.bind_failure
        self.binds.append(layer_id)

    def begin_step(self, slots):
        self.slots = slots

    def after_step(self):
        self.calls["after"] += 1

    def abort(self):
        self.calls["abort"] += 1

    def close(self):
        self.calls["close"] += 1


def _no_checks(monkeypatch, refusals=()):
    monkeypatch.setattr(runtime, "model_refusals", lambda model, config: list(refusals))
    monkeypatch.setattr(
        runtime, "MonoLayerWeights", SimpleNamespace(from_layer=lambda layer: layer)
    )
    monkeypatch.setattr(runtime, "tp_agree", lambda ok: ok)


@pytest.fixture
def decode(monkeypatch):
    _no_checks(monkeypatch)
    layers = [
        SimpleNamespace(layer_id=i, self_attn=SimpleNamespace(layer_name=f"layer.{i}"))
        for i in (3, 4)
    ]
    executor = _Executor()
    instance = runtime.SpecializedDecode(
        SimpleNamespace(layers=layers), DecodeConfig(last_layer=4), executor
    )
    return instance, executor


def test_plan_maps_every_sparse_layer_once_per_forward(decode, monkeypatch):
    instance, executor = decode
    context = SimpleNamespace(
        attn_metadata={"layer.3": _metadata(1)},
        cudagraph_runtime_mode=NONE,
    )
    monkeypatch.setattr(runtime, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(runtime, "get_forward_context", lambda: context)

    assert instance.plan(torch.zeros(1, dtype=torch.int64), object()) is None
    step = instance.plan(torch.zeros(1, dtype=torch.int64), None)
    assert step is not None and step.launched
    assert [step.layer(i) is not None for i in (2, 3, 4, 5)] == [
        False,
        True,
        True,
        False,
    ]
    assert (instance.mono_steps, instance.stock_steps) == (1, 1)
    assert executor.slots is not None and executor.slots.numel() == 1


@pytest.mark.parametrize(
    "refusals, peers_agree, match",
    [(["layer 3 is odd"], True, "layer 3 is odd"), ([], False, "another TP rank")],
)
def test_refusal_is_rank_uniform_and_precedes_the_executor(
    monkeypatch, refusals, peers_agree, match
):
    _no_checks(monkeypatch, refusals)
    monkeypatch.setattr(runtime, "tp_agree", lambda ok: ok and peers_agree)
    built: list = []
    with pytest.raises(ValueError, match=match):
        runtime.SpecializedDecode(
            SimpleNamespace(layers=[]), DecodeConfig(), built.append
        )
    assert not built


def _binding() -> CacheBinding:
    return CacheBinding(*(torch.empty(1) for _ in range(8)))


def test_cache_bind_rebinds_only_replaced_caches(decode, monkeypatch):
    instance, executor = decode
    bindings = {3: _binding()}
    monkeypatch.setattr(runtime, "checked_cache_bindings", lambda layers: bindings)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    instance.bind_caches()
    instance.bind_caches()
    assert executor.binds == [3]
    bindings[3] = _binding()
    instance.bind_caches()
    assert executor.binds == [3, 3]

    published = dict(instance._cache_identities)
    bindings[3] = _binding()
    executor.bind_failure = ValueError("injected")
    with pytest.raises(RuntimeError, match="rank-uniform.*cache bind") as error:
        instance.bind_caches()
    assert isinstance(error.value.__cause__, ValueError)
    assert instance._cache_identities == published


def _bare_decode(executor) -> runtime.SpecializedDecode:
    decode = object.__new__(runtime.SpecializedDecode)
    decode.executor = executor
    decode._closed = False
    return decode


LAUNCHED = runtime.Step(3, (lambda *args: args[1:],))


@pytest.mark.parametrize("step", [None, runtime.Step(3, (None,)), LAUNCHED])
def test_every_forward_asserts_the_error_word_is_clear(step):
    """Stock and mono steps alike, so a word set between steps (a host abort)
    stops the next step whichever path it takes."""
    executor = _Executor()
    decode = _bare_decode(executor)
    decode.after_step(step)
    assert executor.calls["after"] == (step is LAUNCHED)
    executor.fault_word[0] = 1
    with pytest.raises(RuntimeError, match="error word set"):
        decode.after_step(step)


@pytest.mark.parametrize("step, aborts", [(None, 0), (LAUNCHED, 1)])
def test_layer_exception_marks_peers_only_after_a_launch(step, aborts):
    executor = _Executor()
    decode = _bare_decode(executor)
    with pytest.raises(ValueError, match="layer"):
        decode.after_step(step, ValueError("layer"))
    assert executor.calls == Counter(abort=aborts)


def test_close_is_idempotent_and_stops_reading_the_word():
    executor = _Executor()
    decode = _bare_decode(executor)
    decode.close()
    decode.close()
    assert executor.calls == Counter(close=1)
    executor.fault_word[0] = 1
    decode.after_step(None)


def test_abort_never_raises():
    executor = object.__new__(FfnExecutor)
    executor.rank = 1

    def broken():
        raise RuntimeError("peer view")

    executor.peer = SimpleNamespace(
        bytes=torch.zeros(16, dtype=torch.uint8),
        addresses=SimpleNamespace(tolist=broken),
    )
    executor.abort()
