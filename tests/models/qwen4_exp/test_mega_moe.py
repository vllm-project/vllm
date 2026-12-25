# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for Qwen4Exp routed experts loaded for MegaMoE."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen4ExpTextConfig

from tests.config_utils import create_test_vllm_config
from tests.utils import init_test_distributed_environment, multi_gpu_test
from vllm.config import (
    KernelConfig,
    ParallelConfig,
    SchedulerConfig,
    set_current_vllm_config,
)
from vllm.config.quantization import QuantizationConfigArgs
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_FP8_BLOCK,
    MEGA_MOE_FP8_BLOCK_SM90,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    mega_moe_weight_format,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.model_executor.utils import weights_already_processed
from vllm.models.common.ops.sequence_parallel import sp_padding_mask, sp_shard
from vllm.models.qwen4_exp.nvidia.mega_moe import (
    Qwen4ExpMegaMoeBlock,
    Qwen4ExpMegaMoEExperts,
    mega_moe_expert_formats,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.network_utils import get_open_port

HIDDEN, INTER = 512, 256
pytestmark = pytest.mark.skipif(
    not is_deep_gemm_supported(), reason="Requires DeepGEMM"
)
dg_math = pytest.importorskip("vllm.third_party.deep_gemm.utils.math")
CASTS = {
    "mxfp8": dg_math.per_token_cast_to_fp8,
    "mxfp4": dg_math.per_token_cast_to_fp4,
}


def _checkpoint(checkpoint_format: str, num_experts: int, generator):
    """{(expert, proj): (weight, scale)} as the checkpoint stores them."""
    shapes = {
        "gate_proj": (INTER, HIDDEN),
        "up_proj": (INTER, HIDDEN),
        "down_proj": (HIDDEN, INTER),
    }
    ckpt = {}
    for e in range(num_experts):
        for proj, (rows, cols) in shapes.items():
            if checkpoint_format == "fp8_block":
                weight = torch.randn(rows, cols, generator=generator)
                scale = torch.rand(rows // 128, cols // 128, generator=generator)
                ckpt[e, proj] = weight.to(torch.float8_e4m3fn), scale * 1e-2 + 1e-3
                continue
            x = torch.randn(rows, cols, generator=generator) * 1e-2
            if checkpoint_format == "bf16":
                ckpt[e, proj] = x.bfloat16(), None
                continue
            values, sf = CASTS[checkpoint_format](x, use_ue8m0=True, gran_k=32)
            # MXFP4 checkpoints store packed uint8 values; scales are UE8M0 bytes.
            if checkpoint_format == "mxfp4":
                values = values.view(torch.uint8)
            ckpt[e, proj] = values, (sf.view(torch.int32) >> 23).to(torch.uint8)
    return ckpt


def _names(checkpoint_format, ckpt, generator) -> list[tuple[str, torch.Tensor]]:
    """Per-expert checkpoint tensors in a random order."""
    names = [(f"{e}.{p}.weight", w) for (e, p), (w, _) in ckpt.items()]
    if checkpoint_format != "bf16":
        scale_name = "weight_scale" if "mx" in checkpoint_format else "weight_scale_inv"
        names += [(f"{e}.{p}.{scale_name}", s) for (e, p), (_, s) in ckpt.items()]
    return [names[i] for i in torch.randperm(len(names), generator=generator)]


def _experts(cls, fmt, num_local, start, num_logical, checkpoint_format=None):
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    kwargs = dict(
        weight_format=fmt,
        num_experts=num_logical,
        num_local_experts=num_local,
        experts_start_idx=start,
        num_logical_experts=num_logical,
        top_k=2,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
    )
    if cls is DeepGemmMegaMoEExperts:
        kwargs["activation"] = MegaMoEActivation()
    else:
        kwargs["checkpoint_format"] = checkpoint_format
    with torch.device("cuda"):
        return cls(vllm_config, **kwargs)


def _expected(checkpoint_format, fmt, ckpt, num_local, start, num_logical):
    """Experts written shard by shard through the generic MegaMoE loader,
    requantized with DeepGEMM's own casts."""
    if fmt is MEGA_MOE_FP8_BLOCK:
        # SM100 runs block FP8 as MXFP8: check it against DeepGEMM's cast.
        fmt = MEGA_MOE_MXFP8
    expected = _experts(DeepGemmMegaMoEExperts, fmt, num_local, start, num_logical)
    shard_ids = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
    for (e, proj), (weight, scale) in ckpt.items():
        if checkpoint_format != fmt.name:
            weight = weight.cuda()
            if checkpoint_format == "bf16":
                x = weight.float()
            elif checkpoint_format == "fp8_block":
                block = scale.cuda().repeat_interleave(128, 0).repeat_interleave(128, 1)
                x = weight.float() * block
            else:
                sf = (scale.cuda().to(torch.int32) << 23).view(torch.float32)
                cast_back = (
                    dg_math.cast_back_from_fp4
                    if checkpoint_format == "mxfp4"
                    else dg_math.cast_back_from_fp8
                )
                x = cast_back(weight, sf, gran_k=32)
            weight, sf = CASTS[fmt.name](x, use_ue8m0=True, gran_k=32)
            scale = (sf.view(torch.int32) >> 23).to(torch.uint8)
        prefix = "w2" if proj == "down_proj" else "w13"
        scale_suffix = "weight_scale_inv" if fmt.stages_block_scales else "weight_scale"
        for suffix, value in (("weight", weight), (scale_suffix, scale)):
            if value is not None:
                name = f"{prefix}_{suffix}"
                expected.weight_loader(
                    getattr(expected, name), value, name, shard_ids[proj], e
                )
    expected.process_weights_after_loading()
    return expected


def _assert_same_experts(a, b) -> None:
    for name, param in b.named_parameters():
        assert torch.equal(getattr(a, name), param), name


@pytest.fixture
def any_device_mega_moe(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe."
        "check_deep_gemm_mega_moe_supported",
        lambda *args: None,
    )


def _with_online(config, **online) -> SimpleNamespace:
    config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(**online)
    )
    return SimpleNamespace(quant_config=config)


def test_expert_formats_follow_checkpoint_and_quantization_config(monkeypatch):
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda *args, **kwargs: False
    )
    prefix, other = "model.layers.3.mlp.experts", "model.layers.47.mlp.experts"
    fp8 = Fp8Config(weight_block_size=[128, 128])
    # Block FP8 runs as stored (as MXFP8 on SM100) unless a format is forced.
    assert mega_moe_expert_formats(SimpleNamespace(quant_config=fp8), prefix) == (
        "fp8_block",
        MEGA_MOE_FP8_BLOCK,
    )
    config = _with_online(fp8, moe="mxfp4", ignore=["*.layers.47.*"])
    assert mega_moe_expert_formats(config, prefix)[1] is MEGA_MOE_MXFP4
    assert mega_moe_expert_formats(config, other)[1] is MEGA_MOE_FP8_BLOCK
    # Only the forced layer shows in the online quantization summary.
    assert list(config.quant_config.online_quantization_config.quantized_layers) == [
        prefix
    ]
    config = _with_online(
        Fp8Config(weight_block_size=[128, 128]), targets={prefix: "mxfp4"}
    )
    assert mega_moe_expert_formats(config, prefix)[1] is MEGA_MOE_MXFP4
    assert mega_moe_expert_formats(config, other)[1] is MEGA_MOE_FP8_BLOCK
    config = _with_online(Fp8Config(weight_block_size=[128, 128]), moe="mxfp8")
    assert mega_moe_expert_formats(config, prefix) == ("fp8_block", MEGA_MOE_MXFP8)

    mxfp8 = ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    assert mega_moe_expert_formats(SimpleNamespace(quant_config=mxfp8), prefix) == (
        "mxfp8",
        MEGA_MOE_MXFP8,
    )
    config = _with_online(mxfp8, moe="mxfp4")
    assert mega_moe_expert_formats(config, prefix) == ("mxfp8", MEGA_MOE_MXFP4)

    bf16 = SimpleNamespace(quant_config=None)
    assert mega_moe_expert_formats(bf16, prefix) == ("bf16", MEGA_MOE_BF16)
    online = OnlineQuantizationConfig(QuantizationConfigArgs(moe="mxfp4"))
    online_bf16 = SimpleNamespace(quant_config=online)
    assert mega_moe_expert_formats(online_bf16, prefix) == ("bf16", MEGA_MOE_MXFP4)


@pytest.mark.parametrize(
    "checkpoint_format,fmt",
    [
        # Block FP8 as MXFP8 (SM100), and this GPU's block-FP8 row.
        ("fp8_block", MEGA_MOE_FP8_BLOCK),
        (
            "fp8_block",
            MEGA_MOE_FP8_BLOCK_SM90
            if current_platform.is_device_capability(90)
            else MEGA_MOE_FP8_BLOCK,
        ),
        ("fp8_block", MEGA_MOE_MXFP8),
        ("mxfp8", MEGA_MOE_MXFP8),
        ("mxfp4", MEGA_MOE_MXFP4),
        ("mxfp8", MEGA_MOE_MXFP4),
        ("mxfp4", MEGA_MOE_MXFP8),
        ("fused_bf16", MEGA_MOE_BF16),
        ("fused_bf16", MEGA_MOE_MXFP4),
    ],
)
def test_experts_load_checkpoint_into_kernel_layout(
    any_device_mega_moe, checkpoint_format, fmt
):
    """Shards in any order, weight and scale apart, only owned experts kept."""
    fused = checkpoint_format == "fused_bf16"
    checkpoint_format = "bf16" if fused else checkpoint_format
    generator = torch.Generator().manual_seed(2)
    ckpt = _checkpoint(checkpoint_format, 4, generator)
    if fused:
        # The official BF16 checkpoint's [E, N, K] experts, gate rows first.
        gate_up = [
            torch.cat([ckpt[e, "gate_proj"][0], ckpt[e, "up_proj"][0]])
            for e in range(4)
        ]
        down = [ckpt[e, "down_proj"][0] for e in range(4)]
        names = [
            ("gate_up_proj", torch.stack(gate_up)),
            ("down_proj", torch.stack(down)),
        ]
    else:
        names = _names(checkpoint_format, ckpt, generator)
    # EP rank 1 of 2 owns logical experts 2 and 3.
    experts = _experts(Qwen4ExpMegaMoEExperts, fmt, 2, 2, 4, checkpoint_format)
    loaded = experts.load_weights(names)
    # Every parameter but the block-FP8 kernel scales, derived after loading.
    assert loaded == {
        n for n, p in experts.named_parameters() if getattr(p, "weight_loader_numel", 1)
    }
    experts.process_weights_after_loading()
    _assert_same_experts(experts, _expected(checkpoint_format, fmt, ckpt, 2, 2, 4))


def test_weight_and_scale_may_arrive_in_separate_calls(any_device_mega_moe):
    """Chunked weight updates may split an expert's weight from its scale and
    a rank's experts across calls; a pair still incomplete fails the load."""
    generator = torch.Generator().manual_seed(3)
    ckpt = _checkpoint("fp8_block", 2, generator)
    names = _names("fp8_block", ckpt, generator)
    experts = _experts(Qwen4ExpMegaMoEExperts, MEGA_MOE_MXFP8, 2, 0, 2, "fp8_block")
    first = [n for n in names if n[0].startswith("0.") or n[0].endswith(".weight")]
    experts.load_weights(first)
    with pytest.raises(ValueError, match="without both weight and scale"):
        experts.process_weights_after_loading()
    experts.load_weights([n for n in names if n not in first])
    experts.process_weights_after_loading()
    _assert_same_experts(experts, _expected("fp8_block", MEGA_MOE_MXFP8, ckpt, 2, 0, 2))


def test_kernel_format_reload_keeps_kernel_tensors(any_device_mega_moe):
    """`is_checkpoint_format=False` reloads copy kernel tensors in and then run
    the post-load hooks, which must not rebuild them from staged scales."""
    generator = torch.Generator().manual_seed(7)
    fmt = mega_moe_weight_format("fp8_block")
    old = _checkpoint("fp8_block", 2, generator)
    new = _expected("fp8_block", fmt, _checkpoint("fp8_block", 2, generator), 2, 0, 2)
    experts = _experts(Qwen4ExpMegaMoEExperts, fmt, 2, 0, 2, "fp8_block")
    experts.load_weights(_names("fp8_block", old, generator))
    experts.process_weights_after_loading()

    kernel_tensors = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    for name in kernel_tensors:
        getattr(experts, name).copy_(getattr(new, name))
    with weights_already_processed():
        finalize_model_weights(experts)

    for name in kernel_tensors:
        assert torch.equal(getattr(experts, name), getattr(new, name)), name

    # A later update of expert 0 leaves expert 1 as the reload wrote it.
    names = _names("fp8_block", old, generator)
    experts.load_weights([n for n in names if n[0].startswith("0.")])
    experts.process_weights_after_loading()
    for name in kernel_tensors:
        assert torch.equal(getattr(experts, name)[1], getattr(new, name)[1]), name


def test_layerwise_reload_replaces_routed_experts(any_device_mega_moe):
    """reload_weights / weight transfer put the experts on meta and wrap their
    loaders; the new experts must land in the original kernel tensors."""
    checkpoint_format, fmt = "fp8_block", MEGA_MOE_MXFP4
    generator = torch.Generator().manual_seed(5)
    old = _checkpoint(checkpoint_format, 2, generator)
    new = _checkpoint(checkpoint_format, 2, generator)
    experts = _experts(Qwen4ExpMegaMoEExperts, fmt, 2, 0, 2, checkpoint_format)
    with torch.device("cuda"):
        record_metadata_for_reloading(experts)
    experts.load_weights(_names(checkpoint_format, old, generator))
    experts.process_weights_after_loading()
    pointers = {n: p.data_ptr() for n, p in experts.named_parameters()}

    initialize_layerwise_reload(experts)
    experts.load_weights(_names(checkpoint_format, new, generator))
    finalize_layerwise_reload(experts, None)

    _assert_same_experts(experts, _expected(checkpoint_format, fmt, new, 2, 0, 2))
    # CUDA graphs keep pointing at the same storage.
    assert {n: p.data_ptr() for n, p in experts.named_parameters()} == pointers


@torch.inference_mode()
def _check_tp_mega_moe(rank: int, rendezvous: str) -> None:
    torch.accelerator.set_device_index(rank)
    config = create_test_vllm_config(
        Qwen4ExpTextConfig(
            architectures=["Qwen4ExpForCausalLM"],
            hidden_size=HIDDEN,
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            ple_layer_ids=[],
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=INTER,
            shared_expert_intermediate_size=INTER,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, enable_expert_parallel=True, enable_hc_sp=True
        ),
        kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe"),
        quant_config=Fp8Config(
            weight_block_size=[128, 128],
            ignored_layers=[
                "model.layers.0.mlp.shared_expert." + p
                for p in ("gate_up_proj", "gate_proj", "up_proj", "down_proj")
            ],
        ),
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=257, max_num_seqs=8
        ),
    )
    with set_current_vllm_config(config):
        init_test_distributed_environment(2, 1, rank, rendezvous)
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device(f"cuda:{rank}"):
                block = Qwen4ExpMegaMoeBlock(config, prefix="model.layers.0.mlp")
                assert block.experts.max_num_tokens == 129
                assert block.shared_expert.gate_up_proj.weight.shape == (
                    2 * INTER,
                    HIDDEN,
                )
                assert block.shared_expert.down_proj.weight.shape == (HIDDEN, INTER)
                generator = torch.Generator(device="cpu").manual_seed(13)
                with torch.device("cpu"):
                    ckpt = _checkpoint("fp8_block", 8, generator)
                    for weight, _ in ckpt.values():
                        weight.zero_()
                    weights = _names("fp8_block", ckpt, generator)
                block.experts.load_weights(weights)
                block.experts.process_weights_after_loading()
                torch.manual_seed(19)
                block.gate.weight.normal_(std=0.02)
                block.shared_expert_gate.weight.zero_()
                for proj in (
                    block.shared_expert.gate_up_proj,
                    block.shared_expert.down_proj,
                ):
                    proj.weight.normal_(std=0.02)
                x = torch.randn(257, HIDDEN)
                local = sp_shard(x)
                expected = block.shared_expert(local)
                with set_forward_context(
                    None, config, is_padding=sp_padding_mask(None, x)
                ):
                    actual = block(local)
                torch.testing.assert_close(actual, expected)
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="SM90 block FP8"
)
@multi_gpu_test(num_gpus=2)
def test_tp_mega_moe_shared_expert():
    """With zero routed weights each local row must receive the entire shared MLP."""
    torch.multiprocessing.spawn(
        _check_tp_mega_moe, args=(str(get_open_port()),), nprocs=2
    )
