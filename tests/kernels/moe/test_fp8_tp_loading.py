# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed as distributed
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe import (
    unquantized_fused_moe_method as unquantized_module,
)
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import fp8 as fp8_module
from vllm.model_executor.layers.quantization.fp8 import Fp8Config


def _make_fp8_tp_experts(
    monkeypatch,
    tp_size,
    tp_rank,
    backend="flashinfer_trtllm",
    *,
    mock_backend=True,
    num_experts=2,
    hidden_dim=256,
    intermediate_size=640,
    quant_config=None,
    config_overrides=None,
    ep_size=1,
):
    # Exercise allocation and the public weight loader without selecting a GPU kernel.
    if mock_backend:
        monkeypatch.setattr(
            fp8_module, "select_fp8_moe_backend", lambda **kwargs: (None, None)
        )
        monkeypatch.setattr(
            unquantized_module,
            "select_unquantized_moe_backend",
            lambda **kwargs: (None, None),
        )
    monkeypatch.setattr(
        fp8_module, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    # The block-shape validator imports this function from vllm.distributed.
    monkeypatch.setattr(
        distributed, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    config = make_dummy_moe_config(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_size,
        experts_per_token=min(num_experts, 10),
    )
    config.routing_method = RoutingMethodType.RenormalizeNaive
    config.moe_parallel_config.tp_size = tp_size
    config.moe_parallel_config.tp_rank = tp_rank
    config.moe_parallel_config.ep_size = ep_size
    config.intermediate_size_per_partition = intermediate_size // tp_size
    config.intermediate_size_per_partition_unpadded = intermediate_size // tp_size
    config.moe_backend = backend
    for field, value in (config_overrides or {}).items():
        setattr(config, field, value)
    return RoutedExperts(
        "model.layers.0.mlp.experts",
        torch.bfloat16,
        config,
        quant_config
        or Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]),
        expert_map_manager=SimpleNamespace(
            local_num_experts=num_experts,
            num_fused_shared_experts=0,
            placement_strategy="linear",
            expert_map=None,
            expert_mask=None,
            routing_tables=None,
            map_global_to_local=lambda index: index,
        ),
    )


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("intermediate_size", [640, 896])
def test_fp8_block_aligned_tp_preserves_checkpoint(
    monkeypatch, tp_size, batched, intermediate_size
):
    """All ranks reconstruct the original dequantized projections, including
    padding-only ranks. Reloading must clear stale weights and scales.
    """
    generator = torch.Generator().manual_seed(42)
    weights = {
        "w1": torch.randn(2, intermediate_size, 256, generator=generator).to(
            torch.float8_e4m3fn
        ),
        "w3": torch.randn(2, intermediate_size, 256, generator=generator).to(
            torch.float8_e4m3fn
        ),
        "w2": torch.randn(2, 256, intermediate_size, generator=generator).to(
            torch.float8_e4m3fn
        ),
    }
    scales = {
        name: torch.rand(2, w.shape[1] // 128, w.shape[2] // 128, generator=generator)
        + 0.1
        for name, w in weights.items()
    }
    reconstructed: dict[str, list[torch.Tensor]] = {name: [] for name in weights}
    num_blocks = intermediate_size // 128
    for rank in range(tp_size):
        layer = _make_fp8_tp_experts(
            monkeypatch, tp_size, rank, intermediate_size=intermediate_size
        )
        assert layer.quant_method.weight_scale_refine is None
        assert layer.quant_method.moe_block_shape == [128, 128]
        width = layer.moe_config.intermediate_size_per_partition
        assert width == ((num_blocks + tp_size - 1) // tp_size) * 128
        for name in weights:
            prefix = "w2" if name == "w2" else "w13"
            for suffix, checkpoint in (
                ("weight", weights[name]),
                ("weight_scale_inv", scales[name]),
            ):
                param_name = f"{prefix}_{suffix}"
                param = getattr(layer, param_name)
                # Also reload after dirtying the destination, to catch padding leaks.
                for _ in range(2):
                    if name != "w3":
                        param.data.fill_(7)
                    if batched:
                        assert param.weight_loader(
                            param, checkpoint, param_name, name, 0, return_success=True
                        )
                    else:
                        for expert in range(2):
                            assert param.weight_loader(
                                param,
                                checkpoint[expert],
                                param_name,
                                name,
                                expert,
                                return_success=True,
                            )
            w = getattr(layer, f"{prefix}_weight").float()
            s = getattr(layer, f"{prefix}_weight_scale_inv")
            if name in ("w1", "w3"):
                half = 0 if name == "w1" else 1
                w = w.chunk(2, dim=1)[half]
                s = s.chunk(2, dim=1)[half]
            dim = 2 if name == "w2" else 1
            valid = max(0, min(width, intermediate_size - rank * width))
            assert torch.count_nonzero(w.narrow(dim, valid, width - valid)) == 0
            assert torch.all(s.narrow(dim, valid // 128, (width - valid) // 128) == 1)
            dequant = w * s.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
            reconstructed[name].append(dequant.narrow(dim, 0, valid))
    for name, parts in reconstructed.items():
        expected = weights[name].float() * scales[name].repeat_interleave(
            128, dim=1
        ).repeat_interleave(128, dim=2)
        assert torch.equal(torch.cat(parts, dim=2 if name == "w2" else 1), expected)


def _set_trtllm_runs_padded_shard(monkeypatch, runs: bool):
    """Decide whether FlashInfer TRTLLM accepts the padded TP shard, so that
    the layout choice of `auto` does not depend on the test GPU."""
    original = fp8_oracle.Fp8MoEKernelOracle.try_backend

    def try_backend(self, backend, *args, **kwargs):
        if backend == fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM:
            return (RoutedExperts if runs else None), []
        return original(self, backend, *args, **kwargs)

    monkeypatch.setattr(fp8_oracle.Fp8MoEKernelOracle, "try_backend", try_backend)
    if runs:
        # `auto` tries TRTLLM first, as on SM100-family GPUs.
        original_priority = fp8_oracle._get_priority_backends

        def priority(*args):
            backends = original_priority(*args)
            backends.remove(fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM)
            return [fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM, *backends]

        monkeypatch.setattr(fp8_oracle, "_get_priority_backends", priority)


@pytest.mark.parametrize("backend", ["auto", "triton"])
@pytest.mark.parametrize("tp_size,block", [(2, 64), (4, 32)])
def test_fp8_tp_default_keeps_refined_layout(monkeypatch, backend, tp_size, block):
    # Without a TRTLLM kernel for the padded shard, `auto` refines the scales.
    _set_trtllm_runs_padded_shard(monkeypatch, runs=False)
    layer = _make_fp8_tp_experts(monkeypatch, tp_size, 0, backend)
    assert layer.moe_config.intermediate_size_per_partition == 640 // tp_size
    assert layer.quant_method.moe_block_shape == [block, block]


@pytest.mark.parametrize("tp_size,padded", [(2, 384), (4, 256)])
def test_fp8_tp_auto_pads_when_trtllm_runs_padded_shard(
    monkeypatch, default_vllm_config, tp_size, padded
):
    # `auto` pads to whole checkpoint blocks when TRTLLM can run the padded
    # shard, instead of refining the scales to a block only Triton accepts.
    _set_trtllm_runs_padded_shard(monkeypatch, runs=True)
    layer = _make_fp8_tp_experts(monkeypatch, tp_size, 0, "auto")
    assert layer.moe_config.intermediate_size_per_partition == padded
    assert layer.moe_config.tp_shard_with_padding
    assert layer.quant_method.moe_block_shape == [128, 128]
    assert layer.quant_method.weight_scale_refine is None


@pytest.mark.parametrize("case", ["ep", "lora", "bias", "deep_gemm"])
def test_fp8_tp_auto_keeps_refined_layout_outside_padding_rule(
    monkeypatch, default_vllm_config, case
):
    # Even when TRTLLM can run the padded shard, `auto` keeps the refined layout
    # for expert parallelism, LoRA, expert bias and a forced DeepGEMM.
    _set_trtllm_runs_padded_shard(monkeypatch, runs=True)
    if case == "deep_gemm":
        monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "1")
    layer = _make_fp8_tp_experts(
        monkeypatch,
        2,
        0,
        "auto",
        config_overrides={
            "is_lora_enabled": case == "lora",
            "has_bias": case == "bias",
        },
        ep_size=2 if case == "ep" else 1,
    )
    assert layer.moe_config.intermediate_size_per_partition == 320
    assert not layer.moe_config.tp_shard_with_padding
    assert layer.quant_method.moe_block_shape == [64, 64]


def _requires_trtllm_fp8_moe():
    from vllm.platforms import current_platform
    from vllm.utils.flashinfer import has_flashinfer_trtllm_fused_moe

    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and has_flashinfer_trtllm_fused_moe()
    ):
        pytest.skip("Requires datacenter Blackwell and FlashInfer TRTLLM")


@pytest.mark.parametrize("tp_size,padded", [(2, 384), (4, 256)])
def test_fp8_tp_auto_selects_trtllm_on_padded_shard(
    monkeypatch, default_vllm_config, tp_size, padded
):
    # Real support check and real `auto` selection, Qwen3.8-Flash-Next-FP8 shapes.
    from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
        TrtLlmFp8ExpertsMonolithic,
    )

    _requires_trtllm_fp8_moe()
    layer = _make_fp8_tp_experts(
        monkeypatch,
        tp_size,
        0,
        "auto",
        mock_backend=False,
        num_experts=512,
        hidden_dim=2560,
    )
    assert layer.moe_config.intermediate_size_per_partition == padded
    assert layer.moe_config.tp_shard_with_padding
    assert layer.quant_method.moe_block_shape == [128, 128]
    assert layer.quant_method.weight_scale_refine is None
    assert layer.quant_method.fp8_backend == fp8_oracle.Fp8MoeBackend.FLASHINFER_TRTLLM
    assert layer.quant_method.experts_cls is TrtLlmFp8ExpertsMonolithic


def test_fp8_tp_auto_forced_deep_gemm_still_rejects_refined_shard(
    monkeypatch, default_vllm_config
):
    # The shard is not padded for a forced DeepGEMM: backend selection rejects
    # the refined block, as it does without the `auto` padding rule.
    _requires_trtllm_fp8_moe()
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "1")
    with pytest.raises(ValueError):
        _make_fp8_tp_experts(
            monkeypatch, 2, 0, "auto", mock_backend=False, hidden_dim=2560
        )


def test_fp8_tp_pinned_triton_keeps_refined_layout_when_trtllm_runs(monkeypatch):
    # Padding is only an `auto` decision: a pinned Triton backend still refines.
    _set_trtllm_runs_padded_shard(monkeypatch, runs=True)
    layer = _make_fp8_tp_experts(monkeypatch, 2, 0, "triton")
    assert layer.moe_config.intermediate_size_per_partition == 320
    assert layer.quant_method.moe_block_shape == [64, 64]


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_dim", 192),
        ("intermediate_size", 672),
        ("is_lora_enabled", True),
        ("has_bias", True),
    ],
)
def test_fp8_block_aligned_tp_rejects_unsupported_layout(monkeypatch, field, value):
    with pytest.raises(ValueError, match="Block-aligned FP8 TP sharding requires"):
        _make_fp8_tp_experts(monkeypatch, 4, 0, config_overrides={field: value})


@pytest.mark.parametrize("tp_size", [1, 5])
def test_fp8_aligned_tp_keeps_original_layout(monkeypatch, tp_size):
    layer = _make_fp8_tp_experts(monkeypatch, tp_size, 0)
    assert layer.moe_config.intermediate_size_per_partition == 640 // tp_size
    assert not layer.moe_config.tp_shard_with_padding
    assert layer.quant_method.weight_scale_refine is None


def test_fp8_skipped_layer_keeps_original_tp_layout(monkeypatch, default_vllm_config):
    layer = _make_fp8_tp_experts(
        monkeypatch,
        4,
        0,
        quant_config=Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            ignored_layers=["model.layers.0.mlp.experts"],
        ),
    )
    assert isinstance(layer.quant_method, unquantized_module.UnquantizedFusedMoEMethod)
    assert not layer.moe_config.tp_shard_with_padding
    assert layer.moe_config.intermediate_size_per_partition == 160
    assert layer.w13_weight.shape == (2, 320, 256)
    assert layer.w2_weight.shape == (2, 256, 160)


def test_fp8_block_aligned_tp_rejects_presharded_weights(monkeypatch):
    layer = _make_fp8_tp_experts(monkeypatch, 4, 0)
    with pytest.raises(ValueError, match="unsharded checkpoint"):
        layer.w13_weight.weight_loader(
            layer.w13_weight,
            torch.zeros(160, 256, dtype=torch.float8_e4m3fn),
            "w13_weight",
            "w1",
            0,
        )


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [1, 17])
@torch.inference_mode()
def test_fp8_block_aligned_tp_flashinfer_matches_unsharded(
    monkeypatch,
    tp_size,
    num_tokens,
    dist_init,
    workspace_init,
):
    """Compare sharded FI with unsharded FI, reporting the cross-backend
    difference separately because activation quantization can differ.
    """
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("Requires datacenter Blackwell and FlashInfer TRTLLM")
    torch.manual_seed(42)
    e, h, n, topk = 16, 2560, 640, 10
    with torch.device("cuda"), set_current_vllm_config(VllmConfig()):
        x = torch.randn(num_tokens, h, dtype=torch.bfloat16) / 10
        logits = torch.randn(num_tokens, e, dtype=torch.float32)
        probabilities = logits.softmax(dim=-1)
        topk_weights, topk_ids = probabilities.topk(topk, dim=-1)
        topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
        weights = {
            "w1": torch.randn(e, n, h).to(torch.float8_e4m3fn),
            "w3": torch.randn(e, n, h).to(torch.float8_e4m3fn),
            "w2": torch.randn(e, h, n).to(torch.float8_e4m3fn),
        }
        scales = {
            name: (torch.rand(e, w.shape[1] // 128, w.shape[2] // 128) + 0.5) / 32
            for name, w in weights.items()
        }
        ref = fused_experts(
            x,
            torch.cat([weights["w1"], weights["w3"]], dim=1),
            weights["w2"],
            topk_weights,
            topk_ids,
            quant_config=fp8_w8a8_moe_quant_config(
                w1_scale=torch.cat([scales["w1"], scales["w3"]], dim=1),
                w2_scale=scales["w2"],
                block_shape=[128, 128],
            ),
        )
        total = torch.zeros_like(ref, dtype=torch.float32)
        fi_reference = None
        for rank in range(-1, tp_size):
            layer = _make_fp8_tp_experts(
                monkeypatch,
                1 if rank == -1 else tp_size,
                max(rank, 0),
                mock_backend=False,
                num_experts=e,
                hidden_dim=h,
            )
            for name in weights:
                prefix = "w2" if name == "w2" else "w13"
                for suffix, checkpoint in (
                    ("weight", weights[name]),
                    ("weight_scale_inv", scales[name]),
                ):
                    param_name = f"{prefix}_{suffix}"
                    param = getattr(layer, param_name)
                    param.weight_loader(param, checkpoint, param_name, name, 0)
            method = layer.quant_method
            method.process_weights_after_loading(layer)
            assert method.is_monolithic
            out = method.apply_monolithic(layer, x, logits)
            assert torch.isfinite(out).all()
            if rank == -1:
                fi_reference = out.float().clone()
            else:
                total += out.float()
        # Different FP8 GEMM reduction orders need not be bitwise identical.
        assert fi_reference is not None
        relative_l2 = (total - fi_reference).norm() / fi_reference.norm().clamp_min(
            1e-8
        )
        cross_backend_l2 = (
            fi_reference - ref.float()
        ).norm() / ref.float().norm().clamp_min(1e-8)
        print(
            f"TP{tp_size} M={num_tokens}: shard_l2={relative_l2.item():.6f}, "
            f"unsharded_fi_vs_triton_l2={cross_backend_l2.item():.6f}"
        )
        assert relative_l2 < 0.01, relative_l2.item()


def _static_fp8() -> Fp8Config:
    return Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="static")


def _make_padded_experts(monkeypatch, quant_config=None):
    """Intermediate rounded up from 256 to 384 per rank, as MXFP4/TRT-LLM do."""
    return _make_fp8_tp_experts(
        monkeypatch,
        1,
        0,
        intermediate_size=256,
        quant_config=quant_config,
        config_overrides={"intermediate_size_per_partition": 384},
    )


@pytest.mark.parametrize("static", [False, True])
def test_direct_reload_after_dummy_start_resets_padding(monkeypatch, static):
    """After a dummy start, begin zeroes the padding of a padded layer."""
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        record_checkpoint_layout,
    )

    quant_config = _static_fp8() if static else None
    suffixes = ("weight",) if static else ("weight", "weight_scale_inv")
    generator = torch.Generator().manual_seed(0)
    checkpoint = {
        name: (
            torch.randn(2, 256, 256, generator=generator).to(torch.float8_e4m3fn),
            torch.rand(2, 2, 2, generator=generator) + 2,
        )
        for name in ("w1", "w3", "w2")
    }

    def make_and_load(dummy: bool):
        layer = _make_padded_experts(monkeypatch, quant_config)
        model = torch.nn.Module()
        model.experts = layer
        if dummy:
            layer.e_score_correction_bias = torch.nn.Parameter(
                torch.full((2,), 7.0), requires_grad=False
            )
            for p in layer.parameters():
                p.data.fill_(7)
            record_checkpoint_layout(model)
            # Post-load processing may rewrite moe_config; the construction flag stands.
            layer.moe_config.intermediate_size_per_partition_unpadded = 384
            begin_direct_reload(model)
        else:
            for p in layer.parameters():
                p.data.zero_()
        for name, tensors in checkpoint.items():
            prefix = "w2" if name == "w2" else "w13"
            for suffix, tensor in zip(suffixes, tensors):
                param = getattr(layer, f"{prefix}_{suffix}")
                assert param.weight_loader(
                    param, tensor, f"{prefix}_{suffix}", name, 0, return_success=True
                )
        return layer

    expected = make_and_load(dummy=False)
    layer = make_and_load(dummy=True)
    kept = {"e_score_correction_bias"}
    if static:
        kept |= {f"{w}_{s}_scale" for w in ("w13", "w2") for s in ("weight", "input")}
    assert kept <= dict(layer.named_parameters()).keys()
    for name, p in layer.named_parameters():
        if name in kept:
            assert torch.all(p == 7), name
        else:
            torch.testing.assert_close(
                p.float(), getattr(expected, name).float(), rtol=0, atol=0
            )


def _flagged(layer) -> set[str]:
    return {
        n for n, p in layer.named_parameters() if getattr(p, "fill_on_reload", False)
    }


def test_padded_experts_flagged_for_reload_fill(monkeypatch):
    """Construction flags the padded expert tensors, not per-expert scalars."""
    padded = _make_padded_experts(monkeypatch, _static_fp8())
    assert _flagged(padded) == {"w13_weight", "w2_weight"}  # scales are (E,), (E, 2)

    block_tp = _make_fp8_tp_experts(monkeypatch, 2, 0, intermediate_size=640)
    assert block_tp.moe_config.tp_shard_with_padding
    assert _flagged(block_tp) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    }

    assert _flagged(_make_fp8_tp_experts(monkeypatch, 1, 0)) == set()


@pytest.mark.parametrize("unpadded", [None, 256])
def test_factory_unpadded_size_flags_padding(dist_init, unpadded):
    """Kimi-K3 passes the checkpoint's size as `intermediate_size_unpadded`."""
    vllm_config = VllmConfig()
    vllm_config.compilation_config.static_forward_context = dict()
    with set_current_vllm_config(vllm_config):
        experts = FusedMoEFactory(
            num_experts=2,
            top_k=1,
            hidden_size=256,
            intermediate_size=384,
            params_dtype=torch.bfloat16,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            prefix="model.layers.0.mlp.experts",
            intermediate_size_unpadded=unpadded,
        ).routed_experts
    assert experts.moe_config.intermediate_size_per_partition_unpadded == (
        unpadded or 384
    )
    assert _flagged(experts) == ({"w13_weight", "w2_weight"} if unpadded else set())
