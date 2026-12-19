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


def _dequant_fp8(w: torch.Tensor, s: torch.Tensor, bn: int, bk: int) -> torch.Tensor:
    return w.float() * s.repeat_interleave(bn, dim=-2).repeat_interleave(bk, dim=-1)


def _make_fp8_moe_checkpoint(num_experts: int, hidden: int, inter: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    shapes = {
        "w1": (num_experts, inter, hidden),
        "w3": (num_experts, inter, hidden),
        "w2": (num_experts, hidden, inter),
    }
    weights = {
        n: torch.randn(s, generator=gen).to(torch.float8_e4m3fn)
        for n, s in shapes.items()
    }
    scales = {
        n: torch.rand(num_experts, s[1] // 128, s[2] // 128, generator=gen) + 0.1
        for n, s in shapes.items()
    }
    return weights, scales


def _load_fp8_moe_checkpoint(
    layer,
    weights: dict[str, torch.Tensor],
    scales: dict[str, torch.Tensor],
    *,
    batched: bool,
    reload_dirty: bool = False,
) -> None:
    num_experts = weights["w1"].shape[0]
    for name in weights:
        prefix = "w2" if name == "w2" else "w13"
        for suffix, checkpoint in (
            ("weight", weights[name]),
            ("weight_scale_inv", scales[name]),
        ):
            param_name = f"{prefix}_{suffix}"
            param = getattr(layer, param_name)
            for _ in range(2 if reload_dirty else 1):
                if reload_dirty and name != "w3":
                    param.data.fill_(7)
                if batched:
                    assert param.weight_loader(
                        param, checkpoint, param_name, name, 0, return_success=True
                    )
                else:
                    for expert in range(num_experts):
                        assert param.weight_loader(
                            param,
                            checkpoint[expert],
                            param_name,
                            name,
                            expert,
                            return_success=True,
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
    weights, scales = _make_fp8_moe_checkpoint(2, 256, intermediate_size, seed=42)
    reconstructed: dict[str, list[torch.Tensor]] = {name: [] for name in weights}
    num_blocks = intermediate_size // 128
    for rank in range(tp_size):
        layer = _make_fp8_tp_experts(
            monkeypatch, tp_size, rank, intermediate_size=intermediate_size
        )
        assert layer.quant_method.w13_weight_scale_refine is None
        assert layer.quant_method.w2_weight_scale_refine is None
        assert layer.quant_method.moe_block_shape == [128, 128]
        assert layer.quant_method.w2_moe_block_shape == [128, 128]
        width = layer.moe_config.intermediate_size_per_partition
        assert width == ((num_blocks + tp_size - 1) // tp_size) * 128
        # Also reload after dirtying the destination, to catch padding leaks.
        _load_fp8_moe_checkpoint(
            layer, weights, scales, batched=batched, reload_dirty=True
        )
        for name in weights:
            prefix = "w2" if name == "w2" else "w13"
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
            reconstructed[name].append(
                _dequant_fp8(w, s, 128, 128).narrow(dim, 0, valid)
            )
    for name, parts in reconstructed.items():
        expected = _dequant_fp8(weights[name], scales[name], 128, 128)
        assert torch.equal(torch.cat(parts, dim=2 if name == "w2" else 1), expected)


@pytest.mark.parametrize("backend", ["auto", "triton"])
@pytest.mark.parametrize("tp_size,block", [(2, 64), (4, 32)])
def test_fp8_tp_default_keeps_refined_layout(monkeypatch, backend, tp_size, block):
    layer = _make_fp8_tp_experts(monkeypatch, tp_size, 0, backend)
    assert layer.moe_config.intermediate_size_per_partition == 640 // tp_size
    assert layer.quant_method.moe_block_shape == [block, 128]
    assert layer.quant_method.w2_moe_block_shape == [128, block]
    assert layer.quant_method.w13_weight_scale_refine == (128 // block, 1)
    assert layer.quant_method.w2_weight_scale_refine == (1, 128 // block)
    assert layer.w13_weight_scale_inv.shape == (2, 2 * (640 // tp_size // block), 2)
    assert layer.w2_weight_scale_inv.shape == (2, 2, 640 // tp_size // block)


def _block_fp8_moe_ref(
    x, w13, w2, w13_s, w2_s, topk_weights, topk_ids, w13_block, w2_block
):
    from tests.kernels.quant_utils import native_w8a8_block_matmul
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    act = SiluAndMul()
    x_q, x_s = per_token_group_quant_fp8(x, w13_block[1], dtype=w13.dtype)
    out = torch.zeros_like(x, dtype=torch.float32)
    for eid in range(w13.shape[0]):
        tok_idx, k_idx = (topk_ids == eid).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        h = act.forward_native(
            native_w8a8_block_matmul(
                x_q[tok_idx], w13[eid], x_s[tok_idx], w13_s[eid], w13_block, x.dtype
            )
        )
        a2_q, a2_s = per_token_group_quant_fp8(h, w2_block[1], dtype=w13.dtype)
        y = native_w8a8_block_matmul(a2_q, w2[eid], a2_s, w2_s[eid], w2_block, x.dtype)
        out.index_add_(0, tok_idx, y.float() * topk_weights[tok_idx, k_idx, None])
    return out.to(x.dtype)


@pytest.mark.parametrize(
    ("intermediate_size", "tp_size", "block"), [(640, 4, 32), (1536, 8, 64)]
)
@pytest.mark.parametrize("batched", [False, True])
def test_fp8_asymmetric_refined_tp_loading_and_dequantize(
    monkeypatch, intermediate_size, tp_size, block, batched
):
    """Asymmetric TP refinement upsamples only the sharded axis and reconstructs
    exact dequantized weights across all TP ranks (including `dequantize_weight`).
    """
    weights, scales = _make_fp8_moe_checkpoint(2, 256, intermediate_size, seed=17)
    reconstructed: dict[str, list[torch.Tensor]] = {n: [] for n in weights}
    dq_w13, dq_w2 = [], []

    for rank in range(tp_size):
        layer = _make_fp8_tp_experts(
            monkeypatch, tp_size, rank, "auto", intermediate_size=intermediate_size
        )
        assert layer.quant_method.moe_block_shape == [block, 128]
        assert layer.quant_method.w2_moe_block_shape == [128, block]
        _load_fp8_moe_checkpoint(layer, weights, scales, batched=batched)

        w1_l, w3_l = layer.w13_weight.chunk(2, dim=1)
        s1_l, s3_l = layer.w13_weight_scale_inv.chunk(2, dim=1)
        reconstructed["w1"].append(_dequant_fp8(w1_l, s1_l, block, 128))
        reconstructed["w3"].append(_dequant_fp8(w3_l, s3_l, block, 128))
        reconstructed["w2"].append(
            _dequant_fp8(layer.w2_weight, layer.w2_weight_scale_inv, 128, block)
        )
        chunks = list(layer.quant_method.dequantize_weight(layer))
        assert len(chunks) == 1
        dq_w13.append(chunks[0][1])
        dq_w2.append(chunks[0][2])

    expected = {n: _dequant_fp8(weights[n], scales[n], 128, 128) for n in weights}
    for name, parts in reconstructed.items():
        assert torch.equal(
            torch.cat(parts, dim=2 if name == "w2" else 1), expected[name]
        )
    for half, name in enumerate(("w1", "w3")):
        assert torch.equal(
            torch.cat([c.chunk(2, dim=1)[half] for c in dq_w13], dim=1),
            expected[name].to(torch.bfloat16),
        )
    assert torch.equal(torch.cat(dq_w2, dim=2), expected["w2"].to(torch.bfloat16))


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
    assert layer.quant_method.w13_weight_scale_refine is None
    assert layer.quant_method.w2_weight_scale_refine is None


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


@pytest.mark.parametrize(
    ("intermediate_size", "tp_size", "block"), [(640, 4, 32), (1536, 8, 64)]
)
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
@torch.inference_mode()
def test_fp8_asymmetric_refined_triton_moe_accuracy(
    intermediate_size, tp_size, block, num_tokens, workspace_init
):
    """Verify TritonExperts and fused_experts with asymmetric FP8 block shapes
    ([block, 128] for w13, [128, block] for w2) match the PyTorch reference.
    """
    from tests.kernels.moe.utils import modular_triton_fused_moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.platforms import current_platform

    if not (current_platform.is_cuda_alike() and current_platform.supports_fp8()):
        pytest.skip("Requires CUDA/ROCm native FP8 GPU support")

    torch.manual_seed(42)
    e, hidden, topk = 8, 512, 2
    ispp, factor = intermediate_size // tp_size, 128 // block
    nb, fp8_dtype = ispp // block, current_platform.fp8_dtype()

    with torch.device("cuda"), set_current_vllm_config(VllmConfig()):
        x = (torch.randn(num_tokens, hidden, dtype=torch.bfloat16) / 4).contiguous()
        topk_weights, topk_ids = (
            torch.randn(num_tokens, e, dtype=torch.float32)
            .softmax(dim=-1)
            .topk(topk, dim=-1)
        )
        topk_weights /= topk_weights.sum(dim=-1, keepdim=True)

        # TP rank 1 scales cross a 128-block boundary for both 160 and 192.
        w13 = torch.randn(e, 2 * ispp, hidden).to(fp8_dtype)
        w2 = torch.randn(e, hidden, ispp).to(fp8_dtype)
        n_blk, k_blk = intermediate_size // 128, hidden // 128
        s13 = (torch.rand(2, e, n_blk, k_blk) + 0.5) / 16.0
        s2 = (torch.rand(e, k_blk, n_blk) + 0.5) / 16.0
        w13_s = torch.cat(
            [s.repeat_interleave(factor, dim=-2)[:, nb : 2 * nb] for s in s13], dim=1
        ).contiguous()
        w2_s = s2.repeat_interleave(factor, dim=-1)[:, :, nb : 2 * nb].contiguous()

        moe_config = make_dummy_moe_config(
            num_experts=e,
            experts_per_token=topk,
            hidden_dim=hidden,
            intermediate_size=ispp,
            max_num_tokens=num_tokens,
        )
        qc = fp8_w8a8_moe_quant_config(
            w1_scale=w13_s,
            w2_scale=w2_s,
            block_shape=[block, 128],
            w2_block_shape=[128, block],
        )
        out_mod = modular_triton_fused_moe(moe_config, qc).apply(
            x,
            w13,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        out_func = fused_experts(x, w13, w2, topk_weights, topk_ids, quant_config=qc)
        ref = _block_fp8_moe_ref(
            x, w13, w2, w13_s, w2_s, topk_weights, topk_ids, [block, 128], [128, block]
        )
        torch.testing.assert_close(out_mod, ref, atol=0.035, rtol=0.035)
        assert torch.equal(out_mod, out_func)
