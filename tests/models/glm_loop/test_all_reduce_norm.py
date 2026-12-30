# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4's Lamport all-reduce + RMSNorm boundary at TP4 against the stock
chain (finalize, shared add, FlashInfer all-reduce + RMSNorm, DeepGEMM
activation quantization) and an FP64 reference."""

import pytest
import ray
import torch
import torch.distributed as dist

from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.platforms import current_platform

HIDDEN, TOP_K, EPS = 6144, 8, 1e-5


@ray.remote(num_gpus=1, max_calls=1)
def _boundary(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.common.ops.fused_allreduce_rms_norm import (
        fused_allreduce_rms_norm,
    )
    from vllm.models.glm_loop.nvidia.specialized_decode.all_reduce_norm import (
        create_all_reduce_norm,
    )

    with monkeypatch.context() as m, set_current_vllm_config(VllmConfig()):
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        op = create_all_reduce_norm(
            hidden_size=HIDDEN, max_num_tokens=64, top_k=TOP_K, eps=EPS, device=device
        )
        assert op is not None
        norm = RMSNorm(HIDDEN, eps=EPS).to(device)
        g = torch.Generator(device=device).manual_seed(0)
        norm.weight.data = 1 + 0.2 * torch.randn(HIDDEN, generator=g, device=device)
        norm.weight.data = norm.weight.data.bfloat16()

        def fp64(local, residual):
            parts = [torch.empty_like(local) for _ in range(tp_size)]
            dist.all_gather(parts, local, group=group)
            total = sum(parts) + residual.double()
            normed = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + EPS)
            return normed * norm.weight.double(), total

        def errors(normed, residual, ref):
            return [(x.double() - r).abs().mean().item() for x, r in
                    zip((normed, residual), ref)]  # fmt: skip

        for tokens in (1, 4, 16, 64):
            same = torch.Generator(device=device).manual_seed(tokens)
            g = torch.Generator(device=device).manual_seed(100 * tokens + rank)

            def randn(*shape, scale, generator=g):
                x = torch.randn(*shape, generator=generator, device=device)
                return (x * scale).bfloat16()

            rows = randn(tokens * TOP_K, HIDDEN, scale=0.05)
            weights = torch.rand(tokens, TOP_K, generator=g, device=device) * 0.6
            permute = torch.randperm(tokens * TOP_K, generator=g, device=device)
            permute = permute.view(tokens, TOP_K).int()
            shared = randn(tokens, HIDDEN, scale=0.05)
            residual = randn(tokens, HIDDEN, scale=1.0, generator=same)

            # The MoE boundary: routes summed as they are published.
            moe = MoEOutput(
                routed=UnfinalizedMoEOutput(
                    gemm2_permuted=rows,
                    expert_weights=weights,
                    expanded_idx_to_permuted_idx=permute,
                ),
                shared_output=shared,
            )
            normed, new_residual, codes, scales = op(
                moe, residual, norm.weight, quant=True
            )
            routed = (rows.float()[permute.long()] * weights[..., None]).sum(1)
            local = routed.bfloat16() + shared
            stock = fused_allreduce_rms_norm(local, residual.clone(), norm)
            local64 = rows.double()[permute.long()] * weights.double()[..., None]
            ref = fp64(local64.sum(1) + shared.double(), residual)
            ours_err, stock_err = (
                errors(normed, new_residual, ref),
                errors(stock[0], stock[1], ref),
            )
            for o, s in zip(ours_err, stock_err):
                assert o <= s * 1.05, (tokens, ours_err, stock_err)
            # The codes are DeepGEMM's quantization of the normalized rows.
            want_codes, want_scales = per_token_group_quant_fp8_packed_for_deepgemm(
                normed, 128, use_ue8m0=True
            )
            assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
            assert torch.equal(scales, want_scales)
            # Every rank continues from the same rows.
            gathered = [torch.empty_like(normed) for _ in range(tp_size)]
            dist.all_gather(gathered, normed, group=group)
            assert all(torch.equal(gathered[0], x) for x in gathered)

            # Route-major rows (the one-kernel routed experts: route k of token
            # t is row `TOP_K * t + k`, BF16 weights) take the finalize that
            # loads everything in one round: the same rows, bit for bit.
            by_route = rows[permute.long()].reshape(-1, HIDDEN).contiguous()
            identity = torch.arange(tokens * TOP_K, device=device).int()
            results = [
                op(
                    MoEOutput(
                        routed=UnfinalizedMoEOutput(
                            gemm2_permuted=routes,
                            expert_weights=weights.bfloat16(),
                            expanded_idx_to_permuted_idx=index,
                            route_major=major,
                        ),
                        shared_output=shared,
                    ),
                    residual,
                    norm.weight,
                    quant=True,
                )
                for routes, index, major in (
                    (rows, permute, False),
                    (by_route, identity.view(tokens, TOP_K), True),
                )
            ]
            for generic, route_major in zip(results[0][:2], results[1][:2]):
                assert torch.equal(
                    generic.view(torch.int16), route_major.view(torch.int16)
                ), tokens

            # A plain TP-partial output (the attention's) into a MoE: MXFP8
            # codes as the MoE's input quantization, FP8 for the shared expert.
            normed, new_residual, codes, scales, mx_codes, mx_scales = op(
                local, residual, norm.weight, quant=True, mx=True
            )
            stock = fused_allreduce_rms_norm(local, residual.clone(), norm)
            ref = fp64(local.double(), residual)
            ours_err, stock_err = (
                errors(normed, new_residual, ref),
                errors(stock[0], stock[1], ref),
            )
            for o, s in zip(ours_err, stock_err):
                assert o <= s * 1.05, (tokens, ours_err, stock_err)
            want_codes, want_scales = mxfp8_e4m3_quantize(normed, False, 0)
            assert torch.equal(mx_codes.view(torch.uint8), want_codes.view(torch.uint8))
            assert torch.equal(mx_scales, want_scales.view(torch.uint8))
            want_codes, want_scales = per_token_group_quant_fp8_packed_for_deepgemm(
                normed, 128, use_ue8m0=True
            )
            assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
            assert torch.equal(scales, want_scales)


@ray.remote(num_gpus=1, max_calls=1)
def _column_gather(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.models.glm_loop.nvidia.specialized_decode.all_reduce_norm import (
        ColumnPartial,
        create_all_reduce_norm,
    )

    with monkeypatch.context() as m, set_current_vllm_config(VllmConfig()):
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        op = create_all_reduce_norm(
            hidden_size=HIDDEN, max_num_tokens=64, top_k=TOP_K, eps=EPS, device=device
        )
        assert op is not None
        same = torch.Generator(device=device).manual_seed(0)
        gamma = (1 + 0.2 * torch.randn(HIDDEN, generator=same, device=device)).to(
            torch.bfloat16
        )
        width = HIDDEN // tp_size
        for tokens in (1, 4, 16):
            g = torch.Generator(device=device).manual_seed(100 * tokens + rank)
            columns = torch.randn(tokens, width, generator=g, device=device).to(
                torch.bfloat16
            )
            zero = torch.zeros(tokens, HIDDEN, dtype=torch.bfloat16, device=device)
            normed, residual, codes, scales = op(
                ColumnPartial(columns), zero, gamma, quant=True
            )
            parts = [torch.empty_like(columns) for _ in range(tp_size)]
            dist.all_gather(parts, columns, group=group)
            gathered = torch.cat(parts, dim=1)
            # The boundary's sum of disjoint slices is the gathered rows.
            assert torch.equal(residual, gathered)
            # As publishing the same rows padded with zeros.
            padded = torch.zeros_like(zero)
            padded[:, rank * width : (rank + 1) * width] = columns
            want = op(padded, zero, gamma, quant=True)
            for x, y in zip(want, (normed, residual, codes, scales)):
                assert (
                    torch.equal(x, y)
                    if x.dtype != torch.float8_e4m3fn
                    else torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                )


@ray.remote(num_gpus=1, max_calls=1)
def _region(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.models.glm_loop.common.layout import compute_glm_loop_damp_beta
    from vllm.models.glm_loop.nvidia.specialized_decode.all_reduce_norm import (
        GATE_EPS,
        Region,
        create_all_reduce_norm,
    )

    with monkeypatch.context() as m, set_current_vllm_config(VllmConfig()):
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        capacity = 64
        op = create_all_reduce_norm(
            hidden_size=HIDDEN,
            max_num_tokens=capacity,
            top_k=TOP_K,
            eps=EPS,
            device=device,
        )
        assert op is not None
        same = torch.Generator(device=device).manual_seed(0)
        gamma = (1 + 0.2 * torch.randn(HIDDEN, generator=same, device=device)).to(
            torch.bfloat16
        )
        gate = torch.nn.Linear(HIDDEN, 1).to(device, torch.bfloat16)
        gate.weight.data = (
            0.05 * torch.randn(1, HIDDEN, generator=same, device=device)
        ).bfloat16()
        gate.bias.data = torch.full((1,), 0.3, device=device).bfloat16()
        # Scale 0.02 gives rows of RMS ~0.1, as the model's loop entries have,
        # where the gate norm's eps (FP32's, not BF16's) moves beta.
        # 32 rows take the two-shot kernels (from `TWO_SHOT_ROWS`).
        for tokens, scale in ((1, 1.0), (4, 1.0), (16, 1.0), (16, 0.02), (32, 0.02)):
            g = torch.Generator(device=device).manual_seed(100 * tokens + rank)
            partial = (
                scale * torch.randn(tokens, HIDDEN, generator=g, device=device)
            ).bfloat16()
            same_g = torch.Generator(device=device).manual_seed(tokens)
            residual = (
                4 * scale * torch.randn(tokens, HIDDEN, generator=same_g, device=device)
            ).bfloat16()
            start = (
                4 * scale * torch.randn(tokens, HIDDEN, generator=same_g, device=device)
            ).bfloat16()
            parts = [torch.empty_like(partial) for _ in range(tp_size)]
            dist.all_gather(parts, partial, group=group)
            reduced = torch.stack(parts).float().sum(0).bfloat16()
            entered = reduced + residual
            betas = torch.empty(2 * capacity, dtype=torch.bfloat16, device=device)
            betas[:tokens] = torch.rand(tokens, generator=same_g, device=device)
            old = betas[:tokens, None]
            for commit, with_gate in ((False, True), (True, True), (True, False)):
                # Stock `_enter_region`: commit with the saved beta, then gate.
                want = start + old * (entered - start) if commit else entered
                kept = torch.empty_like(want)
                normed, stream, codes, scales = op(
                    partial,
                    residual,
                    gamma,
                    quant=True,
                    region=Region(
                        betas,
                        cycle_input=start if commit else None,
                        gate_weight=gate.weight if with_gate else None,
                        gate_bias=gate.bias if with_gate else None,
                        cycle_output=kept if with_gate else None,
                    ),
                )
                assert torch.equal(stream, want)
                # The norm and codes are the plain boundary's of that stream.
                plain = op(torch.zeros_like(partial), want, gamma, quant=True)
                for x, y in zip(plain, (normed, stream, codes, scales)):
                    assert (
                        torch.equal(x, y)
                        if x.dtype != torch.float8_e4m3fn
                        else torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                    )
                if with_gate:
                    assert torch.equal(kept, want)
                    beta = betas[capacity : capacity + tokens, None]
                    stock = compute_glm_loop_damp_beta(gate, want)
                    exact = torch.sigmoid(
                        torch.nn.functional.rms_norm(
                            want.double(), (HIDDEN,), eps=GATE_EPS
                        )
                        @ gate.weight.double().T
                        + gate.bias.double()
                    )
                    # Within the stock rounding, no further from FP64.
                    assert (beta.float() - stock.float()).abs().max() <= 2**-8
                    assert (beta.double() - exact).abs().max() <= (
                        stock.double() - exact
                    ).abs().max() + 2**-9


@ray.remote(num_gpus=1, max_calls=1)
def _gemv_publish(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.glm_loop.nvidia.ops.gemv import _mma, _quant
    from vllm.models.glm_loop.nvidia.specialized_decode.all_reduce_norm import (
        create_all_reduce_norm,
    )

    with monkeypatch.context() as m, set_current_vllm_config(VllmConfig()):
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        op = create_all_reduce_norm(
            hidden_size=HIDDEN, max_num_tokens=64, top_k=TOP_K, eps=EPS, device=device
        )
        assert op is not None
        k = 1024
        g = torch.Generator(device=device).manual_seed(rank)
        weight = (torch.randn(HIDDEN, k, generator=g, device=device) * 0.1).to(
            torch.float8_e4m3fn
        )
        scale = torch.rand(HIDDEN // 128, k // 128, generator=g, device=device) + 0.5
        gamma = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)
        for tokens in (3, 4, 8):
            x = torch.randn(tokens, k, generator=g, device=device).bfloat16()
            codes, x_scale = _quant(x)
            residual = torch.randn(tokens, HIDDEN, generator=g, device=device)
            residual = residual.bfloat16()
            want = op(_mma(weight, scale, codes, x_scale), residual, gamma, quant=True)
            out = _mma(weight, scale, codes, x_scale, op.mailbox())
            op.published(out)
            got = op(out, residual, gamma, quant=True)
            for a, b in zip(want, got):
                assert (
                    torch.equal(a, b)
                    if a.dtype != torch.float8_e4m3fn
                    else torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                )


@ray.remote(num_gpus=1, max_calls=1)
def _nvfp4(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm import _custom_ops as ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.glm_loop.nvidia.specialized_decode.all_reduce_norm import (
        create_all_reduce_norm,
    )

    with monkeypatch.context() as m, set_current_vllm_config(VllmConfig()):
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        op = create_all_reduce_norm(
            hidden_size=HIDDEN,
            max_num_tokens=64,
            top_k=TOP_K,
            eps=EPS,
            device=device,
            nvfp4=True,
        )
        assert op is not None
        g = torch.Generator(device=device).manual_seed(rank)
        weight = (1 + 0.2 * torch.randn(HIDDEN, generator=g, device=device)).bfloat16()
        for tokens in (1, 9, 64):
            # Large blocks reach the E4M3 scale's saturation at the larger
            # global scale; an all-zero block takes the zero scale.
            local = torch.randn(tokens, HIDDEN, generator=g, device=device)
            local[:, :64] *= 50
            local[0, 64:96] = 0
            residual = torch.zeros(tokens, HIDDEN, device=device).bfloat16()
            for global_scale in (1.0, 896.0):
                gs = torch.tensor([global_scale], device=device)
                normed, _, codes, scales = op(
                    local.bfloat16(), residual, weight, nvfp4=gs
                )
                want_codes, want_scales = ops.scaled_fp4_quant(
                    normed, gs, is_sf_swizzled_layout=False
                )
                want_scales = want_scales[:tokens].contiguous().view(torch.uint8)
                assert torch.equal(codes, want_codes[:tokens].view(torch.uint8))
                assert torch.equal(scales, want_scales.reshape(tokens, -1))


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_loop_all_reduce_norm_takes_gemv_published_rows(monkeypatch):
    """An MMA GEMV that multicasts its rows itself makes the boundary's
    output of its stored rows published by the publish kernel."""
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _gemv_publish)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_loop_all_reduce_norm_enters_loop_regions(monkeypatch):
    """A loop-region entry fused into the boundary (cycle commit, the next
    cycle's damping gate) makes the stock `_enter_region` stream and beta."""
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _region)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_loop_all_reduce_norm_gathers_column_slices(monkeypatch):
    """A rank's column slice of rows published as an all-gather: the residual
    is the gathered rows and the norm and codes are those of the rows."""
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _column_gather)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_loop_all_reduce_norm_matches_stock(monkeypatch):
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _boundary)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)
def test_loop_all_reduce_norm_nvfp4_matches_scaled_fp4_quant(monkeypatch):
    """The boundary's NVFP4 quantization of its normalized rows (the NVFP4
    routed experts' input) is `scaled_fp4_quant`'s, bit for bit."""
    if torch.accelerator.device_count() < 4:
        pytest.skip("Requires four GPUs with NVLink multicast")
    multi_process_parallel(monkeypatch, 4, 1, _nvfp4)
