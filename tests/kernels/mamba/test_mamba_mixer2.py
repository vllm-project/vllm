# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import patch

import pytest
import torch

from tests.utils import ensure_current_vllm_config, multi_gpu_test
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.mamba import mamba_mixer2 as mamba_mixer2_mod
from vllm.model_executor.layers.mamba.mamba_mixer2 import Mixer2RMSNormGated
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated
from vllm.utils.system_utils import update_environment_variables
from vllm.utils.torch_utils import set_random_seed

_GROUP_MAGNITUDE_SCALES = (0.01, 0.1, 1.0, 10.0, 0.05, 5.0, 20.0, 0.2)


def _build_mixer(
    full_hidden_size: int,
    full_n_groups: int,
    tp_size: int = 1,
    tp_rank: int = 0,
    use_rms_norm: bool = True,
    eps: float = 1e-6,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Mixer2RMSNormGated:
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.NONE)
    )
    with (
        set_current_vllm_config(vllm_config),
        patch.object(
            mamba_mixer2_mod,
            "get_tensor_model_parallel_world_size",
            return_value=tp_size,
        ),
        patch.object(
            mamba_mixer2_mod,
            "get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
    ):
        mixer = Mixer2RMSNormGated(
            full_hidden_size=full_hidden_size,
            full_n_groups=full_n_groups,
            use_rms_norm=use_rms_norm,
            eps=eps,
        )
    if device is not None or dtype is not None:
        mixer = mixer.to(device=device, dtype=dtype)
    return mixer


def _make_grouped_inputs(
    prefix_shape: tuple[int, ...],
    full_hidden_size: int,
    n_groups: int,
    dtype: torch.dtype,
    device: torch.device | str,
    seed: int = 0,
    non_contiguous_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate non-trivial inputs with distinct per-group magnitudes.

    Varying per-group magnitudes ensures a broken implementation that reduces
    over the full hidden dimension instead of each group fails loudly.
    """
    set_random_seed(seed)
    group_size = full_hidden_size // n_groups
    x = torch.randn(*prefix_shape, full_hidden_size, dtype=dtype, device=device)
    x_grouped = x.view(*prefix_shape, n_groups, group_size)
    for g in range(n_groups):
        scale = _GROUP_MAGNITUDE_SCALES[g % len(_GROUP_MAGNITUDE_SCALES)]
        x_grouped[..., g, :].mul_(scale)
    x = x_grouped.view(*prefix_shape, full_hidden_size)

    if non_contiguous_gate:
        # Mirror MambaMixer2.forward: gate is a slice of projected_states.
        proj = (
            torch.randn(
                *prefix_shape, full_hidden_size + 256, dtype=dtype, device=device
            )
            * 1.5
        )
        gate = proj[..., :full_hidden_size]
    else:
        gate = (
            torch.randn(*prefix_shape, full_hidden_size, dtype=dtype, device=device)
            * 1.5
        )

    # Non-all-ones weights with both positive and negative entries.
    weight = torch.randn(full_hidden_size, dtype=dtype, device=device) * 0.5 + 1.0
    return x, gate, weight


@pytest.mark.parametrize(
    "full_hidden_size,n_groups,tp_size,tp_rank,use_rms_norm,expected_route",
    [
        # n_groups=8, TP=1: fused Triton with 8 independent groups.
        (4096, 8, 1, 0, True, "triton"),
        # n_groups=8, TP=2/4/8: each rank owns complete groups, no collective.
        (4096, 8, 2, 1, True, "triton"),
        (4096, 8, 4, 2, True, "triton"),
        (4096, 8, 8, 7, True, "triton"),
        # n_groups=6, TP=4 (hidden_size divisible by both 6 and 4):
        # group boundaries split across ranks -> must keep native all_gather path.
        (3072, 6, 4, 1, True, "native_all_gather"),
        # n_groups=1, TP=1: existing fused Triton path.
        (4096, 1, 1, 0, True, "triton"),
        # n_groups=1, TP>1: existing cross-rank all_reduce path.
        (4096, 1, 4, 0, True, "native_all_reduce"),
        # Oversized group (> 64KB in fp32: group_size=20480 -> 80KB):
        # must fall back to forward_native instead of raising in Triton kernel.
        (40960, 2, 1, 0, True, "native_oversized"),
        # use_rms_norm=False: gate-only path, never calls rms_norm_gated.
        (4096, 8, 1, 0, False, "gate_only"),
        (4096, 1, 1, 0, False, "gate_only"),
    ],
)
def test_mixer2_gated_norm_dispatch_branches(
    full_hidden_size: int,
    n_groups: int,
    tp_size: int,
    tp_rank: int,
    use_rms_norm: bool,
    expected_route: str,
):
    """Verify forward_cuda dispatch across all TP / n_groups / use_rms_norm cases.

    Note: single-process branch tests verify dispatch decisions and collective
    avoidance; real multi-GPU collective correctness is covered separately by
    `test_mixer2_gated_norm_multi_gpu`.
    """
    dtype = torch.float32
    mixer = _build_mixer(
        full_hidden_size=full_hidden_size,
        full_n_groups=n_groups,
        tp_size=tp_size,
        tp_rank=tp_rank,
        use_rms_norm=use_rms_norm,
        dtype=dtype,
        device="cpu",
    )
    local_hidden = full_hidden_size // tp_size
    expected_group_size = full_hidden_size // n_groups
    x = torch.randn(4, local_hidden, dtype=dtype)
    gate = torch.randn(4, local_hidden, dtype=dtype)

    if tp_size == n_groups and n_groups == 8:
        assert mixer.per_rank_hidden_size == mixer.group_size == expected_group_size

    sentinel = torch.full_like(x, 42.0)

    def _fake_all_gather(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat([tensor] * tp_size, dim=dim)

    def _fake_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        return tensor * tp_size

    with (
        patch.object(
            mamba_mixer2_mod, "rms_norm_gated", return_value=sentinel
        ) as mock_triton,
        patch.object(mixer, "forward_native", wraps=mixer.forward_native) as spy_native,
        patch.object(
            mamba_mixer2_mod,
            "tensor_model_parallel_all_gather",
            side_effect=_fake_all_gather,
        ) as mock_all_gather,
        patch.object(
            mamba_mixer2_mod,
            "tensor_model_parallel_all_reduce",
            side_effect=_fake_all_reduce,
        ) as mock_all_reduce,
    ):
        out = mixer.forward_cuda(x, gate)

        if expected_route == "triton":
            assert out is sentinel
            mock_triton.assert_called_once()
            _, kwargs = mock_triton.call_args
            assert kwargs["group_size"] == expected_group_size
            assert kwargs["norm_before_gate"] is False
            assert kwargs["eps"] == mixer.variance_epsilon
            assert kwargs["bias"] is None
            spy_native.assert_not_called()
            mock_all_gather.assert_not_called()
            mock_all_reduce.assert_not_called()
        elif expected_route == "native_all_gather":
            mock_triton.assert_not_called()
            spy_native.assert_called_once()
            mock_all_gather.assert_called_once()
            mock_all_reduce.assert_not_called()
            assert out.shape == x.shape
            assert out.dtype == dtype
        elif expected_route == "native_all_reduce":
            mock_triton.assert_not_called()
            spy_native.assert_called_once()
            mock_all_reduce.assert_called_once()
            mock_all_gather.assert_not_called()
            assert out.shape == x.shape
            assert out.dtype == dtype
        elif expected_route == "native_oversized":
            mock_triton.assert_not_called()
            spy_native.assert_called_once()
            mock_all_gather.assert_not_called()
            mock_all_reduce.assert_not_called()
            assert out.shape == x.shape
            assert out.dtype == dtype
        elif expected_route == "gate_only":
            mock_triton.assert_not_called()
            spy_native.assert_not_called()
            mock_all_gather.assert_not_called()
            mock_all_reduce.assert_not_called()
            expected = mixer.forward_native(x, gate)
            torch.testing.assert_close(out, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel test"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "full_hidden_size,n_groups,tp_size",
    [
        (4096, 8, 1),
        (8192, 8, 1),
        (3072, 8, 1),  # non-power-of-2 group_size=384
        (8192, 8, 2),
        (8192, 8, 4),
        (8192, 8, 8),  # 1 full group per rank
        (4096, 1, 1),
    ],
)
@pytest.mark.parametrize("prefix_shape", [(1,), (4,), (16,), (2, 7)])
@pytest.mark.parametrize("non_contiguous_gate", [False, True])
def test_mixer2_gated_norm_cuda_correctness_and_routing(
    dtype: torch.dtype,
    full_hidden_size: int,
    n_groups: int,
    tp_size: int,
    prefix_shape: tuple[int, ...],
    non_contiguous_gate: bool,
):
    """End-to-end single-GPU correctness + real-entry routing test."""
    device = torch.device("cuda")
    full_x, full_gate, full_weight = _make_grouped_inputs(
        prefix_shape=prefix_shape,
        full_hidden_size=full_hidden_size,
        n_groups=n_groups,
        dtype=dtype,
        device=device,
        seed=42,
        non_contiguous_gate=non_contiguous_gate,
    )

    tp_rank = tp_size - 1
    local_hidden = full_hidden_size // tp_size
    start = tp_rank * local_hidden
    end = start + local_hidden
    x_local = full_x[..., start:end]
    gate_local = full_gate[..., start:end]
    weight_local = full_weight[start:end]

    mixer = _build_mixer(
        full_hidden_size=full_hidden_size,
        full_n_groups=n_groups,
        tp_size=tp_size,
        tp_rank=tp_rank,
        use_rms_norm=True,
        dtype=dtype,
        device=device,
    )
    mixer.weight.data.copy_(weight_local)

    with (
        patch.object(
            mamba_mixer2_mod, "rms_norm_gated", wraps=rms_norm_gated
        ) as spy_triton,
        patch.object(mixer, "forward_native", wraps=mixer.forward_native) as spy_native,
    ):
        # Invoke the real Mixer2RMSNormGated entry point (CustomOp.__call__).
        out = mixer(x_local, gate_local)

    spy_triton.assert_called_once()
    _, kwargs = spy_triton.call_args
    assert kwargs["group_size"] == full_hidden_size // n_groups
    assert kwargs["cast_before_weight"] == (n_groups > 1)
    assert kwargs["norm_before_gate"] is False
    spy_native.assert_not_called()

    assert out.shape == x_local.shape
    assert out.dtype == dtype

    ref_local = mixer.forward_native(x_local, gate_local)
    atol, rtol = (2e-2, 1.6e-2) if dtype == torch.bfloat16 else (5e-3, 2e-3)
    torch.testing.assert_close(out, ref_local, atol=atol, rtol=rtol)

    # For TP>1 with complete local groups, also check against TP=1 full native slice.
    if tp_size > 1:
        mixer_tp1 = _build_mixer(
            full_hidden_size=full_hidden_size,
            full_n_groups=n_groups,
            tp_size=1,
            tp_rank=0,
            use_rms_norm=True,
            dtype=dtype,
            device=device,
        )
        mixer_tp1.weight.data.copy_(full_weight)
        ref_full = mixer_tp1.forward_native(full_x, full_gate)[..., start:end]
        torch.testing.assert_close(out, ref_full, atol=atol, rtol=rtol)

    # Sanity check that our varying group magnitudes would catch an accidental
    # full-row (ungrouped) RMSNorm whenever a rank holds >1 groups.
    local_groups = n_groups // tp_size
    if local_groups > 1:
        ungrouped = rms_norm_gated(
            x_local,
            mixer.weight.data,
            bias=None,
            z=gate_local,
            eps=mixer.variance_epsilon,
            group_size=None,
            norm_before_gate=False,
        )
        max_diff = (out.float() - ungrouped.float()).abs().max().item()
        assert max_diff > 0.5, (
            f"Expected distinct group magnitudes to separate grouped vs "
            f"ungrouped RMSNorm, got max_diff={max_diff}"
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel test"
)
@pytest.mark.parametrize(
    "dtype,value,scale",
    [(torch.bfloat16, 2**-7, 1.75), (torch.float16, 2**-5, 1.5)],
)
def test_grouped_rms_norm_gated_cast_before_weight(dtype, value, scale):
    eps = 1e-6
    group_size = 1024
    x = torch.full((1, 2 * group_size), value, dtype=dtype, device="cuda")
    x[:, group_size:].neg_()
    gate = torch.ones_like(x)
    weight = torch.full_like(x[0], scale)

    gated = (x * torch.nn.functional.silu(gate.float())).view(1, 2, group_size)
    normalized = (
        gated * (gated.square().mean(-1, keepdim=True) + eps).rsqrt()
    ).view_as(x)
    expected = normalized.to(dtype) * weight
    # These inputs distinguish rounding before and after the weight multiply.
    assert not torch.equal(expected, (normalized * weight.float()).to(dtype))

    actual = rms_norm_gated(
        x,
        weight,
        bias=None,
        z=gate,
        eps=eps,
        group_size=group_size,
        norm_before_gate=False,
        cast_before_weight=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel test"
)
@pytest.mark.parametrize("cast_before_weight", [False, True])
def test_grouped_rms_norm_gated_matches_eager_under_torch_compile(cast_before_weight):
    # Small activations make the mean square comparable to eps.
    torch.manual_seed(0)
    x = (0.005 * torch.randn(578, 8192, device="cuda")).to(torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(8192, device="cuda")).to(torch.bfloat16)
    gate = torch.randn_like(x)

    def norm(x, weight, gate):
        return rms_norm_gated(
            x,
            weight,
            bias=None,
            z=gate,
            eps=1e-5,
            group_size=1024,
            norm_before_gate=False,
            cast_before_weight=cast_before_weight,
        )

    eager = norm(x, weight, gate)
    compiled = torch.compile(norm, backend="inductor", fullgraph=True)(x, weight, gate)
    torch.testing.assert_close(compiled, eager, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel test"
)
def test_grouped_rms_norm_gated_matches_for_padded_single_row():
    torch.manual_seed(624)
    x = torch.randn(17, 3072, device="cuda", dtype=torch.float32)
    gate = torch.randn_like(x)
    weight = torch.randn(3072, device="cuda", dtype=x.dtype)
    x = torch.nn.functional.pad(x, (1, 8))[:, 1:-8]
    gate = torch.nn.functional.pad(gate, (3, 10))[:, 3:-10]
    weight = torch.nn.functional.pad(weight, (5, 12))[5:-12]

    def norm(x, weight, gate):
        return rms_norm_gated(
            x, weight, bias=None, z=gate, group_size=384, norm_before_gate=False
        )

    row = slice(2, 3)
    eager = norm(x[row], weight, gate[row])
    compiled = torch.compile(norm, backend="inductor", fullgraph=True)(
        x[row], weight, gate[row]
    )
    torch.testing.assert_close(compiled, eager, rtol=0, atol=0)
    torch.testing.assert_close(eager, norm(x, weight, gate)[row], rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Mixer2 kernel test"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixer2_gated_norm_preserves_mixed_dtype_output(dtype, tmp_path):
    with ensure_current_vllm_config():
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=(tmp_path / "rendezvous").as_uri(),
            local_rank=0,
            backend="gloo",
        )
        try:
            initialize_model_parallel(backend="gloo")
            mixer = Mixer2RMSNormGated(2048, 2).to(device="cuda", dtype=torch.float32)
            x = torch.zeros((1, 2048), device="cuda", dtype=dtype)
            x[0, 0] = 1
            gate = torch.ones_like(x)
            with torch.no_grad():
                # The normalized value times this weight can exceed FP16 range.
                mixer.weight[0] = 4096
                expected = mixer.forward_native(x, gate)
                out = mixer.forward_cuda(x, gate)
            assert expected.dtype == torch.float32
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for gate-only CUDA test"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n_groups", [1, 8])
def test_mixer2_gated_norm_use_rms_norm_false_cuda(dtype: torch.dtype, n_groups: int):
    device = torch.device("cuda")
    x, gate, _ = _make_grouped_inputs(
        prefix_shape=(8,),
        full_hidden_size=4096,
        n_groups=n_groups,
        dtype=dtype,
        device=device,
        seed=7,
    )
    mixer = _build_mixer(
        full_hidden_size=4096,
        full_n_groups=n_groups,
        tp_size=1,
        tp_rank=0,
        use_rms_norm=False,
        dtype=dtype,
        device=device,
    )
    with patch.object(
        mamba_mixer2_mod, "rms_norm_gated", wraps=rms_norm_gated
    ) as spy_triton:
        out = mixer(x, gate)
    spy_triton.assert_not_called()
    assert out.shape == x.shape
    assert out.dtype == dtype
    ref = mixer.forward_native(x, gate)
    atol, rtol = (2e-2, 1.6e-2) if dtype == torch.bfloat16 else (5e-3, 2e-3)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for CUDA Graph test"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@pytest.mark.parametrize(
    "full_hidden_size,n_groups,tp_size",
    [
        (8192, 8, 1),
        (8192, 8, 4),
        (8192, 8, 8),
    ],
)
def test_mixer2_gated_norm_cudagraph_capture_replay(
    dtype: torch.dtype,
    num_tokens: int,
    full_hidden_size: int,
    n_groups: int,
    tp_size: int,
):
    """Verify CUDA Graph capture & replay through Mixer2RMSNormGated."""
    device = torch.device("cuda")
    local_hidden = full_hidden_size // tp_size
    mixer = _build_mixer(
        full_hidden_size=full_hidden_size,
        full_n_groups=n_groups,
        tp_size=tp_size,
        tp_rank=0,
        use_rms_norm=True,
        dtype=dtype,
        device=device,
    )
    x0, g0, w = _make_grouped_inputs(
        prefix_shape=(num_tokens,),
        full_hidden_size=full_hidden_size,
        n_groups=n_groups,
        dtype=dtype,
        device=device,
        seed=100,
    )
    mixer.weight.data.copy_(w[:local_hidden])
    static_x = x0[..., :local_hidden].clone()
    static_g = g0[..., :local_hidden].clone()

    # Warmup outside capture (triggers Triton JIT compilation).
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _ = mixer(static_x, static_g)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    # Capture graph.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = mixer(static_x, static_g)

    atol, rtol = (2e-2, 1.6e-2) if dtype == torch.bfloat16 else (5e-3, 2e-3)

    # Replay with two distinct input batches to verify live execution.
    outputs = []
    for seed in (201, 202):
        nx, ng, _ = _make_grouped_inputs(
            prefix_shape=(num_tokens,),
            full_hidden_size=full_hidden_size,
            n_groups=n_groups,
            dtype=dtype,
            device=device,
            seed=seed,
        )
        static_x.copy_(nx[..., :local_hidden])
        static_g.copy_(ng[..., :local_hidden])
        graph.replay()
        torch.cuda.synchronize()

        ref = mixer.forward_native(static_x, static_g)
        assert static_out.shape == static_x.shape
        assert static_out.dtype == dtype
        torch.testing.assert_close(static_out, ref, atol=atol, rtol=rtol)
        outputs.append(static_out.clone())

    assert not torch.allclose(outputs[0], outputs[1])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for oversized fallback"
)
@pytest.mark.parametrize(
    "dtype,full_hidden_size,n_groups",
    [
        # BF16/FP16: 36864 * 2B = 72KB > 64KB per group -> fallback to native.
        (torch.bfloat16, 73728, 2),
        (torch.float16, 73728, 2),
    ],
)
def test_mixer2_gated_norm_oversized_group_fallback_cuda(
    dtype: torch.dtype, full_hidden_size: int, n_groups: int
):
    device = torch.device("cuda")
    x, gate, weight = _make_grouped_inputs(
        prefix_shape=(2,),
        full_hidden_size=full_hidden_size,
        n_groups=n_groups,
        dtype=dtype,
        device=device,
        seed=11,
    )
    mixer = _build_mixer(
        full_hidden_size=full_hidden_size,
        full_n_groups=n_groups,
        tp_size=1,
        tp_rank=0,
        use_rms_norm=True,
        dtype=dtype,
        device=device,
    )
    mixer.weight.data.copy_(weight)

    with (
        patch.object(
            mamba_mixer2_mod, "rms_norm_gated", wraps=rms_norm_gated
        ) as spy_triton,
        patch.object(mixer, "forward_native", wraps=mixer.forward_native) as spy_native,
    ):
        out = mixer(x, gate)

    spy_triton.assert_not_called()
    spy_native.assert_called_once()
    ref = mixer.forward_native(x, gate)
    torch.testing.assert_close(out, ref)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize(
    "hidden_size_n_groups",
    [
        (64, 1),
        (64, 2),
        (64, 4),  # hidden_size be divisible by num_gpus
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16])
def test_mixer2_gated_norm_multi_gpu(
    batch_size: int,
    seq_len: int,
    hidden_size_n_groups: tuple[int, int],
    dtype: torch.dtype,
    device: str = "cuda",
):
    hidden_size, n_groups = hidden_size_n_groups
    num_processes = 2

    def run_torch_spawn(fn, nprocs):
        # need to use torch.mp.spawn otherwise will have problems with
        # torch.distributed and cuda
        torch.multiprocessing.spawn(
            fn,
            args=(
                num_processes,
                batch_size,
                seq_len,
                hidden_size,
                n_groups,
                dtype,
                device,
            ),
            nprocs=nprocs,
        )

    run_torch_spawn(mixer2_gated_norm_tensor_parallel, 2)


def mixer2_gated_norm_tensor_parallel(
    local_rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    n_groups: int,
    dtype: torch.dtype,
    device: str,
):
    set_random_seed(0)

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "12345",
        }
    )

    # initialize distributed
    init_distributed_environment()
    with ensure_current_vllm_config():
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    # create random weights an inputs
    weight = torch.rand((hidden_size,), dtype=dtype, device=device)
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    gate_states = torch.randn(batch_size, seq_len, hidden_size)

    # create gated-norm with TP
    with ensure_current_vllm_config():
        mixer = Mixer2RMSNormGated(
            full_hidden_size=hidden_size,
            full_n_groups=n_groups,
        )
    mixer.weight.weight_loader(mixer.weight, weight)  # load

    # create gated-norm without TP to compute reference
    # - utilize mock patching to disable TP when
    with (
        ensure_current_vllm_config(),
        unittest.mock.patch(
            "vllm.model_executor.layers.mamba.mamba_mixer2."
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        unittest.mock.patch(
            "vllm.model_executor.layers.mamba.mamba_mixer2."
            "get_tensor_model_parallel_rank",
            return_value=0,
        ),
    ):
        mixer_single_gpu = Mixer2RMSNormGated(
            full_hidden_size=hidden_size,
            full_n_groups=n_groups,
        )
    # assign weight to single-gpu mixer
    mixer_single_gpu.weight.data = weight

    # generate and compare
    N = hidden_size // world_size
    output = mixer(
        hidden_states[..., local_rank * N : (local_rank + 1) * N],
        gate_states[..., local_rank * N : (local_rank + 1) * N],
    )
    ref_output = mixer_single_gpu(hidden_states, gate_states)
    torch.testing.assert_close(
        output,
        ref_output[..., local_rank * N : (local_rank + 1) * N],
        atol=5e-3,
        rtol=1e-3,
    )
