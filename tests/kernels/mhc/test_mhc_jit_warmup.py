# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate JIT dispatch against pre-contract behavior."""

from typing import Any

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("NVIDIA dispatch tests require CUDA", allow_module_level=True)

from vllm.model_executor.kernels.mhc.tilelang_kernels import (
    HcHeadFusedTileLangKernel,
    HcPrenormGemmTileLangKernel,
    MhcFusedTileLangKernel,
    MhcPostTileLangKernel,
    MhcPreBigFuseTileLangKernel,
    mhc_fused_post_pre_split_config,
    require_fused_post_pre_config,
)
from vllm.model_executor.warmup import jit_warmup_tilelang_helper


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            dict(
                num_tokens=64,
                hc_hidden_size=4096,
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
            ),
            (2048, 2, 128, 1024, 4, 1, False, 1),
        ),
        (
            dict(
                num_tokens=1024,
                hc_hidden_size=4096,
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
            ),
            (2048, 2, 128, 512, 12, 1, True, 2),
        ),
        (
            dict(
                num_tokens=64,
                hc_hidden_size=4096,
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=256,
                tile_n=8,
                n_splits=4,
            ),
            (2048, 2, 128, 256, 8, 4, False, 1),
        ),
    ],
)
def test_hc_prenorm_gemm_dispatch_matches_legacy_runtime_config(
    kwargs: dict[str, Any],
    expected: tuple[int, int, int, int, int, int, bool, int],
) -> None:
    kernel = HcPrenormGemmTileLangKernel()

    assert kernel.dispatch(**kwargs) == kernel.CompileKey(*expected)


@pytest.mark.parametrize(
    ("is_broadcast", "use_norm_weight", "expected_use_norm", "expected_eps"),
    [
        (False, False, False, 0.0),
        (False, True, True, 1.0e-5),
        (True, False, True, 2.0e-5),
    ],
)
def test_mhc_pre_big_fuse_dispatch_matches_legacy_runtime_config(
    is_broadcast: bool,
    use_norm_weight: bool,
    expected_use_norm: bool,
    expected_eps: float,
) -> None:
    kernel = MhcPreBigFuseTileLangKernel()

    assert kernel.dispatch(
        hidden_size=4096,
        hc_mult=4,
        n_splits=2,
        is_broadcast=is_broadcast,
        use_norm_weight=use_norm_weight,
        rms_eps=1.0e-6,
        hc_pre_eps=2.0e-6,
        hc_sinkhorn_eps=3.0e-6,
        hc_post_mult_value=0.5,
        sinkhorn_repeat=3,
        norm_eps=1.0e-5,
        broadcast_norm_eps=2.0e-5,
    ) == kernel.CompileKey(
        hidden_size=4096,
        hc_mult=4,
        n_splits=2,
        use_norm_weight=expected_use_norm,
        is_broadcast=is_broadcast,
        rms_eps=1.0e-6,
        hc_pre_eps=2.0e-6,
        hc_sinkhorn_eps=3.0e-6,
        hc_post_mult_value=0.5,
        sinkhorn_repeat=3,
        norm_eps=expected_eps,
    )


SM100_PLUS = current_platform.is_cuda() and current_platform.has_device_capability(100)


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "expected", "expected_sm100_plus"),
    [
        (1, 4096, (2, 8), (2, 16)),
        (4, 4096, (2, 8), (2, 16)),
        (5, 4096, (2, 8), (2, 8)),
        (4, 8192, (2, 8), (2, 8)),
        (8, 5120, (2, 8), (2, 8)),
        (16, 5120, (6, 8), (6, 8)),
        (32, 7168, (6, 8), (6, 8)),
    ],
)
def test_mhc_fused_dispatch_matches_the_launch_config(
    num_tokens: int,
    hidden_size: int,
    expected: tuple[int, int],
    expected_sm100_plus: tuple[int, int],
) -> None:
    """The compile key must be the config the launch will actually use.

    Both read mhc_fused_post_pre_split_config, so this pins the tuned bands
    and guards against the two drifting apart again.
    """
    kernel = MhcFusedTileLangKernel()
    tile_n, n_splits, n_thr = require_fused_post_pre_config(
        num_tokens, hidden_size, hc_mult=4
    )

    assert (tile_n, n_splits) == (expected_sm100_plus if SM100_PLUS else expected)
    assert kernel.dispatch(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        hc_mult=4,
    ) == kernel.CompileKey(
        hidden_size=hidden_size,
        hc_mult=4,
        n_splits=n_splits,
        tile_n=tile_n,
        n_thr=n_thr,
    )


def test_mhc_fused_declines_shapes_it_cannot_tile() -> None:
    """Above the token cutoff, and for a hidden size the block cannot split."""
    assert mhc_fused_post_pre_split_config(33, 5120, 4) is None
    assert mhc_fused_post_pre_split_config(1, 5137, 4) is None
    with pytest.raises(ValueError, match="does not cover num_tokens"):
        require_fused_post_pre_config(33, 5120, 4)


@pytest.mark.parametrize(
    ("kernel", "compile_key"),
    [
        (
            HcPrenormGemmTileLangKernel(),
            HcPrenormGemmTileLangKernel.CompileKey(
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=1024,
                tile_n=4,
                n_splits=1,
                use_block_m=False,
                block_m=1,
            ),
        ),
        (
            HcPrenormGemmTileLangKernel(),
            HcPrenormGemmTileLangKernel.CompileKey(
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=512,
                tile_n=12,
                n_splits=1,
                use_block_m=False,
                block_m=1,
            ),
        ),
        (
            HcPrenormGemmTileLangKernel(),
            HcPrenormGemmTileLangKernel.CompileKey(
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=512,
                tile_n=12,
                n_splits=1,
                use_block_m=True,
                block_m=2,
            ),
        ),
        (
            MhcPreBigFuseTileLangKernel(),
            MhcPreBigFuseTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=2,
                use_norm_weight=True,
                is_broadcast=False,
                rms_eps=1.0e-6,
                hc_pre_eps=2.0e-6,
                hc_sinkhorn_eps=3.0e-6,
                hc_post_mult_value=0.5,
                sinkhorn_repeat=3,
                norm_eps=1.0e-5,
            ),
        ),
        (
            MhcPreBigFuseTileLangKernel(),
            MhcPreBigFuseTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=1,
                use_norm_weight=False,
                is_broadcast=False,
                rms_eps=1.0e-6,
                hc_pre_eps=2.0e-6,
                hc_sinkhorn_eps=3.0e-6,
                hc_post_mult_value=0.5,
                sinkhorn_repeat=3,
                norm_eps=0.0,
            ),
        ),
        (
            MhcPreBigFuseTileLangKernel(),
            MhcPreBigFuseTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=2,
                use_norm_weight=True,
                is_broadcast=True,
                rms_eps=1.0e-6,
                hc_pre_eps=2.0e-6,
                hc_sinkhorn_eps=3.0e-6,
                hc_post_mult_value=0.5,
                sinkhorn_repeat=3,
                norm_eps=1.0e-5,
            ),
        ),
        (
            MhcPostTileLangKernel(),
            MhcPostTileLangKernel.CompileKey(hidden_size=4096, hc_mult=4),
        ),
        (
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=8,
                tile_n=6,
                n_thr=128,
            ),
        ),
        (
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=8,
                tile_n=2,
                n_thr=128,
            ),
        ),
        pytest.param(
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=16,
                tile_n=2,
                n_thr=256,
            ),
            marks=pytest.mark.skipif(not SM100_PLUS, reason="SM100+ band"),
        ),
        (
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=8192,
                hc_mult=4,
                n_splits=8,
                tile_n=2,
                n_thr=128,
            ),
        ),
        (
            HcHeadFusedTileLangKernel(),
            HcHeadFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                rms_eps=1.0e-6,
                hc_eps=2.0e-6,
            ),
        ),
    ],
)
def test_tilelang_warmup_inputs_reproduce_compile_key(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Any,
    compile_key: Any,
) -> None:
    compiled: list[Any] = []
    single_kernel = isinstance(
        kernel,
        (MhcPostTileLangKernel, MhcFusedTileLangKernel, HcHeadFusedTileLangKernel),
    )
    expected_kernel = kernel.kernel() if single_kernel else kernel.kernel(compile_key)
    if single_kernel:
        monkeypatch.setattr(
            kernel,
            "dispatch",
            lambda **kwargs: pytest.fail("single-kernel launch must not dispatch"),
        )
    monkeypatch.setattr(
        jit_warmup_tilelang_helper,
        "compile_tilelang",
        lambda jit_impl, *args, **kwargs: compiled.append(jit_impl),
    )

    kernel.compile(compile_key)

    assert compiled == [expected_kernel]


def test_mhc_boundary_warmup_keys_match_runtime_tokens() -> None:
    pytest.importorskip("cutlass")
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.models.deepseek_v41.nvidia.ops import mhc_boundary

    kernel = mhc_boundary.MhcBoundaryJitKernel()
    full_keys = kernel.get_warmup_keys(hidden=5120, sinkhorn_iters=20, max_tokens=8192)
    runtime_keys = {
        kernel.dispatch(hidden=5120, sinkhorn_iters=20, tokens=t)
        for t in range(1, mhc_boundary.MAX_TOKENS + 1)
    }
    assert set(full_keys) == runtime_keys
    assert [k.tile for k in full_keys] == list(mhc_boundary.TILES)

    capped_keys = kernel.get_warmup_keys(hidden=5120, sinkhorn_iters=20, max_tokens=30)
    assert [k.tile for k in capped_keys] == [1, 2, 3]
    assert kernel.get_warmup_keys(hidden=5120, sinkhorn_iters=20, max_tokens=0) == []

    registry = JitWarmupRegistry(vllm_config=None)
    with registry.activate():
        for _ in range(40):
            kernel.register_warmup(hidden=5120, sinkhorn_iters=20, max_tokens=8192)
    assert len(registry) == 1


def test_mhc_boundary_warmup_reuses_compiled_executors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass")
    import torch

    from vllm.model_executor.warmup import jit_warmup_cutedsl_helper
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.models.deepseek_v41.nvidia.ops import mhc_boundary

    compiled: list[tuple[int, int, int, str]] = []
    launched: list[int] = []

    def fake_compile(entry: Any, *args: Any, options: str = "", **kwargs: Any) -> Any:
        compiled.append((entry.hidden, entry.sinkhorn_iters, entry.tile, options))
        tile = entry.tile

        def executor(*runtime_args: Any) -> None:
            launched.append(tile)

        return executor

    kernel = mhc_boundary.MhcBoundaryJitKernel()
    monkeypatch.setattr(mhc_boundary, "MHC_BOUNDARY_KERNEL", kernel)
    monkeypatch.setattr(jit_warmup_cutedsl_helper, "compile_cutedsl", fake_compile)

    def run_boundary(tokens: int, *, capturing: bool) -> Any:
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda: capturing
        )
        hidden, mult = 5120, mhc_boundary.MULT
        return mhc_boundary.mhc_shifted_post_pre_boundary(
            torch.empty(tokens, hidden, dtype=torch.bfloat16),
            torch.empty(tokens, mult, hidden, dtype=torch.bfloat16),
            torch.empty(tokens, mult, dtype=torch.float32),
            torch.empty(tokens, mult, 1, dtype=torch.float32),
            torch.empty(tokens, mult, mult, dtype=torch.float32),
            torch.empty(mhc_boundary.boundary_weight_shape(hidden), dtype=torch.int32),
            torch.empty(3, dtype=torch.float32),
            torch.empty(mhc_boundary.MIXES, dtype=torch.float32),
            1e-6,
            1e-6,
            2.0,
            1e-6,
            20,
            torch.empty(hidden, dtype=torch.bfloat16),
            1e-6,
        )

    assert run_boundary(1, capturing=True) is None
    assert compiled == []

    registry = JitWarmupRegistry(vllm_config=None)
    with registry.activate():
        kernel.register_warmup(hidden=5120, sinkhorn_iters=20, max_tokens=4096)
    registry.warmup()

    assert compiled == [
        (5120, 20, tile, "--opt-level 2 --enable-tvm-ffi")
        for tile in mhc_boundary.TILES
    ]

    for tile in mhc_boundary.TILES:
        tokens = tile * mhc_boundary.CLUSTERS
        assert run_boundary(tokens, capturing=tile % 2 == 0) is not None
    assert len(compiled) == len(mhc_boundary.TILES)
    assert launched == list(mhc_boundary.TILES)
