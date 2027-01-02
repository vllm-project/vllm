# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib

import pytest
import torch
import torch.nn.functional as F

from vllm import envs
from vllm.models.kimi_k3.common.mtp import fused_mtp_input
from vllm.models.kimi_k3.nvidia.ops import attn_res
from vllm.platforms import current_platform

HIDDEN_SIZE = 7168
MAX_BLOCKS = 8
EPS = 1e-5
attn_res_module = importlib.import_module("vllm.models.kimi_k3.nvidia.ops.attn_res")
xpu_attn_res_module = importlib.import_module("vllm.models.kimi_k3.xpu.ops.attn_res")


def _on_rocm_below_10() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_rocm_version

    return (get_rocm_version() or (0,)) < (10,)


# The Triton bundled with ROCm < 10 (3.7.x) crashes in the AMD
# CanonicalizePointers pass on the kernel's tl.where over pointer tensors. Only
# the num_blocks > 0 loop contains it. ROCm serves AttnRes from
# vllm/models/kimi_k3/amd/ops/attn_res.py instead, so nothing real is lost.
_OLD_ROCM = _on_rocm_below_10()


def _skip_on_old_rocm(num_blocks: int) -> None:
    if _OLD_ROCM and num_blocks > 0:
        pytest.skip("Triton on ROCm < 10 cannot compile this kernel's pointer select")


def _randn_with_row_padding(*shape: int, padding: int = 0) -> torch.Tensor:
    storage = torch.randn(
        *shape[:-1],
        shape[-1] + padding,
        device=current_platform.device_type,
        dtype=torch.bfloat16,
    )
    return storage[..., : shape[-1]]


def _reference(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if delta is not None:
        prefix = prefix + delta
    values = torch.cat((blocks[:, :num_blocks], prefix.unsqueeze(1)), dim=1)
    keys = F.rms_norm(values, (HIDDEN_SIZE,), norm_weight, EPS)
    probs = (keys @ qk_weight).softmax(dim=-1)
    output = torch.matmul(probs.unsqueeze(1), values).squeeze(1)
    if output_norm_weight is not None:
        output = F.rms_norm(output, (HIDDEN_SIZE,), output_norm_weight, EPS)
    return output, prefix


@pytest.mark.parametrize(
    (
        "num_tokens",
        "num_blocks",
        "row_padding",
        "write_block",
        "has_delta",
        "backend",
    ),
    [
        pytest.param(1, 0, 0, True, False, "triton", id="triton-empty"),
        pytest.param(1, 0, 0, True, True, "triton", id="triton-empty-add"),
        pytest.param(17, 5, 7, True, False, "triton", id="triton-write"),
        pytest.param(17, 5, 7, True, True, "triton", id="triton-write-add"),
        pytest.param(3, 8, 0, False, False, "triton", id="triton-full"),
        pytest.param(3, 8, 0, False, True, "triton", id="triton-full-add"),
        pytest.param(1, 4, 0, False, True, "nvidia", id="nvidia-single-token"),
        pytest.param(320, 1, 0, False, True, "nvidia", id="nvidia-1"),
        pytest.param(320, 4, 0, False, True, "nvidia", id="nvidia-4"),
        pytest.param(320, 8, 0, False, True, "nvidia", id="nvidia-8"),
    ],
)
def test_attn_res(
    num_tokens: int,
    num_blocks: int,
    row_padding: int,
    write_block: bool,
    has_delta: bool,
    backend: str,
):
    if backend == "nvidia" and not current_platform.is_device_capability_family(100):
        pytest.skip("NVIDIA AttnRes requires the SM100 family")
    _skip_on_old_rocm(num_blocks)

    prefix = _randn_with_row_padding(num_tokens, HIDDEN_SIZE, padding=row_padding)
    delta = (
        _randn_with_row_padding(num_tokens, HIDDEN_SIZE, padding=row_padding)
        if has_delta
        else None
    )
    blocks = _randn_with_row_padding(
        num_tokens, MAX_BLOCKS, HIDDEN_SIZE, padding=row_padding
    )
    norm_weight = 1 + 0.1 * torch.randn(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    qk_weight = (
        torch.randn(
            HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
        )
        / HIDDEN_SIZE**0.5
    )
    output_norm_weight = 1 + 0.1 * torch.randn(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    original_blocks = blocks.clone()
    expected, expected_prefix = _reference(
        prefix.clone(),
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
    )
    block_write_idx = num_blocks if write_block else -1

    actual = attn_res(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
        EPS,
        EPS,
    )

    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)
    torch.testing.assert_close(prefix, expected_prefix, atol=0, rtol=0)
    if write_block:
        original_blocks[:, block_write_idx].copy_(expected_prefix)
    torch.testing.assert_close(blocks, original_blocks, atol=0, rtol=0)
    assert actual.is_contiguous()


@pytest.mark.parametrize("num_blocks", range(MAX_BLOCKS + 1))
def test_attn_res_block_counts(num_blocks: int):
    _skip_on_old_rocm(num_blocks)
    prefix = torch.randn(
        1, HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    blocks = torch.randn(
        1,
        MAX_BLOCKS,
        HIDDEN_SIZE,
        device=current_platform.device_type,
        dtype=torch.bfloat16,
    )
    norm_weight = torch.ones(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    qk_weight = (
        torch.randn(
            HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
        )
        / HIDDEN_SIZE**0.5
    )
    output_norm_weight = torch.ones_like(norm_weight)
    expected, _ = _reference(
        prefix.clone(),
        None,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
    )

    actual = attn_res(
        prefix,
        None,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        -1,
        EPS,
        EPS,
    )

    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)


def test_attn_res_without_output_norm():
    _skip_on_old_rocm(MAX_BLOCKS)
    prefix = torch.randn(
        7, HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    delta = torch.randn_like(prefix)
    blocks = torch.randn(
        7,
        MAX_BLOCKS,
        HIDDEN_SIZE,
        device=current_platform.device_type,
        dtype=torch.bfloat16,
    )
    norm_weight = torch.randn(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    qk_weight = (
        torch.randn(
            HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
        )
        / HIDDEN_SIZE**0.5
    )
    expected, _ = _reference(
        prefix.clone(), delta, blocks, norm_weight, qk_weight, None, MAX_BLOCKS
    )

    actual = attn_res(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        None,
        MAX_BLOCKS,
        -1,
        EPS,
        0.0,
    )

    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)


@pytest.mark.parametrize(
    ("num_blocks", "has_delta", "has_output_norm", "write_block"),
    [
        (0, False, True, True),
        (4, True, True, True),
        (4, False, True, False),
        (8, True, False, False),
    ],
)
def test_sm100_variants_do_not_fall_back_to_triton(
    monkeypatch,
    num_blocks: int,
    has_delta: bool,
    has_output_norm: bool,
    write_block: bool,
):
    if not current_platform.is_device_capability_family(100) or not hasattr(
        torch.ops._C, "kimi_k3_attn_res"
    ):
        pytest.skip("native AttnRes requires an SM100 build")

    class FailingKernel:
        def __getitem__(self, grid):
            raise AssertionError(f"unexpected Triton launch with grid {grid}")

    monkeypatch.setattr(attn_res_module, "_attn_res_kernel", FailingKernel())
    prefix = torch.randn(
        1, HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    delta = torch.zeros_like(prefix) if has_delta else None
    blocks = torch.randn(
        1,
        MAX_BLOCKS,
        HIDDEN_SIZE,
        device=current_platform.device_type,
        dtype=torch.bfloat16,
    )
    norm_weight = torch.ones(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    qk_weight = torch.randn_like(norm_weight) / HIDDEN_SIZE**0.5
    output_norm_weight = torch.ones_like(norm_weight) if has_output_norm else None

    attn_res(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        num_blocks if write_block else -1,
        EPS,
        EPS,
    )


@pytest.mark.parametrize("backend", ["nvidia", "xpu"])
@pytest.mark.parametrize("num_blocks", [2, 4])
def test_triton_fallback_tiling_is_batch_invariant(
    monkeypatch, backend: str, num_blocks: int
):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    module = attn_res_module if backend == "nvidia" else xpu_attn_res_module
    launches: list[tuple[object, object]] = []

    class RecordingKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((kwargs["BLOCK_L"], kwargs["num_warps"]))

            return launch

    monkeypatch.setattr(module, "_attn_res_kernel", RecordingKernel())
    # CPU tensors and a non-Kimi hidden size: no native op, no kernel launch.
    hidden_size = 128
    weight = torch.ones(hidden_size, dtype=torch.bfloat16)
    for num_tokens in (1, 255, 256, 1000):
        prefix = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16)
        blocks = torch.zeros(num_tokens, num_blocks, hidden_size).bfloat16()
        module.attn_res(
            prefix, None, blocks, weight, weight, None, num_blocks, -1, EPS, 0.0
        )

    assert len(launches) == 4
    assert len(set(launches)) == 1, launches


def _padded_rows(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    # Padded rows keep SM100 on the Triton fallback.
    out = _randn_with_row_padding(len(rows), *x.shape[1:], padding=8)
    return out.copy_(x[rows])


@pytest.mark.parametrize("backend", ["nvidia", "xpu"])
@pytest.mark.parametrize("batch_size", [8, 300])
@pytest.mark.parametrize("num_blocks", [2, 4])
def test_triton_fallback_rows_batch_invariant(
    monkeypatch, backend: str, batch_size: int, num_blocks: int
):
    if backend == "nvidia" and not current_platform.is_cuda_alike():
        pytest.skip("NVIDIA Triton fallback requires CUDA or ROCm")
    if backend == "xpu" and not current_platform.is_xpu():
        pytest.skip("XPU AttnRes requires XPU")
    _skip_on_old_rocm(num_blocks)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    module = attn_res_module if backend == "nvidia" else xpu_attn_res_module
    torch.manual_seed(0)
    num_tokens = batch_size + 5
    prefix = _randn_with_row_padding(num_tokens, HIDDEN_SIZE)
    delta = 0.3 * _randn_with_row_padding(num_tokens, HIDDEN_SIZE)
    blocks = _randn_with_row_padding(num_tokens, MAX_BLOCKS, HIDDEN_SIZE)
    norm_weight = 1 + 0.1 * _randn_with_row_padding(HIDDEN_SIZE)
    qk_weight = _randn_with_row_padding(HIDDEN_SIZE) / HIDDEN_SIZE**0.5
    output_norm_weight = 1 + 0.1 * _randn_with_row_padding(HIDDEN_SIZE)

    def run(rows: torch.Tensor) -> torch.Tensor:
        output = module.attn_res(
            _padded_rows(prefix, rows),
            _padded_rows(delta, rows),
            blocks[rows],
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks,
            -1,
            EPS,
            EPS,
        )
        assert isinstance(output, torch.Tensor)
        return output

    device = current_platform.device_type
    targets = torch.arange(5, device=device)
    others = torch.arange(5, num_tokens, device=device)
    alone = run(targets)
    batched = run(torch.cat((others, targets)))
    torch.testing.assert_close(batched[batch_size:], alone, atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [0, 1, 17])
def test_fused_mtp_input(num_tokens: int):
    positions = torch.arange(num_tokens, device=current_platform.device_type)
    inputs_embeds = _randn_with_row_padding(num_tokens, HIDDEN_SIZE, padding=7)
    previous_hidden_states = _randn_with_row_padding(
        num_tokens, HIDDEN_SIZE, padding=11
    )
    enorm_weight = torch.randn(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )
    hnorm_weight = torch.randn(
        HIDDEN_SIZE, device=current_platform.device_type, dtype=torch.bfloat16
    )

    masked_inputs_embeds = torch.where(positions.unsqueeze(-1) == 0, 0, inputs_embeds)
    expected = torch.cat(
        (
            F.rms_norm(masked_inputs_embeds, (HIDDEN_SIZE,), enorm_weight, EPS),
            F.rms_norm(previous_hidden_states, (HIDDEN_SIZE,), hnorm_weight, EPS),
        ),
        dim=-1,
    )
    actual = fused_mtp_input(
        positions,
        inputs_embeds,
        previous_hidden_states,
        enorm_weight,
        hnorm_weight,
        EPS,
    )

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    assert actual.shape == (num_tokens, 2 * HIDDEN_SIZE)
    assert actual.is_contiguous()
