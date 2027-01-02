# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel tests for ROCm AITER fused MoE.

This file owns the ROCm-specific fused-MoE custom-op path:
- custom-op registration and fake-tensor support
- enablement gating for `VLLM_ROCM_USE_AITER_MOE` and shared experts
- BF16 accuracy for the fused MoE kernel on representative shapes
- CDNA4+ 128x128 block FP8 accuracy (`AiterFp8BlockExperts`)
- AITER MXFP4 MoE support per arch (incl. the MXFP4 experts check), and the
  gfx950-only W4A16 accuracy and determinism
- MoE-facing FP8 group-quant activation quality
- deterministic routing and representative gfx942 / gfx950 coverage

Generic fused-MoE backend selection and non-ROCm kernel coverage live in the
generic MoE test files under `tests/kernels/moe`.

Raw ROCm AITER helper-op coverage such as `group_fp8_quant` and
`per_tensor_quant` lives in `tests/kernels/core/test_rocm_aiter_ops.py`.
This file only keeps the MoE-shaped integration angle for those helpers.
"""

import importlib
import math
import warnings
from typing import Any, NamedTuple
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.moe.utils import _interleave_gate_up_rows
from tests.kernels.utils import _assert_deterministic
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.platforms import current_platform
from vllm.platforms.rocm import get_cdna_version, on_gfx942, on_gfx950, on_gfx1250
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)


# Helpers -----------------------------------------------------------------


def _reload_envs():
    import vllm.envs as envs

    return importlib.reload(envs)


@pytest.fixture(autouse=True)
def _restore_rocm_env_state():
    """Restore global env + AITER flag state after every test."""
    yield
    _reload_envs()
    from vllm._aiter_ops import rocm_aiter_ops

    rocm_aiter_ops.refresh_env_variables()


def _assert_aiter_supported() -> None:
    from vllm._aiter_ops import is_aiter_found_and_supported

    assert is_aiter_found_and_supported(), (
        "aiter is required on supported ROCm hardware for this test"
    )


def _format_observed_rate(count: int, total: int) -> str:
    return f"{count / total:.4%} ({count}/{total})"


def _format_allowed_rate(rate: float, total: int) -> str:
    allowed_count = int(rate * total)
    return f"{rate:.4%} (<= {allowed_count}/{total})"


def _quantile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return 0.0
    return torch.quantile(values, q).item()


def _assert_close_budget(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    atol: float,
    rtol: float = 0.0,
    pass_rate: float = 0.99999,
    max_violation_factor: float = 3.0,
) -> None:
    actual_f = actual.detach().float().flatten()
    expected_f = expected.detach().float().flatten()
    abs_diff = (actual_f - expected_f).abs()
    allowed = atol + rtol * expected_f.abs()

    total = abs_diff.numel()
    within = abs_diff <= allowed
    passed = int(within.sum().item())
    failed = total - passed
    allowed_fail_rate = 1.0 - pass_rate

    max_abs = abs_diff.max().item()
    mean_abs = abs_diff.mean().item()
    p99_abs = _quantile(abs_diff, 0.99)
    p999_abs = _quantile(abs_diff, 0.999)
    worst_ratio = (abs_diff / allowed.clamp_min(1e-12)).max().item()
    max_atol = max_violation_factor * atol
    above_max_count = int((abs_diff > max_atol).sum().item())

    msg = (
        "[rocm_aiter_moe] "
        f"{label}: "
        f"pass={passed / total:.4%} ({passed}/{total}) "
        f"fail={_format_observed_rate(failed, total)} "
        f"allowed_fail={_format_allowed_rate(allowed_fail_rate, total)} "
        f"atol={atol:g} "
        f"rtol={rtol:g} "
        f"abs>{max_atol:g}={_format_observed_rate(above_max_count, total)} "
        f"allowed_above_max={_format_allowed_rate(0.0, total)} "
        f"max_abs={max_abs:.6g} "
        f"mean_abs={mean_abs:.6g} "
        f"p99_abs={p99_abs:.6g} "
        f"p999_abs={p999_abs:.6g} "
        f"worst_ratio={worst_ratio:.6g}"
    )
    print(msg)
    if failed > 0:
        warnings.warn(msg, stacklevel=2)

    assert passed / total >= pass_rate, msg
    assert max_abs <= max_atol, msg
    assert mean_abs <= atol * 0.25, msg


def _assert_group_quant_quality(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    preferred_rel: float = 0.06,
    pass_rate: float = 0.9999,
    max_rel: float = 0.55,
    max_fail_rate: float = 0.000005,
    mean_limit: float = 0.03,
) -> None:
    rel = (
        (actual.float() - expected.float()).abs()
        / expected.float().abs().clamp_min(1e-5)
    ).flatten()
    total = rel.numel()
    within_preferred_count = int((rel <= preferred_rel).sum().item())
    fail_count = total - within_preferred_count
    allowed_fail_rate = 1.0 - pass_rate
    above_max_count = int((rel > max_rel).sum().item())
    mean_rel = rel.mean().item()
    max_rel_err = rel.max().item()
    p99 = _quantile(rel, 0.99)
    p999 = _quantile(rel, 0.999)

    msg = (
        "[rocm_aiter_moe] "
        f"{label}: "
        f"rel<={preferred_rel:g} pass={within_preferred_count / total:.4%} "
        f"({within_preferred_count}/{total}) "
        f"fail={_format_observed_rate(fail_count, total)} "
        f"allowed_fail={_format_allowed_rate(allowed_fail_rate, total)} "
        f"rel>{max_rel:g}={_format_observed_rate(above_max_count, total)} "
        f"allowed_above_max={_format_allowed_rate(max_fail_rate, total)} "
        f"mean_rel={mean_rel:.6g} "
        f"max_rel={max_rel_err:.6g} "
        f"p99={p99:.6g} "
        f"p999={p999:.6g}"
    )
    print(msg)
    if fail_count > 0:
        warnings.warn(msg, stacklevel=2)

    assert within_preferred_count / total >= pass_rate, msg
    assert above_max_count / total <= max_fail_rate, msg
    assert mean_rel < mean_limit, msg


def ref_moe_forward(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Float32 mask-based MoE reference for the ROCm fused-MoE kernel."""
    num_tokens, hidden_dim = hidden_states.shape
    num_experts = w1.shape[0]
    intermediate_dim = w1.shape[1] // 2
    topk = topk_ids.shape[1]
    device = hidden_states.device

    hidden_states_f = hidden_states.float()
    w1_f = w1.float()
    w2_f = w2.float()

    expanded = hidden_states_f.view(num_tokens, 1, hidden_dim).expand(
        num_tokens, topk, hidden_dim
    )
    expanded = expanded.reshape(num_tokens * topk, hidden_dim)
    output = torch.zeros(
        num_tokens * topk, hidden_dim, dtype=torch.float32, device=device
    )
    flat_topk_ids = topk_ids.view(-1).long()

    for expert_idx in range(num_experts):
        expert_mask = flat_topk_ids == expert_idx
        if expert_mask.sum() == 0:
            continue
        gate_up = expanded[expert_mask] @ w1_f[expert_idx].T
        gate = gate_up[:, :intermediate_dim]
        up = gate_up[:, intermediate_dim:]
        if activation == "relu2":
            act = F.relu(gate_up).square()
        elif activation == "silu":
            if swiglu_limit is not None:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(-swiglu_limit, swiglu_limit)
            act = F.silu(gate) * up
        elif activation == "gelu":
            act = F.gelu(gate) * up
        elif activation == "swigluoai":
            gate = gate.clamp(max=7.0)
            up = up.clamp(-7.0, 7.0)
            act = gate * torch.sigmoid(1.702 * gate) * (up + 1)
        else:
            raise ValueError(f"Unknown activation: {activation}")
        output[expert_mask] = act @ w2_f[expert_idx].T

    output = output.view(num_tokens, topk, hidden_dim)
    weights = topk_weights.float().view(num_tokens, topk, 1)
    return (output * weights).sum(dim=1)


class AiterMxfp4MoeCase(NamedTuple):
    hidden_states: torch.Tensor
    w1_kernel: torch.Tensor
    w2_kernel: torch.Tensor
    w1_ref: torch.Tensor
    w2_ref: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    moe_config: Any
    quant_config: Any


def _make_topk_ids(
    num_tokens: int,
    num_experts: int,
    topk: int,
    *,
    device: str = "cuda",
) -> torch.Tensor:
    """Generate distinct expert IDs per token with the same top-k shape as
    production routing."""
    router_logits = torch.randn(num_tokens, num_experts, device=device)
    _, topk_ids = torch.topk(torch.softmax(router_logits, dim=-1), k=topk, dim=-1)
    return topk_ids.to(torch.int32)


def _shuffle_moe_weights(
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shuffle MoE weights into the AITER CK layout used in production."""
    from vllm._aiter_ops import rocm_aiter_ops

    w1_shuffled, w2_shuffled = rocm_aiter_ops.shuffle_weights(w1, w2)
    w1_shuffled.is_shuffled = True
    w2_shuffled.is_shuffled = True
    return w1_shuffled, w2_shuffled


def _make_moe_case(
    *,
    num_tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_experts: int,
    topk: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    torch.set_default_device("cuda")
    set_random_seed(seed)

    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    w1 = torch.randn(
        num_experts,
        intermediate_dim * 2,
        hidden_dim,
        dtype=torch.bfloat16,
    ) / math.sqrt(hidden_dim)
    w2 = torch.randn(
        num_experts,
        hidden_dim,
        intermediate_dim,
        dtype=torch.bfloat16,
    ) / math.sqrt(intermediate_dim)
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = _make_topk_ids(num_tokens, num_experts, topk)
    return {
        "hidden_states": hidden_states,
        "w1": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
    }


def _make_aiter_mxfp4_moe_case(
    *,
    num_tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_experts: int,
    topk: int,
    seed: int,
    activation: str = "SWIGLUOAI",
) -> AiterMxfp4MoeCase:
    from triton_kernels.numerics_details.mxfp import (
        downcast_to_mxfp,
        upcast_from_mxfp,
    )

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_quant_config,
    )

    torch.set_default_device("cuda")
    set_random_seed(seed)

    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    relu2 = activation == "RELU2_NO_MUL"
    w1 = torch.randn(
        num_experts,
        intermediate_dim if relu2 else intermediate_dim * 2,
        hidden_dim,
        dtype=torch.bfloat16,
    ) / math.sqrt(hidden_dim)
    w2 = torch.randn(
        num_experts,
        hidden_dim,
        intermediate_dim,
        dtype=torch.bfloat16,
    ) / math.sqrt(intermediate_dim)
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = _make_topk_ids(num_tokens, num_experts, topk)

    w1_q, w1_scale = downcast_to_mxfp(w1, torch.uint8, axis=-1)
    w2_q, w2_scale = downcast_to_mxfp(w2, torch.uint8, axis=-1)

    w1_ref = upcast_from_mxfp(w1_q, w1_scale, torch.bfloat16, axis=-1)
    w2_ref = upcast_from_mxfp(w2_q, w2_scale, torch.bfloat16, axis=-1)

    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_dim,
        in_dtype=torch.bfloat16,
        activation=MoEActivation[activation],
    )
    if relu2:
        layer = torch.nn.Module()
        layer.moe_config = moe_config
        (
            w1_kernel,
            w2_kernel,
            w1_scale_kernel,
            w2_scale_kernel,
            _,
            _,
        ) = AiterMxfp4Experts.prepare_mxfp4_weights(
            layer, w1_q, w2_q, w1_scale, w2_scale, None, None, None
        )
    else:
        (
            w1_kernel,
            w2_kernel,
            w1_scale_kernel,
            w2_scale_kernel,
            _,
            _,
        ) = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.AITER,
            layer=torch.nn.Module(),
            # w13 rows must be gpt-oss-interleaved; the converter de-interleaves
            # them back to the contiguous gate/up blocks that ``w1_ref`` /
            # ``ref_moe_forward`` use. w2 has no gate/up split, so it stays as-is.
            w13_weight=_interleave_gate_up_rows(w1_q),
            w2_weight=w2_q.clone(),
            w13_weight_scale=_interleave_gate_up_rows(w1_scale),
            w2_weight_scale=w2_scale.clone(),
        )

    quant_config = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.AITER,
        w1_scale=w1_scale_kernel,
        w2_scale=w2_scale_kernel,
    )

    return AiterMxfp4MoeCase(
        hidden_states=hidden_states,
        w1_kernel=w1_kernel,
        w2_kernel=w2_kernel,
        w1_ref=w1_ref,
        w2_ref=w2_ref,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        moe_config=moe_config,
        quant_config=quant_config,
    )


def _run_fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation_method: int,
    quant_method: int,
) -> torch.Tensor:
    w1_shuffled, w2_shuffled = _shuffle_moe_weights(w1, w2)
    return torch.ops.vllm.rocm_aiter_fused_moe(
        hidden_states,
        w1_shuffled,
        w2_shuffled,
        topk_weights,
        topk_ids,
        expert_mask=None,
        activation_method=activation_method,
        quant_method=quant_method,
        doweight_stage1=False,
    )


# Custom op tests ---------------------------------------------------------


def test_aiter_fused_moe_custom_op_registered():
    """The main fused-MoE custom op should stay registered for runtime use."""
    _assert_aiter_supported()
    import vllm._aiter_ops as aiter_ops  # noqa: F401

    assert hasattr(torch.ops.vllm, "rocm_aiter_fused_moe")
    assert callable(torch.ops.vllm.rocm_aiter_fused_moe)


def test_aiter_asm_moe_tkw1_custom_op_registered():
    """The tkw1 custom op should stay registered for FP8 apply-router-weight
    paths."""
    _assert_aiter_supported()
    import vllm._aiter_ops as aiter_ops  # noqa: F401

    assert hasattr(torch.ops.vllm, "rocm_aiter_asm_moe_tkw1")
    assert callable(torch.ops.vllm.rocm_aiter_asm_moe_tkw1)


def test_aiter_fused_moe_fake_tensor_support():
    """The fused-MoE op should preserve fake-tensor compatibility for
    torch.compile-style tracing."""
    _assert_aiter_supported()
    import vllm._aiter_ops  # noqa: F401

    num_tokens = 16
    hidden_dim = 1024
    intermediate_dim = 2048
    num_experts = 8
    topk = 2

    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda"
    )
    w1 = torch.randn(
        num_experts,
        intermediate_dim * 2,
        hidden_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    w2 = torch.randn(
        num_experts,
        hidden_dim,
        intermediate_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32, device="cuda")
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = _make_topk_ids(num_tokens, num_experts, topk, device="cuda")

    torch.library.opcheck(
        torch.ops.vllm.rocm_aiter_fused_moe,
        (hidden_states, w1, w2, topk_weights, topk_ids),
        kwargs={
            "expert_mask": None,
            "activation_method": 0,
            "quant_method": 0,
            "doweight_stage1": False,
        },
        test_utils=("test_faketensor",),
    )


# Env gating tests --------------------------------------------------------


@pytest.mark.parametrize(
    ("use_aiter", "use_moe", "expected"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
def test_aiter_moe_enablement_follows_env(
    use_aiter: bool,
    use_moe: bool,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """The fused-MoE gate should depend only on the main AITER toggle and the
    MoE-specific toggle."""
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()

    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_USE_AITER", "1" if use_aiter else "0")
        mp.setenv("VLLM_ROCM_USE_AITER_MOE", "1" if use_moe else "0")
        _reload_envs()
        rocm_aiter_ops.refresh_env_variables()

        assert rocm_aiter_ops.is_fused_moe_enabled() is expected


@pytest.mark.parametrize(
    ("use_aiter", "use_moe", "use_shared", "expected"),
    [
        (True, True, True, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
    ],
)
def test_aiter_moe_shared_experts_enablement_follows_env(
    use_aiter: bool,
    use_moe: bool,
    use_shared: bool,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """Shared-expert fusion should only be enabled when the fused-MoE path is
    enabled too."""
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()

    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_USE_AITER", "1" if use_aiter else "0")
        mp.setenv("VLLM_ROCM_USE_AITER_MOE", "1" if use_moe else "0")
        mp.setenv(
            "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS",
            "1" if use_shared else "0",
        )
        _reload_envs()
        rocm_aiter_ops.refresh_env_variables()

        assert rocm_aiter_ops.is_fusion_moe_shared_experts_enabled() is expected


@pytest.mark.parametrize(
    "value,expected_act,expected_env",
    [
        # Unset / auto / legacy "1" all mean the a4w4 default.
        (None, "a4w4", {"AITER_SITUV2_A4W4": "1"}),
        ("auto", "a4w4", {"AITER_SITUV2_A4W4": "1"}),
        ("1", "a4w4", {"AITER_SITUV2_A4W4": "1"}),
        ("a4w4", "a4w4", {"AITER_SITUV2_A4W4": "1"}),
        ("0", "a16w4", {}),
        ("a16w4", "a16w4", {}),
        ("A8W4", "a8w4", {"AITER_SITUV2_A8W4": "1"}),
    ],
)
def test_aiter_moe_situv2_activation_syncs_aiter_env(
    value: str | None,
    expected_act: str,
    expected_env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
):
    """Each SiTUv2 activation choice sets exactly its AITER dispatch env."""
    import os

    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()

    with monkeypatch.context() as mp:
        # Stale AITER overrides must be replaced by the vLLM selection.
        mp.setenv("AITER_SITUV2_A8W4", "1")
        mp.setenv("AITER_SITUV2_A4W4", "1")
        mp.setenv("VLLM_ROCM_USE_AITER", "1")
        mp.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        if value is None:
            mp.delenv("VLLM_ROCM_USE_AITER_MOE_SITUV2", raising=False)
        else:
            mp.setenv("VLLM_ROCM_USE_AITER_MOE_SITUV2", value)
        _reload_envs()
        rocm_aiter_ops.refresh_env_variables()

        assert rocm_aiter_ops.get_fused_moe_situv2_activation() == expected_act
        assert rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved() is (
            expected_act == "a8w4"
        )
        assert rocm_aiter_ops.is_fused_moe_situv2_enabled() is (expected_act != "a16w4")
        for name in ("AITER_SITUV2_A8W4", "AITER_SITUV2_A4W4"):
            assert os.environ.get(name) == expected_env.get(name)


def test_aiter_moe_situv2_rejects_unknown_activation(
    monkeypatch: pytest.MonkeyPatch,
):
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_USE_AITER_MOE_SITUV2", "a8w8")
        _reload_envs()
        import vllm.envs as envs

        with pytest.raises(ValueError, match="VLLM_ROCM_USE_AITER_MOE_SITUV2"):
            _ = envs.VLLM_ROCM_USE_AITER_MOE_SITUV2


@pytest.mark.parametrize("moe_padding", [True, False])
def test_aiter_moe_padding_env_var(
    moe_padding: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """The ROCm MoE padding env var should keep its exact parse contract."""
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_MOE_PADDING", "1" if moe_padding else "0")
        envs = _reload_envs()
        assert envs.VLLM_ROCM_MOE_PADDING is moe_padding


@pytest.mark.parametrize(
    ("activation", "use_mxfp4_w4a4", "use_mxfp4_w4a16", "tp_size", "pads", "expected"),
    [
        # W4A4 SiLU: AITER doubles the pad itself, at TP1 (and EP) as at TP2.
        ("SILU", True, False, 1, (0, 64), (0, 64)),
        ("SILU", True, False, 1, (0, 128), (0, 128)),
        ("SILU", True, False, 2, (0, 64), (0, 64)),
        # gpt-oss W4A16: AITER doubles the pad itself, at TP1 as at TP2.
        ("SWIGLUOAI", False, True, 1, (0, 192), (0, 192)),
        ("SWIGLUOAI", False, True, 2, (0, 96), (0, 64)),
        # BF16 SiLU at TP1 keeps the doubled pad.
        ("SILU", False, False, 1, (0, 192), (0, 384)),
        # SITU passes through unrounded.
        ("SITU", False, True, 1, (40, 96), (40, 96)),
    ],
)
def test_aiter_moe_pads(
    activation,
    use_mxfp4_w4a4,
    use_mxfp4_w4a16,
    tp_size,
    pads: tuple[int, int],
    expected,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        aiter_moe_pads,
    )

    assert (
        aiter_moe_pads(
            *pads, MoEActivation[activation], use_mxfp4_w4a4, use_mxfp4_w4a16, tp_size
        )
        == expected
    )


# a4w4 (FP4 activation) opt-in gating test ---------------------------------


@pytest.mark.parametrize(
    ("env_value", "model_type", "expected"),
    [
        # Unset/"0" is opt-in-only: a4w4 never turns on by itself, even on
        # a validated model type.
        (None, "deepseek_v41", False),
        ("0", "deepseek_v41", False),
        ("1", "deepseek_v41", True),
        ("1", "deepseek_v41_text", True),
    ],
)
def test_aiter_moe_a4w4_dsv4_is_opt_in(
    env_value: str | None,
    model_type: str,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """vllm-project/vllm#58819's a4w4 MoE activation path must stay a plain
    explicit opt-in (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1), with no
    default-on behavior, but is still only permitted on the model types
    this flag has been validated for."""
    import types

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()

    fake_vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(model_type=model_type)
        )
    )

    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_USE_AITER", "1")
        mp.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        if env_value is None:
            mp.delenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", raising=False)
        else:
            mp.setenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", env_value)
        _reload_envs()
        rocm_aiter_ops.refresh_env_variables()

        with mock.patch(
            "vllm.config.get_current_vllm_config_or_none",
            return_value=fake_vllm_config,
        ):
            moe_config = make_dummy_moe_config(
                num_experts=4,
                experts_per_token=2,
                hidden_dim=256,
                intermediate_size=512,
                in_dtype=torch.bfloat16,
            )

        assert moe_config.use_mxfp4_w4a4_dsv4 is expected


@pytest.mark.parametrize("model_type", ["deepseek_v4", "gpt_oss", None])
def test_aiter_moe_a4w4_dsv4_rejects_unvalidated_model_type(
    model_type: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    """Forcing a4w4 on a model type this flag hasn't been GSM8K/AgentX
    validated for must raise: it also flips the MXFP4 weight-shuffle layout
    (ATOM SEPARATED vs INTERLEAVE), which silently produces garbled output
    on the wrong model rather than just being a slower path — the same bug
    class vllm-project/vllm#58819's own second commit fixed for DeepSeek
    V4.1 itself."""
    import types

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()

    fake_vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(model_type=model_type)
        )
    )

    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_USE_AITER", "1")
        mp.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        mp.setenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", "1")
        _reload_envs()
        rocm_aiter_ops.refresh_env_variables()

        with (
            mock.patch(
                "vllm.config.get_current_vllm_config_or_none",
                return_value=fake_vllm_config,
            ),
            pytest.raises(ValueError, match="VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4"),
        ):
            make_dummy_moe_config(
                num_experts=4,
                experts_per_token=2,
                hidden_dim=256,
                intermediate_size=512,
                in_dtype=torch.bfloat16,
            )


# Dispatch-policy forwarding test ------------------------------------------


@pytest.mark.parametrize("dispatch_policy", [0, 1, 2])
def test_aiter_moe_dispatch_policy_forwarded_to_fused_moe(
    dispatch_policy: int,
    monkeypatch: pytest.MonkeyPatch,
):
    """VLLM_ROCM_AITER_MOE_DISPATCH_POLICY should reach rocm_aiter_ops.fused_moe
    unchanged, the same forwarding AiterExperts.apply does via
    rocm_aiter_fused_experts, for every documented policy value (0=auto,
    1=always single-pass, 2=always multi-pass). See vllm-project/vllm#54966.
    """
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
        rocm_aiter_fused_experts,
    )

    _assert_aiter_supported()
    case = _make_moe_case(
        num_tokens=8,
        hidden_dim=256,
        intermediate_dim=512,
        num_experts=4,
        topk=2,
        seed=5,
    )
    w1_shuffled, w2_shuffled = _shuffle_moe_weights(case["w1"], case["w2"])
    moe_config = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=512,
        in_dtype=torch.bfloat16,
    )

    with monkeypatch.context() as mp:
        mp.setenv("VLLM_ROCM_AITER_MOE_DISPATCH_POLICY", str(dispatch_policy))
        _reload_envs()
        rocm_aiter_ops.refresh_env_variables()

        assert rocm_aiter_ops.get_moe_dispatch_policy() == dispatch_policy, (
            "rocm_aiter_ops cached a stale dispatch policy after the env var changed."
        )

        with mock.patch.object(
            rocm_aiter_ops, "fused_moe", wraps=rocm_aiter_ops.fused_moe
        ) as fused_moe_mock:
            rocm_aiter_fused_experts(
                hidden_states=case["hidden_states"],
                w1=w1_shuffled,
                w2=w2_shuffled,
                topk_weights=case["topk_weights"],
                topk_ids=case["topk_ids"],
                moe_config=moe_config,
                quant_type=AiterQuantType.NO,
                activation=MoEActivation.SILU,
                moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
            )

        assert (
            fused_moe_mock.call_args.kwargs["moe_sorting_dispatch_policy"]
            == dispatch_policy
        ), (
            "VLLM_ROCM_AITER_MOE_DISPATCH_POLICY was not forwarded to "
            "rocm_aiter_ops.fused_moe."
        )


@pytest.mark.parametrize(
    ("activation", "biased", "expected_pad", "use_mxfp8"),
    [
        # Bias-less (DeepSeek-V4.1): AITER leaves the padded columns unwritten.
        ("SILU", False, 0, False),
        ("SILU", False, 0, True),
        # Biased (gpt-oss): the pad stays declared, undoubled at TP1.
        ("SWIGLUOAI", True, 64, False),
        # SITU zeroes its own scratch on a non-zero pad.
        ("SITU", False, 64, False),
    ],
)
def test_aiter_mxfp4_w4a16_intermediate_pad_reaching_aiter(
    activation: str, biased: bool, expected_pad: int, use_mxfp8: bool
):
    """Check the intermediate pad and activation dtype passed to AITER."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
        AiterMxfp4Mxfp8Experts,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    _assert_aiter_supported()
    num_experts, hidden_dim, padded, unpadded = 4, 256, 640, 576
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=2,
        hidden_dim=hidden_dim,
        intermediate_size=padded,
        activation=MoEActivation[activation],
    )
    moe_config.intermediate_size_per_partition_unpadded = unpadded
    bias1 = torch.zeros(num_experts, 2 * padded, device="cuda") if biased else None
    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_scale=torch.empty(0, device="cuda"),
        w2_scale=torch.empty(0, device="cuda"),
        w1_bias=bias1,
    )
    hidden_states = torch.zeros(8, hidden_dim, dtype=torch.bfloat16, device="cuda")
    experts_cls = AiterMxfp4Mxfp8Experts if use_mxfp8 else AiterMxfp4Experts
    experts = experts_cls(moe_config, quant_config)
    workspace = torch.empty(0, device="cuda")

    with mock.patch.object(
        rocm_aiter_ops, "fused_moe", return_value=hidden_states
    ) as fused_moe_mock:
        experts.apply(
            output=torch.empty_like(hidden_states),
            hidden_states=hidden_states,
            w1=torch.empty(0, device="cuda"),
            w2=torch.empty(0, device="cuda"),
            topk_weights=torch.ones(8, 2, device="cuda"),
            topk_ids=torch.zeros(8, 2, dtype=torch.int32, device="cuda"),
            activation=moe_config.activation,
            global_num_experts=num_experts,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=workspace,
            workspace2=workspace,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    assert fused_moe_mock.call_args.kwargs["intermediate_pad"] == expected_pad
    expected_dtype = kMxfp8Dynamic.dtype if use_mxfp8 else None
    assert fused_moe_mock.call_args.kwargs["q_dtype_a"] == expected_dtype


@pytest.mark.skipif(
    # AITER only ships an asm tkw1 build for CDNA 3/4 today; not an
    # architectural limit, so widen this if gfx1250 gets one too.
    get_cdna_version() not in (3, 4),
    reason="AITER tkw1 asm MoE is MI300/MI350 only",
)
def test_aiter_fp8_channel_tkw1_metadata_token_counts():
    """Metadata without expert token counts (e.g. DeepEP v2 under CUDA graphs)
    must reach the tkw1 kernel exactly like no metadata; metadata that carries
    counts must still be rejected."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from tests.kernels.moe.utils import make_dummy_moe_config, make_test_weights
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterFp8ChannelExperts,
    )

    _assert_aiter_supported()
    set_random_seed(0)
    num_tokens, hidden_dim, intermediate_dim, num_experts = 32, 2048, 1024, 32
    (_, w1, w1_scale, _), (_, w2, w2_scale, _) = make_test_weights(
        num_experts,
        intermediate_dim,
        hidden_dim,
        quant_dtype=current_platform.fp8_dtype(),
        per_out_ch_quant=True,
    )
    w1, w2 = rocm_aiter_ops.shuffle_weights(w1, w2)
    experts = AiterFp8ChannelExperts(
        make_dummy_moe_config(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            intermediate_size=intermediate_dim,
        ),
        fp8_w8a8_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            per_act_token_quant=True,
            per_out_ch_quant=True,
        ),
    )
    hidden_states = (
        torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda") / 10
    )
    topk_weights = torch.rand(num_tokens, 1, device="cuda")
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, 1), dtype=torch.int32, device="cuda"
    )
    workspace = torch.empty(0, device="cuda")

    def run(
        expert_tokens_meta: "mk.ExpertTokensMetadata | None",
    ) -> tuple[torch.Tensor, int]:
        """Returns the output and how many times the tkw1 kernel was called."""
        output = torch.empty_like(hidden_states)
        with mock.patch.object(
            rocm_aiter_ops, "asm_moe_tkw1", wraps=rocm_aiter_ops.asm_moe_tkw1
        ) as tkw1_mock:
            experts.apply(
                output=output,
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=workspace,
                workspace2=workspace,
                expert_tokens_meta=expert_tokens_meta,
                apply_router_weight_on_input=True,
            )
        return output, tkw1_mock.call_count

    without_counts = mk.ExpertTokensMetadata(
        expert_num_tokens=None, expert_num_tokens_cpu=None
    )
    out_without_counts, calls_without_counts = run(without_counts)
    out_no_meta, calls_no_meta = run(None)
    # The generic route is numerically equivalent, so pin the kernel itself.
    assert calls_without_counts == calls_no_meta == 1, (
        "count-free metadata did not reach the tkw1 kernel"
    )
    # tkw1 is not bitwise deterministic run to run (~1 bf16 ulp).
    torch.testing.assert_close(out_without_counts, out_no_meta, rtol=1e-2, atol=1e-2)

    with_counts = mk.ExpertTokensMetadata(
        expert_num_tokens=torch.zeros(num_experts, dtype=torch.int32, device="cuda"),
        expert_num_tokens_cpu=None,
    )
    with pytest.raises(AssertionError, match="num_local_tokens"):
        run(with_counts)


def test_aiter_fp8_channel_uses_tkw1_predicates():
    """Verify cached AiterFp8ChannelExperts tkw1 eligibility and top-1 guards."""
    from dataclasses import replace

    import vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe as rmoe
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config

    empty = torch.empty(0)
    qcfg = fp8_w8a8_moe_quant_config(
        w1_scale=empty,
        w2_scale=empty,
        per_act_token_quant=True,
        per_out_ch_quant=True,
    )
    base_cfg = make_dummy_moe_config(
        num_experts=8, experts_per_token=1, hidden_dim=64, intermediate_size=32
    )

    with mock.patch.object(rmoe.current_platform, "is_rocm", return_value=False):
        exp = rmoe.AiterFp8ChannelExperts(base_cfg, qcfg)
        assert exp.router_weight_application() == mk.RouterWeightApplication.PREPARE

    with (
        mock.patch.object(rmoe.current_platform, "is_rocm", return_value=True),
        mock.patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=True),
        mock.patch("vllm.platforms.rocm.get_cdna_version", return_value=4),
    ):
        assert (
            rmoe.AiterFp8ChannelExperts(base_cfg, qcfg).router_weight_application()
            == mk.RouterWeightApplication.GEMM1
        )
        for backend, mori_v2, expected in (
            ("allgather_reducescatter", False, mk.RouterWeightApplication.GEMM1),
            ("mori", True, mk.RouterWeightApplication.PREPARE),
            ("mori", False, mk.RouterWeightApplication.PREPARE),
            ("deepep_high_throughput", False, mk.RouterWeightApplication.PREPARE),
            ("deepep_v2", False, mk.RouterWeightApplication.PREPARE),
        ):
            par = replace(
                base_cfg.moe_parallel_config,
                dp_size=2,
                ep_size=2,
                use_ep=True,
                all2all_backend=backend,
                mori_ep_v2=mori_v2,
            )
            cfg = replace(base_cfg, moe_parallel_config=par)
            assert (
                rmoe.AiterFp8ChannelExperts(cfg, qcfg).router_weight_application()
                == expected
            )
        for bad_cfg in (
            replace(base_cfg, swiglu_limit=1.0),
            replace(base_cfg, activation=MoEActivation.SWIGLUOAI),
            replace(base_cfg, in_dtype=torch.float16),
            replace(base_cfg, hidden_dim_unpadded=48),
            replace(base_cfg, intermediate_pad=16),
        ):
            assert (
                rmoe.AiterFp8ChannelExperts(bad_cfg, qcfg).router_weight_application()
                == mk.RouterWeightApplication.PREPARE
            )

        exp_silu = rmoe.AiterFp8ChannelExperts(base_cfg, qcfg)
        with pytest.raises(ValueError, match="does not match moe_config.activation"):
            exp_silu.apply(
                output=empty,
                hidden_states=empty,
                w1=empty,
                w2=empty,
                topk_weights=torch.ones(2, 1),
                topk_ids=torch.zeros(2, 1, dtype=torch.int32),
                activation=MoEActivation.SWIGLUOAI,
                global_num_experts=8,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=empty,
                workspace2=empty,
                expert_tokens_meta=None,
                apply_router_weight_on_input=True,
            )

    prep_exp = rmoe.AiterFp8ChannelExperts(replace(base_cfg, swiglu_limit=1.0), qcfg)
    with pytest.raises(ValueError, match="topk=1"):
        rmoe.resolve_aiter_router_weight_on_input(
            prep_exp, torch.ones(2, 2), apply_router_weight_on_input=True
        )


def test_aiter_flydsl_mxfp4_experts_router_weight_on_input(workspace_init):
    """AiterFlydslMxfp4Experts pre-scales in PREPARE and forwards unit weights."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import mxfp4_w4a16_moe_quant_config
    from vllm.model_executor.layers.fused_moe.experts import aiter_flydsl_mxfp4_moe
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    _assert_aiter_supported()
    pytest.importorskip("aiter.ops.flydsl.moe_common")
    num_experts, hidden_dim, intermediate_dim, num_tokens = 4, 256, 128, 8
    empty = torch.empty(0, device="cuda")
    w1 = torch.empty(
        (num_experts, 2 * intermediate_dim, hidden_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    w2 = torch.empty(
        (num_experts, hidden_dim, intermediate_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_dim,
    )
    quant_config = mxfp4_w4a16_moe_quant_config(w1_scale=empty, w2_scale=empty)
    hidden_states = torch.ones(
        num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda"
    )
    flydsl = aiter_flydsl_mxfp4_moe.AiterFlydslMxfp4Experts(moe_config, quant_config)
    assert flydsl.router_weight_application() == mk.RouterWeightApplication.PREPARE
    with pytest.raises(ValueError, match="topk=1"):
        flydsl.apply(
            output=torch.empty_like(hidden_states),
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=torch.full((num_tokens, 2), 0.5, device="cuda"),
            topk_ids=torch.zeros(num_tokens, 2, dtype=torch.int32, device="cuda"),
            activation=MoEActivation.SITU,
            global_num_experts=num_experts,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=empty,
            workspace2=empty,
            expert_tokens_meta=None,
            apply_router_weight_on_input=True,
        )

    if rocm_aiter_ops.get_aiter_activation_type("situ") is None:
        pytest.skip("AITER build lacks situ activation")
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), flydsl)
    with mock.patch.object(
        rocm_aiter_ops, "fused_moe", return_value=hidden_states
    ) as fused_moe_mock:
        kernel.apply(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=torch.full(
                (num_tokens, 1), 0.5, dtype=torch.bfloat16, device="cuda"
            ),
            topk_ids=torch.zeros(num_tokens, 1, dtype=torch.int32, device="cuda"),
            activation=MoEActivation.SITU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=True,
        )
    args, kwargs = fused_moe_mock.call_args
    assert kwargs["doweight_stage1"] is False
    torch.testing.assert_close(args[0], torch.full_like(hidden_states, 0.5))
    assert args[3].dtype == torch.float32
    torch.testing.assert_close(
        args[3], torch.ones(num_tokens, 1, dtype=torch.float32, device="cuda")
    )


@pytest.mark.parametrize(
    ("scheme", "num_tokens", "use_ep_mask"),
    [
        ("bf16", 64, True),
        ("fp8_channel", 64, True),
        ("fp8_channel", 1, True),
        ("fp8_channel_clamped", 64, False),
        ("fp8_tensor_dynamic", 64, True),
        ("fp8_tensor_static", 64, True),
        ("mxfp4_mxfp8_silu", 64, True),
        ("mxfp4_w4a16_swigluoai", 64, True),
        ("mxfp4_w4a4_silu", 64, True),
        ("mxfp8_silu", 64, True),
    ],
)
def test_aiter_modular_router_weight_applied_once(
    monkeypatch: pytest.MonkeyPatch,
    workspace_init,
    scheme: str,
    num_tokens: int,
    use_ep_mask: bool,
):
    """Modular AITER MoE experts apply top-1 input router weights once."""
    from dataclasses import replace

    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from tests.kernels.moe.utils import make_dummy_moe_config, make_test_weights
    from vllm import _custom_ops as ops
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEQuantConfig,
        fp8_w8a8_moe_quant_config,
        mxfp4_moe_quant_config,
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import (
        AiterMxfp8Experts,
    )
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterExperts,
        AiterFp8ChannelExperts,
        AiterFp8TensorExperts,
        AiterMxfp4Experts,
        AiterMxfp4Mxfp8Experts,
        AiterUnquantizedExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
        mxfp4_quantize,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch,
        dequant_mxfp8_to_bf16,
    )

    if scheme.startswith(("mxfp4_", "mxfp8_")):
        if not on_gfx950():
            pytest.skip(f"{scheme} requires gfx950")
    elif not (on_gfx942() or on_gfx950()):
        pytest.skip(f"{scheme} requires gfx942 or gfx950")

    _assert_aiter_supported()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    _reload_envs()
    rocm_aiter_ops.refresh_env_variables()

    if (
        scheme == "fp8_channel_clamped"
        and not rocm_aiter_ops.fused_moe_fp8_applies_swiglu_limit()
    ):
        pytest.skip("FP8 swiglu_limit requires AITER >= v0.1.30")

    set_random_seed(0)
    num_experts, hidden_dim, intermediate_dim = 16, 2048, 1024
    expert_mask = None
    start, end = 0, num_experts
    if use_ep_mask:
        local_num, _, expert_mask_cpu = determine_expert_map(
            ep_size=2,
            ep_rank=1,
            global_num_experts=num_experts,
            return_expert_mask=True,
        )
        assert expert_mask_cpu is not None and local_num == num_experts // 2
        expert_mask = expert_mask_cpu.to(device="cuda")
        start, end = num_experts // 2, num_experts

    swiglu_limit = 1.0 if scheme == "fp8_channel_clamped" else None
    moe_config = replace(
        make_dummy_moe_config(
            num_experts=num_experts,
            experts_per_token=1,
            hidden_dim=hidden_dim,
            intermediate_size=intermediate_dim,
        ),
        num_local_experts=end - start,
        swiglu_limit=swiglu_limit,
    )
    activation = MoEActivation.SILU
    ref_act = "silu"
    tol = 0.08

    if scheme == "bf16":
        tol = 0.02
        (w1_ref, w1_all, _, _), (w2_ref, w2_all, _, _) = make_test_weights(
            num_experts, intermediate_dim, hidden_dim
        )
        w1, w2 = _shuffle_moe_weights(
            w1_all[start:end].contiguous(), w2_all[start:end].contiguous()
        )
        experts = AiterUnquantizedExperts(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    elif scheme in ("fp8_channel", "fp8_channel_clamped"):
        if scheme == "fp8_channel_clamped":
            tol = 0.10
        (_, w1_all, w1_s_all, _), (_, w2_all, w2_s_all, _) = make_test_weights(
            num_experts,
            intermediate_dim,
            hidden_dim,
            quant_dtype=current_platform.fp8_dtype(),
            per_out_ch_quant=True,
        )
        w1_ref = w1_all.float() * w1_s_all.view(num_experts, -1, 1)
        w2_ref = w2_all.float() * w2_s_all.view(num_experts, -1, 1)
        w1, w2, w1_scale, w2_scale = AiterExperts.prepare_fp8_weights(
            None,
            w1_all[start:end].contiguous(),
            w2_all[start:end].contiguous(),
            w1_s_all[start:end].contiguous(),
            w2_s_all[start:end].contiguous(),
            None,
            None,
        )
        experts = AiterFp8ChannelExperts(
            moe_config,
            fp8_w8a8_moe_quant_config(
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                per_act_token_quant=True,
                per_out_ch_quant=True,
            ),
        )
    elif scheme in ("fp8_tensor_dynamic", "fp8_tensor_static"):
        (_, w1_all, w1_s_all, _), (_, w2_all, w2_s_all, _) = make_test_weights(
            num_experts,
            intermediate_dim,
            hidden_dim,
            quant_dtype=current_platform.fp8_dtype(),
            per_out_ch_quant=False,
        )
        w1_ref = w1_all.float() * w1_s_all.view(num_experts, 1, 1)
        w2_ref = w2_all.float() * w2_s_all.view(num_experts, 1, 1)
        w1, w2, w1_scale, w2_scale = AiterExperts.prepare_fp8_weights(
            None,
            w1_all[start:end].contiguous(),
            w2_all[start:end].contiguous(),
            w1_s_all.view(num_experts)[start:end].contiguous(),
            w2_s_all.view(num_experts)[start:end].contiguous(),
            None,
            None,
        )
        a1_scale = (
            torch.tensor([0.02], dtype=torch.float32, device="cuda")
            if scheme == "fp8_tensor_static"
            else None
        )
        experts = AiterFp8TensorExperts(
            moe_config,
            fp8_w8a8_moe_quant_config(
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                a1_scale=a1_scale,
                per_act_token_quant=False,
                per_out_ch_quant=False,
            ),
        )
    else:
        w1_bf16 = torch.randn(
            num_experts,
            2 * intermediate_dim,
            hidden_dim,
            dtype=torch.bfloat16,
            device="cuda",
        ) / math.sqrt(hidden_dim)
        w2_bf16 = torch.randn(
            num_experts,
            hidden_dim,
            intermediate_dim,
            dtype=torch.bfloat16,
            device="cuda",
        ) / math.sqrt(intermediate_dim)
        if scheme == "mxfp8_silu":
            if not AiterMxfp8Experts._supports_current_device():
                pytest.skip("AiterMxfp8Experts is not supported on this build")
            w1_q, w1_s = _mxfp8_e4m3_quantize_torch(w1_bf16)
            w2_q, w2_s = _mxfp8_e4m3_quantize_torch(w2_bf16)
            w1_ref = dequant_mxfp8_to_bf16(w1_q, w1_s).float()
            w2_ref = dequant_mxfp8_to_bf16(w2_q, w2_s).float()
            w1, w2, w1_scale, w2_scale = AiterMxfp8Experts.prepare_fp8_weights(
                None,
                w1_q[start:end].contiguous(),
                w2_q[start:end].contiguous(),
                w1_s[start:end].contiguous(),
                w2_s[start:end].contiguous(),
                None,
                None,
            )
            experts = AiterMxfp8Experts(
                moe_config,
                FusedMoEQuantConfig.make(
                    quant_dtype=current_platform.fp8_dtype(),
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    block_shape=[1, 32],
                ),
            )
        else:
            w1_q, w1_s = mxfp4_quantize(w1_bf16)
            w2_q, w2_s = mxfp4_quantize(w2_bf16)
            w1_ref = dequantize_mxfp4_e8m0(w1_q, w1_s, torch.float32)
            w2_ref = dequantize_mxfp4_e8m0(w2_q, w2_s, torch.float32)
            w1_loc = w1_q[start:end].contiguous()
            w2_loc = w2_q[start:end].contiguous()
            w1_s_loc = w1_s[start:end].contiguous()
            w2_s_loc = w2_s[start:end].contiguous()
            if scheme == "mxfp4_mxfp8_silu":
                layer = torch.nn.Module()
                layer.moe_config = moe_config
                w1, w2, w1_scale, w2_scale, _, _ = (
                    AiterMxfp4Experts.prepare_mxfp4_weights(
                        layer, w1_loc, w2_loc, w1_s_loc, w2_s_loc, None, None, None
                    )
                )
                experts = AiterMxfp4Mxfp8Experts(
                    moe_config,
                    mxfp4_w4a16_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale),
                )
            else:
                if scheme == "mxfp4_w4a16_swigluoai":
                    activation = MoEActivation.SWIGLUOAI
                    ref_act = "swigluoai"
                    tol = 0.02
                    moe_config = replace(
                        moe_config,
                        activation=activation,
                        swiglu_alpha=1.702,
                        swiglu_beta=1.0,
                        swiglu_limit=7.0,
                    )
                    mxfp4_backend = Mxfp4MoeBackend.AITER_MXFP4_BF16
                    w13_in = _interleave_gate_up_rows(w1_loc)
                    w13_s_in = _interleave_gate_up_rows(w1_s_loc)
                else:
                    tol = 0.30
                    mxfp4_backend = Mxfp4MoeBackend.AITER_MXFP4_MXFP4
                    w13_in = w1_loc
                    w13_s_in = w1_s_loc
                w1, w2, w1_scale, w2_scale, _, _ = (
                    convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
                        mxfp4_backend=mxfp4_backend,
                        layer=torch.nn.Module(),
                        w13_weight=w13_in,
                        w2_weight=w2_loc,
                        w13_weight_scale=w13_s_in,
                        w2_weight_scale=w2_s_loc,
                    )
                )
                quant_cfg = (
                    mxfp4_w4a16_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale)
                    if scheme == "mxfp4_w4a16_swigluoai"
                    else mxfp4_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale)
                )
                experts = AiterMxfp4Experts(moe_config, quant_cfg)

    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)

    # Distinct per-token activations and non-power-of-2 period-3 weights
    # (coprime to E=16) so intra-expert tokens carry distinct vectors/scales.
    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda"
    )
    weight_cycle = (0.15, 0.45, 0.65)
    topk_weights = torch.tensor(
        [[weight_cycle[i % 3]] for i in range(num_tokens)],
        dtype=torch.float32,
        device="cuda",
    )
    # For M=1 with EP mask, route to remote expert 0 (< start) to test 0 local
    # hits; for M=64, span all experts so half hit local [start, end).
    topk_ids = torch.tensor(
        [
            [0] if (num_tokens == 1 and use_ep_mask) else [i % num_experts]
            for i in range(num_tokens)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    unit_weights = torch.ones_like(topk_weights)

    uses_gemm1_tkw1 = scheme == "fp8_channel"
    expected_stage = (
        mk.RouterWeightApplication.GEMM1
        if uses_gemm1_tkw1
        else mk.RouterWeightApplication.PREPARE
    )
    assert kernel.impl.router_weight_application == expected_stage

    # Warm up lazy hsaco / FlyDSL module loads outside the sync-debug region.
    _ = kernel.apply(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        global_num_experts=num_experts,
        expert_map=expert_mask,
        apply_router_weight_on_input=True,
    )
    torch.accelerator.synchronize()

    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        if uses_gemm1_tkw1:
            with mock.patch.object(
                rocm_aiter_ops, "asm_moe_tkw1", wraps=rocm_aiter_ops.asm_moe_tkw1
            ) as tkw1_spy:
                out = kernel.apply(
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=num_experts,
                    expert_map=expert_mask,
                    apply_router_weight_on_input=True,
                )
            assert tkw1_spy.call_count == 1
        else:
            with mock.patch.object(
                rocm_aiter_ops, "fused_moe", wraps=rocm_aiter_ops.fused_moe
            ) as fused_moe_spy:
                out = kernel.apply(
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=num_experts,
                    expert_map=expert_mask,
                    apply_router_weight_on_input=True,
                )
            assert fused_moe_spy.call_count == 1
            assert fused_moe_spy.call_args.kwargs["doweight_stage1"] is False
            spy_weights = fused_moe_spy.call_args.args[3]

            prescaled_out = kernel.apply(
                hidden_states=hidden_states * topk_weights.to(hidden_states.dtype),
                w1=w1,
                w2=w2,
                topk_weights=unit_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=num_experts,
                expert_map=expert_mask,
                apply_router_weight_on_input=False,
            )
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)

    if not uses_gemm1_tkw1:
        torch.testing.assert_close(spy_weights, unit_weights)

    if uses_gemm1_tkw1:
        # GEMM1-order reference: per-token dynamic FP8 quant of unscaled x,
        # then top-1 weight applied to GEMM1 output before SiLU.
        x_q, x_s = ops.scaled_fp8_quant(hidden_states, use_per_token_if_dynamic=True)
        x_deq = (x_q.float() * x_s).to(hidden_states.dtype)
        ref_once = ref_moe_forward(
            x_deq * topk_weights.to(hidden_states.dtype),
            w1_ref,
            w2_ref,
            unit_weights,
            topk_ids,
            activation=ref_act,
        )
        ref_twice = ref_moe_forward(
            (x_deq * topk_weights.to(hidden_states.dtype))
            * topk_weights.to(hidden_states.dtype),
            w1_ref,
            w2_ref,
            unit_weights,
            topk_ids,
            activation=ref_act,
        )
    else:
        torch.testing.assert_close(out, prescaled_out, rtol=1e-3, atol=1e-3)
        x_once = hidden_states * topk_weights.to(hidden_states.dtype)
        x_twice = x_once * topk_weights.to(hidden_states.dtype)
        ref_once = ref_moe_forward(
            x_once,
            w1_ref,
            w2_ref,
            unit_weights,
            topk_ids,
            activation=ref_act,
            swiglu_limit=swiglu_limit,
        )
        ref_twice = ref_moe_forward(
            x_twice,
            w1_ref,
            w2_ref,
            unit_weights,
            topk_ids,
            activation=ref_act,
            swiglu_limit=swiglu_limit,
        )

    active = (topk_ids[:, 0] >= start) & (topk_ids[:, 0] < end)
    if use_ep_mask:
        assert torch.all(out[~active] == 0)
    if not active.any():
        return

    per_tok_once = (out[active].float() - ref_once[active]).norm(dim=-1) / ref_once[
        active
    ].norm(dim=-1)
    per_tok_twice = (out[active].float() - ref_twice[active]).norm(dim=-1) / ref_twice[
        active
    ].norm(dim=-1)
    per_tok_double_gap = (ref_twice[active] - ref_once[active]).norm(dim=-1) / ref_once[
        active
    ].norm(dim=-1)
    assert torch.all(per_tok_once < tol), (
        f"{scheme} M={num_tokens} ep={use_ep_mask}: "
        f"max per-token err={per_tok_once.max().item():.4f} >= {tol}"
    )
    assert torch.all(per_tok_double_gap > tol) and torch.all(
        per_tok_once < 0.35 * per_tok_twice
    ), (
        f"{scheme} M={num_tokens} ep={use_ep_mask}: "
        f"once={per_tok_once.max().item():.4f} "
        f"twice={per_tok_twice.min().item():.4f}"
    )


@pytest.mark.skipif(
    not (on_gfx942() or on_gfx950()),
    reason="AITER CK/ASM MoE is gfx942/gfx950 only",
)
@pytest.mark.parametrize("scheme", ["bf16", "fp8_channel"])
@override_parallel_groups(SingleRankGroup())
def test_aiter_llama4_fused_moe_factory_router_weight_once(
    monkeypatch: pytest.MonkeyPatch,
    default_vllm_config,
    workspace_init,
    scheme: str,
):
    """FusedMoEFactory with Llama4MoE routing weights top-1 input once."""
    num_tokens = 16
    from tests.quantization.utils import quant_config_args
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterFp8ChannelExperts,
        AiterUnquantizedExperts,
    )
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.models.llama4 import Llama4MoE
    from vllm.utils.torch_utils import set_default_torch_dtype

    _assert_aiter_supported()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    _reload_envs()
    rocm_aiter_ops.refresh_env_variables()

    set_random_seed(7)
    num_experts, hidden_dim, intermediate_dim = 16, 2048, 1024
    quant_config = (
        OnlineQuantizationConfig(quant_config_args(moe="fp8_per_channel_static"))
        if scheme == "fp8_channel"
        else None
    )
    expected_cls = (
        AiterFp8ChannelExperts if scheme == "fp8_channel" else AiterUnquantizedExperts
    )
    tol = 0.08 if scheme == "fp8_channel" else 0.02

    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        moe = FusedMoEFactory(
            num_experts=num_experts,
            top_k=1,
            hidden_size=hidden_dim,
            intermediate_size=intermediate_dim,
            custom_routing_function=Llama4MoE.custom_routing_function,
            apply_router_weight_on_input=True,
            renormalize=False,
            quant_config=quant_config,
            prefix="model.layers.0.feed_forward.experts",
        )
    routed = moe.routed_experts
    w1_ref = torch.randn(
        num_experts,
        2 * intermediate_dim,
        hidden_dim,
        dtype=torch.bfloat16,
        device="cuda",
    ) / math.sqrt(hidden_dim)
    w2_ref = torch.randn(
        num_experts,
        hidden_dim,
        intermediate_dim,
        dtype=torch.bfloat16,
        device="cuda",
    ) / math.sqrt(intermediate_dim)
    routed.w13_weight = torch.nn.Parameter(w1_ref.clone(), requires_grad=False)
    routed.w2_weight = torch.nn.Parameter(w2_ref.clone(), requires_grad=False)
    routed.quant_method.process_weights_after_loading(routed)

    assert isinstance(routed.quant_method.moe_kernel.fused_experts, expected_cls)

    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda"
    )
    # Deterministic top-1 logits whose sigmoids alternate between 0.5 and 0.75.
    router_logits = torch.full(
        (num_tokens, num_experts), -10.0, dtype=torch.bfloat16, device="cuda"
    )
    for i in range(num_tokens):
        router_logits[i, i % num_experts] = 0.0 if i % 2 == 0 else math.log(3.0)

    with torch.no_grad(), set_forward_context(None, default_vllm_config):
        out = moe(hidden_states, router_logits)

    topk_weights, topk_ids = Llama4MoE.custom_routing_function(
        hidden_states, router_logits, topk=1, renormalize=False
    )
    unit_weights = torch.ones_like(topk_weights)
    x_once = hidden_states * topk_weights.to(hidden_states.dtype)
    x_twice = x_once * topk_weights.to(hidden_states.dtype)
    ref_once = ref_moe_forward(x_once, w1_ref, w2_ref, unit_weights, topk_ids)
    ref_twice = ref_moe_forward(x_twice, w1_ref, w2_ref, unit_weights, topk_ids)

    per_tok_once = (out.float() - ref_once).norm(dim=-1) / ref_once.norm(dim=-1)
    per_tok_twice = (out.float() - ref_twice).norm(dim=-1) / ref_twice.norm(dim=-1)
    assert torch.all(per_tok_once < tol), (
        f"{scheme} M={num_tokens}: max per-token err={per_tok_once.max().item():.4f}"
    )
    assert torch.all(per_tok_twice > 0.35) and torch.all(
        per_tok_once < 0.3 * per_tok_twice
    )


# Enum tests --------------------------------------------------------------


def test_aiter_quant_type_matches_aiter():
    """`AiterQuantType` must keep the wire values of `aiter.QuantType`."""
    _assert_aiter_supported()
    from aiter import QuantType

    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
    )

    assert int(QuantType.No) == AiterQuantType.NO
    assert int(QuantType.per_Tensor) == AiterQuantType.PER_TENSOR
    assert int(QuantType.per_Token) == AiterQuantType.PER_TOKEN
    assert int(QuantType.per_1x32) == AiterQuantType.BLOCK_1X32
    assert int(QuantType.per_1x128) == AiterQuantType.BLOCK_1X128
    assert AiterQuantType.BLOCK_128x128 == int(QuantType.per_128x128)


# MXFP4 kernel tests ------------------------------------------------------


def test_aiter_mxfp4_quant_scheme_support_matches_gfx950():
    """AITER MXFP4 MoE support should stay gfx950-only."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Static,
    )

    assert AiterMxfp4Experts._supports_quant_scheme(kMxfp4Static, None) is on_gfx950()


def _fake_rocm_arch(monkeypatch: pytest.MonkeyPatch, arch: str) -> None:
    from vllm.platforms import rocm

    for name in ("gfx942", "gfx950", "gfx1250"):
        monkeypatch.setattr(rocm, f"on_{name}", lambda name=name: name == arch)


@pytest.mark.parametrize(
    ("arch", "mxfp4"),
    [("gfx942", False), ("gfx950", True), ("gfx1250", False)],
)
def test_aiter_mxfp4_experts_quant_scheme_support_by_arch(
    monkeypatch: pytest.MonkeyPatch, arch: str, mxfp4: bool
):
    """MXFP4 on gfx950 only; int4 belongs to AiterInt4Experts."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt4Static32,
        kMxfp4Dynamic,
        kMxfp4Static,
    )

    _fake_rocm_arch(monkeypatch, arch)
    supports = AiterMxfp4Experts._supports_quant_scheme
    assert not supports(kInt4Static32, None)
    assert supports(kMxfp4Static, None) is mxfp4
    assert supports(kMxfp4Static, kMxfp4Dynamic) is mxfp4


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
def test_aiter_int4_experts_support_gfx942_only(
    monkeypatch: pytest.MonkeyPatch, arch: str
):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt4Static32,
        kMxfp4Static,
    )

    _fake_rocm_arch(monkeypatch, arch)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", True)
    experts = rocm_aiter_moe.AiterInt4Experts
    assert experts._supports_current_device() is (arch == "gfx942")
    assert experts._supports_quant_scheme(kInt4Static32, None)
    assert not experts._supports_quant_scheme(kMxfp4Static, None)
    assert experts._supports_activation(MoEActivation.SILU)
    assert not experts._supports_activation(MoEActivation.SWIGLUOAI)


@pytest.mark.parametrize(
    ("honours_activation", "situv2", "supported"),
    [(True, "a16w4", True), (False, "a16w4", False), (True, "a8w4", False)],
)
def test_aiter_int4_experts_situ_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    honours_activation: bool,
    situv2: str,
    supported: bool,
):
    """SiTU needs an AITER build whose a16wi4 stage 1 takes the activation,
    and w13 shuffled with gate and up separated, as the weights are."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe

    monkeypatch.setattr(
        rocm_aiter_moe, "_a16wi4_honours_activation", lambda: honours_activation
    )
    monkeypatch.setattr(rocm_aiter_ops, "_MOE_SITUV2", situv2)
    supports = rocm_aiter_moe.AiterInt4Experts._supports_activation
    assert supports(MoEActivation.SITU) is supported


@pytest.mark.parametrize("kind", ["int4", "fp8_block", "w4a4", "triton_w4a8"])
def test_aiter_int4_experts_reject_router_weight_on_input(kind: str):
    """Unsupported modular AITER experts fail closed with NotImplementedError."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        fp8_w8a8_moe_quant_config,
        int4_w4a16_moe_quant_config,
        mxfp4_moe_quant_config,
        mxfp4_mxfp8_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts import (
        aiter_mxfp4_w4a4_moe,
        aiter_mxfp4_w4a8_moe,
        rocm_aiter_moe,
    )

    num_experts, hidden_dim, intermediate_dim, num_tokens = 4, 256, 128, 8
    empty = torch.empty(0)
    cfg = make_dummy_moe_config(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_dim,
    )
    if kind == "int4":
        experts = rocm_aiter_moe.AiterInt4Experts(
            cfg, int4_w4a16_moe_quant_config(empty, empty, block_shape=[0, 32])
        )
    elif kind == "fp8_block":
        experts = rocm_aiter_moe.AiterFp8BlockExperts(
            cfg, fp8_w8a8_moe_quant_config(empty, empty, block_shape=[128, 128])
        )
    elif kind == "w4a4":
        experts = aiter_mxfp4_w4a4_moe.AiterW4A4Experts(
            cfg, mxfp4_moe_quant_config(empty, empty)
        )
    else:
        experts = aiter_mxfp4_w4a8_moe.AiterTritonMxfp4Mxfp8Experts(
            cfg, mxfp4_mxfp8_moe_quant_config(empty, empty)
        )
    hidden_states = torch.zeros(num_tokens, hidden_dim, dtype=torch.bfloat16)
    with (
        mock.patch.object(rocm_aiter_ops, "fused_moe") as fused_moe,
        pytest.raises(NotImplementedError, match="apply_router_weight_on_input"),
    ):
        experts.apply(
            output=torch.empty_like(hidden_states),
            hidden_states=hidden_states,
            w1=empty,
            w2=empty,
            topk_weights=torch.ones(num_tokens, 1),
            topk_ids=torch.zeros(num_tokens, 1, dtype=torch.int32),
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=torch.arange(num_experts, dtype=torch.int32),
            a1q_scale=None,
            a2_scale=None,
            workspace13=empty,
            workspace2=empty,
            expert_tokens_meta=None,
            apply_router_weight_on_input=True,
        )
    fused_moe.assert_not_called()


@pytest.mark.parametrize(
    ("backend", "arch", "activation"),
    [
        ("AITER_MXFP4_BF16", "gfx950", "SWIGLUOAI"),
        ("AITER_MXFP4_BF16", "gfx950", "RELU2_NO_MUL"),
        ("AITER_MXFP4_MXFP8", "gfx950", "SILU"),
        ("AITER_MXFP4_MXFP4", "gfx950", "SILU"),
        ("AITER_TRITON_MXFP4_BF16", "gfx942", "SWIGLUOAI"),
        ("AITER_TRITON_MXFP4_BF16", "gfx950", "SWIGLUOAI"),
        ("AITER_TRITON_MXFP4_BF16", "gfx1250", "SWIGLUOAI"),
        ("AITER_MXFP4_FP8", "gfx950", "SWIGLUOAI"),
        ("AITER_MXFP4_FP8", "gfx1250", "SWIGLUOAI"),
        ("AITER_TRITON_MXFP4_MXFP4", "gfx1250", "SILU"),
        ("AITER_TRITON_MXFP4_MXFP8", "gfx1250", "RELU2_NO_MUL"),
    ],
)
def test_mxfp4_experts_check_accepts_aiter_deployments(
    monkeypatch: pytest.MonkeyPatch, backend: str, arch: str, activation: str
):
    """make_mxfp4_moe_kernel's fail-closed experts check must accept every
    AITER MXFP4 backend on the archs it is deployed on."""
    from dataclasses import replace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        _validate_mxfp4_experts_config,
        backend_to_kernel_cls,
    )

    _fake_rocm_arch(monkeypatch, arch)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", True)
    moe_config = replace(
        make_dummy_moe_config(
            num_experts=128,
            experts_per_token=4,
            hidden_dim=2880,
            intermediate_size=2880,
            activation=MoEActivation[activation],
        ),
        routing_method=RoutingMethodType.Renormalize,
    )
    mxfp4_backend = Mxfp4MoeBackend[backend]
    experts_classes = backend_to_kernel_cls(mxfp4_backend)
    rejections = []
    for experts_cls in experts_classes:
        try:
            _validate_mxfp4_experts_config(experts_cls, moe_config, mxfp4_backend)
        except ValueError as e:
            rejections.append(str(e))
    # A backend may also list EP-only experts (MoRI); one class must accept.
    assert len(rejections) < len(experts_classes), rejections


@pytest.mark.skipif(not on_gfx1250(), reason="gfx1250 ROCm only")
@pytest.mark.parametrize("use_expert_map", [False, True])
def test_aiter_triton_mxfp4_mxfp8_reduce_matches_post_gemm2_hook(
    default_vllm_config, use_expert_map: bool
):
    """Without a `post_gemm2_hook`, AiterTritonMxfp4Mxfp8Experts reduces over
    top-k itself, skipping other ranks' experts, to what a hook reduces from the
    unweighted rows it is handed instead."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        mxfp4_mxfp8_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
        AiterTritonMxfp4Mxfp8Experts,
    )

    _assert_aiter_supported()
    set_random_seed(0)
    num_experts, top_k, hidden, inter, num_tokens = 16, 4, 512, 256, 37
    num_local = num_experts // 2 if use_expert_map else num_experts
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        num_local_experts=num_local,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    layer = torch.nn.Module()
    for name, n, k in (("w13", inter, hidden), ("w2", hidden, inter)):
        # Random FP4 codes; E8M0 scales of 2**-4 keep the activations O(1).
        weight = torch.randint(256, (num_local, n, k // 2), dtype=torch.uint8)
        scale = torch.full((num_local, n, k // 32), 127 - 4, dtype=torch.uint8)
        for suffix, t in (("weight", weight), ("weight_scale", scale)):
            layer.register_parameter(
                f"{name}_{suffix}", torch.nn.Parameter(t.cuda(), requires_grad=False)
            )
    w13, w2, w13_precision, w2_precision, _, _ = (
        AiterTritonMxfp4Mxfp8Experts.prepare_mxfp4_weights(
            layer,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            None,
            None,
            None,
        )
    )
    experts = AiterTritonMxfp4Mxfp8Experts(
        moe_config,
        mxfp4_mxfp8_moe_quant_config(w1_scale=w13_precision, w2_scale=w2_precision),
    )
    expert_map = None
    if use_expert_map:
        # Every other expert is remote.
        expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
        expert_map[::2] = torch.arange(num_local, dtype=torch.int32)
    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.bfloat16).cuda()
    topk_weights = torch.rand(num_tokens, top_k).cuda()
    topk_ids = torch.rand(num_tokens, num_experts).argsort(dim=1)[:, :top_k]
    topk_ids = topk_ids.to(torch.int32).cuda()

    def run() -> torch.Tensor:
        output = torch.full_like(hidden_states, torch.nan)
        experts.apply(
            output=output,
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.RELU2_NO_MUL,
            global_num_experts=num_experts,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(0, device="cuda"),
            workspace2=torch.empty(0, device="cuda"),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return output

    expected = run()

    def reduce_routes(unfinalized, output):
        idx = unfinalized.expanded_idx_to_permuted_idx.long()
        rows = unfinalized.gemm2_permuted[idx.clamp(min=0)].float()
        weights = unfinalized.expert_weights.float() * (idx >= 0)
        output.copy_((rows * weights.unsqueeze(-1)).sum(dim=1))

    experts.post_gemm2_hook = reduce_routes
    actual = run()

    assert torch.isfinite(expected).all()
    assert expected.abs().amax() > 0
    # The hook sums top_k BF16-rounded rows, the kernel sums FP32 ones: allow
    # top_k BF16 ulp of the largest output. A misrouted or unweighted route is
    # off by a row's magnitude.
    ulp = torch.finfo(torch.bfloat16).eps * expected.abs().max().item()
    torch.testing.assert_close(actual, expected, atol=top_k * ulp, rtol=0)


@pytest.mark.skipif(not on_gfx950(), reason="gfx950 ROCm only")
def test_aiter_mxfp4_relu2_selects_bf16_activations(monkeypatch):
    from dataclasses import replace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
        AiterMxfp4Mxfp8Experts,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static

    _assert_aiter_supported()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    _reload_envs()
    rocm_aiter_ops.refresh_env_variables()

    config = make_dummy_moe_config(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=8192,
        intermediate_size=2048,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    supported, reason = AiterMxfp4Experts.is_supported_config(
        AiterMxfp4Experts, config, kMxfp4Static, None, config.activation_format
    )
    assert supported, reason
    supported, reason = AiterMxfp4Mxfp8Experts.is_supported_config(
        AiterMxfp4Mxfp8Experts, config, kMxfp4Static, None, config.activation_format
    )
    assert not supported
    assert reason == "this model or layout keeps its AITER activation policy"
    for moe_config in (
        replace(config, in_dtype=torch.float16),
        replace(config, has_bias=True),
    ):
        supported, reason = AiterMxfp4Experts.is_supported_config(
            AiterMxfp4Experts,
            moe_config,
            kMxfp4Static,
            None,
            moe_config.activation_format,
        )
        assert not supported
        assert reason == "kernel supports ReLU² only with bf16 activations, no bias"


@pytest.mark.skipif(not on_gfx950(), reason="gfx950 ROCm only")
@pytest.mark.parametrize(
    "activation,ref_activation",
    [("SWIGLUOAI", "swigluoai"), ("RELU2_NO_MUL", "relu2")],
)
def test_aiter_fused_moe_mi350_mxfp4_w4a16_accuracy(activation, ref_activation):
    """The gfx950 AITER MXFP4 W4A16 MoE path, on weights in the layout its
    weight preparation produces, should match the dequantized MXFP4
    reference."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
        mxfp4_w4a16_extra_kwargs,
        rocm_aiter_fused_experts,
    )

    _assert_aiter_supported()
    case = _make_aiter_mxfp4_moe_case(
        num_tokens=32,
        hidden_dim=512,
        intermediate_dim=1024,
        num_experts=4,
        topk=2,
        seed=11,
        activation=activation,
    )
    ref_out = ref_moe_forward(
        case.hidden_states,
        case.w1_ref,
        case.w2_ref,
        case.topk_weights,
        case.topk_ids,
        activation=ref_activation,
    )
    out = rocm_aiter_fused_experts(
        hidden_states=case.hidden_states,
        w1=case.w1_kernel,
        w2=case.w2_kernel,
        topk_weights=case.topk_weights,
        topk_ids=case.topk_ids,
        activation=MoEActivation[activation],
        quant_config=case.quant_config,
        moe_config=case.moe_config,
        quant_type=AiterQuantType.BLOCK_1X32,
        expert_mask=None,
        **mxfp4_w4a16_extra_kwargs(case.quant_config, case.moe_config),
    )

    assert out.shape == case.hidden_states.shape
    _assert_close_budget(
        out.float(),
        ref_out.float(),
        label="mi350_mxfp4_w4a16_accuracy",
        atol=0.1,
        rtol=0.1,
        pass_rate=0.99,
        max_violation_factor=2.0,
    )


@pytest.mark.skipif(not on_gfx950(), reason="gfx950 ROCm only")
def test_aiter_fused_moe_mi350_mxfp4_w4a16_determinism():
    """The gfx950 AITER MXFP4 W4A16 MoE path should stay bitwise
    deterministic."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
        mxfp4_w4a16_extra_kwargs,
        rocm_aiter_fused_experts,
    )

    _assert_aiter_supported()
    case = _make_aiter_mxfp4_moe_case(
        num_tokens=8,
        hidden_dim=512,
        intermediate_dim=1024,
        num_experts=4,
        topk=2,
        seed=13,
    )

    def run_mxfp4_moe():
        return rocm_aiter_fused_experts(
            hidden_states=case.hidden_states,
            w1=case.w1_kernel,
            w2=case.w2_kernel,
            topk_weights=case.topk_weights,
            topk_ids=case.topk_ids,
            activation=MoEActivation.SWIGLUOAI,
            quant_config=case.quant_config,
            moe_config=case.moe_config,
            quant_type=AiterQuantType.BLOCK_1X32,
            expert_mask=None,
            **mxfp4_w4a16_extra_kwargs(case.quant_config, case.moe_config),
        )

    _assert_deterministic(run_mxfp4_moe, n_runs=4)


# FP8 group-quant tests ---------------------------------------------------


@pytest.mark.skipif(
    not (on_gfx942() or on_gfx950()),
    reason="gfx942/gfx950 ROCm only",
)
@pytest.mark.parametrize("num_tokens,hidden_dim", [(16, 2048), (64, 4096), (128, 8192)])
def test_aiter_moe_group_fp8_quant_reconstructs_hidden_states(
    num_tokens: int,
    hidden_dim: int,
):
    """The MoE-facing FP8 group-quant helper should reconstruct hidden states
    within the expected FP8 error budget.

    The raw op's shape and standalone roundtrip contracts are covered in
    `tests/kernels/core/test_rocm_aiter_ops.py`. This test keeps the
    representative hidden-state sizes that the fused-MoE path actually cares
    about.
    """
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()
    torch.set_default_device("cuda")
    set_random_seed(1)

    group_size = 128
    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    x_fp8, scales = rocm_aiter_ops.group_fp8_quant(hidden_states, group_size)

    assert x_fp8.shape == hidden_states.shape
    assert scales.shape == (num_tokens, (hidden_dim + group_size - 1) // group_size)
    assert scales.dtype == torch.float32

    scales_expanded = scales.repeat_interleave(group_size, dim=1)[:, :hidden_dim]
    dequantized = x_fp8.float() * scales_expanded

    _assert_group_quant_quality(
        dequantized,
        hidden_states,
        label=f"group_fp8_quant shape=({num_tokens}, {hidden_dim})",
    )


# Kernel accuracy tests ---------------------------------------------------


@pytest.mark.parametrize(
    "num_tokens,hidden_dim,intermediate_dim",
    [
        (16, 512, 1024),
        (128, 2048, 4096),
        (2048, 4096, 11008),
    ],
)
def test_aiter_fused_moe_bf16_accuracy(
    num_tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
):
    """The ROCm AITER fused-MoE BF16 path should match the float32 reference
    on representative shapes."""
    from aiter import ActivationType, QuantType

    _assert_aiter_supported()
    case = _make_moe_case(
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=8,
        topk=2,
        seed=0,
    )
    ref_out = ref_moe_forward(
        case["hidden_states"],
        case["w1"],
        case["w2"],
        case["topk_weights"],
        case["topk_ids"],
        activation="silu",
    )
    out = _run_fused_moe(
        case["hidden_states"],
        case["w1"],
        case["w2"],
        case["topk_weights"],
        case["topk_ids"],
        activation_method=int(ActivationType.Silu),
        quant_method=int(QuantType.No),
    )

    assert out.shape == (num_tokens, hidden_dim)
    _assert_close_budget(
        out.float(),
        ref_out,
        label=f"bf16_accuracy shape=({num_tokens}, {hidden_dim}, {intermediate_dim})",
        atol=0.05,
        rtol=0.0,
    )


def test_aiter_fused_moe_gelu_accuracy():
    """The GELU activation variant should stay aligned with the float32
    reference."""
    from aiter import ActivationType, QuantType

    _assert_aiter_supported()
    case = _make_moe_case(
        num_tokens=32,
        hidden_dim=512,
        intermediate_dim=1024,
        num_experts=4,
        topk=2,
        seed=42,
    )
    ref_out = ref_moe_forward(
        case["hidden_states"],
        case["w1"],
        case["w2"],
        case["topk_weights"],
        case["topk_ids"],
        activation="gelu",
    )
    out = _run_fused_moe(
        case["hidden_states"],
        case["w1"],
        case["w2"],
        case["topk_weights"],
        case["topk_ids"],
        activation_method=int(ActivationType.Gelu),
        quant_method=int(QuantType.No),
    )

    assert out.shape == case["hidden_states"].shape
    _assert_close_budget(
        out.float(),
        ref_out,
        label="gelu_accuracy",
        atol=0.05,
        rtol=0.0,
    )


def test_aiter_fused_moe_determinism():
    """The BF16 fused-MoE kernel should stay bitwise deterministic for the
    same inputs."""
    from aiter import ActivationType, QuantType

    _assert_aiter_supported()
    case = _make_moe_case(
        num_tokens=8,
        hidden_dim=256,
        intermediate_dim=512,
        num_experts=4,
        topk=2,
        seed=2,
    )

    def run_moe():
        return _run_fused_moe(
            case["hidden_states"],
            case["w1"],
            case["w2"],
            case["topk_weights"],
            case["topk_ids"],
            activation_method=int(ActivationType.Silu),
            quant_method=int(QuantType.No),
        )

    _assert_deterministic(run_moe, n_runs=4)


# Routed end-to-end tests -------------------------------------------------


@pytest.mark.parametrize(
    "num_tokens,num_experts,topk",
    [
        (1, 8, 2),
        (16, 8, 2),
        (64, 16, 4),
    ],
)
def test_aiter_fused_moe_end_to_end(
    num_tokens: int,
    num_experts: int,
    topk: int,
):
    """The full router-logits to top-k to fused-MoE path should stay accurate."""
    from aiter import ActivationType, QuantType

    _assert_aiter_supported()
    torch.set_default_device("cuda")
    set_random_seed(7)

    hidden_dim = 512
    intermediate_dim = 1024
    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    w1 = torch.randn(
        num_experts,
        intermediate_dim * 2,
        hidden_dim,
        dtype=torch.bfloat16,
    ) / math.sqrt(hidden_dim)
    w2 = torch.randn(
        num_experts,
        hidden_dim,
        intermediate_dim,
        dtype=torch.bfloat16,
    ) / math.sqrt(intermediate_dim)

    router_logits = torch.randn(num_tokens, num_experts, device="cuda")
    router_probs = torch.softmax(router_logits, dim=-1)
    topk_weights, topk_ids = torch.topk(router_probs, k=topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.float()
    topk_ids = topk_ids.to(torch.int32)

    ref_out = ref_moe_forward(hidden_states, w1, w2, topk_weights, topk_ids)
    out = _run_fused_moe(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation_method=int(ActivationType.Silu),
        quant_method=int(QuantType.No),
    )

    assert out.shape == (num_tokens, hidden_dim)
    assert out.dtype == torch.bfloat16
    _assert_close_budget(
        out.float(),
        ref_out,
        label=f"end_to_end tokens={num_tokens} experts={num_experts} topk={topk}",
        atol=0.05,
        rtol=0.0,
    )


# Arch-specific tests -----------------------------------------------------


@pytest.mark.skipif(
    not (on_gfx942() or on_gfx950()),
    reason="gfx942/gfx950 ROCm only",
)
def test_aiter_fused_moe_mi3xx_bf16_accuracy():
    from aiter import ActivationType, QuantType

    _assert_aiter_supported()
    case = _make_moe_case(
        num_tokens=64,
        hidden_dim=4096,
        intermediate_dim=11008,
        num_experts=8,
        topk=2,
        seed=42,
    )
    ref_out = ref_moe_forward(
        case["hidden_states"],
        case["w1"],
        case["w2"],
        case["topk_weights"],
        case["topk_ids"],
    )
    out = _run_fused_moe(
        case["hidden_states"],
        case["w1"],
        case["w2"],
        case["topk_weights"],
        case["topk_ids"],
        activation_method=int(ActivationType.Silu),
        quant_method=int(QuantType.No),
    )

    _assert_close_budget(
        out.float(),
        ref_out,
        label=(f"mi3xx_bf16_accuracy arch={'gfx942' if on_gfx942() else 'gfx950'}"),
        atol=0.05,
        rtol=0.0,
    )


@pytest.mark.skipif(
    not (on_gfx942() or on_gfx950()),
    reason="gfx942/gfx950 ROCm only",
)
def test_aiter_fused_moe_mi3xx_fp8_accuracy():
    """The MI3xx FP8 per-tensor MoE path should stay within the measured FP8
    error budget."""
    from aiter import ActivationType, QuantType

    from tests.kernels.moe.utils import make_test_weights
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()
    torch.set_default_device("cuda")
    set_random_seed(99)

    num_tokens = 32
    hidden_dim = 512
    intermediate_dim = 1024
    num_experts = 4
    topk = 2

    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16) / 10
    fp8_dtype = current_platform.fp8_dtype()
    (w1_bf16, w1_fp8, w1_scale, _), (w2_bf16, w2_fp8, w2_scale, _) = make_test_weights(
        num_experts,
        intermediate_dim * 2,
        hidden_dim,
        torch.bfloat16,
        torch.float8_e4m3fn,
        per_out_ch_quant=False,
    )
    _, a1_scale = rocm_aiter_ops.per_tensor_quant(hidden_states, fp8_dtype)
    router_logits = torch.randn(num_tokens, num_experts, device="cuda")
    router_probs = torch.softmax(router_logits, dim=-1)
    topk_weights, topk_ids = torch.topk(router_probs, k=topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.float()
    topk_ids = topk_ids.to(torch.int32)

    ref_out = ref_moe_forward(
        hidden_states,
        w1_bf16,
        w2_bf16,
        topk_weights,
        topk_ids,
    )

    w1_shuffled, w2_shuffled = _shuffle_moe_weights(w1_fp8, w2_fp8)
    out = torch.ops.vllm.rocm_aiter_fused_moe(
        hidden_states,
        w1_shuffled,
        w2_shuffled,
        topk_weights,
        topk_ids,
        expert_mask=None,
        activation_method=int(ActivationType.Silu),
        quant_method=int(QuantType.per_Tensor),
        doweight_stage1=False,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
    )

    assert out.shape == hidden_states.shape
    _assert_close_budget(
        out.float(),
        ref_out,
        label=(f"mi3xx_fp8_accuracy arch={'gfx942' if on_gfx942() else 'gfx950'}"),
        atol=0.02,
        rtol=0.0,
        pass_rate=1.0,
        max_violation_factor=1.5,
    )


@pytest.mark.skipif(get_cdna_version() < 4, reason="CDNA4+ ROCm only")
@pytest.mark.parametrize(
    "M,N,K,E,topk",
    [(1, 256, 7168, 16, 6), (83, 512, 512, 8, 2), (1335, 4608, 7168, 2, 1)],
)
def test_aiter_fused_moe_block_fp8_accuracy(M, N, K, E, topk, default_vllm_config):
    """The 128x128 block FP8 MoE path used by `AiterFp8BlockExperts` should
    match the block FP8 reference. AITER keeps the intermediate in fp32 and
    quantizes with torch's rounding, so the reference does the same."""
    from aiter import ActivationType, QuantType

    from tests.kernels.moe.test_block_fp8 import torch_w8a8_block_fp8_moe
    from tests.kernels.moe.utils import make_test_weights
    from tests.kernels.quant_utils import native_per_token_group_quant_fp8

    _assert_aiter_supported()
    torch.set_default_device("cuda")
    set_random_seed(0)

    block_shape = [128, 128]
    a = torch.randn(M, K, dtype=torch.bfloat16) / 10
    (_, w1, w1_s, _), (_, w2, w2_s, _) = make_test_weights(
        E, N, K, torch.bfloat16, torch.float8_e4m3fn, block_shape=block_shape
    )
    router_probs = torch.softmax(torch.randn(M, E), dim=-1)
    topk_weights, topk_ids = torch.topk(router_probs, k=topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)

    ref_out = torch_w8a8_block_fp8_moe(
        a.float(),
        w1,
        w2,
        w1_s,
        w2_s,
        topk_weights,
        topk_ids,
        block_shape,
        quant_fn=native_per_token_group_quant_fp8,
    )

    w1_shuffled, w2_shuffled = _shuffle_moe_weights(w1, w2)
    out = torch.ops.vllm.rocm_aiter_fused_moe(
        a,
        w1_shuffled,
        w2_shuffled,
        topk_weights,
        topk_ids,
        expert_mask=None,
        activation_method=int(ActivationType.Silu),
        quant_method=int(QuantType.per_128x128),
        doweight_stage1=False,
        w1_scale=w1_s,
        w2_scale=w2_s,
    )

    torch.testing.assert_close(out.float(), ref_out, atol=0.035, rtol=0.035)


# SwiGLU clamp tests ------------------------------------------------------
#
# AITER before v0.1.30 accepts `swiglu_limit` for FP8 SiLU experts and drops it
# (ROCm/aiter#7019, ROCm/aiter#7361), so these experts must not run on it.

CLAMP_LIMIT = 10.0


def _make_fp8_clamp_moe(
    scale: str, swiglu_limit: float | None, layer_idx: int = 0
) -> Any:
    """A real MoE layer whose FP8 experts use `scale` weight scales."""
    from tests.quantization.utils import quant_config_args
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    quant_config: Any
    if scale == "block":
        quant_config = Fp8Config(weight_block_size=[128, 128])
    elif scale == "tensor":
        quant_config = Fp8Config()
    else:
        quant_config = OnlineQuantizationConfig(
            quant_config_args(moe="fp8_per_channel_static")
        )
    return FusedMoEFactory(
        num_experts=6,
        top_k=2,
        hidden_size=256,
        intermediate_size=384,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        swiglu_limit=swiglu_limit,
        prefix=f"model.layers.{layer_idx}.mlp.experts",
    )


def _enable_aiter_by_global_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """`VLLM_ROCM_USE_AITER=1` alone: AITER MoE is preferred, not required."""
    from vllm._aiter_ops import rocm_aiter_ops

    _assert_aiter_supported()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.delenv("VLLM_ROCM_USE_AITER_MOE", raising=False)
    _reload_envs()
    rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("moe_backend", ["aiter", "auto", "triton"])
@pytest.mark.parametrize("aiter_clamps", [False, True])
@pytest.mark.parametrize("scale", ["block", "tensor", "channel"])
@override_parallel_groups(SingleRankGroup())
def test_aiter_fp8_moe_selection_needs_swiglu_limit_support(
    scale: str,
    aiter_clamps: bool,
    moe_backend: str,
    monkeypatch: pytest.MonkeyPatch,
    default_vllm_config,
):
    """FP8 experts of a model that sets `swiglu_limit` are served by AITER only
    if its kernels apply the limit. Otherwise `auto` selects another backend
    and an explicit `aiter` is rejected when the layer is built. Experts
    without a limit stay on AITER."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

    _enable_aiter_by_global_toggle(monkeypatch)
    monkeypatch.setattr(
        rocm_aiter_ops,
        "fused_moe_fp8_applies_swiglu_limit",
        classmethod(lambda cls: aiter_clamps),
    )
    default_vllm_config.kernel_config = KernelConfig(moe_backend=moe_backend)

    def selected_backend(swiglu_limit: float | None) -> Fp8MoeBackend:
        moe = _make_fp8_clamp_moe(scale, swiglu_limit, int(swiglu_limit is None))
        return moe.routed_experts.quant_method.fp8_backend

    if moe_backend == "triton":
        assert selected_backend(CLAMP_LIMIT) is Fp8MoeBackend.TRITON
        return
    assert selected_backend(None) is Fp8MoeBackend.AITER
    if aiter_clamps:
        assert selected_backend(CLAMP_LIMIT) is Fp8MoeBackend.AITER
    elif moe_backend == "auto":
        assert selected_backend(CLAMP_LIMIT) is Fp8MoeBackend.TRITON
    else:
        with pytest.raises(ValueError, match=r"SwiGLU clamp.*AITER v0\.1\.30"):
            selected_backend(CLAMP_LIMIT)


@pytest.mark.parametrize("scale", ["block", "tensor"])
@override_parallel_groups(SingleRankGroup())
def test_aiter_env_fp8_moe_applies_swiglu_limit(
    scale: str,
    monkeypatch: pytest.MonkeyPatch,
    default_vllm_config,
    workspace_init,
):
    """With `VLLM_ROCM_USE_AITER=1`, FP8 experts match the clamped reference
    whichever AITER is installed: on AITER if it applies `swiglu_limit`, on
    another backend if it would drop it. Dropping the clamp costs ~290%."""
    from tests.kernels.moe.utils import make_test_weights
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

    _enable_aiter_by_global_toggle(monkeypatch)
    torch.set_default_device("cuda")
    set_random_seed(0)
    moe = _make_fp8_clamp_moe(scale, CLAMP_LIMIT)
    layer = moe.routed_experts

    num_experts, intermediate, hidden = 6, 384, 256
    (w13_ref, w13, w13_scale, _), (w2_ref, w2, w2_scale, _) = make_test_weights(
        num_experts,
        intermediate,
        hidden,
        torch.bfloat16,
        torch.float8_e4m3fn,
        block_shape=[128, 128] if scale == "block" else None,
    )
    scale_name = "weight_scale_inv" if scale == "block" else "weight_scale"
    layer.w13_weight.data.copy_(w13)
    layer.w2_weight.data.copy_(w2)
    for name, value in (("w13", w13_scale), ("w2", w2_scale)):
        assert value is not None
        param = getattr(layer, f"{name}_{scale_name}")
        # Per-tensor w13 holds the expert's scale once per gate/up half.
        value = value.flatten(1).expand(-1, param[0].numel())
        param.data.copy_(value.reshape(param.shape))
    layer.quant_method.process_weights_after_loading(layer)

    # 15x unit inputs put ~65% of the pre-activations beyond the limit.
    num_tokens = 48
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16) * 15
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16)
    with torch.no_grad(), set_forward_context(None, default_vllm_config):
        out = moe(x, router_logits)

    topk_weights, topk_ids = router_logits.float().softmax(-1).topk(2, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    expected = ref_moe_forward(
        x, w13_ref, w2_ref, topk_weights, topk_ids, swiglu_limit=CLAMP_LIMIT
    )
    error = (out.float() - expected).norm() / expected.norm()
    assert float(error) < 0.1, float(error)
    uses_aiter = layer.quant_method.fp8_backend is Fp8MoeBackend.AITER
    assert uses_aiter == rocm_aiter_ops.fused_moe_fp8_applies_swiglu_limit()


# Weight alignment tests --------------------------------------------------
#
# AITER's CK 2stages MoE kernel rejects an intermediate size not divisible by
# its tile width (64 at or below inter_dim 192, 128 above). Some model + TP
# splits land on an unaligned size (e.g. 1792 / TP=8 = 224), so the AITER path
# rounds the intermediate dim up in ``maybe_roundup_sizes`` and allocates the
# weights at the padded size.

ALIGNMENT_HIDDEN = 64
ALIGNMENT_NUM_EXPERTS = 2


def _make_alignment_moe_config(intermediate: int):
    from tests.kernels.moe.utils import make_dummy_moe_config

    return make_dummy_moe_config(
        num_experts=ALIGNMENT_NUM_EXPERTS,
        hidden_dim=ALIGNMENT_HIDDEN,
        intermediate_size=intermediate,
    )


def _make_aiter_method(moe_config):
    """Build the unquantized method with the backend pinned to AITER.

    `select_unquantized_moe_backend` needs a real ROCm + AITER runtime, so
    stub it out and set the backend directly.
    """
    from unittest.mock import patch

    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    with patch(
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"
        ".select_unquantized_moe_backend",
        return_value=(UnquantizedMoeBackend.AITER, None),
    ):
        return UnquantizedFusedMoEMethod(moe_config)


def _roundup(method, moe_config, intermediate):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    return method.maybe_roundup_sizes(
        hidden_size=ALIGNMENT_HIDDEN,
        intermediate_size_per_partition=intermediate,
        act_dtype=moe_config.in_dtype,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    )


@pytest.mark.parametrize(
    ("intermediate", "expected_padded"),
    [
        (64, 64),  # already aligned, untouched
        (96, 128),
        (160, 192),
        (192, 192),  # must stay 192: it is valid and has tuned configs
        (224, 256),  # K2-Horizon-375B at TP=8
        (256, 256),
        (448, 512),  # K2-Horizon-375B at TP=4
        (4096, 4096),
    ],
)
def test_aiter_moe_roundup_pads_intermediate(
    intermediate,
    expected_padded,
    default_vllm_config,
):
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        aiter_moe_intermediate_alignment,
    )

    moe_config = _make_alignment_moe_config(intermediate)
    method = _make_aiter_method(moe_config)

    hidden, padded = _roundup(method, moe_config, intermediate)

    assert padded == expected_padded
    assert hidden == ALIGNMENT_HIDDEN
    # Padding must not move a size across the <= 192 threshold, or the
    # alignment we picked is not the one the kernel dispatches the padded
    # shape to.
    assert aiter_moe_intermediate_alignment(padded) == (
        aiter_moe_intermediate_alignment(intermediate)
    )


@pytest.mark.parametrize("backend_name", ["TRITON", "FLASHINFER_CUTLASS"])
def test_aiter_moe_roundup_is_not_applied_to_other_backends(
    backend_name,
    default_vllm_config,
):
    """Backends with no alignment requirement keep the unaligned size."""
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )

    intermediate = 224
    moe_config = _make_alignment_moe_config(intermediate)
    method = _make_aiter_method(moe_config)
    method.unquantized_backend = UnquantizedMoeBackend[backend_name]

    _, padded = _roundup(method, moe_config, intermediate)

    assert padded == intermediate


@pytest.mark.parametrize("intermediate", [224, 448])
def test_aiter_moe_reload_zeroes_intermediate_padding(
    intermediate,
    monkeypatch,
    default_vllm_config,
):
    """A reload must re-zero pad lanes left dirty in the weight storage.

    The reload writes back only the logical slices, so the pad lanes hold
    garbage (NaN here) that the AITER conversion must zero. Two passes also
    cover reloading into storage that already holds a previous conversion.
    """
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        aiter_moe_intermediate_alignment,
    )

    alignment = aiter_moe_intermediate_alignment(intermediate)
    padded = -(-intermediate // alignment) * alignment
    assert padded != intermediate

    moe_config = _make_alignment_moe_config(intermediate)
    assert moe_config.is_act_and_mul
    method = _make_aiter_method(moe_config)
    # RoutedExperts records the rounded-up size after maybe_roundup_sizes.
    moe_config.intermediate_size_per_partition = padded
    layer = torch.nn.Module()
    layer.moe_config = moe_config

    method.create_weights(
        layer=layer,
        num_experts=ALIGNMENT_NUM_EXPERTS,
        hidden_size=ALIGNMENT_HIDDEN,
        intermediate_size_per_partition=padded,
        params_dtype=torch.float32,
    )

    # Identity shuffle keeps pad lanes sliceable; both stubs need real ROCm.
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized"
        ".rocm_aiter_ops.shuffle_weights",
        lambda w13, w2: (w13, w2),
    )
    monkeypatch.setattr(
        method,
        "_init_moe_kernel",
        lambda _layer: setattr(method, "moe_kernel", MagicMock()),
    )

    up = padded  # up projection starts one padded block into the fused rows

    for _ in range(2):
        gate = torch.randn(ALIGNMENT_NUM_EXPERTS, intermediate, ALIGNMENT_HIDDEN)
        up_proj = torch.randn(ALIGNMENT_NUM_EXPERTS, intermediate, ALIGNMENT_HIDDEN)
        down = torch.randn(ALIGNMENT_NUM_EXPERTS, ALIGNMENT_HIDDEN, intermediate)

        # NaN the pads, then write only the logical slices like the loader.
        layer.w13_weight.data.fill_(float("nan"))
        layer.w2_weight.data.fill_(float("nan"))
        layer.w13_weight.data[:, :intermediate].copy_(gate)
        layer.w13_weight.data[:, up : up + intermediate].copy_(up_proj)
        layer.w2_weight.data[:, :, :intermediate].copy_(down)

        method.process_weights_after_loading(layer)

        w13 = layer.w13_weight
        w2 = layer.w2_weight
        assert torch.equal(w13[:, :intermediate], gate)
        assert torch.equal(w13[:, up : up + intermediate], up_proj)
        assert torch.equal(w2[:, :, :intermediate], down)
        assert torch.all(w13[:, intermediate:up] == 0)
        assert torch.all(w13[:, up + intermediate :] == 0)
        assert torch.all(w2[:, :, intermediate:] == 0)


def _aiter_accepts_intermediate(intermediate: int, num_tokens: int) -> bool:
    """Run the real AITER CK MoE kernel and report whether it dispatched."""
    from aiter import ActivationType, QuantType

    case = _make_moe_case(
        num_tokens=num_tokens,
        hidden_dim=1024,
        intermediate_dim=intermediate,
        num_experts=8,
        topk=2,
        seed=0,
    )
    try:
        _run_fused_moe(
            case["hidden_states"],
            case["w1"],
            case["w2"],
            case["topk_weights"],
            case["topk_ids"],
            activation_method=int(ActivationType.Silu),
            quant_method=int(QuantType.No),
        )
    except RuntimeError:
        return False
    return True


@pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Only test on ROCm with AITER installed and supported",
)
@pytest.mark.parametrize("intermediate", [192, 224, 256])
# With topk=2 and 8 experts, these token counts select block_m 32 / 64 / 128
# respectively (AITER's get_block_size_M, on both 256- and 304-CU parts).
@pytest.mark.parametrize("num_tokens", [1024, 2560, 5120])
def test_aiter_moe_alignment_rule_holds_across_block_m(intermediate, num_tokens):
    """The alignment rule must hold at every reachable `block_m`.

    Stage 1 checks `NPerBlock` and stage 2 `KPerBlock`; both vary with
    `block_m`, so a size validated at one tile size says nothing about the
    others.
    """
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        aiter_moe_intermediate_alignment,
    )

    _assert_aiter_supported()

    alignment = aiter_moe_intermediate_alignment(intermediate)
    padded = -(-intermediate // alignment) * alignment

    assert _aiter_accepts_intermediate(intermediate, num_tokens) == (
        intermediate % alignment == 0
    )
    assert _aiter_accepts_intermediate(padded, num_tokens)
