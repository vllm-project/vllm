# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.models.kimi_k3.amd import linear
from vllm.models.kimi_k3.amd.linear import KimiLinearModel
from vllm.models.kimi_k3.amd.ops import attn_res as attn_res_ops
from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.worker import workspace

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD AttnRes requires ROCm",
)


def _randn_with_row_padding(*shape: int, padding: int = 0) -> torch.Tensor:
    storage = torch.randn(
        *shape[:-1],
        shape[-1] + padding,
        device="cuda",
        dtype=torch.bfloat16,
    )
    return storage[..., : shape[-1]]


def _reference(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    num_blocks: int,
    eps: float,
) -> torch.Tensor:
    hidden_size = prefix.shape[-1]
    values = torch.cat((blocks[:, :num_blocks], prefix.unsqueeze(1)), dim=1)
    keys = F.rms_norm(values, (hidden_size,), norm_weight, eps)
    probs = (keys @ qk_weight).softmax(dim=-1)
    return torch.matmul(probs.unsqueeze(1), values).squeeze(1)


@pytest.mark.parametrize(
    (
        "num_tokens",
        "num_blocks",
        "block_capacity",
        "hidden_size",
        "row_padding",
    ),
    [
        pytest.param(0, 3, 5, 128, 0, id="empty"),
        pytest.param(1, 1, 2, 128, 0, id="decode-single"),
        pytest.param(17, 4, 6, 1024, 7, id="decode-padded"),
        pytest.param(320, 8, 10, 7168, 0, id="prefill-full"),
    ],
)
def test_amd_attn_res_matches_reference(
    num_tokens: int,
    num_blocks: int,
    block_capacity: int,
    hidden_size: int,
    row_padding: int,
) -> None:
    eps = 1e-5
    prefix = _randn_with_row_padding(num_tokens, hidden_size, padding=row_padding)
    blocks = _randn_with_row_padding(
        num_tokens,
        block_capacity,
        hidden_size,
        padding=row_padding,
    )
    norm_weight = 1 + 0.1 * torch.randn(
        hidden_size, device="cuda", dtype=torch.bfloat16
    )
    qk_weight = (
        torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) / hidden_size**0.5
    )
    expected = _reference(
        prefix,
        blocks,
        norm_weight,
        qk_weight,
        num_blocks,
        eps,
    )
    original_prefix = prefix.clone()
    original_blocks = blocks.clone()

    actual = attn_res(
        prefix,
        None,
        blocks,
        norm_weight,
        qk_weight,
        None,
        num_blocks,
        -1,
        eps,
        0.0,
    )

    assert isinstance(actual, torch.Tensor)
    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)
    torch.testing.assert_close(prefix, original_prefix, atol=0, rtol=0)
    torch.testing.assert_close(blocks, original_blocks, atol=0, rtol=0)
    assert actual.shape == prefix.shape
    assert actual.is_contiguous()


@pytest.mark.parametrize(
    (
        "num_tokens",
        "num_blocks",
        "hidden_size",
        "has_delta",
        "write_block",
        "apply_output_norm",
    ),
    [
        pytest.param(1, 0, 128, False, True, True, id="empty-write-norm"),
        pytest.param(7, 1, 1024, True, False, True, id="single-add-norm"),
        pytest.param(17, 5, 7168, True, True, True, id="padded-write-add"),
        pytest.param(3, 8, 7168, True, False, True, id="full-add-norm"),
        pytest.param(320, 4, 7168, True, False, False, id="prefill-add"),
        # Decode shapes of the gfx950 paths: every num_blocks of the model.
        pytest.param(5, 0, 7168, True, True, True, id="decode-nb0"),
        pytest.param(5, 1, 7168, True, True, True, id="decode-nb1-write"),
        pytest.param(5, 1, 7168, False, False, True, id="decode-nb1"),
        pytest.param(12, 2, 7168, True, True, True, id="decode-nb2-write"),
        pytest.param(12, 3, 7168, True, False, True, id="decode-nb3"),
        pytest.param(9, 4, 7168, True, True, True, id="decode-nb4-write"),
        pytest.param(9, 6, 7168, True, True, True, id="decode-nb6-write"),
        pytest.param(9, 7, 7168, False, False, True, id="decode-nb7"),
        pytest.param(255, 8, 7168, True, False, False, id="decode-nb8-no-norm"),
        pytest.param(256, 2, 7168, True, True, True, id="prefill-nb2-write"),
    ],
)
def test_amd_attn_res_fused_contract(
    num_tokens: int,
    num_blocks: int,
    hidden_size: int,
    has_delta: bool,
    write_block: bool,
    apply_output_norm: bool,
) -> None:
    torch.manual_seed(42)
    eps = 1e-5
    output_eps = 2e-5
    block_capacity = 9
    prefix = _randn_with_row_padding(num_tokens, hidden_size, padding=7)
    delta = (
        _randn_with_row_padding(num_tokens, hidden_size, padding=11)
        if has_delta
        else None
    )
    blocks = _randn_with_row_padding(
        num_tokens, block_capacity, hidden_size, padding=13
    )
    norm_weight = 1 + 0.1 * torch.randn(
        hidden_size, device="cuda", dtype=torch.bfloat16
    )
    qk_weight = (
        torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) / hidden_size**0.5
    )
    output_norm_weight = (
        1 + 0.1 * torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
        if apply_output_norm
        else None
    )
    expected_prefix = prefix.clone()
    if delta is not None:
        expected_prefix = expected_prefix + delta
    values = torch.cat(
        (blocks[:, :num_blocks].clone(), expected_prefix.unsqueeze(1)), dim=1
    )
    keys = F.rms_norm(values.float(), (hidden_size,), norm_weight.float(), eps)
    probs = (keys @ qk_weight.float()).softmax(dim=-1)
    expected = torch.matmul(probs.unsqueeze(1), values.float()).squeeze(1)
    if output_norm_weight is not None:
        expected = F.rms_norm(
            expected, (hidden_size,), output_norm_weight.float(), output_eps
        )
    expected = expected.to(prefix.dtype)
    original_blocks = blocks.clone()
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
        eps,
        output_eps,
    )

    assert isinstance(actual, torch.Tensor)
    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)
    torch.testing.assert_close(prefix, expected_prefix, atol=0, rtol=0)
    if write_block:
        original_blocks[:, block_write_idx].copy_(expected_prefix)
    torch.testing.assert_close(blocks, original_blocks, atol=0, rtol=0)
    assert actual.is_contiguous()


@pytest.mark.parametrize(
    "num_tokens,num_blocks,has_delta,write_block",
    [
        (0, 0, False, False),
        (1, 0, True, True),
        (17, 4, True, True),
        (320, 8, False, False),
    ],
)
def test_amd_attn_res_fp8_preserves_prefix_and_quantized_output(
    num_tokens,
    num_blocks,
    has_delta,
    write_block,
    default_vllm_config,
):
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    torch.manual_seed(41)
    hidden_size = 7168
    prefix = _randn_with_row_padding(num_tokens, hidden_size, padding=7)
    delta = _randn_with_row_padding(num_tokens, hidden_size) if has_delta else None
    blocks = _randn_with_row_padding(num_tokens, 9, hidden_size, padding=13)
    norm = 1 + torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
    score = torch.randn_like(norm) / hidden_size**0.5
    out_norm = 1 + torch.randn_like(norm) * 0.1
    ref_prefix, ref_blocks = prefix.clone(), blocks.clone()
    kwargs = dict(
        num_blocks=num_blocks,
        block_write_idx=num_blocks if write_block else -1,
        eps=1e-5,
        output_norm_eps=1e-5,
    )
    reference = attn_res(ref_prefix, delta, ref_blocks, norm, score, out_norm, **kwargs)
    output, scale = attn_res(
        prefix,
        delta,
        blocks,
        norm,
        score,
        out_norm,
        quant_dtype=current_platform.fp8_dtype(),
        **kwargs,
    )
    assert output.dtype == current_platform.fp8_dtype()
    assert scale.shape == (num_tokens, 1)
    if num_tokens:
        # Keep reference rounding independent of Inductor's fused quantization.
        quant = QuantFP8(
            static=False, group_shape=GroupShape.PER_TOKEN, compile_native=False
        )
        ref_output, ref_scale = quant(reference)
        torch.testing.assert_close(scale, ref_scale, atol=1e-7, rtol=1e-6)

        # Floating-point fusion can move values at FP8 rounding midpoints.
        # Bound each change to the adjacent code and bound how often it occurs.
        # Codes are sign-magnitude, so order them by value to keep a step
        # across zero adjacent.
        def ordinal(x: torch.Tensor) -> torch.Tensor:
            code = x.view(torch.uint8).to(torch.int16)
            return torch.where(code >= 0x80, 0x80 - code, code)

        code_delta = (ordinal(output) - ordinal(ref_output)).abs()
        assert code_delta.max().item() <= 1
        assert (code_delta != 0).float().mean().item() < 1e-4
    torch.testing.assert_close(prefix, ref_prefix, atol=0, rtol=0)
    torch.testing.assert_close(blocks, ref_blocks, atol=0, rtol=0)


@pytest.mark.skipif(
    not attn_res_ops._USE_GLUON or envs.VLLM_BATCH_INVARIANT,
    reason="Gluon decode kernels are not enabled",
)
@pytest.mark.parametrize(
    "num_tokens,num_blocks,has_delta,write_block,apply_output_norm",
    [
        (5, 1, True, True, True),
        (64, 1, False, True, True),
        (9, 4, True, True, True),
        (17, 5, True, True, True),
        (9, 6, True, True, True),
        (9, 7, False, False, True),
        (255, 8, True, False, False),
    ],
)
def test_amd_attn_res_gluon_decode_matches_triton(
    monkeypatch,
    num_tokens,
    num_blocks,
    has_delta,
    write_block,
    apply_output_norm,
):
    torch.manual_seed(7)
    hidden_size = 7168
    prefix = _randn_with_row_padding(num_tokens, hidden_size, padding=7)
    delta = (
        _randn_with_row_padding(num_tokens, hidden_size, padding=11)
        if has_delta
        else None
    )
    blocks = _randn_with_row_padding(num_tokens, 9, hidden_size, padding=13)
    norm = 1 + torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
    score = torch.randn_like(norm) / hidden_size**0.5
    out_norm = 1 + torch.randn_like(norm) * 0.1 if apply_output_norm else None
    ref_prefix, ref_blocks = prefix.clone(), blocks.clone()
    args = (norm, score, out_norm, num_blocks, num_blocks if write_block else -1)
    eps = (1e-5, 1e-5 if apply_output_norm else 0.0)

    launched = []
    for name in (
        "_attn_res_kernel",
        "_attn_res_decode_gluon_kernel",
        "_attn_res_nb1_gluon_kernel",
    ):
        kernel = getattr(attn_res_ops, name)

        def run(*a, _run=kernel.run, _name=name, **kw):
            launched.append(_name)
            return _run(*a, **kw)

        monkeypatch.setattr(kernel, "run", run)

    output = attn_res(prefix, delta, blocks, *args, *eps)
    expected_kernel = (
        "_attn_res_nb1_gluon_kernel"
        if num_blocks == 1
        else "_attn_res_decode_gluon_kernel"
    )
    assert launched == [expected_kernel]

    launched.clear()
    monkeypatch.setattr(attn_res_ops, "_USE_GLUON", False)
    reference = attn_res(ref_prefix, delta, ref_blocks, *args, *eps)
    assert launched == ["_attn_res_kernel"]

    torch.testing.assert_close(output, reference, atol=8e-2, rtol=3e-2)
    torch.testing.assert_close(prefix, ref_prefix, atol=0, rtol=0)
    torch.testing.assert_close(blocks, ref_blocks, atol=0, rtol=0)


@pytest.mark.parametrize(
    "matching,requires_unquantized", [(True, False), (False, False), (True, True)]
)
def test_mla_input_quant_requires_all_consumers(matching, requires_unquantized):
    from types import SimpleNamespace

    from torch import nn

    from vllm.model_executor.layers.fusion.quant_activation import (
        expose_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )
    from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper

    attention = object.__new__(KimiK3MultiHeadLatentAttentionWrapper)
    nn.Module.__init__(attention)
    attention.indexer = None
    attention.q_lora_rank = 1536
    attention.fused_qkv_a_proj = nn.Identity()
    attention.g_proj = nn.Identity()
    kernel = SimpleNamespace(
        input_quant_key=lambda: kFp8DynamicTokenSym,
        input_scale_layout=lambda: None,
    )
    expose_input_quant_key(attention.fused_qkv_a_proj, kernel)
    if matching:
        expose_input_quant_key(attention.g_proj, kernel)
    attention.g_proj.requires_unquantized_input = requires_unquantized
    actual = attention.get_input_quant_key()
    assert actual == (
        kFp8DynamicTokenSym if matching and not requires_unquantized else None
    )


# Small so the CPU tests stay cheap; the size itself has no significance.
BANK_TOKENS = 64
HIDDEN = 16


@pytest.fixture
def workspace_manager(monkeypatch):
    """A CPU workspace manager with two DBO micro-batch slots; set ubatch[0]."""
    ubatch = [0]
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: ubatch[0])
    workspace.init_workspace_manager(torch.device("cpu"), num_ubatches=2)
    yield ubatch
    workspace.reset_workspace_manager()


def _model() -> KimiLinearModel:
    model = object.__new__(KimiLinearModel)
    nn.Module.__init__(model)
    model.max_num_batched_tokens = BANK_TOKENS
    return model


def _pass_through_layer(positions, hidden_states, residual, prefix_delta):
    return hidden_states, residual, torch.zeros_like(hidden_states)


@pytest.mark.parametrize(
    "step_tokens",
    [
        pytest.param((1, 17, 40, 41, 63, BANK_TOKENS), id="growing"),
        pytest.param((BANK_TOKENS, 40, 1), id="shrinking"),
        pytest.param((BANK_TOKENS, 1, BANK_TOKENS, 7), id="full-bank-repeats"),
    ],
)
def test_forward_reuses_one_fixed_bank_across_steps(
    workspace_manager, monkeypatch, step_tokens
):
    # Per-step allocations sized by the token count are what piled up; every
    # step's block residual must instead be a view of the same fixed bank.
    model = _model()
    model.config = SimpleNamespace(attn_res_block_size=2, hidden_size=HIDDEN)
    model.start_layer, model.end_layer = 0, 1
    model.layers = [_pass_through_layer]
    # A non-last PP rank returns the block residual it built.
    monkeypatch.setattr(
        linear,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False),
    )

    residuals = []
    for num_tokens in step_tokens:
        out = model.forward(
            None,
            torch.arange(num_tokens),
            None,
            inputs_embeds=torch.randn(num_tokens, HIDDEN),
        )
        assert isinstance(out, IntermediateTensors)
        residuals.append(out["residual"])
    bank = workspace.current_workspace_manager().get_persistent(
        "kimi_k3_attn_res_block_residual", (BANK_TOKENS, 1, HIDDEN), torch.float32
    )
    for num_tokens, residual in zip(step_tokens, residuals):
        assert residual.shape == (num_tokens, 1, HIDDEN)
        assert residual.data_ptr() == bank.data_ptr()


def test_each_dbo_ubatch_slot_keeps_its_own_bank(workspace_manager):
    model = _model()
    hidden_states = torch.empty(BANK_TOKENS, HIDDEN)
    banks = []
    for ubatch in (0, 1):
        workspace_manager[0] = ubatch
        banks.append(model._new_block_residual(hidden_states, num_blocks=2))
    assert banks[0].data_ptr() != banks[1].data_ptr()

    # Once warmed, each slot serves every step from its bank after the lock.
    workspace.current_workspace_manager().lock()
    for ubatch, bank in enumerate(banks):
        workspace_manager[0] = ubatch
        rows = model._new_block_residual(hidden_states[:7], num_blocks=2)
        assert rows.data_ptr() == bank.data_ptr()


def test_block_residual_rejects_steps_past_the_bank(workspace_manager):
    with pytest.raises(AssertionError):
        _model()._new_block_residual(torch.empty(BANK_TOKENS + 1, HIDDEN), num_blocks=2)


def test_block_residual_without_workspace_manager(monkeypatch):
    monkeypatch.setattr(workspace, "_manager", None)
    rows = _model()._new_block_residual(torch.empty(5, HIDDEN), num_blocks=2)
    assert rows.shape == (5, 2, HIDDEN)
