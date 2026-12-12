# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer CuTe-DSL KDA decode/prefill require 16-byte aligned contiguous
`state_indices` tensors (TVM-FFI alignment check)."""

import pytest
import torch

from vllm.models.glm5next.common import kda as glm5_kda


def test_aligned_contiguous_state_indices_helper():
    aligned = torch.arange(8, dtype=torch.int32)
    assert aligned.data_ptr() % 16 == 0
    # Already contiguous and 16-byte aligned: zero-copy fast path.
    out = glm5_kda._aligned_contiguous_state_indices(aligned)
    assert out is aligned

    # Contiguous but 4-byte offset (data_ptr % 16 == 4): must clone/realign.
    misaligned = aligned[1:]
    assert misaligned.is_contiguous()
    assert misaligned.data_ptr() % 16 != 0
    fixed_misaligned = glm5_kda._aligned_contiguous_state_indices(misaligned)
    assert fixed_misaligned.is_contiguous()
    assert fixed_misaligned.data_ptr() % 16 == 0
    assert torch.equal(fixed_misaligned, misaligned)

    # Strided column-0 view of a multi-column block table: must copy/realign.
    strided = torch.arange(24, dtype=torch.int32).view(8, 3)[:, 0]
    assert not strided.is_contiguous()
    fixed_strided = glm5_kda._aligned_contiguous_state_indices(strided)
    assert fixed_strided.is_contiguous()
    assert fixed_strided.data_ptr() % 16 == 0
    assert torch.equal(fixed_strided, strided)


@pytest.mark.parametrize("packed", [False, True], ids=["direct", "packed"])
@pytest.mark.parametrize("layout", ["misaligned", "strided"])
def test_flashinfer_decode_enforces_aligned_contiguous_state_indices(
    monkeypatch, packed: bool, layout: str
):
    """`_flashinfer_decode` always passes a contiguous 16-byte aligned
    `state_indices` tensor to FlashInfer's direct and packed decode kernels."""
    layer = object.__new__(glm5_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer._fi_conv_weight = torch.zeros((3, 4, 16))
    layer._fi_norm_weight = torch.ones((128,))
    layer.A_log = torch.zeros((4,))
    layer.dt_bias = torch.zeros((16,))
    layer.kda_lower_bound = -5.0
    layer.o_norm = type("_Norm", (), {"eps": 1e-6})()

    if packed:
        base = torch.arange(16, dtype=torch.int32)
        if layout == "misaligned":
            # 1-element shift breaks 16-byte alignment while staying contiguous.
            state_indices = base[1:13].view(4, 3)
            assert state_indices.is_contiguous()
            assert state_indices.data_ptr() % 16 != 0
        else:
            state_indices = torch.arange(24, dtype=torch.int32).view(4, 6)[:, :3]
            assert not state_indices.is_contiguous()
        qsl = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)
        accepted = torch.ones(4, dtype=torch.int32)
    else:
        if layout == "misaligned":
            state_indices = torch.arange(9, dtype=torch.int32)[1:]
            assert state_indices.is_contiguous()
            assert state_indices.data_ptr() % 16 != 0
        else:
            state_indices = torch.arange(24, dtype=torch.int32).view(8, 3)[:, 0]
            assert not state_indices.is_contiguous()
        qsl = None
        accepted = None

    captured: dict[str, torch.Tensor] = {}

    def fake_kernel(*, state_indices: torch.Tensor, **kwargs):
        assert state_indices.is_contiguous(), "state_indices must be contiguous"
        assert state_indices.data_ptr() % 16 == 0, (
            f"state_indices misaligned: {state_indices.data_ptr() % 16}"
        )
        captured["state_indices"] = state_indices

    target_name = (
        "flashinfer_packed_fused_kda_decode"
        if packed
        else "flashinfer_fused_kda_decode"
    )
    monkeypatch.setattr(glm5_kda, target_name, fake_kernel)

    layer._flashinfer_decode(
        x=torch.zeros((8, 16)),
        conv_state=torch.zeros((8, 16, 3)),
        raw_gate=torch.zeros((1, 8, 4, 128)),
        raw_beta=torch.zeros((1, 8, 4)),
        state_indices=state_indices,
        state=torch.zeros((8, 4, 128, 128)),
        output_gate=torch.zeros((8, 4, 128)),
        output=torch.zeros((1, 8, 4, 128)),
        query_start_loc=qsl,
        num_accepted_tokens=accepted,
    )
    assert "state_indices" in captured
    assert torch.equal(captured["state_indices"], state_indices)
