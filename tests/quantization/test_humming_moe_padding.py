# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.model_executor.layers.quantization.utils.humming import moe


class _Platform:
    def __init__(self, *, is_cuda: bool, capability: int | None):
        self._is_cuda = is_cuda
        self._capability = capability

    def is_cuda(self) -> bool:
        return self._is_cuda

    def is_device_capability_family(self, capability: int) -> bool:
        return (
            self._capability is not None and self._capability // 10 == capability // 10
        )


@pytest.mark.parametrize(
    ("is_cuda", "capability", "a_bits", "expected"),
    [
        (True, 120, 16, (128, 64)),
        (True, 120, 8, (128, 64)),
        # 4-bit activations pack two 64-column K blocks per scale vector.
        (True, 120, 4, (128, 128)),
        # The compact layout applies to the whole SM12x family.
        (True, 121, 8, (128, 64)),
        (True, 90, 8, (256, 128)),
        (True, 100, 8, (256, 128)),
        (False, 120, 8, (256, 128)),
    ],
)
def test_humming_moe_padding_multiples(
    monkeypatch, is_cuda, capability, a_bits, expected
):
    monkeypatch.setattr(
        moe, "current_platform", _Platform(is_cuda=is_cuda, capability=capability)
    )

    assert moe._humming_moe_padding_multiples(a_bits) == expected
