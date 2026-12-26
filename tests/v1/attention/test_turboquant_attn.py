# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Constructor guards for TurboQuant / UltraQuant attention.

Both backends accepted `alibi_slopes` and `logits_soft_cap` and silently
discarded them, so a model that needs either (e.g. BLOOM, which is
ALiBi-only) ran without them and produced silently wrong output. The
constructors now fail fast instead.
"""

import pytest

from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionImpl
from vllm.v1.attention.backends.ultraquant_attn import UltraQuantAttentionImpl


@pytest.mark.parametrize(
    "impl_cls", [TurboQuantAttentionImpl, UltraQuantAttentionImpl]
)
def test_rejects_alibi_slopes(impl_cls):
    with pytest.raises(NotImplementedError, match="does not support ALiBi"):
        impl_cls(8, 64, 0.125, alibi_slopes=[1.0] * 8)


@pytest.mark.parametrize(
    "impl_cls", [TurboQuantAttentionImpl, UltraQuantAttentionImpl]
)
def test_rejects_logits_soft_cap(impl_cls):
    with pytest.raises(
        NotImplementedError, match="does not support logits soft cap"
    ):
        impl_cls(8, 64, 0.125, logits_soft_cap=30.0)
