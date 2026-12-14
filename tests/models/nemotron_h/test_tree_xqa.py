# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check XQA tree masks against ordinary causal decode on each branch."""

import pytest
import torch

from tests.models.nemotron_h.utils import BUSHY, DEVICE, VerifyStep, rel_rms, root_path
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(120)
    ),
    reason="XQA tree verification requires compute capability 12.x",
)
@torch.inference_mode()
def test_xqa_tree_rows_match_causal_paths():
    from vllm.v1.attention.backends.flashinfer import (
        FlashInferDecodeKernel,
        _make_xqa_draft_block_mask,
    )

    step = VerifyStep(BUSHY, prefix_len=3)
    step.query = step.query.bfloat16()
    step.metadata.q_data_type_decode = torch.bfloat16
    decode = step.metadata.decode
    decode.kernel = FlashInferDecodeKernel.XQA
    decode.mask = _make_xqa_draft_block_mask(len(BUSHY), True, DEVICE).unsqueeze(0)
    rows = step.tree_rows()
    for leaf in sorted(set(range(len(BUSHY))) - set(BUSHY)):
        path = root_path(BUSHY, leaf)
        assert rel_rms(rows[path], step.chain_rows(path)) <= 3e-2
