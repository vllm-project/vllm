# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op


@pytest.mark.parametrize(
    "tags", [(), (torch.Tag.cudagraph_unsafe,)], ids=["untagged", "non_layout_tag"]
)
def test_custom_op_preserves_eager_strides(tags, use_fresh_inductor_cache):
    """A custom op without a layout tag must see the same strides as in eager."""

    def get_strides(key: torch.Tensor) -> torch.Tensor:
        return torch.tensor(key.stride(), device=key.device)

    def fake_get_strides(key: torch.Tensor) -> torch.Tensor:
        return key.new_empty((key.ndim,), dtype=torch.int64)

    with torch.library._scoped_library("vllm", "FRAGMENT") as lib:
        direct_register_custom_op(
            "test_eager_strides",
            get_strides,
            fake_impl=fake_get_strides,
            target_lib=lib,
            tags=tags,
        )

        def forward(key):
            # RoPE works in head-major order. The KV-cache op expects token-major
            # strides even when Inductor can fuse the transposes into the add.
            rotated = key.transpose(0, 1) + 1
            return torch.ops.vllm.test_eager_strides(rotated.transpose(0, 1))

        key = torch.ones(64, 8, 128, device=current_platform.device_type)
        expected = forward(key)
        actual = torch.compile(forward, fullgraph=True, dynamic=True)(key)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
