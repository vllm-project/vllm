# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSA indexer top-k under sparse_indexer_topk_backend="deep_select" (and
its deprecated alias "trtllm_gvr2") must be exact AND deterministic: the same
BF16 logits give the same column set in the same order on every call.

BF16 logits tie at the top-2048 cutoff on almost every long-context row, and the
sparse MLA is order-sensitive, so a top-k that resolves ties or emits rows in a
different order per call makes identical steps differ (decode rows of a short P
step and long-prefix prefill chunks alike).
"""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform.is_device_capability_family(100),
    reason="BF16 DeepGEMM logits / DeepSelect target SM10x",
)

K = 2048


def _require_deep_select():
    from vllm.model_executor.layers.indexer_topk import deep_select_built

    if not deep_select_built():
        pytest.skip("vllm._deepselect_C is not built")


def _sorted_scores(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    v = x.float().gather(1, idx.long().clamp(min=0))
    return v.masked_fill(idx < 0, float("-inf")).sort(dim=1, descending=True).values


def _decode_logits(
    batch: int, next_n: int, context: int, kind: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 decode logits of `batch` requests x `next_n` rows at `context`
    tokens (row ends context - next_n + 1 .. context), DeepGEMM's 1024 B row
    stride, and the (B, next_n) per-row ends of native spec decode."""
    torch.manual_seed(batch * 7 + next_n + context)
    ends = context - next_n + 1 + torch.arange(next_n, dtype=torch.int32)
    ends = ends.repeat(batch, 1).cuda()
    cols = (context + 511) // 512 * 512
    x = torch.randn(batch * next_n, cols, device="cuda") * 3
    if kind == "zero_prefix":
        x[:, : context - 64] = 0.0  # zero KV: the prefix scores all tie at 0
    return x.to(torch.bfloat16), ends.contiguous()


@pytest.mark.parametrize("backend", ["deep_select", "trtllm_gvr2"])
@pytest.mark.parametrize(
    "batch,next_n,context,kind",
    [
        (1, 1, 4096, "random"),
        (1, 2, 65536, "random"),
        (1, 4, 262144, "random"),
        (4, 4, 16384, "random"),
        (2, 3, 16384, "zero_prefix"),
    ],
)
@torch.inference_mode()
def test_deep_select_decode_topk_is_deterministic(
    backend, batch, next_n, context, kind
):
    from vllm.config import KernelConfig
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    _require_deep_select()
    configured = KernelConfig(sparse_indexer_topk_backend=backend)
    resolved = configured.sparse_indexer_topk_backend
    assert resolved == "deep_select"
    x, ends = _decode_logits(batch, next_n, context, kind)
    rows = batch * next_n
    topk = get_indexer_topk(resolved)
    outs = []
    for _ in range(4):
        out = torch.full((rows, K), -2, dtype=torch.int32, device="cuda")
        topk(x, ends, next_n, out, K, context)
        outs.append(out)
    torch.accelerator.synchronize()
    for out in outs[1:]:
        assert torch.equal(out, outs[0]), (
            f"{int((out != outs[0]).any(1).sum())} of {rows} rows differ between "
            "two calls on the same logits"
        )
    # Exact: every row keeps K columns below its end, the row's top-K scores.
    assert bool((outs[0] >= 0).all())
    assert bool((outs[0] < ends.view(-1, 1)).all())
    col = torch.arange(x.shape[1], device="cuda")[None, :]
    masked = x.float().masked_fill(col >= ends.view(-1, 1), float("-inf"))
    ref = torch.sort(masked, dim=1, descending=True, stable=True).indices[:, :K]
    torch.testing.assert_close(
        _sorted_scores(x, outs[0]), _sorted_scores(masked, ref.int()), atol=0, rtol=0
    )


def _prefill_logits(
    rows: int, prefix: int, kind: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """A chunk of `rows` queries over a `prefix`-token cached context plus their
    causal new tokens; DeepGEMM's 1024 B row stride."""
    torch.manual_seed(rows + prefix)
    ends = prefix + 1 + 8 * torch.arange(rows, dtype=torch.int32, device="cuda")
    cols = (int(ends.max()) + 511) // 512 * 512
    x = torch.randn(rows, cols, device="cuda") * 3
    if kind == "zero_prefix":
        x[:, :prefix] = 0.0  # zero KV: every prefix score ties at 0
    col = torch.arange(cols, device="cuda")[None, :]
    x = x.masked_fill(col >= ends[:, None].long(), float("-inf"))
    return x.to(torch.bfloat16).contiguous(), ends.contiguous()


@pytest.mark.parametrize(
    "rows,prefix,kind",
    [(2048, 98304, "random"), (2048, 98304, "zero_prefix"), (512, 16384, "random")],
)
@pytest.mark.parametrize("dcp_world_size", [1, 8])
@torch.inference_mode()
def test_deep_select_prefill_topk_is_deterministic(rows, prefix, kind, dcp_world_size):
    """The prefill path the indexer takes for "deep_select" (with or without
    DCP): DeepSelect on the BF16 logits, then the -1 mask past each row end."""
    from vllm.model_executor.layers.indexer_topk import (
        deep_select_topk,
        get_indexer_topk,
    )

    _require_deep_select()
    x, ends = _prefill_logits(rows, prefix, kind)
    assert get_indexer_topk("deep_select").prefill_takes_bf16_logits(
        x, K, dcp_world_size
    )
    outs = []
    for _ in range(4):
        out = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
        deep_select_topk(x, K, end=ends, output_idx=out, mask_out_of_range=True)
        outs.append(out)
    torch.accelerator.synchronize()
    for out in outs[1:]:
        assert torch.equal(out, outs[0]), (
            f"{int((out != outs[0]).any(1).sum())} of {rows} rows differ between "
            "two calls on the same logits"
        )
    ref = torch.sort(x.float(), dim=1, descending=True, stable=True).indices[:, :K]
    torch.testing.assert_close(
        _sorted_scores(x, outs[0]), _sorted_scores(x, ref.int()), atol=0, rtol=0
    )
