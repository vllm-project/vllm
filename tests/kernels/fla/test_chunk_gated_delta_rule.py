# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mid-sequence checkpoints of the FLA chunked gated delta rule.

Align-mode prefix caching stores these snapshots as the state of a cache block
inside the prefill, so a wrong one is served silently on a later prefix hit.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from vllm.triton_utils import triton
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a GPU",
)

NUM_K_HEADS, NUM_V_HEADS, HEAD_DIM = 2, 4, 128


def _run(inputs, seq_lens, *, output_final_state=True, **kwargs):
    q, k, v, g, beta = inputs
    cu_seqlens = torch.tensor([0, *seq_lens]).cumsum(0).to(torch.int32)
    return chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        **kwargs,
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_checkpoints_are_states_at_their_offsets(
    state_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row n of the buffer is sequence n's final state cut at its offset.

    Only offsets on the 64-token chunk grid strictly inside a sequence are
    stored: 0 means none, 128 is the whole 128-token sequence and 100 is off
    the grid, and their rows are left untouched. Storing checkpoints leaves the
    outputs and final states unchanged.
    """
    torch.set_default_device(current_platform.device_type)
    set_random_seed(0)
    seq_lens = [300, 50, 257, 128, 200, 192]
    offsets = [128, 0, 256, 128, 100, 64]
    stored = [0, 2, 5]
    num_tokens = sum(seq_lens)
    q, k = (
        F.normalize(
            torch.randn(1, num_tokens, NUM_K_HEADS, HEAD_DIM), dim=-1
        ).bfloat16()
        for _ in range(2)
    )
    v = torch.randn(1, num_tokens, NUM_V_HEADS, HEAD_DIM).bfloat16()
    g = F.logsigmoid(torch.randn(1, num_tokens, NUM_V_HEADS))
    beta = torch.sigmoid(torch.randn(1, num_tokens, NUM_V_HEADS))
    inputs = (q, k, v, g, beta)
    initial_state = 0.1 * torch.randn(len(seq_lens), NUM_V_HEADS, HEAD_DIM, HEAD_DIM)
    initial_state[2] = 0

    snapshots = torch.full_like(initial_state, 7.0, dtype=state_dtype)
    o, final_state = _run(
        inputs,
        seq_lens,
        initial_state=initial_state,
        checkpoint_state=snapshots,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
    )

    autotuner = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    monkeypatch.setattr(autotuner, "configs", [autotuner.best_config])
    monkeypatch.setattr(autotuner, "cache", {})
    monkeypatch.setattr(autotuner, "cache_results", False)
    o_ref, final_ref = _run(inputs, seq_lens, initial_state=initial_state)
    torch.testing.assert_close(o, o_ref, atol=0, rtol=0)
    torch.testing.assert_close(final_state, final_ref, atol=0, rtol=0)
    skipped = [i for i in range(len(seq_lens)) if i not in stored]
    assert (snapshots[skipped] == 7.0).all()
    starts = [0, *torch.tensor(seq_lens).cumsum(0).tolist()]
    for i in stored:
        start, offset = starts[i], offsets[i]
        _, expected = _run(
            tuple(x[:, start : start + offset] for x in inputs),
            [offset],
            initial_state=initial_state[i : i + 1],
        )
        torch.testing.assert_close(
            snapshots[i], expected[0].to(state_dtype), atol=0, rtol=0
        )


def test_checkpoints_reject_a_noncontiguous_output_buffer():
    """Checkpoint writes must reach the caller's output buffer."""
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 128, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 128, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 128, NUM_V_HEADS)
    snapshots = torch.empty(1, NUM_V_HEADS, HEAD_DIM, HEAD_DIM + 8)[..., :HEAD_DIM]
    with pytest.raises(ValueError, match="contiguous"):
        _run(
            (q, q, v, g, g),
            [128],
            checkpoint_state=snapshots,
            checkpoint_offsets=torch.tensor([64], dtype=torch.int32),
        )


def test_offset_checkpoint_metadata_reuses_warmed_kernel(monkeypatch):
    """A decode prefix makes the prefill metadata an offset view."""
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 257, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 257, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 257, NUM_V_HEADS)
    metadata = {
        "cu_seqlens": torch.tensor([0, 257], dtype=torch.int32),
        "checkpoint_offsets": torch.tensor([128], dtype=torch.int32),
    }
    snapshots = torch.empty(1, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)

    def run():
        return chunk_gated_delta_rule(
            q, q, v, g, g, checkpoint_state=snapshots, **metadata
        )

    expected, _ = run()
    expected_snapshot = snapshots.clone()
    for name, tensor in metadata.items():
        view = tensor.new_empty(tensor.numel() + 1)[1:]
        view.copy_(tensor)
        metadata[name] = view
    compiled = []

    def record_compile(**kwargs):
        compiled.append(getattr(kwargs.get("fn"), "name", None))

    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", record_compile)
    actual, _ = run()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(snapshots, expected_snapshot, atol=0, rtol=0)
    assert "chunk_gated_delta_rule_fwd_kernel_h_blockdim64" not in compiled


@pytest.mark.parametrize(
    "state_dtype,indices_dtype",
    [(torch.float32, torch.int32), (torch.bfloat16, torch.int64)],
)
@torch.inference_mode()
def test_inplace_state_matches_gather_and_scatter(state_dtype, indices_dtype):
    torch.set_default_device(current_platform.device_type)
    set_random_seed(0)
    seq_lens = [89, 73, 67]
    num_tokens = sum(seq_lens)
    q, k = (
        F.normalize(
            torch.randn(1, num_tokens, NUM_K_HEADS, HEAD_DIM), dim=-1
        ).bfloat16()
        for _ in range(2)
    )
    v = torch.randn(1, num_tokens, NUM_V_HEADS, HEAD_DIM).bfloat16()
    g = torch.full((1, num_tokens, NUM_V_HEADS), -0.01)
    beta = torch.rand_like(g)
    state = 0.05 * torch.randn(5, 2, NUM_V_HEADS, HEAD_DIM, HEAD_DIM, dtype=state_dtype)
    pool = state[:, 0]
    expected_pool = pool.clone()
    indices = torch.tensor([4, 3, 1, 2, NULL_BLOCK_ID, 3], dtype=indices_dtype)[::2]
    has_initial_state = torch.tensor([True, True, False, False, True, False])[::2]
    offsets = torch.tensor([64, 0, 64, 0, 64, 0], dtype=torch.int32)[::2]
    checkpoints = torch.full((3, *pool.shape[1:]), 7, dtype=state_dtype)
    expected_checkpoints = torch.full_like(checkpoints, 7)
    o, final_state = _run(
        (q, k, v, g, beta),
        seq_lens,
        initial_state=pool,
        ssm_state_indices=indices,
        has_initial_state=has_initial_state,
        checkpoint_state=checkpoints,
        checkpoint_offsets=offsets,
    )
    o_ref, final_ref = _run(
        (q, k, v, g, beta),
        seq_lens,
        initial_state=gather_initial_states(
            expected_pool, indices, has_initial_state & (indices != NULL_BLOCK_ID)
        ),
        checkpoint_state=expected_checkpoints,
        checkpoint_offsets=offsets.contiguous(),
    )
    scatter_states(expected_pool, final_ref, indices)
    assert final_state is pool
    torch.testing.assert_close(o, o_ref)
    torch.testing.assert_close(pool[[4, 1]], expected_pool[[4, 1]])
    untouched = [NULL_BLOCK_ID, 2, 3]
    assert torch.equal(pool[untouched], expected_pool[untouched])
    torch.testing.assert_close(checkpoints, expected_checkpoints)


@torch.inference_mode()
def test_offset_inplace_state_metadata_reuses_warmed_kernel(monkeypatch):
    torch.set_default_device(current_platform.device_type)
    set_random_seed(0)
    q = F.normalize(torch.randn(1, 7, NUM_K_HEADS, HEAD_DIM), dim=-1).bfloat16()
    v = torch.randn(1, 7, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.full((1, 7, NUM_V_HEADS), -0.01)
    beta = torch.full_like(g, 0.5)
    seed = torch.randn(3, NUM_V_HEADS, HEAD_DIM, HEAD_DIM) * 0.1
    indices = torch.tensor([1, 2], dtype=torch.int32)
    has_initial_state = torch.tensor([False, True])

    def run(pool, indices, has_initial_state):
        return _run(
            (q, q, v, g, beta),
            [3, 4],
            initial_state=pool,
            ssm_state_indices=indices,
            has_initial_state=has_initial_state,
        )

    pool = seed.clone()
    expected, _ = run(pool, indices, has_initial_state)
    offset_indices = indices.new_empty(4)[1::2]
    offset_flags = has_initial_state.new_empty(4)[1::2]
    offset_indices.copy_(indices)
    offset_flags.copy_(has_initial_state)
    padded = pool.new_empty(3, 2, *pool.shape[1:])[:, 0]
    padded.copy_(seed)
    compiled = []

    def record_compile(**kwargs):
        compiled.append(getattr(kwargs.get("fn"), "name", None))

    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", record_compile)
    actual, _ = run(padded, offset_indices, offset_flags)
    assert torch.equal(actual, expected)
    assert torch.equal(padded, pool)
    assert not compiled


@pytest.mark.parametrize(
    "output_final_state", [False, True], ids=["read_only", "write"]
)
@torch.inference_mode()
def test_inplace_state_expanded_pool(output_final_state):
    torch.set_default_device(current_platform.device_type)
    q = torch.full((1, 2, NUM_K_HEADS, HEAD_DIM), 0.125, dtype=torch.bfloat16)
    v = torch.ones(1, 2, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 2, NUM_V_HEADS)
    inputs = (q, q, v, g, g)
    row = torch.ones(1, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)
    pool = row.expand(3, -1, -1, -1)
    kwargs = dict(
        initial_state=pool,
        ssm_state_indices=torch.tensor([1, 2], dtype=torch.int32),
        has_initial_state=torch.tensor([False, True]),
        output_final_state=output_final_state,
    )

    if output_final_state:
        with pytest.raises(ValueError, match="overlap"):
            _run(inputs, [1, 1], **kwargs)
    else:
        actual, final_state = _run(inputs, [1, 1], **kwargs)
        expected, _ = _run(
            inputs,
            [1, 1],
            initial_state=torch.cat((torch.zeros_like(row), row)),
            output_final_state=False,
        )
        assert final_state is None
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (pool == 1).all()


@torch.inference_mode()
def test_oversized_core_attn_out_writes_in_place():
    torch.set_default_device(current_platform.device_type)
    q = torch.full((1, 1, NUM_K_HEADS, HEAD_DIM), 0.125, dtype=torch.bfloat16)
    v = torch.ones(1, 1, NUM_V_HEADS, HEAD_DIM, dtype=q.dtype)
    g = torch.zeros(1, 1, NUM_V_HEADS)
    inputs = (q, q, v, g, torch.ones_like(g))
    out_buffer = torch.full((2, NUM_V_HEADS, HEAD_DIM), 7, dtype=q.dtype)

    expected, _ = _run(inputs, [1], output_final_state=False)
    actual, _ = _run(inputs, [1], output_final_state=False, core_attn_out=out_buffer)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.data_ptr() == out_buffer[0].data_ptr()
    assert torch.equal(out_buffer[0], expected[0, 0])
    assert (out_buffer[1] == 7).all()


@pytest.mark.parametrize(
    "stride,dtype,device,numel_offset,error",
    [
        (2, torch.bfloat16, None, 0, "contiguous"),
        (1, torch.float32, None, 0, "dtype"),
        (1, torch.bfloat16, "cpu", 0, "device"),
        (1, torch.bfloat16, None, -1, "too small"),
    ],
)
@torch.inference_mode()
def test_inplace_state_rejects_invalid_core_attn_out(
    stride, dtype, device, numel_offset, error
):
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 1, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 1, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 1, NUM_V_HEADS)
    pool = torch.ones(2, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)
    before = pool.clone()
    out_size = v.numel() + numel_offset
    out = torch.empty(out_size * stride, dtype=dtype, device=device)[::stride]
    with pytest.raises(ValueError, match=f"core_attn_out.*{error}"):
        _run(
            (q, q, v, g, g),
            [1],
            initial_state=pool,
            ssm_state_indices=torch.tensor([1], dtype=torch.int32),
            has_initial_state=torch.tensor([False]),
            core_attn_out=out,
        )
    assert torch.equal(pool, before)


@pytest.mark.parametrize("missing", ["ssm_state_indices", "has_initial_state", None])
@torch.inference_mode()
def test_inplace_state_rejects_invalid_inputs(missing):
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 1, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 1, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 1, NUM_V_HEADS)
    pool = torch.empty(2, NUM_V_HEADS, HEAD_DIM, HEAD_DIM + 8)[..., :HEAD_DIM]
    metadata = {
        "ssm_state_indices": torch.tensor([1], dtype=torch.int32),
        "has_initial_state": torch.tensor([True]),
    }
    if missing is not None:
        metadata.pop(missing)
    with pytest.raises(ValueError, match="go together" if missing else "contiguous"):
        _run((q, q, v, g, g), [1], initial_state=pool, **metadata)
