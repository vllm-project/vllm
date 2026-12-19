# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FA2 split-KV decode must match the paged varlen call it replaces."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

if not current_platform.is_cuda() or not is_fa_version_supported(2):
    pytest.skip("FA2 on CUDA only", allow_module_level=True)

from vllm.v1.attention.backends import flash_attn
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionImpl,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.attention.ops.fa2_split_kv_decode import (
    FA2RecentBlocks,
    FA2SplitKVDecode,
    fa2_packed_gqa_decode,
    fa2_split_kv_decode,
)

BLOCK_SIZE = 16
HEAD_SIZE = 128
DEVICE = torch.device("cuda", torch.accelerator.current_device_index())
NUM_SMS = current_platform.num_compute_units(DEVICE.index)


MAX_NUM_SEQS = 256


def _make_builder(
    num_heads,
    windows,
    query_len,
    spec_config=None,
    fa_versions=(2,),
    alibi=False,
    **attrs,
):
    """A builder stub set up by the real `_init_fa2_split_kv`."""
    defaults = dict(
        use_full_cuda_graph=True,
        dcp_world_size=1,
        num_heads_q=num_heads[0],
        num_heads_kv=num_heads[1],
        block_size=BLOCK_SIZE,
        device=DEVICE,
    )
    builder = SimpleNamespace(**(defaults | attrs))
    alibi_slopes = torch.ones(num_heads[0]) if alibi else None
    layers = {
        f"layer{i}": SimpleNamespace(
            impl=SimpleNamespace(sliding_window=window, alibi_slopes=alibi_slopes)
        )
        for i, window in enumerate(windows)
    }
    vllm_config = SimpleNamespace(
        speculative_config=spec_config,
        num_speculative_tokens=query_len - 1,
        scheduler_config=SimpleNamespace(max_num_seqs=MAX_NUM_SEQS),
    )
    FlashAttentionMetadataBuilder._init_fa2_split_kv(
        builder, set(fa_versions), layers, vllm_config
    )
    return builder


class _Batch:
    """A uniform batch over a shuffled paged KV cache."""

    def __init__(self, num_heads, max_reqs, max_blocks, query_len):
        num_q_heads, num_kv_heads = num_heads
        num_blocks = max_reqs * max_blocks
        shape = (num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE)
        self.key_cache = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        self.value_cache = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        self.block_table = torch.zeros(
            (max_reqs, max_blocks), dtype=torch.int32, device=DEVICE
        )
        self.seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=DEVICE)
        self.query = torch.empty(
            max_reqs * query_len,
            num_q_heads,
            HEAD_SIZE,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        self.output = torch.empty_like(self.query)
        self.query_len = query_len

    def reset(self, seq_lens):
        self.seq_lens.zero_()
        self.seq_lens[: len(seq_lens)] = torch.tensor(seq_lens, dtype=torch.int32)
        num_blocks = self.key_cache.shape[0]
        self.block_table.copy_(
            torch.randperm(num_blocks, device=DEVICE).view(self.block_table.shape)
        )
        self.query.normal_()

    def expected(self, num_reqs, window_left, softcap=0.0, alibi_slopes=None):
        num_tokens = num_reqs * self.query_len
        return flash_attn_varlen_func(
            q=self.query[:num_tokens],
            k=self.key_cache,
            v=self.value_cache,
            max_seqlen_q=self.query_len,
            cu_seqlens_q=torch.arange(
                0, num_tokens + 1, self.query_len, dtype=torch.int32, device=DEVICE
            ),
            max_seqlen_k=int(self.seq_lens.max()),
            seqused_k=self.seq_lens[:num_reqs],
            softmax_scale=HEAD_SIZE**-0.5,
            causal=True,
            window_size=None if window_left < 0 else [window_left, 0],
            block_table=self.block_table[:num_reqs],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            fa_version=2,
        )


def _make_run(batch, path, window_left, softcap=0.0, alibi_slopes=None):
    """The attention call of one layer, cut tables refilled first."""
    max_reqs = batch.seq_lens.shape[0]
    recent = None
    if path != "full":
        recent = FA2RecentBlocks(
            window_left if path == "window" else 0,
            batch.query_len,
            BLOCK_SIZE,
            max_reqs,
            DEVICE,
        )

    def run():
        seq_lens, block_table = batch.seq_lens, batch.block_table
        if recent is not None:
            cut = recent.fill(seq_lens, block_table, batch.query_len)
        if path == "packed":
            fa2_packed_gqa_decode(
                batch.query,
                batch.key_cache,
                batch.value_cache,
                batch.output,
                block_table,
                cut,
                batch.query_len,
                softmax_scale=HEAD_SIZE**-0.5,
                softcap=softcap,
            )
            return
        if path == "window":
            seq_lens, block_table, _ = cut
        fa2_split_kv_decode(
            batch.query,
            batch.key_cache,
            batch.value_cache,
            batch.output,
            seq_lens,
            block_table,
            batch.query_len,
            softmax_scale=HEAD_SIZE**-0.5,
            window_left=window_left,
            alibi_slopes=alibi_slopes,
            softcap=softcap,
        )

    return run


PATHS = [("full", -1), ("window", 255), ("packed", -1)]
# Short lengths leave the packed path an empty prefix before the tail.
SEQ_LENS = [[37], [5, 300, 1029], [2000, 19, 4100]]


def _check(num_heads, seq_lens, query_len, path, window_left, **kwargs):
    torch.manual_seed(0)
    max_blocks = cdiv(max(seq_lens), BLOCK_SIZE) + 2
    batch = _Batch(num_heads, len(seq_lens), max_blocks, query_len)
    batch.reset(seq_lens)
    _make_run(batch, path, window_left, **kwargs)()
    expected = batch.expected(len(seq_lens), window_left, **kwargs)
    torch.testing.assert_close(batch.output, expected, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("path,window_left", PATHS)
@pytest.mark.parametrize("num_heads", [(8, 2), (10, 2), (20, 4), (8, 8)])
@pytest.mark.parametrize("seq_lens", SEQ_LENS)
@pytest.mark.parametrize("query_len", [1, 4])
def test_matches_varlen(path, window_left, num_heads, seq_lens, query_len):
    if path == "packed" and (num_heads[0] == num_heads[1] or query_len == 1):
        pytest.skip("MHA has no group to fold; one token is folded by varlen")
    _check(num_heads, seq_lens, query_len, path, window_left)


@pytest.mark.parametrize("path,window_left", PATHS)
def test_matches_varlen_softcap(path, window_left):
    _check((10, 2), SEQ_LENS[1], 4, path, window_left, softcap=30.0)


@pytest.mark.parametrize("path,window_left", [("full", -1), ("window", 255)])
def test_matches_varlen_alibi(path, window_left):
    alibi_slopes = torch.rand(10, dtype=torch.float32, device=DEVICE)
    _check((10, 2), SEQ_LENS[1], 4, path, window_left, alibi_slopes=alibi_slopes)


@pytest.mark.parametrize("path,window_left", PATHS)
def test_cuda_graph_replay(path, window_left):
    """Replay one graph with new lengths, block tables and seq_len-0 padding."""
    torch.manual_seed(0)
    batch = _Batch((10, 2), max_reqs=4, max_blocks=128, query_len=4)
    batch.reset([64])
    run = _make_run(batch, path, window_left)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for seq_lens in ([2000], [5, 1500], [37, 2048, 700], [2040, 4, 300, 1100]):
        batch.reset(seq_lens)
        graph.replay()
        num_tokens = len(seq_lens) * batch.query_len
        expected = batch.expected(len(seq_lens), window_left)
        output = batch.output[:num_tokens]
        torch.testing.assert_close(output, expected, atol=2e-3, rtol=1e-2)
        assert torch.isfinite(batch.output).all()


@pytest.mark.parametrize(
    "num_heads,windows,query_len,alibi,window_left,width",
    [
        ((10, 2), [(255, 0)], 4, False, 255, 18),  # cdiv(255 + 4 + 15, 16)
        ((10, 2), [(4095, 0), (4095, 0)], 4, False, 4095, 258),
        ((10, 2), [(-1, -1)], 4, False, 0, 2),  # GQA global: the causal tail
        ((10, 2), [(-1, -1)], 1, False, None, None),  # no spec: varlen folds
        ((10, 2), [(-1, -1)], 4, True, None, None),  # ALiBi cannot fold
        ((8, 8), [(-1, -1)], 4, False, None, None),  # MHA cannot fold
        ((10, 2), [(255, 0), (-1, -1)], 4, False, None, None),  # mixed windows
        ((10, 2), [(255, 255)], 4, False, None, None),  # bidirectional window
    ],
)
def test_init_recent_blocks(num_heads, windows, query_len, alibi, window_left, width):
    builder = _make_builder(num_heads, windows, query_len, alibi=alibi)
    assert builder.fa2_decode_query_len == query_len
    if window_left == 0:
        # Folding the group beats varlen at any batch size.
        assert builder.fa2_split_kv_max_reqs == MAX_NUM_SEQS
    else:
        assert builder.fa2_split_kv_max_reqs == (NUM_SMS - 1) // num_heads[0]
    if window_left is None:
        assert builder._fa2_recent is None
    else:
        assert builder._fa2_recent.window_left == window_left
        shape = (builder.fa2_split_kv_max_reqs, width)
        assert builder._fa2_recent.block_table.shape == shape


@pytest.mark.parametrize(
    "case",
    ["not_fa2", "batch_invariant", "adaptive", "piecewise", "dcp", "too_many_heads"],
)
def test_init_disabled(monkeypatch, case):
    spec_config, attrs, num_heads, fa_versions = None, {}, (10, 2), (2,)
    if case == "not_fa2":
        fa_versions = (3,)
    elif case == "batch_invariant":
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    elif case == "adaptive":
        spec_config = SimpleNamespace(enable_adaptive_verification=True)
    elif case == "piecewise":
        attrs["use_full_cuda_graph"] = False
    elif case == "dcp":
        attrs["dcp_world_size"] = 2
    else:
        num_heads = (NUM_SMS, 2)
    builder = _make_builder(num_heads, [(255, 0)], 4, spec_config, fa_versions, **attrs)
    assert builder.fa2_split_kv_max_reqs == 0
    assert builder._fa2_recent is None


@pytest.mark.parametrize(
    "num_reqs,num_tokens,max_query_len,causal,expected",
    [
        (1, 4, 4, True, 4),  # spec-decode verify
        (1, 1, 1, True, 1),  # decode
        (8, 32, 4, True, 4),  # at the request limit
        (9, 36, 4, True, 0),  # too many requests to leave SMs idle
        (2, 5, 4, True, 0),  # mixed query lengths
        (1, 8, 8, True, 0),  # longer than a decode / verify step
        (0, 0, 0, True, 0),  # empty batch
        (1, 4, 4, False, 0),  # non-causal
        (1, 4, 4, "tensor", 0),  # per-request causal
    ],
)
def test_batch_gate(num_reqs, num_tokens, max_query_len, causal, expected):
    if causal == "tensor":
        causal = torch.ones(num_reqs, dtype=torch.int32)
    builder = SimpleNamespace(
        fa2_split_kv_max_reqs=8, fa2_decode_query_len=4, _fa2_recent=None
    )
    split_kv = FlashAttentionMetadataBuilder._fa2_split_kv(
        builder, num_reqs, num_tokens, max_query_len, causal, None, None
    )
    assert (split_kv.query_len if split_kv else 0) == expected


@pytest.mark.parametrize(
    "query_len,window,num_heads,alibi,version,has_recent,capturing,expected",
    [
        (4, -1, (10, 2), False, 2, True, True, "packed"),  # verify, GQA global
        (4, -1, (10, 2), False, 2, False, True, "full"),  # mixed group
        (1, -1, (10, 2), False, 2, True, True, None),  # varlen folds the group
        (1, -1, (8, 8), False, 2, False, True, "full"),  # MHA cannot fold
        (4, -1, (10, 2), True, 2, True, True, "full"),  # ALiBi cannot fold
        (1, 255, (10, 2), False, 2, True, True, "window"),  # sliding window
        (1, 255, (10, 2), False, 2, False, True, None),  # mixed windows
        (4, -1, (10, 2), False, 3, True, True, None),  # not FA2
        (4, -1, (10, 2), False, 2, True, False, None),  # eager or piecewise
        (0, -1, (10, 2), False, 2, True, True, None),  # batch not eligible
    ],
)
def test_layer_path(
    monkeypatch,
    query_len,
    window,
    num_heads,
    alibi,
    version,
    has_recent,
    capturing,
    expected,
):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        flash_attn,
        "fa2_split_kv_decode",
        lambda *args, **kwargs: calls.append(("split", args, kwargs)),
    )
    monkeypatch.setattr(
        flash_attn,
        "fa2_packed_gqa_decode",
        lambda *args, **kwargs: calls.append(("packed", args, kwargs)),
    )
    recent = (torch.ones(2), torch.ones(2, 2), torch.ones(2))
    split_kv = None
    if query_len:
        split_kv = FA2SplitKVDecode(query_len, recent if has_recent else None)
    seq_lens, block_table = torch.ones(3), torch.ones(3, 2)
    metadata = SimpleNamespace(
        fa2_split_kv=split_kv,
        query_start_loc=torch.arange(3),
        seq_lens=seq_lens,
        block_table=block_table,
    )
    impl = SimpleNamespace(
        vllm_flash_attn_version=version,
        sliding_window=(window, 0 if window >= 0 else -1),
        num_heads=num_heads[0],
        num_kv_heads=num_heads[1],
        alibi_slopes=torch.ones(num_heads[0]) if alibi else None,
        scale=1.0,
        logits_soft_cap=0.0,
    )
    ran = FlashAttentionImpl._try_fa2_split_kv(impl, None, None, None, None, metadata)
    assert ran == (expected is not None)
    if expected is None:
        assert not calls
        return
    [(kind, args, _)] = calls
    if expected == "packed":
        assert kind == "packed" and args[5] is recent
    elif expected == "window":
        assert kind == "split" and args[4] is recent[0] and args[5] is recent[1]
    else:
        assert kind == "split"
        assert args[4]._base is seq_lens and args[5]._base is block_table
        assert args[4].shape == (2,) and args[5].shape == (2, 2)
