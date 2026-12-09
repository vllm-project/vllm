# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DecoderReplayLayers runs the replay layers on the forward's replay batch."""

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import CompilationConfig, CUDAGraphMode, LoRAConfig
from vllm.config.kernel import FLASHINFER_MOE_EP_BACKENDS, NATIVE_MEGA_MOE_BACKENDS
from vllm.distributed.parallel_state import GraphCaptureContext
from vllm.forward_context import (
    BatchDescriptor,
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.lora.layers import LoRAMapping
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
    DecoderReplayCudaGraphManager,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu import cudagraph_utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEVICE = torch.device("cuda")
NUM_TOKENS = 401
HC, HIDDEN = 2, 3
# decode (1 token), trimmed prefill (300 of 300), untrimmed prefill (100 of 300)
WINDOW = 128
REPLAY_ROWS = [0, *range(301 - WINDOW, 301), *range(301, 401)]


def _context(metadata):
    return ForwardContext(
        no_compile_layers={},
        attn_metadata=metadata,
        slot_mapping={},
        is_padding=torch.zeros(NUM_TOKENS, dtype=torch.bool, device=DEVICE),
    )


def _set_replay_batch(layers, rows, metadata):
    layers.replay_batch = ReplayBatch(
        torch.tensor(rows, device=DEVICE),
        ForwardContext(no_compile_layers={}, attn_metadata=metadata, slot_mapping={}),
    )


def _states(num_tokens: int):
    """(hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual),
    shaped as the model's: hidden states [T, H], mixes [T, HC], residual [T, HC, H]."""
    hidden = torch.arange(num_tokens, device=DEVICE, dtype=torch.float32)
    hidden = hidden[:, None].expand(num_tokens, HIDDEN).contiguous()
    mix = hidden[:, :HC].contiguous()
    residual = hidden[:, None, :].expand(num_tokens, HC, HIDDEN).contiguous()
    return (
        hidden,
        torch.arange(num_tokens, device=DEVICE),
        None,
        mix + 1,
        mix + 2,
        mix + 3,
        residual,
    )


def test_run_gathers_states():
    """Every row's KV is written first; the layers then run on the replay rows."""
    seen = {}

    def run_layers(hidden_states, positions, input_ids, pre_mix, post, res, residual):
        seen["hidden_states"] = hidden_states.clone()
        replay_context = get_forward_context()
        seen["attn_metadata"] = replay_context.attn_metadata
        seen["is_padding"] = replay_context.is_padding
        return residual, pre_mix

    write_batch_kv = MagicMock()
    layers = DecoderReplayLayers(WINDOW, run_layers, write_batch_kv, set(), "swa")
    states = _states(NUM_TOKENS)
    hidden, residual = states[0], states[-1]
    full, sub = object(), object()
    _set_replay_batch(layers, REPLAY_ROWS, sub)
    context = _context(full)
    with override_forward_context(context):
        outputs = layers(*states)
        assert get_forward_context() is context

    write_batch_kv.assert_called_once_with(*states)
    rows = torch.tensor(REPLAY_ROWS, device=DEVICE)
    assert torch.equal(seen["hidden_states"], hidden[rows])
    assert seen["attn_metadata"] is sub and seen["is_padding"] is None
    assert len(outputs) == 2 and outputs[0].shape == residual.shape
    assert torch.equal(outputs[0][rows], residual[rows])
    assert outputs[0][1:173].abs().sum() == 0


def test_parts_run_in_order_under_their_contexts():
    """A replay batch with parts: each part's rows run under its own forward
    context, in order, and the outputs land on the batch's rows."""
    seen = []

    def run_layers(hidden_states, positions, input_ids, pre_mix, post, res, residual):
        seen.append((get_forward_context().attn_metadata, hidden_states.clone()))
        return residual, pre_mix

    layers = DecoderReplayLayers(WINDOW, run_layers, MagicMock(), set(), "swa")
    states = _states(NUM_TOKENS)
    hidden, residual = states[0], states[-1]
    # the last part starts over rows that the part before it ran
    spans = [(0, 100), (100, 200), (129, 229)]
    _set_replay_batch(layers, REPLAY_ROWS, {})
    layers.replay_batch.parts = lambda: (
        (lo, hi, _context(i)) for i, (lo, hi) in enumerate(spans)
    )
    with override_forward_context(_context(object())):
        outputs = layers(*states)

    rows = torch.tensor(REPLAY_ROWS, device=DEVICE)
    assert [metadata for metadata, _ in seen] == [0, 1, 2]
    for (lo, hi), (_, part_hidden) in zip(spans, seen):
        assert torch.equal(part_hidden, hidden[rows[lo:hi]])
    assert torch.equal(outputs[0][rows], residual[rows])
    assert outputs[0][1:173].abs().sum() == 0


@pytest.mark.parametrize("declines", [False, True])
def test_finalize_runs_on_the_replay_rows(declines):
    """`finalize` turns the replay rows' (hidden states, pre_mix) into the final
    hidden states before the scatter; a declined finalize keeps the outputs."""
    seen = []

    def run_layers(hidden_states, positions, input_ids, pre_mix, post, res, residual):
        return residual, pre_mix, hidden_states

    def finalize(hidden_states, pre_mix):
        seen.append(hidden_states.shape[0])
        return None if declines else hidden_states.sum(1) * pre_mix.sum(1, True)

    layers = DecoderReplayLayers(
        WINDOW, run_layers, MagicMock(), set(), "swa", finalize=finalize
    )
    states = _states(NUM_TOKENS)
    _set_replay_batch(layers, REPLAY_ROWS, object())
    with override_forward_context(_context(object())):
        outputs = layers(*states)

    rows = torch.tensor(REPLAY_ROWS, device=DEVICE)
    residual, pre_mix, aux = states[-1], states[3], states[0]
    assert seen == [len(REPLAY_ROWS)]
    if declines:
        assert outputs[0].shape == residual.shape and outputs[1] is not None
        return
    final = residual[rows].sum(1) * pre_mix[rows].sum(1, True)
    assert outputs[1] is None and outputs[0].shape == (NUM_TOKENS, HIDDEN)
    assert torch.equal(outputs[0][rows], final)
    assert outputs[0][1:173].abs().sum() == 0
    assert torch.equal(outputs[2][rows], aux[rows])


def test_no_replay_batch_runs_the_whole_batch():
    seen = {}

    def run_layers(hidden_states, *rest):
        seen["attn_metadata"] = get_forward_context().attn_metadata
        return (hidden_states,)

    write_batch_kv = MagicMock()
    layers = DecoderReplayLayers(WINDOW, run_layers, write_batch_kv, set(), "swa")
    states = _states(NUM_TOKENS)
    full = object()
    with override_forward_context(_context(full)):
        (output,) = layers(*states)
    assert output is states[0] and seen["attn_metadata"] is full
    write_batch_kv.assert_not_called()


def _graph_context(num_tokens):
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
    )


def test_piecewise_graphs_break_out_by_size():
    """A PIECEWISE graph's KV write and break are fixed at capture, when no replay
    batch is set, so both follow the graph's size rather than the replay batch."""
    write_batch_kv = MagicMock()
    layers = DecoderReplayLayers(
        WINDOW, lambda *states: ("whole",), write_batch_kv, set(), "swa"
    )
    layers._run_in_graph_break = lambda *states: ("break",)  # type: ignore[method-assign]
    states = _states(NUM_TOKENS)
    with override_forward_context(_graph_context(1024)):
        assert layers(*states) == ("whole",)  # no threshold: no break
        layers.trim_threshold = 768
        assert layers(*states) == ("break",)
    _set_replay_batch(layers, REPLAY_ROWS, object())
    with override_forward_context(_graph_context(576)):
        assert not layers.uses_replay_batch()  # a replay batch alone does not break out
    write_batch_kv.assert_called_once_with(*states)


@pytest.mark.parametrize(
    ("moe_backend", "ids_dtype", "with_lora"),
    [
        ("auto", torch.int32, False),
        ("auto", torch.int32, True),
        *((b, torch.int64, False) for b in sorted(NATIVE_MEGA_MOE_BACKENDS)),
        *((b, torch.int32, False) for b in sorted(FLASHINFER_MOE_EP_BACKENDS)),
    ],
    ids=str,
)
def test_replay_graph_matches_eager(monkeypatch, moe_backend, ids_dtype, with_lora):
    """The replay graph of the next captured size pads and runs the rows. Input ids
    arrive as the model passes them: int32, cast to int64 for native MegaMoE only."""
    current_platform.reset_global_graph_pool()
    monkeypatch.setattr(cudagraph_utils, "get_pp_group", MagicMock)

    @contextmanager
    def fake_graph_capture(device, stream=None):
        if stream is None:
            stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            yield GraphCaptureContext(stream)

    monkeypatch.setattr(cudagraph_utils, "graph_capture", fake_graph_capture)
    compilation = CompilationConfig(decoder_replay_cudagraph_capture_sizes=[4])
    cfg = MagicMock(compilation_config=compilation, speculative_config=None)
    # Mocking it true would capture into the cuMem pool, which breaks on ROCm.
    cfg.use_cumem_cudagraph_pool = False
    cfg.scheduler_config = MagicMock(max_num_seqs=2, max_num_batched_tokens=64)
    cfg.cache_config.use_kda_recoverssm = False
    width = 64 if with_lora else HIDDEN
    cfg.model_config.hf_config = MagicMock(hc_mult=HC, hidden_size=width)
    cfg.model_config.dtype = torch.bfloat16 if with_lora else torch.float32
    cfg.model_config.max_model_len = 64
    cfg.kernel_config.moe_backend = moe_backend

    punica = None
    meta = None
    lora_case = 0
    if with_lora:
        config = LoRAConfig(max_loras=2, max_lora_rank=8)
        punica = PunicaWrapperGPU(12, 3, DEVICE, lora_config=config)
        meta = LoRAKernelMeta.make_fixed_slots(config.max_loras, 4, DEVICE)
        lora_case = config.max_loras + 1
        a = torch.zeros(2, 1, 8, width, dtype=torch.bfloat16, device=DEVICE)
        b = a.new_zeros(2, 1, width, 8)
        a[:, 0, 0, 0] = 1
        b[:, 0, 0, 0] = b.new_tensor([2, 3])

    def run_layers(hidden, positions, ids, pre, post, mix, residual):
        delta = torch.zeros_like(hidden)
        if punica is not None:
            punica.add_lora_linear(delta, hidden, (a,), (b,), 1.0, (width,))
        return (
            residual + hidden[:, None] + positions[:, None, None] + delta[:, None],
            pre + ids[:, None],
        )

    layers = DecoderReplayLayers(4, run_layers, MagicMock(), set(), "swa")
    manager = DecoderReplayCudaGraphManager(cfg, DEVICE, layers, lora_case)

    def context(desc, rows, *, dummy):
        forward = _graph_context(desc.num_tokens)
        forward.batch_descriptor = BatchDescriptor(
            num_tokens=desc.num_tokens, num_active_loras=desc.num_active_loras
        )
        if punica is not None:
            assert meta is not None
            punica.prepare_replay_lora(
                meta,
                rows,
                desc.num_tokens,
                has_lora=desc.num_active_loras > 0,
                dummy=dummy,
            )
            forward.lora_token_mapping_override = (punica, meta)
        return forward

    def prepare(desc):
        rows = torch.arange(desc.num_tokens, device=DEVICE)
        layers.replay_batch = ReplayBatch(rows, context(desc, rows, dummy=True))

    manager.capture_replay_graphs(prepare)
    captured = {
        key: entry.capture for key, entry in manager.breakable_cg_runner.entries.items()
    }
    assert captured.keys() == {
        BatchDescriptor(num_tokens=4, num_active_loras=case) for case in {0, lora_case}
    }
    states = [buf.new_ones((12, *buf.shape[1:])) for buf in manager.input_buffers]
    assert states[2].dtype == ids_dtype
    states[1] = torch.arange(12, device=DEVICE)
    states[2] = torch.arange(12, device=DEVICE, dtype=ids_dtype)
    cases = [
        ([11, 2, 7], (1,) * 4 + (2,) * 4 + (0,) * 4),
        ([3, 8], (0,) * 4 + (1,) * 4 + (2,) * 4),
        ([1, 6, 9], (0,) * 12),
        ([0, 5, 10], (2,) * 4 + (0,) * 4 + (1,) * 4),
    ]
    for row_indices, adapters in cases if with_lora else cases[:1]:
        if punica is not None:
            punica.update_metadata(
                LoRAMapping(adapters, (0,)), [1, 2], max_loras=3, vocab_size=64
            )
        rows = torch.tensor(row_indices, device=DEVICE)
        full = run_layers(*states)
        case = lora_case if any(adapters) else 0
        desc = manager.dispatch(2, rows.numel(), None, case)
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        forward = context(desc, rows, dummy=False)
        with override_forward_context(forward):
            actual = manager.run(rows, states)
        for a_out, expected in zip(actual, full):
            torch.testing.assert_close(a_out, expected[rows], rtol=0, atol=0)

    assert {
        key: entry.capture for key, entry in manager.breakable_cg_runner.entries.items()
    } == captured
