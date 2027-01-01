# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 mono decode path through the real model: a five-layer
DeepSeek-V4.1-Flash at TP2 and TP4 on CDNA4, and at TP4 and TP8 on gfx942, served with
`--monokernel` on and off on the same random weights: every decoder layer's
outputs at every decode step must match. Unlike
`test_dsv41_mono_numerics.py`, which checks the kernels against vLLM's ops
one stage at a time, this runs `DeepseekV4DecoderLayer.forward` as the engine
does -- the model's hooks, the per-step path choice, the weights taken off the
layer, the metadata and the indexer's top-k -- so a change to the decoder layer
that the kernels do not follow fails here.

On gfx942 the indexer is vLLM's FP8 indexer, because the MXFP4 indexer cache
needs CDNA4, and the kernels read the copies of the weights that the model
makes when it loads them. A decode step of 8 rows there takes two GEMV passes
of 6 rows, the second one padded, and a step of 42 rows, the most that the
gfx942 kernels take, takes seven.

Every layer takes the whole-layer path (K1 + K2); the five hold each variant:
- 0: the first layer, sliding window only (K1 takes the embedding settled)
- 1: ratio-2 KV and index source (vLLM's compressor and indexer between K1
  and K2)
- 2: ratio-2 consumer with an Engram (K1 takes the residual settled)
- 3: ratio-1 KV, index and candidate source
- 4: ratio-1 index source over 3's candidates and KV
"""

import functools
import math
import os
import statistics
import zlib
from itertools import combinations
from typing import Any
from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

MODEL = os.environ.get("DSV41_MONO_TEST_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
LOAD_FORMAT = "dsv41_mono_random"
# "fp8": vLLM's default FP8 indexer cache on CDNA4 too, which the kernels take
# on a 128-CTA grid
FP8_INDEXER = os.environ.get("DSV41_MONO_TEST_INDEXER") == "fp8"
TRUNCATED = {
    "num_hidden_layers": 5,
    # one entry a layer, the three MTP layers' included
    "compress_ratios": [0, 2, 2, 1, 1, 0, 0, 0],
    "kv_source_layer_ids": [1, 3],
    # 4: an indexer of its own over 3's candidates (a REINDEX layer)
    "index_source_layer_ids": [1, 3, 4],
    "candidate_source_layer_id": 3,
    # an Engram on a whole layer (K1 then takes its residual settled), its
    # tables shrunk: 24 prime-sized ranges from 1000
    "engram_layer_ids": [2],
    "engram_num_embeddings": [32768],
    "engram_vocab_size": 1000,
    "dspark_target_layer_ids": [2, 3, 4],
}
WHOLE, FFN = (0, 1, 2, 3, 4), ()
REPLAYED = (3, 4)  # the layers from the last KV source on: the replay layers
STEPS = 5  # decode steps after the prefill's token
MERGE_AB = "DSV41_MONO_MERGE_AB"
MAX_ROUTINGS = 64  # the most routings of a tie band that a row replays


def _decodes(tp: int, arch: str) -> int:
    """Decodes an engine runs, so that `_decodes(tp, arch) ** 2` pairs are pooled.

    vLLM's path is not deterministic at TP8 on cdna4, so one decode's flipped
    share is a draw rather than a rate.
    """
    return 4 if (tp, arch) == (8, "cdna4") else 1


def _arch() -> str:
    """The GPU kind that the mono kernels build for, "cdna4" or "gfx942", or
    an empty string on any other GPU."""
    if not current_platform.is_rocm():
        return ""
    from vllm.platforms.rocm import get_cdna_version, on_gfx942

    if get_cdna_version() == 4:
        return "cdna4"
    return "gfx942" if on_gfx942() else ""


# The (tensor parallel size, decode rows) cases of each GPU. The gfx942 kernels
# build for TP4 and TP8. 8 rows are two GEMV passes of 6 rows there, the second
# one padded, and 42 rows are the most that they take. Steps of 48 and 96 rows
# run the large-step MoE block (`largestep`) under --monokernel. On 128 CTAs,
# TP4 runs both launches up to 64 rows and the FFN launch alone up to 192.
CASES = {
    "cdna4": [(2, 8), (4, 8), (4, 56), (4, 96), (8, 8), (8, 28)],
    "gfx942": [(4, 8), (4, 42), (4, 48), (4, 96), (8, 8), (8, 42), (8, 48), (8, 96)],
}


@torch.no_grad()
def _fill(name: str, t: torch.Tensor) -> None:
    """A random value for every weight, seeded by its name (alike on every
    rank and in every run), in the ranges the checkpoint's formats hold."""
    if t.device.type == "meta":
        return  # materialized and filled by the dummy loader's own path
    g = torch.Generator(device=t.device).manual_seed(zlib.crc32(name.encode()))

    def randn(scale=1.0, shift=0.0):
        return torch.randn(t.shape, generator=g, device=t.device) * scale + shift

    if t.dtype == torch.uint8 and "scale" in name:
        # E8M0 2^-12 .. 2^-8, alike over each 32 rows as in the checkpoint (the
        # loader folds per-row scales into 32 x 32 blocks only then). Larger
        # random layers make the stack chaotic: atomics' order alone moves
        # vLLM's own logits run to run.
        rows = t.shape[-2] if t.dim() > 1 else 1
        shape = (*t.shape[:-2], -(-rows // 32), t.shape[-1]) if t.dim() > 1 else t.shape
        e8m0 = torch.randint(115, 120, shape, generator=g, device=t.device)
        if t.dim() > 1:
            e8m0 = e8m0.repeat_interleave(32, dim=-2)[..., :rows, :]
        t.copy_(e8m0)
    elif t.dtype in (torch.uint8, torch.float4_e2m1fn_x2):
        u8 = t.view(torch.uint8)
        u8.copy_(torch.randint(0, 256, u8.shape, generator=g, device=t.device))
    elif t.dtype == torch.float8_e4m3fn:
        t.copy_(randn().clamp(-6, 6))
    elif not torch.is_floating_point(t):
        return
    elif "norm" in name:
        t.copy_(randn(0.1, 1.0))
    elif name.endswith(("hc_attn_scale", "hc_ffn_scale")):
        t.copy_(randn(0.5).abs() + 0.5)
    elif name.endswith(("hc_attn_base", "hc_ffn_base", "attn_sink")):
        t.copy_(randn(0.1))
    elif name.endswith("embed_tokens.weight"):
        t.copy_(randn())
    else:
        t.copy_(randn(0.02))


def _host_reads(hook):
    """The probes copy activations to the host inside the checked step."""

    def wrapper(*args, **kwargs):
        with gpu_sync_allowed():
            return hook(*args, **kwargs)

    return wrapper


# Calls that took the large-step block, per decoder layer, in this worker:
# all of them, and those made while a CUDA graph was being captured. Under
# enforce_eager every decode step is a call. Under CUDA graphs the calls happen
# at capture, and a replay runs the captured launches without a call.
_LARGE_CALLS: dict[int, int] = {}
_LARGE_CAPTURED: dict[int, int] = {}


def _count_large() -> None:
    """Wrap each large-step hook's forward as the model builds it at load, so
    the counts cover graph capture, which runs before any probe call. The
    model keeps no test state."""
    from vllm.models.deepseek_v41.amd import mono_decode

    build = mono_decode.MonoDecodeLayer.build_runner
    if getattr(build, "_counted", False):
        return

    def build_and_count(self, device, layer=None):
        build(self, device, layer)
        ls = getattr(getattr(layer, "ffn", None), "largestep", None)
        if ls is None:
            return
        i = layer.attn.layer_id
        _LARGE_CALLS[i] = _LARGE_CAPTURED[i] = 0
        fwd = ls.forward

        def counted(*a, **kw):
            _LARGE_CALLS[i] += 1
            _LARGE_CAPTURED[i] += int(torch.cuda.is_current_stream_capturing())
            return fwd(*a, **kw)

        ls.forward = counted

    build_and_count._counted = True  # type: ignore[attr-defined]
    mono_decode.MonoDecodeLayer.build_runner = build_and_count  # type: ignore[method-assign]


# The parts that prefills' replay batches ran as, in this worker (gfx942 under
# --monokernel), the mono launches made in them, and whether the replay layers
# are on a replay batch right now.
_PARTS = [0]
_PART_LAUNCHES = [0]
_REPLAYING = [False]


def _mark_replay_batches() -> None:
    """Wrap the replay layers as the model loads. A replay batch's rows are
    prompt rows, which the probe keeps apart from the decode tokens, and a part
    of one is a step of the mono path beside the decode steps."""
    from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers

    run, run_parts = DecoderReplayLayers._run, DecoderReplayLayers.run_parts
    if run.__name__ == "marked":
        return

    def marked(self, *args):
        _REPLAYING[0] = self.replay_batch is not None
        try:
            return run(self, *args)
        finally:
            _REPLAYING[0] = False

    def counted(self, parts, row_inputs):
        from vllm.models.deepseek_v41.amd import mono_decode

        def tally():
            for part in parts:
                _PARTS[0] += 1
                yield part

        def epoch() -> int:
            runner = mono_decode._runner
            if runner is None:
                return 0
            with gpu_sync_allowed():
                return int(runner.epoch[0])

        before = epoch()
        try:
            return run_parts(self, tally(), row_inputs)
        finally:
            _PART_LAUNCHES[0] += epoch() - before

    DecoderReplayLayers._run = marked  # type: ignore[method-assign]
    DecoderReplayLayers.run_parts = counted  # type: ignore[method-assign]


@register_model_loader(LOAD_FORMAT)
class RandomWeightLoader(DummyModelLoader):
    """Dummy loading with weights in the checkpoint's ranges, before post-load
    processing, so every processed copy follows (plain dummy weights leave the
    E8M0 scales zero, and both paths would agree on zeros)."""

    def _process_online_quant_layer(self, layer, info) -> None:
        """Online quantization (`--quantization-config`) processes a layer as
        it loads: fill it first, as the checkpoint would."""
        from vllm.model_executor.model_loader import dummy_loader

        def fill(t, name):
            _fill(f"{self._names[layer]}.{name}", t)

        self._online.add(layer)
        with patch.object(dummy_loader, "initialize_single_dummy_weight", fill):
            super()._process_online_quant_layer(layer, info)

    def load_weights(self, model, model_config) -> None:
        from vllm.distributed import get_tensor_model_parallel_world_size

        _count_large()
        _mark_replay_batches()
        # The shared experts are also `experts._shared_experts._layer`: the
        # loop below fills them under both names, and the last one stays.
        # An online layer is filled under that last name too.
        self._names = {m: n for n, m in model.named_modules(remove_duplicate=False)}
        self._online: set[torch.nn.Module] = set()
        super().load_weights(model, model_config)
        for name, t in model.state_dict().items():
            if model.get_submodule(name.rpartition(".")[0]) not in self._online:
                _fill(name, t)
        # the routed experts' intermediate past this rank's share is the
        # loader's zero padding (576 -> 640 at TP4): the kernels skip it
        inter = model_config.hf_text_config.moe_intermediate_size
        inter //= get_tensor_model_parallel_world_size()
        for m in model.modules():
            w13, w2 = getattr(m, "w13_weight", None), getattr(m, "w2_weight", None)
            if w13 is None or w2 is None or w13.device.type == "meta":
                continue
            padded = w13.shape[1] // 2
            if padded > inter:
                w13, w2 = w13.data.view(torch.uint8), w2.data.view(torch.uint8)
                for half in (0, padded):
                    w13[:, half + inter : half + padded] = 0
                w2[..., inter // 2 :] = 0


class MonoProbe:
    """Worker extension (`worker_extension_cls`): it also brings this module,
    and so the loader, into the workers."""

    def _decoder_layers(self) -> dict:
        from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer

        model = self.model_runner.model  # type: ignore[attr-defined]
        return {
            m.attn.layer_id: m
            for m in model.modules()
            if isinstance(m, DeepseekV4DecoderLayer)
        }

    def capture_steps(
        self, lens: list[int], pin: bool = True, tie: float = 5e-3
    ) -> None:
        """Keep each decoder layer's outputs (x, residual) for every decode
        token taken in a decode-only step (the steps the mono path takes),
        keyed by (layer, prompt length, position): a request's step and row
        can differ between engines (requests reach the engine core while it
        runs), its prompt length and position cannot. `lens`: the prompt
        lengths, all distinct; a row's request is the longest prompt not past
        its position. After `keep_replay_rows`, the rows of a prefill's
        replay batch, which are prompt rows, are kept apart.

        With `pin` (vLLM's path) it also keeps each row's FFN output under
        every routing of its tie band (the experts whose biased score is within
        `tie`, 2.5e-3 at layer 0, of the 6th / 7th midpoint), set by pushing
        the band's biases by +-100; bands of over MAX_ROUTINGS are skipped."""
        from vllm.distributed import get_tp_group
        from vllm.forward_context import get_forward_context

        self._captured: dict = {}
        self._pinned: dict = {}
        self._replayed: dict = {}
        self._replayed_pinned: dict = {}
        self._keep_replayed = False
        self._pin, self._pinning = pin, False
        self._positions: torch.Tensor | None = None
        lens = sorted(lens)

        def hook(layer_id):
            def keep(module, args, kwargs, out):
                pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
                if _REPLAYING[0] and self._keep_replayed:
                    # A prefill's replay batch, whole or by parts (which are
                    # decode-only steps to their metadata): prompt rows.
                    for row, p in enumerate(pos.tolist()):
                        kept = [t[row].float().cpu() for t in out[:2]]
                        self._replayed[(layer_id, p)] = kept
                    return
                md = get_forward_context().attn_metadata
                if not isinstance(md, dict):
                    return
                swa = md.get(module.attn.swa_cache_layer.prefix)
                if swa is None or swa.num_prefills != 0:  # type: ignore[attr-defined]
                    return
                for row, p in enumerate(pos.tolist()):
                    n = max(n for n in lens if n <= p)
                    kept = [t[row].float().cpu() for t in out[:2]]
                    self._captured.setdefault((layer_id, n, p), kept)

            return keep

        def pin_hook(layer_id, layer):
            width = 2.5e-3 if layer_id == 0 else tie

            def pin(ffn, args, kwargs):
                # vLLM's path only (the mono kernels route inside)
                md = get_forward_context().attn_metadata
                if not self._pin or self._pinning or not isinstance(md, dict):
                    return
                swa = md.get(layer.attn.swa_cache_layer.prefix)
                replayed = False
                if swa is None or swa.num_prefills != 0:  # type: ignore[attr-defined]
                    # but for the rows of a replay batch, once they are kept
                    replayed = _REPLAYING[0] and self._keep_replayed
                    if not replayed:
                        return
                h = args[0] if args else kwargs["hidden_states"]
                ids = args[1] if len(args) > 1 else kwargs.get("input_ids")
                bias, k = ffn.gate.e_score_correction_bias, ffn.n_activated_experts
                # sqrt(softplus(logits)) + bias as vLLM routes, rank 0's on
                # every rank: the replays are collective
                logits = h.float() @ ffn.gate.weight.float().T
                score = torch.nn.functional.softplus(logits).sqrt() + bias.float()
                score, order = get_tp_group().broadcast(score).sort(descending=True)
                mid = score[:, k - 1 : k + 1].mean(-1, keepdim=True)
                near, order = ((score - mid).abs() < width).cpu(), order.cpu()
                saved = bias.data.clone()
                assert self._positions is not None
                self._pinning = True
                try:
                    for row, p in enumerate(self._positions.tolist()):
                        band = order[row][near[row]].tolist()
                        taken = int(near[row, :k].sum())
                        if not 1 < math.comb(len(band), taken) <= MAX_ROUTINGS:
                            continue
                        alts = []
                        for chosen in combinations(band, taken):
                            bias.data.copy_(saved)
                            bias.data[band] -= 100
                            bias.data[list(chosen)] += 200
                            alts.append(ffn(h.clone(), ids)[row].float().cpu())
                        if replayed:
                            self._replayed_pinned[(layer_id, p)] = alts
                            continue
                        n = max(n for n in lens if n <= p)
                        self._pinned.setdefault((layer_id, n, p), alts)
                finally:
                    bias.data.copy_(saved)
                    self._pinning = False

            return pin

        def pos_hook(module, args, kwargs):
            self._positions = kwargs.get(
                "positions", args[1] if len(args) > 1 else None
            )

        for i, layer in self._decoder_layers().items():
            layer.register_forward_hook(_host_reads(hook(i)), with_kwargs=True)
            layer.register_forward_pre_hook(pos_hook, with_kwargs=True)
            pin = _host_reads(pin_hook(i, layer))
            layer.ffn.register_forward_pre_hook(pin, with_kwargs=True)

    def reset_capture(self) -> None:
        """Drop the last decode's capture, keeping the hooks registered: a
        second `capture_steps` would register a second set of them."""
        self._captured = {}
        self._pinned = {}

    def save_capture(self, path: str, replay_rows: bool = False) -> None:
        """Save the decode tokens' capture, or with `replay_rows` the replay
        batches' rows kept so far, which it then drops."""
        rank = self.rank  # type: ignore[attr-defined]
        kept = (self._captured, self._pinned)
        if replay_rows:
            kept = (self._replayed, self._replayed_pinned)
            self._replayed, self._replayed_pinned = {}, {}
        torch.save(kept, f"{path}.rank{rank}")

    def keep_replay_rows(self) -> None:
        """From now on also keep the replay layers' outputs (x, residual) for
        the rows of each prefill's replay batch, keyed by (layer, position),
        and with `pin` vLLM's MoE outputs under the routings of their tie
        bands."""
        self._keep_replayed = True

    def mono_layers(self) -> dict:
        from vllm.models.deepseek_v41.amd import mono_decode

        def copies(m) -> bool:
            """Whether the layer holds the gfx942 copies of its weights, which
            the model makes when it loads them (`mono942`)."""
            ffn = m.ffn
            held = [
                ffn.experts.routed_experts,
                ffn.shared_experts.gate_up_proj,
                ffn.shared_experts.down_proj,
            ]
            if not m.mono.ffn_only:
                held += [getattr(m.attn, n) for n in mono_decode.ATTN_LINEARS_942]
            return all(hasattr(t, "mono942") for t in held)

        layers = {
            i: None
            if m.mono is None
            else [
                "ffn" if m.mono.ffn_only else "whole",
                m.mono._weights is not None,
                copies(m),
            ]
            for i, m in self._decoder_layers().items()
        }
        runner = mono_decode._runner
        return {
            "layers": layers,
            "epoch": -1 if runner is None else int(runner.epoch[0]),
            "requantized": any(
                getattr(t.quant_method, "requantization_source", None) is not None
                and t.weight.dtype == current_platform.fp8_dtype()
                for m in self._decoder_layers().values()
                for t in m.modules()
                if hasattr(t, "quant_method")
            ),
            "parts": _PARTS[0],
            "part_launches": _PART_LAUNCHES[0],
            "kernels": 0 if runner is None else len(runner._kernels),
            "large_steps": {i: _LARGE_CALLS.get(i) for i in self._decoder_layers()},
            "large_captured": {
                i: _LARGE_CAPTURED.get(i) for i in self._decoder_layers()
            },
        }

    def compare_merged_replays(self) -> None:
        worker: Any = self
        mr = worker.model_runner
        tensors = list(mr.kv_caches)
        for m in mr.vllm_config.compilation_config.static_forward_context.values():
            kv = getattr(m, "kv_cache", None)
            tensors += kv if isinstance(kv, list | tuple) else [kv]
        caches = list(
            {
                (t.data_ptr(), t.nbytes): t
                for t in tensors
                if isinstance(t, torch.Tensor) and t.is_cuda and t.numel()
            }.values()
        )
        self._merge_ab: dict[str, list] = {"target": [], "draft": []}
        self._merge_ab_tokens: dict[str, list] = {"target": [], "draft": []}

        def both(kind, mgr, outputs):
            replay = mgr.run_fullgraph

            def merged_then_unmerged(desc):
                snap = [t.clone() for t in caches]
                out = replay(desc)
                on = [t.clone() for t in (*outputs(desc, out, False), *caches)]
                for t, s in zip(caches, snap):
                    t.copy_(s)
                mgr.graphs, graphs = mgr.graphs_off, mgr.graphs
                # graphs that return their own outputs keep them per capture
                if hasattr(mgr, "graph_outputs"):
                    outs = mgr.graph_outputs
                    mgr.graph_outputs = mgr.graph_outputs_off
                out = replay(desc)
                mgr.graphs = graphs
                if hasattr(mgr, "graph_outputs"):
                    mgr.graph_outputs = outs
                off = (*outputs(desc, out, True), *caches)
                self._merge_ab[kind].append(
                    [
                        i
                        for i, pair in enumerate(zip(on, off))
                        if not torch.equal(
                            *(t.contiguous().view(torch.uint8) for t in pair)
                        )
                    ]
                )
                self._merge_ab_tokens[kind].append(desc.num_tokens)
                return out

            mgr.run_fullgraph = _host_reads(merged_then_unmerged)

        both(
            "target",
            mr.cudagraph_manager,
            lambda desc, out, off: (
                [out] if isinstance(out, torch.Tensor) else [out[0], *out[1]]
            ),
        )
        if mr.speculator is not None:
            both(
                "draft",
                mr.speculator.query_cudagraph_manager,
                lambda desc, out, off: [_draft_out[off, desc.num_tokens]],
            )

    def merged_replays(self) -> dict:
        from vllm.config import CUDAGraphMode
        from vllm.models.deepseek_v41.amd import mono_decode

        runners = (mono_decode._runner, mono_decode._draft_runner)
        merged = [0 if r is None else len(r._captured_blocks) for r in runners]
        worker: Any = self
        graphs = worker.model_runner.cudagraph_manager._capture_descs
        return {
            **self._merge_ab,
            "tokens": self._merge_ab_tokens,
            "merged": merged,
            "target_graphs": len(graphs[CUDAGraphMode.FULL]),
            "forked": sum(_forked),
        }


_draft_out: dict = {}
_forked: list[bool] = []


def _patch_merge_ab() -> None:
    from vllm.config import CUDAGraphMode
    from vllm.models.deepseek_v41.amd import index_select
    from vllm.models.deepseek_v41.amd import mono_decode as md
    from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer
    from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as px
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    off = [False]
    merges, defers, select = (
        DSV41MonoLayer.merges,
        md.MonoDecodeLayer._defers,
        md._select,
    )
    capture, run_model = CudaGraphManager.capture, DFlashSpeculator._run_model
    side_streams = index_select._side_streams
    kernel_topk, kernel_compact_topk = px._topk, px._compact_topk

    def merges_unless_off(self, tokens):
        return not off[0] and merges(self, tokens)

    def defers_or_flushes(self, layer, runner, rows):
        unlinked = self.next_layer is None and runner.merges(rows)
        return unlinked or defers(self, layer, runner, rows)

    def serial_unless_on(attn):
        streams = None if off[0] else side_streams(attn)
        _forked.append(streams is not None)
        return streams

    def reproducible_topk(logits, lengths, out, k, step_rows=None):
        # Of the logits equal to the k-th largest, the kernels keep the ones
        # their threads reach first, so two replays can pick different sets.
        # Here the lowest index wins.
        rows, width = logits.shape
        cols = torch.arange(max(width, k), device=logits.device)
        ends = lengths.reshape(-1, 1)[:rows].clamp(max=width)
        scores = logits.masked_fill(cols[:width] >= ends, -torch.inf)
        order = scores.sort(dim=-1, descending=True, stable=True).indices
        order = torch.nn.functional.pad(order, (0, max(0, k - width)))[:, :k]
        out[:rows, :k] = torch.where(cols[:k] < ends, order, -1)

    def reproducible_compact_topk(logits, lengths, out, positions, block, *_):
        reproducible_topk(logits, lengths, out, out.shape[1])
        px._remap_compact_topk(out, positions, block)

    def reproducible_select(layer, positions, normed, qr, qx=None, proj=None):
        # `proj`: K1's index projections (`stages.ixp`), when it ran them
        wp = layer.attn.indexer.weights_proj
        w = wp.weight
        wp.forward = lambda x: (
            (x.float().unsqueeze(1) * w.float()).sum(-1).to(x.dtype),
            None,
        )
        px._topk, px._compact_topk = reproducible_topk, reproducible_compact_topk
        select(layer, positions, normed, qr, qx, proj)
        px._topk, px._compact_topk = kernel_topk, kernel_compact_topk
        del wp.forward
        topk = layer.attn.topk_indices_buffer[: normed.shape[0]]
        big = torch.iinfo(topk.dtype).max
        rows = torch.where(topk < 0, big, topk).sort(dim=-1).values
        topk.copy_(torch.where(rows == big, -1, rows))

    def capture_twice(self, *args, **kwargs):
        capture(self, *args, **kwargs)
        full = self._capture_descs.get(CUDAGraphMode.FULL)
        if full:
            descs, self._capture_descs = self._capture_descs, {CUDAGraphMode.FULL: full}
            graphs, self.graphs, off[0] = self.graphs, {}, True
            outs = getattr(self, "graph_outputs", None)
            if outs is not None:
                self.graph_outputs = {}
            capture(self, *args, **kwargs)
            self.graphs_off, self.graphs = self.graphs, graphs
            if outs is not None:
                self.graph_outputs_off = self.graph_outputs
                self.graph_outputs = outs
            self._capture_descs, off[0] = descs, False

    def keep_draft_out(self, num_tokens, *args, **kwargs):
        out = run_model(self, num_tokens, *args, **kwargs)
        _draft_out[off[0], num_tokens] = out
        return out

    DSV41MonoLayer.merges = merges_unless_off  # type: ignore[method-assign]
    md.MonoDecodeLayer._defers = defers_or_flushes  # type: ignore[method-assign]
    md._select = reproducible_select
    index_select._side_streams = serial_unless_on
    CudaGraphManager.capture = capture_twice  # type: ignore[method-assign]
    DFlashSpeculator._run_model = keep_draft_out  # type: ignore[method-assign]


if os.environ.get(MERGE_AB):
    _patch_merge_ab()


def _decode(
    vllm_runner,
    monkeypatch,
    tp: int,
    mono: bool,
    prompts,
    path: str,
    arch: str,
    kv: str = "auto",
    graph_sizes: list[int] | None = None,
    max_num_seqs: int | None = None,
    schedule=None,
    prefix_caching: bool = False,
    jit_warmup: bool = False,
):
    """`_decodes(tp, arch)` greedy decodes of `prompts` on one engine with the
    mono path on or off: (each decode's outputs, the workers' mono layers); each
    decoder layer's outputs for the decode tokens of decode-only steps, and
    vLLM's MoE outputs under the routings of their tie bands, saved under
    `path.d<decode>`. With `graph_sizes`, the run captures
    FULL_DECODE_ONLY CUDA graphs of those sizes instead of running eagerly, and
    keeps only the outputs and the block's call counts (a probe cannot read the
    GPU inside a replay). Outputs carry the chosen token's log-probability.
    `schedule(runner)` sends the prompts itself instead of one `generate`
    call and returns their request outputs. `jit_warmup` turns on
    the JIT kernel warmup, which the test engines start without."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    # fp8_e4m3 KV rows go through aiter's sparse MLA on vLLM's path
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1")
    # CDNA4 has the MXFP4 indexer cache with 128-token blocks. gfx942 keeps
    # vLLM's FP8 indexer, which needs 64-token blocks.
    indexer: dict = dict(block_size=64)
    if arch == "cdna4" and not FP8_INDEXER:
        indexer = dict(
            attention_config={
                "indexer_kv_dtype": "mxfp4",
                "indexer_sparse_logits": True,
            },
            block_size=128,
        )
    with vllm_runner(
        MODEL,
        tensor_parallel_size=tp,
        load_format=LOAD_FORMAT,
        hf_overrides=TRUNCATED,
        worker_extension_cls=f"{__name__}.MonoProbe",
        moe_backend="aiter",
        monokernel=mono,
        kv_cache_dtype=kv,
        language_model_only=True,
        tokenizer_mode="deepseek_v41",
        **indexer,
        **(
            dict(enforce_eager=True)
            if graph_sizes is None
            else dict(
                compilation_config={
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    "cudagraph_capture_sizes": graph_sizes,
                }
            )
        ),
        max_model_len=4096,
        max_num_seqs=max_num_seqs or len(prompts),
        # All prompts prefill in one step, so that no decode token shares a
        # step with a prefill and every decode step has all the rows.
        max_num_batched_tokens=max(16384, sum(len(p) for p in prompts)),
        enable_prefix_caching=prefix_caching,
        gpu_memory_utilization=0.5,
        kernel_config={"enable_jit_warmup": jit_warmup},
    ) as runner:
        eager = graph_sizes is None
        at_start = runner.llm.collective_rpc("mono_layers")
        if eager or schedule is not None:
            tie = 1e-2
            runner.llm.collective_rpc(
                "capture_steps", args=([len(p) for p in prompts], not mono, tie)
            )
        params = SamplingParams(temperature=0.0, max_tokens=STEPS + 1, logprobs=0)
        decodes = []
        for d in range(_decodes(tp, arch)):
            if eager:
                runner.llm.collective_rpc("reset_capture")
            if schedule is not None:
                outs = schedule(runner)
            else:
                outs = runner.llm.generate(
                    [TokensPrompt(prompt_token_ids=p) for p in prompts], params
                )
            if eager:
                runner.llm.collective_rpc("save_capture", args=(f"{path}.d{d}",))
            decodes.append([o.outputs[0] for o in outs])
        probe = runner.llm.collective_rpc("mono_layers")
    for rank, start in zip(probe, at_start):
        rank["at_start"] = {name: start[name] for name in ("parts", "kernels")}
        # a replay batch runs by parts only once the JIT warmup compiled them
        assert jit_warmup or rank["parts"] == 0, rank
    return decodes, probe


# The upper quartile by layer of the compared tokens' errors (x, then the
# residual) on CDNA4 by (TP size, rows, KV cache dtype): the largest of
# several MI355X runs.
CLEAN_UPPER_QUARTILES: dict[tuple[int, int, str], tuple[tuple[float, ...], ...]] = {
    (2, 8, "auto"): (
        (0.0153, 0.0307, 0.0353, 0.0377, 0.0409),
        (0.00054, 0.0015, 0.00228, 0.00295, 0.00342),
    ),
    (2, 8, "fp8_e4m3"): (
        (0.0185, 0.0302, 0.0367, 0.0388, 0.0408),
        (0.00079, 0.00163, 0.00238, 0.00293, 0.00345),
    ),
    (4, 8, "auto"): (
        (0.0203, 0.0348, 0.0376, 0.0413, 0.0413),
        (0.00066, 0.00194, 0.00292, 0.0035, 0.00424),
    ),
    (4, 8, "fp8_e4m3"): (
        (0.0232, 0.0337, 0.0391, 0.0424, 0.0414),
        (0.00095, 0.00208, 0.00301, 0.00363, 0.0043),
    ),
    (8, 8, "auto"): (
        (0.0163, 0.0348, 0.0395, 0.0416, 0.0429),
        (0.00082, 0.00213, 0.00339, 0.00432, 0.00511),
    ),
    (8, 8, "fp8_e4m3"): (
        (0.0214, 0.0357, 0.0408, 0.0421, 0.0439),
        (0.00118, 0.00246, 0.00367, 0.00454, 0.00522),
    ),
    (8, 28, "auto"): (
        (0.0175, 0.0328, 0.0387, 0.0415, 0.0431),
        (0.00078, 0.00213, 0.00328, 0.00433, 0.00515),
    ),
    (8, 28, "fp8_e4m3"): (
        (0.0222, 0.0351, 0.0396, 0.0424, 0.0437),
        (0.00115, 0.00241, 0.00359, 0.00449, 0.0053),
    ),
}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def _merged_matches_two_launches(
    vllm_runner, monkeypatch, tp: int, kv: str, drafts: int
) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    for name in (
        MERGE_AB,
        "VLLM_ROCM_USE_AITER",
        "VLLM_ROCM_USE_AITER_MOE",
        "VLLM_USE_BREAKABLE_CUDAGRAPH",
    ):
        monkeypatch.setenv(name, "1")
    # The workers must import this module with MERGE_AB set: forked ones keep
    # the pytest process's import, made without it, and skip the patches.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # fp8_e4m3 KV rows go through aiter's sparse MLA on vLLM's path
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1")
    g = torch.Generator().manual_seed(0)
    # one request, then two at once: 1 + drafts then twice that target rows,
    # drafts then twice that draft rows
    prompts = [
        torch.randint(1000, 60000, (n,), generator=g).tolist()
        for n in (1000, 1300, 1700)
    ]
    options: dict = dict(block_size=64)
    if not FP8_INDEXER:
        options = dict(
            attention_config={
                "indexer_kv_dtype": "mxfp4",
                "indexer_sparse_logits": True,
            },
            block_size=128,
        )
    if drafts:
        options["speculative_config"] = {
            "method": "dspark",
            "num_speculative_tokens": drafts,
        }
    with vllm_runner(
        MODEL,
        tensor_parallel_size=tp,
        load_format=LOAD_FORMAT,
        hf_overrides={
            "engram_num_embeddings": [32768, 32768],
            "engram_vocab_size": 1000,
        },
        worker_extension_cls=f"{__name__}.MonoProbe",
        moe_backend="aiter",
        monokernel=True,
        language_model_only=True,
        tokenizer_mode="deepseek_v41",
        max_model_len=4096,
        max_num_seqs=2,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 << 30,
        kv_cache_dtype=kv,
        **options,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "max_cudagraph_capture_size": 16,
        },
    ) as runner:
        runner.llm.collective_rpc("compare_merged_replays")
        params = SamplingParams(temperature=0.0, max_tokens=14, ignore_eos=True)
        runner.llm.generate([TokensPrompt(prompt_token_ids=prompts[0])], params)
        one = runner.llm.collective_rpc("merged_replays")
        if not drafts:
            # one-row steps, which merge on a 128-CTA grid only: all 39 boundaries
            # but the two into an Engram layer (no draft reads a layer here), in
            # every graph
            for r in one:
                print(f"one-row merge: {r['merged']}, {len(r['target'])} replays")
                assert r["merged"] == [37 * r["target_graphs"], 0], r
                assert len(r["target"]) >= STEPS and set(r["tokens"]["target"]) == {1}
                assert not any(r["target"]), r["target"]
            return
        runner.llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts[1:]], params
        )
        ranks = runner.llm.collective_rpc("merged_replays")
    # 34 target boundaries and 2 draft ones a merge width, two widths (128 CTAs
    # merge the target's layers in every graph); at TP2 the draft's layers do not
    # merge
    from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS

    for a, r in zip(one, ranks):
        widths = r["target_graphs"] if BLOCKS < 256 else 2
        assert r["merged"] == [34 * widths, 0 if tp == 2 else 4], r
        assert r["forked"] or FP8_INDEXER, "no index source forked"
        assert min(len(a["target"]), len(a["draft"])) >= STEPS, a
        # the two-request steps replayed too
        assert len(r["target"]) - len(a["target"]) >= STEPS, (a, r)
        # each replay whose outputs differ: (replay, its tokens, which outputs);
        # the first len(a[kind]) replays are the one-request steps'
        bad = {
            kind: [(j, r["tokens"][kind][j], d) for j, d in enumerate(r[kind]) if d]
            for kind in ("target", "draft")
        }
        assert not any(bad.values()), (bad, len(a["target"]), len(a["draft"]))


@pytest.mark.parametrize(
    ("tp", "rows"),
    [
        (2, 8), (4, 8), (4, 42), (4, 48), (4, 56), (4, 96),
        (8, 8), (8, 28), (8, 42), (8, 48), (8, 96),
    ],
)  # fmt: skip
@pytest.mark.parametrize("kv", ["auto", "fp8_e4m3"])
def test_mono_decode_matches_the_model(
    vllm_runner, monkeypatch, tmp_path, tp, rows, kv, requantized=False
):
    arch = _arch()
    if not arch:
        pytest.skip("the mono kernels target CDNA4 and gfx942")
    if (tp, rows) not in CASES[arch]:
        pytest.skip(f"not a case of {arch}")
    if kv == "fp8_e4m3" and arch != "cdna4":
        pytest.skip("per-tensor fp8 KV needs gfx950")
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS

    if tp == 2 and BLOCKS < 256:
        pytest.skip("128 CTAs take TP4 and TP8")
    if arch == "cdna4" and tp == 4 and rows > 8 and BLOCKS == 256:
        pytest.skip("a width of 128 CTAs")
    g = torch.Generator().manual_seed(0)
    # Contexts past both ratios' 512 compressed entries, so top-k selects.
    # The captures key a decode token by (prompt length, position), so the
    # lengths are more than STEPS apart: a request whose positions reached a
    # longer prompt's length would share that prompt's keys. Skipping the
    # lengths that are too close keeps the 8-row cases' lengths as they were.
    lens: list[int] = []
    for n in torch.randperm(1700, generator=g).add(300).tolist():
        if all(abs(n - m) > STEPS for m in lens):
            lens.append(n)
        if len(lens) == rows:
            break
    prompts = [torch.randint(1000, 60000, (n,), generator=g).tolist() for n in lens]

    decodes = _decodes(tp, arch)
    on, probe_on = _decode(
        vllm_runner, monkeypatch, tp, True, prompts, f"{tmp_path}/on", arch, kv
    )
    off, probe_off = _decode(
        vllm_runner, monkeypatch, tp, False, prompts, f"{tmp_path}/off", arch, kv
    )

    # both layer kinds took the mono path on every rank, at every decode step,
    # and on gfx942 from the weight copies made at load. A gfx942 step of more
    # than 42 rows takes vLLM's attention and the large-step MoE block instead,
    # in every layer at every decode step.
    launches = len(WHOLE + FFN)  # one launch (pair) a layer a step
    copies = arch == "gfx942"
    from vllm.models.deepseek_v41.amd.largestep.moe import MIN_ROWS

    large = arch == "gfx942" and rows >= MIN_ROWS
    for rank in probe_on:
        assert rank["layers"] == {
            i: ["whole" if i in WHOLE else "ffn", True, copies] for i in WHOLE + FFN
        }, rank
        if large:
            # enforce_eager and equal max_tokens: one block call a decode step,
            # STEPS of them a decode. The scheduler may split a step when
            # requests arrive late, so this bounds the count from both sides.
            n_min, n_max = STEPS * decodes, 2 * STEPS * decodes
            assert all(n_min <= n <= n_max for n in rank["large_steps"].values()), rank
        else:
            assert rank["epoch"] >= launches * STEPS * decodes, rank
            assert rank["epoch"] % launches == 0, rank
    assert all(set(r["layers"].values()) == {None} for r in probe_off)
    assert all(r["requantized"] == requantized for r in probe_on + probe_off)
    assert all(set(r["large_steps"].values()) == {None} for r in probe_off)

    def matching(mono_outs, ref_outs) -> set[tuple[int, int]]:
        """One mono decode against one vLLM decode: each decode token whose
        input matches between them, which is while the greedy tokens before it
        do. (prompt length, position) pairs to compare."""
        same: set[tuple[int, int]] = set()
        for prompt, a, b in zip(prompts, mono_outs, ref_outs):
            for step in range(STEPS):
                if a.token_ids[: step + 1] != b.token_ids[: step + 1]:
                    break
                same.add((len(prompt), len(prompt) + step))
        return same

    # Each layer's outputs for those tokens, mono against vLLM's path, token by
    # token. x is the layer's MoE output, whose activations the kernels quantize
    # to MXFP8 by their own convention: 3% at layer 0 (3.75% with fp8_e4m3 KV,
    # whose input differs the most, and on 128 CTAs, where one token reaches
    # 3.4% with the default KV), 8% past it (random weights amplify the
    # previous layer's difference). The residual stream: 1%.
    # A small error shows in the spread instead: the errors' upper quartile by
    # layer is close to the same every run (CLEAN_UPPER_QUARTILES) and must
    # stay under 1.3x that.
    # A token whose top-6 routing is a near-tie may take other experts on one
    # path: its x must then match vLLM's MoE under one of the routings of the
    # tie band (`capture_steps`), the later layers are exempt for it, and at
    # most a quarter of the tokens may flip.
    # On gfx942 vLLM's path runs the MoE with bf16 activations while the
    # kernels quantize them to MXFP8, which alone moves the FFN output by about
    # 5%: layer 0 gets 6% there, the residual stream 3%, and up to a third of
    # the tokens may flip; its quartiles are not bounded.
    gfx942 = arch == "gfx942"
    res_bound = 0.03 if gfx942 else 0.01
    wide_bound = kv == "fp8_e4m3" or BLOCKS < 256
    first_bound = 0.06 if gfx942 else 0.0375 if wide_bound else 0.03
    clean = None if gfx942 else CLEAN_UPPER_QUARTILES.get((tp, rows, kv))
    flip_divisor = 3 if gfx942 else 4
    for rank in range(tp):
        ref = [torch.load(f"{tmp_path}/off.d{b}.rank{rank}") for b in range(decodes)]
        pooled_flips = pooled_keys = 0
        per_pair: list = []
        # the unflipped tokens' x and residual errors, by layer
        errs: dict[int, list[float]] = {i: [] for i in WHOLE + FFN}
        res_errs: dict[int, list[float]] = {i: [] for i in WHOLE + FFN}
        for a in range(decodes):
            got, _ = torch.load(f"{tmp_path}/on.d{a}.rank{rank}")
            for b, (want, pinned) in enumerate(ref):
                same = matching(on[a], off[b])
                keys: list[tuple[int, int]] = sorted(
                    same & {k[1:] for k in got} & {k[1:] for k in want}
                )
                assert len(keys) >= len(prompts), (rank, a, b, keys)
                flipped: dict = {}
                for i in sorted(WHOLE + FFN):
                    bound = first_bound if i == 0 else 0.08
                    for k in keys:
                        if k in flipped:
                            continue
                        (x, res), (x_ref, res_ref) = got[(i, *k)], want[(i, *k)]
                        where = (rank, a, b, i, k)
                        res_err = _rel(res, res_ref)
                        assert res_err < res_bound, f"{where} residual {res_err:.4f}"
                        err = _rel(x, x_ref)
                        if err < bound:
                            errs[i].append(err)
                            res_errs[i].append(res_err)
                            continue
                        alts = [_rel(x, alt) for alt in pinned.get((i, *k), [])]
                        assert min(alts, default=1.0) < bound, (
                            f"{where} x {err:.4f}, against the tie band's routings "
                            f"{[round(e, 4) for e in alts]}"
                        )
                        flipped[k] = (i, round(min(alts), 4))
                # the pooled rate, not the union over the pairs: a token that
                # flips against one vLLM decode and not another is one flip of
                # the two, and the union would only ever grow
                pooled_flips += len(flipped)
                pooled_keys += len(keys)
                per_pair.append((a, b, sorted(flipped.items()), len(keys)))
        # every pair's flips, on passing runs too: each token's layer and its
        # error against the replay that it matches
        print(f"rank {rank}: {pooled_flips}/{pooled_keys} flipped, {per_pair}")
        assert pooled_flips <= pooled_keys // flip_divisor, rank
        quartiles = tuple(
            tuple(round(statistics.quantiles(e[i], n=4)[2], 5) for i in sorted(e))
            for e in (errs, res_errs)
        )
        print(
            f"rank {rank}: x error median / max, residual max, by layer: "
            + ", ".join(
                f"{statistics.median(e):.4f} / {max(e):.4f}, {max(res_errs[i]):.4f}"
                for i, e in errs.items()
            )
            + f"; upper quartiles (x, residual): {quartiles}"
        )
        if clean is not None:
            for what, got_q, clean_q in zip(("x", "residual"), quartiles, clean):
                for i, (q, c) in enumerate(zip(got_q, clean_q)):
                    assert q < 1.3 * c, f"rank {rank} layer {i} {what} {q} vs {c}"

    # The K2 + K1 merge is CDNA4 only (`DSV41MonoLayer.merges`,
    # `mono_decode.MERGE_WIDTHS`): at TP4 and TP8 the widths of 6 drafts on the
    # default KV layout and those of 5 drafts (the CI recipe) on both, at TP2
    # those of 5 drafts.
    if (tp, rows) in ((2, 8), (4, 8), (8, 8)) and arch == "cdna4":
        from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS

        widths = (6, 5) if kv == "auto" and tp != 2 else (5,)
        if BLOCKS < 256 and tp != 2:
            widths = (0, *widths)  # and the one-row steps, merged there only
        for drafts in widths:
            _merged_matches_two_launches(vllm_runner, monkeypatch, tp, kv, drafts)


def test_mono_decode_matches_the_model_fp8_per_channel(
    vllm_runner, monkeypatch, tmp_path
):
    """With `--quantization-config`, vLLM requantizes the dense linears but
    wo_a at load, and the gfx942 kernels read copies of the checkpoint's
    weights."""
    from vllm.platforms.rocm import get_cdna_version

    if not (current_platform.is_rocm() and get_cdna_version() == 3):
        pytest.skip("online quantization is supported on CDNA3 only")
    quant = {"linear": "fp8_per_channel"}
    runner = functools.partial(vllm_runner, quantization_config=quant)
    test_mono_decode_matches_the_model(
        runner, monkeypatch, tmp_path, 4, 8, "auto", True
    )


# The largest difference of the chosen token's log-probability between the
# padded CUDA graph run and the eager run, up to where a request's two runs
# part. Measured on MI300X: 6.4e-2 and 9.4e-2 at TP4, 1.6e-1 at TP8, with 3 to
# 11 of 45 to 50 requests parting at a near-tie.
LOGPROB_TOL = 0.3


@pytest.mark.parametrize(
    ("tp", "rows", "graph"),
    [
        pytest.param(4, 45, 48, id="TP4-45req-padded-to-48"),
        pytest.param(4, 50, 56, id="TP4-50req-padded-to-56"),
        pytest.param(8, 45, 48, id="TP8-45req-padded-to-48"),
    ],
)
def test_largestep_in_padded_cuda_graphs(
    vllm_runner, monkeypatch, tmp_path, tp, rows, graph
):
    """The large-step block as production runs it: FULL_DECODE_ONLY CUDA
    graphs, a decode step of `rows` requests padded to the captured size
    `graph`, the padding rows routed to expert -1 (VLLM_MOE_SKIP_PADDING).

    The block must be captured into the graph in every layer (its calls happen
    while the stream captures), and the decode must agree with the same run
    under enforce_eager, where every step is an unpadded call of the block,
    within the spread that near-ties of the random-weight model allow."""
    if _arch() != "gfx942":
        pytest.skip("the large-step block is gfx942 only")
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    import flydsl  # noqa: F401  # on gfx942 a missing FlyDSL fails, not skips

    g = torch.Generator().manual_seed(1)
    prompts = [
        torch.randint(1000, 60000, (n,), generator=g).tolist()
        for n in torch.randint(300, 2000, (rows,), generator=g).tolist()
    ]
    # gfx942 runs one decode an engine (`_decodes`), so [0] is the decode.
    (eager,), _ = _decode(
        vllm_runner, monkeypatch, tp, True, prompts, f"{tmp_path}/eager", "gfx942"
    )
    (graphs,), probe = _decode(
        vllm_runner,
        monkeypatch,
        tp,
        True,
        prompts,
        f"{tmp_path}/g",
        "gfx942",
        graph_sizes=[graph],
    )
    for rank in probe:
        captured = [n for n in rank["large_captured"].values() if n is not None]
        assert len(captured) == len(WHOLE + FFN), rank
        assert all(n >= 1 for n in captured), rank
    # Eager and graph runs differ in more than the padding (other attention and
    # GEMM launches, other batch shapes), so their log-probabilities differ a
    # little. The random-weight model's next-token distribution is nearly flat
    # (the chosen token's log-probability is about -7.3, so many tokens are
    # within a few hundredths of it, and lm_head shards that are alike on every
    # rank give exact ties), so the two runs often part at a near-tie. So the
    # check runs per token up to where a request's two runs part: the chosen
    # tokens' log-probabilities agree within LOGPROB_TOL, also at the token
    # where they part, and at most half the requests part. The exact claim,
    # padding rows leave the real rows bit for bit unchanged, is in
    # test_block_padding_rows_change_nothing. This test shows that the block
    # is captured in every layer and that its replays decode like eager calls.
    worst, parted = 0.0, 0
    for a, b in zip(eager, graphs, strict=True):
        for t, (ta, tb) in enumerate(zip(a.token_ids, b.token_ids, strict=True)):
            worst = max(
                worst, abs(a.logprobs[t][ta].logprob - b.logprobs[t][tb].logprob)
            )
            if ta != tb:
                parted += 1
                break
    print(
        f"{tp=} {rows=}: largest log-probability difference {worst:.3e}, "
        f"{parted} of {rows} requests parted at a tie"
    )
    assert worst < LOGPROB_TOL, worst
    assert parted <= rows // 2, parted


@pytest.mark.parametrize("tp", [4, 8])
def test_mono_replay_batch_runs_by_parts(vllm_runner, monkeypatch, tmp_path, tp):
    """gfx942: under --monokernel the replay batch of a step that ends a prompt
    (the prompt's last 128 rows, in layers 3 and 4 here) runs as decode-only
    steps of 32 rows on the mono path, with the real metadata builders:

    - `a`, alone in its step: 4 parts;
    - `b`, ending while `a` decodes: 5 parts, `a`'s row in the first one and
      the last one over rows that the part before it ran;
    - `c`, `a` and 60 more tokens, after a prefix hit: 4 parts over rows that
      the hit replays and new ones.

    The mono engine runs as a deployment does, with FULL_DECODE_ONLY graphs and
    the JIT warmup: once its graphs are captured, the replay batch of a dummy
    prefill has run by parts, and the prompts build no mono kernel. Engines
    without the warmup, as in the other tests, run no part (`_decode`).

    Each replay layer's outputs for those rows are compared with vLLM's path
    as `test_mono_decode_matches_the_model` compares decode tokens: the
    residual within 0.06; x within 0.08, or for a row that took another routing
    at a tie within 0.08 of vLLM's MoE under one of the routings of its tie
    band (at most a third of any 32 rows; their later layers are not
    compared). A row whose residual differs by 0.03 or more, which a decode
    token's may not, is not held to the x bound from that layer on (at most
    one row in 32). The decodes agree within the spread of
    `test_largestep_in_padded_cuda_graphs`."""
    if _arch() != "gfx942":
        pytest.skip("the replay batch runs by parts on gfx942 only")
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    import flydsl  # noqa: F401  # on gfx942 a missing FlyDSL fails, not skips

    import vllm.envs as envs
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    # The engine core in this process: it steps when the test says so.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    g = torch.Generator().manual_seed(2)
    a, b, more = (
        torch.randint(1000, 60000, (n,), generator=g).tolist() for n in (700, 900, 60)
    )
    prompts = {"a": a, "b": b, "c": a + more}
    window, part = 128, 32

    def parts_of(length: int) -> list[list[int]]:
        """A prompt's replay rows, 32 at a time."""
        rows = range(length - window, length)
        return [list(rows[k : k + part]) for k in range(0, window, part)]

    # each phase's replay batches: a's and b's, then c's
    replayed = {
        "ab": parts_of(len(a)) + parts_of(len(b)),
        "c": parts_of(len(a) + len(more)),
    }

    def schedule(path):
        def run(runner):
            engine, done = runner.llm.llm_engine, {}
            params = SamplingParams(
                temperature=0.0, max_tokens=STEPS + 1, logprobs=0, ignore_eos=True
            )

            def add(name):
                prompt = TokensPrompt(prompt_token_ids=prompts[name])
                engine.add_request(name, prompt, params)

            def step_until(finished: int, steps: int = 4 * STEPS):
                for _ in range(steps):
                    for out in engine.step():
                        if out.finished:
                            done[out.request_id] = out
                    if len(done) >= finished:
                        return
                raise AssertionError(f"{len(done)} of {finished} finished")

            runner.llm.collective_rpc("keep_replay_rows")
            add("a")
            for _ in range(2):  # a's prompt, alone, then its first decode step
                engine.step()
            add("b")  # b's prompt ends in a step in which a decodes
            step_until(2)
            runner.llm.collective_rpc("save_capture", args=(f"{path}.ab", True))
            add("c")
            step_until(3)
            runner.llm.collective_rpc("save_capture", args=(f"{path}.c", True))
            # c hit a's first 10 blocks: its replay starts a window before them
            cached = [done[name].num_cached_tokens for name in prompts]
            assert cached == [0, 0, 640], cached
            return [done[name] for name in prompts]

        return run

    # Enough decode rows configured for a 32-row part (one row a request here),
    # and more than the mono path takes in a step: the warmup's decode step
    # builds no kernel of a part's width.
    kwargs = dict(max_num_seqs=64, prefix_caching=True)
    try:
        (on,), probe_on = _decode(
            vllm_runner,
            monkeypatch,
            tp,
            True,
            list(prompts.values()),
            f"{tmp_path}/on",
            "gfx942",
            graph_sizes=[1, 2],
            jit_warmup=True,
            schedule=schedule(f"{tmp_path}/on"),
            **kwargs,
        )
        (off,), probe_off = _decode(
            vllm_runner,
            monkeypatch,
            tp,
            False,
            list(prompts.values()),
            f"{tmp_path}/off",
            "gfx942",
            schedule=schedule(f"{tmp_path}/off"),
            **kwargs,
        )
    finally:
        envs.disable_envs_cache()  # the in-process engine cores turn it on
    # On every rank the dummy prefill's 4 parts ran each time the graphs were
    # captured, the prompts' 4 + 5 + 4 parts took both replay layers on the mono
    # path, and no kernel was built for them.
    for rank in probe_on:
        start = rank["at_start"]
        assert start["parts"] in (4, 8), rank
        assert rank["parts"] == start["parts"] + 13, rank
        assert rank["part_launches"] == len(REPLAYED) * rank["parts"], rank
        assert rank["kernels"] == start["kernels"], rank
    assert all(rank["parts"] == 0 for rank in probe_off), probe_off

    # A replay row's residual differs more than a decode token's (0.03 there):
    # the largest is 0.036 at TP4 and 0.047 at TP8, the same every run. Past
    # 0.03 a row can take another routing outside its tie band (the TP8 row's
    # 6th and 7th scores are 0.024 apart), so its x is not compared.
    res_bound, x_bound, far_bound = 0.06, 0.08, 0.03
    for phase, groups in replayed.items():
        for rank in range(tp):
            got, _ = torch.load(f"{tmp_path}/on.{phase}.rank{rank}")
            want, pinned = torch.load(f"{tmp_path}/off.{phase}.rank{rank}")
            known = {pos for group in groups for pos in group}
            # the decode rows that shared a step with a prompt's end: a's in b's
            beside = sorted({pos for _, pos in want} - known)
            assert len(beside) == (phase == "ab"), beside
            assert {pos for _, pos in got} == known | set(beside)
            flipped: dict[int, int] = {}
            far: set[int] = set()
            for i in REPLAYED:
                errs, res_errs = [], []
                for pos in [*beside, *sorted(known)]:
                    if pos in flipped or pos in far:
                        continue
                    (x, res), (x_ref, res_ref) = got[(i, pos)], want[(i, pos)]
                    res_errs.append(_rel(res, res_ref))
                    where = (phase, rank, i, pos)
                    assert res_errs[-1] < res_bound, f"{where} {res_errs[-1]:.4f}"
                    if res_errs[-1] >= far_bound:
                        far.add(pos)
                        continue
                    err = _rel(x, x_ref)
                    if err < x_bound:
                        errs.append(err)
                        continue
                    alts = [_rel(x, alt) for alt in pinned.get((i, pos), [])]
                    assert min(alts, default=1.0) < x_bound, (
                        f"{where} x {err:.4f}, against the tie band's routings "
                        f"{[round(e, 4) for e in alts]}"
                    )
                    flipped[pos] = i
                assert errs, (phase, rank, i)
                print(
                    f"{tp=} {phase} rank {rank} layer {i}: x error median / max, "
                    f"residual median / max: {statistics.median(errs):.4f} / "
                    f"{max(errs):.4f}, {statistics.median(res_errs):.4f} / "
                    f"{max(res_errs):.4f}; {len(flipped)} of {len(known)} rows "
                    f"flipped so far, past the decode residual bound: "
                    f"{sorted(far)}, the rows beside: {beside}"
                )
            assert len(far) <= len(known) // part, (phase, rank, sorted(far))
            for group in groups:
                parted = [pos for pos in group if pos in flipped]
                assert len(parted) <= len(group) // 3, (phase, rank, parted)

    worst = 0.0
    for mono, ref in zip(on, off, strict=True):
        for t, (ta, tb) in enumerate(zip(mono.token_ids, ref.token_ids, strict=True)):
            la, lb = mono.logprobs[t][ta].logprob, ref.logprobs[t][tb].logprob
            worst = max(worst, abs(la - lb))
            if ta != tb:
                break
    print(f"{tp=}: largest log-probability difference {worst:.3e}")
    assert worst < LOGPROB_TOL, worst
