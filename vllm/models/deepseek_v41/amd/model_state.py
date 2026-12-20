# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm model state of DeepSeek-V4.1: the gfx950 --monokernel step glue (fused
SWA metadata, fused LM head and sampler) and, with --monokernel on gfx942, a
prefill's replay batch as decode-only steps. Otherwise every override defers to
the parent.
"""

from collections.abc import Hashable, Iterator
from dataclasses import replace
from functools import cached_property, partial
from itertools import islice
from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono import swa_group_meta
from vllm.models.deepseek_v41.amd.mono.glue import step_glue_on
from vllm.models.deepseek_v41.decoder_replay_layers import (
    ReplayPart,
    ReplayParts,
    RunPart,
    aligned,
)
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


def split_replay_rows(
    kept_lens: np.ndarray, part_rows: int, decode_rows: int, window: int
) -> list[tuple[int, int]] | None:
    """The ranges [lo, hi) of the last request's replay rows that the parts of a
    replay batch hold, each part a decode-only step of `part_rows` rows, or None
    to run the batch whole.

    The requests before the last keep a decode's rows at most and go whole into
    the first part, with the last request's first rows. Each later part holds
    the next `part_rows` of its rows; when fewer are left, the last part starts
    earlier, over rows that the part before it ran.
    """
    *others, last = (int(k) for k in kept_lens)
    whole = sum(others)
    if (
        not max(part_rows, decode_rows + 1) <= last <= window
        or whole >= part_rows
        or any(not 1 <= k <= decode_rows for k in others)
    ):
        return None
    hi = part_rows - whole
    parts = [(0, hi)]
    while hi < last:
        hi = min(hi + part_rows, last)
        parts.append((hi - part_rows, hi))
    return parts


class ReplayPartGraph:
    """A FULL CUDA graph of the replay layers on a part that holds rows of one
    request. A graph reads the addresses it was captured on, so a part's layer
    inputs and the tensors its metadata is built from are copied into buffers
    of this object, which the dummy part it is captured on sizes."""

    def __init__(self, run_layers: RunPart, vllm_config: VllmConfig) -> None:
        self._runner = CUDAGraphWrapper(run_layers, vllm_config, CUDAGraphMode.FULL)
        self._bufs: dict[Hashable, torch.Tensor] = {}
        self._inputs: list[torch.Tensor | None] = []

    @property
    def captured(self) -> bool:
        """Whether there is a graph to replay: `CUDAGraphWrapper.clear_all_graphs`
        drops it."""
        entries = self._runner.concrete_cudagraph_entries.values()
        return any(entry.cudagraph is not None for entry in entries)

    def buf(self, key: Hashable, value: torch.Tensor) -> torch.Tensor:
        """`value` in the buffer of `key`."""
        buf = self._bufs.get(key)
        if buf is None:
            buf = self._bufs[key] = value.clone()
        else:
            buf.copy_(value)
        return buf

    def capture(
        self, forward_context: ForwardContext, inputs: list[torch.Tensor | None]
    ) -> None:
        """Capture the graph on a part's layer inputs, under its forward
        context. A capture launches nothing."""
        self._inputs = [None if t is None else t.clone() for t in inputs]
        with override_forward_context(forward_context):
            self._runner(*self._inputs)

    def run(self, *inputs: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        """Replay the graph on a part's layer inputs, under its forward context."""
        for buf, t in zip(self._inputs, inputs, strict=True):
            assert (buf is None) == (t is None)
            if buf is not None and t is not None:
                buf.copy_(t)
        outputs = self._runner(*self._inputs)
        assert outputs is not None
        return outputs


def _handed(
    graph: ReplayPartGraph | None, key: Hashable, tensor: torch.Tensor
) -> torch.Tensor:
    """`tensor` as a part hands it to its metadata builds: in the buffer of the
    graph that runs the part, or aligned."""
    return aligned(tensor) if graph is None else graph.buf(key, tensor)


class DeepseekV41RocmModelState(DeepseekV41ModelState):
    _mono_head: Any = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._zero_replay_start: torch.Tensor | None = None
        # the batch of the step whose attention metadata was built last
        self._step_batch: Any | None = None
        # the replay builders that count a request as a decode by its rows
        self._replay_split_builders: list[Any] = []
        # whether the JIT warmup has compiled the kernels of a replay part
        self._replay_parts_warm = False
        # the graph that runs a part of one request's rows, once captured
        self._replay_part_graph: ReplayPartGraph | None = None

    def _build_attn_metadata(
        self,
        input_batch: Any,
        cudagraph_mode: Any,
        block_tables: Any,
        slot_mappings: Any,
        attn_groups: Any,
        kv_cache_config: Any,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: Any | None = None,
    ) -> dict[str, Any]:
        prelaunched: list[Any] = []
        if not for_capture:
            self._step_batch = input_batch
            if step_glue_on():
                prelaunched = swa_group_meta.prelaunch_swa(
                    input_batch,
                    cudagraph_mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    ubatch_idx,
                    model_specific_attn_metadata,
                )
        for builder in prelaunched:
            builder.decode_meta_prelaunched = True
        try:
            return super()._build_attn_metadata(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        finally:
            for builder in prelaunched:
                builder.decode_meta_prelaunched = False

    def _upload_replay_start(self, values: Any, num_reqs: int) -> Any:
        # No replaying request: skip the host-to-device copy (unread then).
        if step_glue_on() and not values.any():
            if self._zero_replay_start is None:
                self._zero_replay_start = torch.zeros_like(self._replay_start)
            return self._zero_replay_start[:num_reqs]
        return super()._upload_replay_start(values, num_reqs)

    # -- mono step glue of the draft and the FULL graphs --------------------
    def full_graph_returns_outputs(self) -> bool:
        return step_glue_on() or super().full_graph_returns_outputs()

    def update_draft_decode_metadata(
        self, attn_groups: Any, attn_metadata: dict[str, Any]
    ) -> bool:
        if not step_glue_on():
            return super().update_draft_decode_metadata(attn_groups, attn_metadata)
        from vllm.models.deepseek_v41.amd.mono import draft_swa_meta

        return draft_swa_meta.update_groups(attn_groups, attn_metadata)

    def prepare_draft_inputs(
        self, shared: dict[str, Any], groups: list[dict[str, Any]]
    ) -> bool:
        if not step_glue_on():
            return super().prepare_draft_inputs(shared, groups)
        from vllm.models.deepseek_v41.amd.mono import draft_prepare

        return draft_prepare.prepare_groups(shared, groups)

    # -- fused LM head / sampling / verify (mono/lm_head) ------------------
    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        if not self._mono_head_supported():
            return super().custom_sampler(sampler)
        from vllm.models.deepseek_v41.amd.mono.lm_head.head import MonoLmHead
        from vllm.models.deepseek_v41.amd.mono.lm_head.sampler import (
            MonoRejectionSampler,
            MonoSampler,
        )
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        mono_sampler = MonoSampler(sampler)
        base_rejection = None
        mono_rejection = None
        spec = self.vllm_config.speculative_config
        if spec is not None:
            base_rejection = RejectionSampler(sampler, spec, self.device)
            mono_rejection = MonoRejectionSampler(base_rejection)
        head = MonoLmHead(
            self, self.vllm_config, self.model, self.device, mono_sampler,
            base_rejection,
        )  # fmt: skip
        mono_sampler.mono_head = head
        if mono_rejection is not None:
            mono_rejection.mono_head = head
        self._mono_head = head
        head.warm_up()
        logger.info_once(
            "DSv4.1 mono decode: fused LM head + sampling + verify enabled (TP%d).",
            head.tp,
        )
        return mono_sampler, mono_rejection

    def _mono_head_supported(self) -> bool:
        reason = self._mono_head_unsupported()
        if reason is not None and step_glue_on():
            logger.info_once("DSv4.1 mono decode: fused LM head off: %s.", reason)
        return reason is None

    def _mono_head_unsupported(self) -> str | None:
        from vllm.platforms import current_platform

        cfg = self.vllm_config
        spec = cfg.speculative_config
        if not step_glue_on() or not current_platform.is_rocm():
            return "mono step glue is off"
        par = cfg.parallel_config
        if par.tensor_parallel_size < 2:
            return "needs TP >= 2"
        if (
            par.pipeline_parallel_size != 1
            or par.data_parallel_size != 1
            or par.prefill_context_parallel_size != 1
            or par.decode_context_parallel_size != 1
        ):
            return "PP/DP/PCP/DCP"
        if par.enable_batch_sharded_sampling:
            # the runner samples these without compute_sample_logits
            return "batch-sharded sampling"
        if getattr(cfg, "watermark_config", None) is not None:
            return "watermarking"
        mc = cfg.model_config
        if mc.enable_trace_replay or mc.return_sampling_mask or mc.use_fp64_gumbel:
            # Sampler.__call__ applies these; the served steps skip it
            return "trace replay, sampling masks or fp64 Gumbel noise"
        if envs.VLLM_COMPUTE_NANS_IN_LOGITS:
            return "NaN counting in logits"
        if not hasattr(self.model, "compute_logits_local"):
            return "the model has no compute_logits_local"
        if spec is not None and (
            spec.enable_adaptive_verification
            or spec.rejection_sample_method == "fly"
            or spec.fly_window_size is not None
        ):
            return "adaptive verification or fly rejection (or its cost overlay)"
        lm = getattr(self.model, "language_model", self.model)
        lp = getattr(lm, "logits_processor", None)
        if lp is None or lp.scale != 1.0 or lp.soft_cap is not None:
            return "logits are scaled or soft-capped"
        return None

    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, input_batch: Any
    ) -> torch.Tensor:
        if (
            self._mono_head is not None
            and input_batch.logits_indices.shape[0] == input_batch.num_tokens
        ):
            # Every token is a logits row, so logits_indices is arange(n): a
            # view instead of a gather launch.
            return hidden_states[: input_batch.num_tokens]
        return super().select_sample_hidden_states(hidden_states, input_batch)

    def take_draft_counts(self, input_batch: Any) -> Any:
        head = self._mono_head
        return head.take_draft_counts(input_batch) if head is not None else None

    def post_update_done(self, sampled_tokens: torch.Tensor) -> bool:
        head = self._mono_head
        return head is not None and head.post_update_done(sampled_tokens)

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head, batch, self._step_batch = self._mono_head, self._step_batch, None
        if (
            head is not None
            and batch is not None
            and batch.logits_indices.shape[0] == hidden_states.shape[0]
        ):
            masked = bool(self.vllm_config.model_config.masked_token_ids)
            head.begin(batch, None, masked)
            if head.serve(hidden_states):
                # The sampler takes the head's tokens; nothing reads these logits.
                return hidden_states.new_empty((hidden_states.shape[0], 0))
        return super().compute_sample_logits(hidden_states)

    # -- a prefill's replay batch as decode-only steps ----------------------
    @cached_property
    def _replay_part_rows(self) -> int:
        """Rows of the decode-only steps a prefill's replay batch runs as, or 0
        to run it whole. With --monokernel on gfx942 the mono decode layers take
        such a step as two launches a layer, and its SWA metadata is one launch.
        They route text tokens only, adaptive verification sizes the decodes on
        the device alone, and the decode buffers hold every request's decode
        rows at most."""
        from vllm.models.deepseek_v41.amd import ops
        from vllm.models.deepseek_v41.amd.mono_decode import MAX_ROWS_GFX942
        from vllm.models.deepseek_v41.amd.ops.swa_decode_meta import GFX942_MAX_ROWS

        rows = min(MAX_ROWS_GFX942, GFX942_MAX_ROWS)
        spec = self.vllm_config.speculative_config
        model = getattr(self.model, "language_model", self.model).model
        decode_rows = min(
            (b.decode_threshold for b in self._replay_split_builders), default=0
        )
        if (
            not ops.enabled()
            or self.vllm_config.model_config.supports_multimodal_inputs
            or (spec is not None and spec.enable_adaptive_verification)
            or rows > self.max_num_reqs * decode_rows
            or any(
                layer.mono is None or layer.mono.ffn_only
                for layer in islice(
                    model.layers, model.decoder_replay_start, model.end_layer
                )
            )
        ):
            return 0
        logger.info_once(
            "DSv4.1 mono decode: a prefill's replay batch runs as decode-only "
            "steps of %d rows.",
            rows,
        )
        return rows

    def _init_replay_attn_groups(self, attn_groups: Any, kv_cache_config: Any) -> None:
        super()._init_replay_attn_groups(attn_groups, kv_cache_config)
        assert self._replay_attn_groups is not None
        self._replay_split_builders = [
            builder
            for groups in self._replay_attn_groups
            for per_cache in groups
            for group in per_cache
            for builder in group.metadata_builders
            if getattr(builder, "decode_threshold", None) is not None
        ]

    def _replay_parts(
        self,
        kept_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kept_slot_mappings: torch.Tensor,
        kv_cache_config: Any,
        replay_start: torch.Tensor,
    ) -> ReplayParts | None:
        # Without the JIT warmup the batch stays whole: a prompt compiles no
        # kernel of the parts' width while serving.
        if not self._replay_parts_warm:
            return None
        layers, part_rows = self.decoder_replay_layers, self._replay_part_rows
        assert layers is not None
        parts = split_replay_rows(
            np.diff(kept_batch.query_start_loc_np),
            part_rows,
            min(b.decode_threshold for b in self._replay_split_builders),
            layers.window,
        )
        if parts is None:
            return None
        return partial(
            self._iter_replay_parts,
            parts,
            part_rows,
            kept_batch,
            block_tables,
            kept_slot_mappings,
            kv_cache_config,
            replay_start,
        )

    def _iter_replay_parts(
        self,
        parts: list[tuple[int, int]],
        part_rows: int,
        kept_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kept_slot_mappings: torch.Tensor,
        kv_cache_config: Any,
        replay_start: torch.Tensor,
    ) -> Iterator[ReplayPart]:
        """Each part's rows [lo, hi) of the replay batch, its forward context
        and, for a part of one request's rows, the graph that runs it once it
        is captured. A part's metadata is built once the part before it has
        run: a builder keeps the metadata it built."""
        num_reqs = kept_batch.num_reqs
        last = num_reqs - 1
        starts, starts_np = kept_batch.query_start_loc, kept_batch.query_start_loc_np
        whole = int(starts_np[last])
        kept_last = int(starts_np[num_reqs]) - whole
        builders = self._replay_split_builders
        thresholds = [b.decode_threshold for b in builders]
        for p, (lo, hi) in enumerate(parts):
            # The first part holds every request, the later ones the last alone.
            first_req, lo = (0, 0) if p == 0 else (last, whole + lo)
            hi += whole
            reqs = slice(first_req, num_reqs)
            # A part of the last request's rows alone is built for the graph:
            # what its metadata is built from sits at the graph's addresses.
            graph = self._replay_part_graph if first_req == last else None
            hand = partial(_handed, graph)
            # The last request's rows are the last of a sequence that ends with
            # them: the rows after them are not there yet.
            later = whole + kept_last - hi
            seq_lens = kept_batch.seq_lens[reqs].clone()
            seq_lens[-1] -= later
            seq_lens_cpu = kept_batch.seq_lens_cpu_upper_bound[reqs].clone()
            seq_lens_cpu[-1] -= later
            prompt_lens = kept_batch.prompt_lens
            if prompt_lens is not None:
                prompt_lens = hand("prompt_lens", prompt_lens[reqs])
            part_starts = (starts[first_req:] - lo).clamp(0, part_rows)
            part_batch = replace(
                kept_batch,
                req_ids=kept_batch.req_ids[reqs],
                num_reqs=num_reqs - first_req,
                num_reqs_after_padding=num_reqs - first_req,
                idx_mapping_np=kept_batch.idx_mapping_np[reqs],
                num_tokens=part_rows,
                num_tokens_after_padding=part_rows,
                query_start_loc=hand("query_start_loc", part_starts),
                query_start_loc_np=(starts_np[first_req:] - lo).clip(0, part_rows),
                max_query_len=part_rows,
                seq_lens=hand("seq_lens", seq_lens),
                seq_lens_cpu_upper_bound=seq_lens_cpu,
                is_prefilling_np=kept_batch.is_prefilling_np[reqs],
                positions=hand("positions", kept_batch.positions[lo:hi]),
                prompt_lens=prompt_lens,
            )
            tables = (hand(("table", i), t[reqs]) for i, t in enumerate(block_tables))
            # The part is one decode-only step: its rows count as decodes.
            for b in builders:
                b.decode_threshold = part_rows
            try:
                context = self._replay_forward_context(
                    part_batch,
                    tuple(tables),
                    hand("slot_mappings", kept_slot_mappings[:, lo:hi]),
                    kv_cache_config,
                    hand("kv_start", self._kept_kv_start[reqs]),
                    hand("first_kv_start", replay_start[reqs]),
                    self._kept_is_padding[:part_rows],
                    cudagraph_runtime_mode=(
                        CUDAGraphMode.NONE if graph is None else CUDAGraphMode.FULL
                    ),
                )
            finally:
                for b, threshold in zip(builders, thresholds):
                    b.decode_threshold = threshold
            run = graph.run if graph is not None and graph.captured else None
            yield lo, hi, context, run

    def capture_inner_cudagraphs(
        self,
        input_buffers: Any,
        block_tables: Any,
        attn_groups: Any,
        kv_cache_config: Any,
        stream: Any | None = None,
    ) -> None:
        super().capture_inner_cudagraphs(
            input_buffers, block_tables, attn_groups, kv_cache_config, stream
        )
        # JIT warmup: run a dummy prefill's replay batch by parts, which
        # compiles the kernels of that step width; prompts take the parts from
        # here on. Every slot is padded: nothing is written. A part takes no
        # more workspace than a decode-only step of every request's decode rows,
        # which the warmup steps have sized before the graphs that serve are
        # captured.
        layers = self.decoder_replay_layers
        if (
            layers is None
            or not self.vllm_config.kernel_config.enable_jit_warmup
            or not self._replay_part_rows
            or layers.window >= self.max_num_tokens
        ):
            return
        self._replay_parts_warm = True
        self._replay_part_graph = None
        num_tokens = layers.window + 1
        self._prepare_replay_batch(
            InputBatch.make_dummy(1, num_tokens, input_buffers, is_prefill=True),
            CUDAGraphMode.NONE,
            block_tables.get_dummy_block_tables(1),
            block_tables.get_dummy_slot_mappings(num_tokens),
            attn_groups,
            kv_cache_config,
            self._replay_start[:1].zero_(),
        )
        replay, layers.replay_batch = layers.replay_batch, None
        if replay is None or replay.parts is None:
            self._replay_parts_warm = False  # nothing was compiled
            return
        config = self.vllm_config.model_config.hf_config
        act = self.vllm_config.model_config.dtype
        hc, h, f32 = config.hc_mult, config.hidden_size, torch.float32
        # hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
        shapes = [(h,), (), (), (hc,), (hc, 1), (hc, hc), (hc, h)]
        dtypes = [act, torch.int64, torch.int32, f32, f32, f32, act]
        num_rows = replay.rows.numel()
        row_inputs = [
            torch.zeros(num_rows, *shape, dtype=dtype, device=self.device)
            for shape, dtype in zip(shapes, dtypes)
        ]
        layers.run_parts(replay.parts(), row_inputs)
        # The dummy's first part again, now built for the graph of a part of
        # one request's rows, to capture that graph on the model graphs' stream.
        self._replay_part_graph = graph = ReplayPartGraph(
            layers.run_layers, self.vllm_config
        )
        with graph_capture(self.device, stream):
            lo, hi, context, _ = next(iter(replay.parts()))
            graph.capture(context, [t[lo:hi] for t in row_inputs])
        logger.info_once(
            "DSv4.1 mono decode: a part of one request's rows replays a CUDA "
            "graph of the replay layers."
        )
