# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The levers on vLLM's GPU model runner.

``VLLM_K31_BEAT_EAGERPREP``: when the step's logits_indices is the identity
(every scheduled token is a logits row, e.g. a pure verify batch), the sampler
takes a view of the leading hidden-state rows instead of a gather launch.
``prepare_inputs`` marks the batch, ``sample`` reads the mark.

``VLLM_K31_BEAT_DRAFTMETA``: ``execute_model`` marks this thread as in the
target step, the one ``prepare_attn`` call that skips the draft-only attention
groups (``KimiK3ModelState.target_attn_groups``); CUDA-graph capture and the
drafter's own calls run outside it."""

import contextlib
import functools
import os
import threading

import numpy as np
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    DRAFTMETA,
    EAGERPREP,
    is_active,
    preparation_on,
    wrap,
)

# The InputBatch attribute ``prepare_inputs`` sets.
IDENTITY = "sd_logits_indices_is_identity"

# Whether this thread runs ``GPUModelRunner.execute_model``.
_local = threading.local()


def install() -> None:
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    wrap(ModelCudaGraphManager, "capture", _wrap_target_capture)
    wrap(ModelCudaGraphManager, "release_graphs", _wrap_release_graphs)
    wrap(GPUModelRunner, "capture_model", _wrap_capture_model)
    wrap(GPUModelRunner, "execute_model", _wrap_execute_model)
    wrap(GPUModelRunner, "prepare_inputs", _wrap_prepare_inputs)
    wrap(GPUModelRunner, "sample", _wrap_sample)
    wrap(GPUModelRunner, "postprocess_sampled", _wrap_postprocess_sampled)


def alias_drafts(runner) -> bool:
    """K31_GLUE=1: the one-request request state's draft row is the drafter's
    own output buffer, so ``sample_tokens`` needs no per-step D2D copy of the
    seven drafts. Every reader of ``req_states.draft_tokens`` (the next step's
    combine and post-processing on main, after the drafter graph) sees the
    same values as after the stock copy; the drafter graph keeps writing the
    buffer it was captured with."""
    spec = getattr(runner, "speculator", None)
    req = getattr(runner, "req_states", None)
    if req is None:
        return False
    buf = getattr(spec, "draft_tokens", None)
    state = getattr(req, "draft_tokens", None)
    if (
        not isinstance(buf, torch.Tensor)
        or not isinstance(state, torch.Tensor)
        or runner.max_num_reqs != 1
        or getattr(spec, "max_num_reqs", None) != 1
        or runner.pp_handler is not None
        or runner.pcp_manager is not None
        or runner.batch_sharder is not None
        or runner.adaptive_verification is not None
        or state.shape != buf.shape
        or state.shape != (1, runner.num_speculative_steps)
        or state.dtype != buf.dtype
        or state.device != buf.device
        or not buf.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if state.data_ptr() != buf.data_ptr():
        buf.copy_(state)
        req.draft_tokens = buf
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "K31_GLUE: request drafts alias the DSpark output buffer"
        )
    return True


def _wrap_capture_model(stock):
    @functools.wraps(stock)
    def capture_model(self, *args, **kwargs):
        if (
            is_active()
            and os.getenv("K31_GLUE") == "1"
            and not kwargs.get("profile_only", False)
        ):
            alias_drafts(self)
        if (
            is_active()
            and os.getenv("K31_VERIFY_WARMUP") == "1"
            and not kwargs.get("profile_only", False)
            and self.cudagraph_manager is not None
            and _single_target_graph(self.cudagraph_manager)
            and all(
                os.getenv(f"K31_VERIFY_{key}") == "1"
                for key in ("IDS", "TABLE", "POST", "QUERY")
            )
        ):
            from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids

            verify_ids.warmup(self)
            if os.getenv("K31_C1_METADATA") == "1":
                from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                    c1_metadata,
                )

                c1_metadata.warmup(self)
        if (
            not is_active()
            or os.getenv("K31_CONTEXT_FC") != "1"
            or kwargs.get("profile_only", False)
            or self.cudagraph_manager is None
        ):
            return stock(self, *args, **kwargs)
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_fc

        manager = self.cudagraph_manager
        previous = getattr(manager, "_sd_context_fc", None)
        manager._sd_context_fc = context_fc.projection(self.speculator)
        try:
            return stock(self, *args, **kwargs)
        finally:
            manager._sd_context_fc = previous

    return capture_model


def _wrap_release_graphs(stock):
    @functools.wraps(stock)
    def release_graphs(self):
        self._sd_target_head = None
        return stock(self)

    return release_graphs


def _wrap_target_capture(stock):
    """Allow a single FULL target graph to write its own output buffers."""

    @functools.wraps(stock)
    def capture(self, *args, **kwargs):
        self._sd_target_head = None
        if (
            not is_active()
            or os.getenv("K31_TARGET_OUTPUTS", "0") != "1"
            or not _single_target_graph(self)
        ):
            return stock(self, *args, **kwargs)
        previous = getattr(_local, "capture", None)
        _local.capture = self
        _local.output_count = 0
        try:
            model = kwargs.get("model", args[0] if args else None)
            context: contextlib.AbstractContextManager = contextlib.nullcontext()
            if os.getenv("K31_TARGET_HEAD_INLINE", "0") == "1" and model is not None:
                from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                    target_head,
                )

                has_lora = kwargs.get("has_lora", args[8] if len(args) > 8 else False)
                has_aux = kwargs.get(
                    "use_aux_hidden_state_outputs", args[9] if len(args) > 9 else False
                )
                context = target_head.capture(self, model, has_lora, has_aux)
            from vllm.models.kimi_k3.amd.specialized_decode.runtime import embedding

            embedding.reset_eager(torch.accelerator.current_device_index())
            with context:
                result = stock(self, *args, **kwargs)
            _bind_eager_embed(self)
            if _local.output_count:
                from vllm.logger import init_logger

                init_logger(__name__).info(
                    "Kimi target graph uses persistent output buffers (%d auxiliary)",
                    _local.output_count,
                )
            return result
        finally:
            _local.capture = previous
            _local.output_count = 0

    return capture


def _bind_eager_embed(manager) -> None:
    """K31_EAGER_EMBED=1: tie the step-start launch left out of the FULL
    target capture to the graph object it precedes on every replay."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import embedding

    manager._sd_eager_embed = None
    if not embedding.eager_enabled():
        return
    eager = embedding.eager_for(torch.accelerator.current_device_index())
    if eager is None:
        return
    from vllm.config.compilation import CUDAGraphMode

    descs = list(manager._capture_descs.get(CUDAGraphMode.FULL) or [])
    graph = manager.graphs.get(descs[0]) if len(descs) == 1 else None
    if graph is None:
        # A graph without its first kernel must never replay unbound.
        raise RuntimeError("K31_EAGER_EMBED lost its FULL target graph")
    eager.desc = descs[0]
    manager._sd_eager_embed = (eager, graph)
    from vllm.logger import init_logger

    init_logger(__name__).info(
        "K31_EAGER_EMBED: FULL target graph starts at layer 0 (eager embedding)"
    )


def _single_target_graph(manager) -> bool:
    from vllm.config.compilation import CUDAGraphMode

    descs = manager._capture_descs.get(CUDAGraphMode.FULL, ())
    if (
        len(descs) != 1
        or manager._capture_mem_samples is not None
        or not manager.is_last_pp_rank
        or manager.max_num_reqs != 1
        or manager.vllm_config.parallel_config.pipeline_parallel_size != 1
    ):
        return False
    desc = descs[0]
    return (
        desc.num_tokens == 8
        and desc.num_reqs == 1
        and desc.uniform_token_count == 8
        and desc.num_active_loras == 0
        and desc.num_ubatches == 1
    )


def target_output_buffers(
    prefix: torch.Tensor, num_aux: int
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    """Use the persistent buffers allocated by the manager during warmup.

    Only the FULL capture runs the specialized forward with runtime mode
    NONE and an active graph capture. The manager's normal output copies
    become self-copies. No tensor from a graph pool changes ownership.
    """
    manager = getattr(_local, "capture", None)
    if manager is None or not manager.use_aux_hidden_state_outputs:
        return None
    if prefix.shape != (8, 7168) or prefix.dtype != torch.bfloat16:
        return None
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context

    if (
        not torch.cuda.is_current_stream_capturing()
        or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    ):
        return None
    final = manager.hidden_states
    aux = manager.aux_hidden_states
    if final is None or not aux or len(aux) != num_aux:
        return None
    for t in (final, *aux):
        if (
            t.ndim != 2
            or t.shape[0] < 8
            or t.shape[1] != 7168
            or not t.is_contiguous()
            or t.dtype != prefix.dtype
            or t.device != prefix.device
        ):
            return None
    _local.output_count = num_aux
    return final[:8], [t[:8] for t in aux]


def in_target_step() -> bool:
    return getattr(_local, "target_step", False)


@contextlib.contextmanager
def target_step():
    """Marks this thread as in ``execute_model``."""
    prev = in_target_step()
    _local.target_step = True
    try:
        yield
    finally:
        _local.target_step = prev


def _wrap_execute_model(stock):
    @functools.wraps(stock)
    def execute_model(self, *args, **kwargs):
        if not preparation_on(DRAFTMETA):
            return stock(self, *args, **kwargs)
        with target_step():
            return stock(self, *args, **kwargs)

    return execute_model


def logits_indices_is_identity(
    cu_num_logits_np: np.ndarray, query_start_loc_np: np.ndarray, num_reqs: int
) -> bool:
    """Whether ``combine_sampled_and_draft_tokens``'s logits_indices is the
    identity. It puts request i's num_logits rows at [query_end - num_logits,
    query_end) from cu_num_logits[i]; when both cumsums coincide, every request's
    num_logits equals its scheduled tokens and row j is token j."""
    n = num_reqs + 1
    return bool(np.array_equal(cu_num_logits_np[:n], query_start_loc_np[:n]))


def select_logits_rows(
    hidden_states: torch.Tensor, logits_indices: torch.Tensor, is_identity: bool
) -> torch.Tensor:
    """``hidden_states[logits_indices]``; a view of the leading rows (no
    gather launch) when logits_indices is the identity."""
    if is_identity:
        return hidden_states[: logits_indices.shape[0]]
    return hidden_states[logits_indices]


def _wrap_prepare_inputs(stock):
    @functools.wraps(stock)
    def prepare_inputs(
        self, scheduler_output, batch_req_state, batch_desc, num_active_loras
    ):
        input_batch = stock(
            self, scheduler_output, batch_req_state, batch_desc, num_active_loras
        )
        # Adaptive verification reallocates the drafts on the GPU only (the host
        # cumsums no longer describe logits_indices); PCP repartitions.
        setattr(
            input_batch,
            IDENTITY,
            preparation_on(EAGERPREP)
            and not (
                self.adaptive_verification is not None
                and scheduler_output.scheduled_spec_decode_tokens
            )
            and input_batch.num_draft_tokens_per_req is not None
            and self.pcp_manager is None
            and logits_indices_is_identity(
                input_batch.cu_num_logits_np,
                input_batch.query_start_loc_np,
                input_batch.num_reqs,
            ),
        )
        manager = getattr(self, "cudagraph_manager", None)
        if getattr(manager, "_sd_target_head", None) is not None:
            from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                target_head,
            )

            input_batch._sd_head_token = target_head.select(
                manager, input_batch, batch_desc
            )
        return input_batch

    return prepare_inputs


def _wrap_sample(stock):
    @functools.wraps(stock)
    def sample(self, hidden_states, input_batch, grammar_output):
        if (
            self.batch_sharder is not None
            or not preparation_on(EAGERPREP)
            or not getattr(input_batch, IDENTITY, False)
        ):
            return stock(self, hidden_states, input_batch, grammar_output)
        return _sample_identity(self, hidden_states, input_batch, grammar_output)

    return sample


def _sample_identity(self, hidden_states, input_batch, grammar_output):
    """``GPUModelRunner.sample`` without the batch sharder, the logits rows a
    view (``select_logits_rows``)."""
    from vllm.v1.worker.gpu.structured_outputs import grammar_invalid_drafts

    sample_hidden_states = select_logits_rows(
        hidden_states, input_batch.logits_indices, True
    )
    head = None
    if grammar_output is None and getattr(input_batch, "_sd_head_token", None):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import target_head

        head = target_head.for_batch(self.cudagraph_manager, input_batch)
    if head is not None:
        logits = head.run(self.model, sample_hidden_states)
    else:
        logits = self.model.compute_logits(sample_hidden_states)
    from vllm.models.kimi_k3.amd.specialized_decode.levers import dist_verify

    dist = dist_verify.active()
    if dist:
        dist_verify.new_step(logits)

    def gather() -> None:
        # K31_DIST_VERIFY: only the shard verification reads the rank's own
        # columns; every other consumer needs the full logits.
        if dist:
            spec = self.speculator
            dist_verify.gather_full(logits, None if spec is None else spec.draft_logits)

    invalid_drafts = None
    # A diffusion prefill has no logit rows even when a bitmask row arrived for
    # it.
    if grammar_output is not None and logits.shape[0] > 0:
        # Apply grammar bitmask to the logits in-place.
        assert self.structured_outputs_worker is not None
        gather()
        self.structured_outputs_worker.apply_grammar_bitmask(
            logits,
            input_batch,
            grammar_output.structured_output_request_ids,
            grammar_output.grammar_bitmask,
        )
        invalid_drafts = grammar_invalid_drafts(
            input_batch,
            grammar_output.structured_output_request_ids,
            grammar_output.num_acceptable_drafts,
        )

    if input_batch.num_reqs == 0:
        sampler_output = None
    elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
        assert self.sampler is not None
        gather()
        sampler_output = self.sampler(logits, input_batch)
    else:
        # Rejection sampling for spec decoding.
        assert self.rejection_sampler is not None
        assert self.speculator is not None
        samples = getattr(input_batch.logits_indices, "_sd_verify_ids", None)
        if samples is not None and grammar_output is None:
            from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids

            checked = verify_ids.sample(
                self.rejection_sampler,
                logits,
                input_batch,
                self.speculator.draft_logits,
                samples,
            )
            if checked is not None:
                if os.getenv("K31_VERIFY_POST", "0") == "1":
                    if os.getenv("K31_VERIFY_QUERY", "0") == "1":
                        checked.num_rejected._sd_query_batch = input_batch
                        if head is not None and os.getenv("K31_QUERY_EVENT") == "1":
                            from . import sideprep

                            if sideprep.can_share_query_event(self, input_batch):
                                checked._copy_after_draft_prep = True
                    checked.num_rejected._sd_verify_post = (
                        input_batch.idx_mapping,
                        checked.sampled_token_ids,
                        checked.num_sampled,
                        input_batch.query_start_loc,
                        input_batch.seq_lens,
                    )
                return checked, checked.num_sampled, checked.num_rejected
        gather()
        sampler_output = self.rejection_sampler(
            logits,
            input_batch,
            # Draft logits are needed for probabilistic rejection sampling.
            self.speculator.draft_logits,
            invalid_drafts,
        )

    assert sampler_output is not None
    return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected


def _wrap_postprocess_sampled(stock):
    @functools.wraps(stock)
    def postprocess_sampled(
        self,
        idx_mapping,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc=None,
        draft_tokens=None,
    ):
        mark = getattr(num_rejected, "_sd_verify_post", None)
        if mark is not None:
            # A private, single-use marker on a fresh per-step tensor. No
            # runner-global pointer survives a failure or a fallback.
            del num_rejected._sd_verify_post
            batch = getattr(num_rejected, "_sd_query_batch", None)
            if batch is not None:
                del num_rejected._sd_query_batch
            idx, sampled, count, starts, lens = mark
            if (
                draft_tokens is None
                and idx is idx_mapping
                and sampled is sampled_tokens
                and count is num_sampled
                and starts is query_start_loc
                and preparation_on(EAGERPREP)
            ):
                from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                    post_verify,
                )

                if post_verify.try_update(
                    self, idx, sampled, count, num_rejected, starts, lens, batch
                ):
                    return None
        return stock(
            self,
            idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            draft_tokens,
        )

    return postprocess_sampled
