# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group
from vllm.model_executor.layered_prefill import LayerSlice, layer_group_context
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.input_batch import InputBatch

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.distributed.pp_transport import PPTransport
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


class LayeredModelCudaGraphManager(ModelCudaGraphManager):
    """Capture local prefill groups alongside decode lower/upper/full graphs."""

    def _init_candidates(self) -> None:
        super()._init_candidates()
        groups = self.vllm_config.scheduler_config.num_layer_groups
        decode_slices: Sequence[LayerSlice] = [
            *(cast(LayerSlice, ("lower", g)) for g in range(1, groups)),
            *(cast(LayerSlice, ("upper", g)) for g in range(groups - 1)),
        ]
        mixed_mode = self.cudagraph_mode.mixed_mode()
        decode_mode = self.cudagraph_mode.decode_mode()
        has_separate_full_decode = (
            self.cudagraph_mode.separate_routine() and decode_mode == CUDAGraphMode.FULL
        )
        if mixed_mode in self._capture_descs:
            descs = []
            for desc in self._capture_descs[mixed_mode]:
                for group in [None, *range(groups)]:
                    descs.append(replace(desc, layer_group_idx=group))
                if (
                    not has_separate_full_decode
                    and desc.num_tokens <= self.max_num_reqs
                ):
                    for sl in decode_slices:
                        descs.append(replace(desc, layer_group_idx=sl))
            self._capture_descs[mixed_mode] = descs

        if has_separate_full_decode and CUDAGraphMode.FULL in self._capture_descs:
            base_full = self._capture_descs[CUDAGraphMode.FULL]
            # Keep full-depth (None) descriptors first so memory profiling
            # samples full-depth graphs and allocates the pool at full depth.
            expanded = list(base_full)
            for desc in base_full:
                if desc.uniform_token_count is not None:
                    for sl in decode_slices:
                        expanded.append(replace(desc, layer_group_idx=sl))
            self._capture_descs[CUDAGraphMode.FULL] = expanded


def stage_layered_intermediates(
    buffers: IntermediateTensors,
    batch: InputBatch,
    incoming: dict[str, IntermediateTensors],
) -> IntermediateTensors:
    """Gather continuations into capture buffers in the V2 batch's order."""
    staged = buffers[: batch.num_tokens_after_padding]
    for key, buffer in staged.items():
        parts = [incoming[req_id][key] for req_id in batch.req_ids]
        if len(parts) == 1:
            buffer[: batch.num_tokens].copy_(parts[0], non_blocking=True)
        else:
            torch.cat(parts, dim=0, out=buffer[: batch.num_tokens])
        buffer[batch.num_tokens :].zero_()
    return staged


class LayeredPrefillRunner:
    """Retain each request's activations across local groups and PP transfers."""

    def __init__(
        self,
        model_runner: "GPUModelRunner",
        num_groups: int,
        execute_full_model: Callable[[SchedulerOutput], object] | None = None,
        max_concurrent_batches: int = 1,
        pp_transport: "PPTransport | None" = None,
    ) -> None:
        self.model_runner = model_runner
        self.num_groups = num_groups
        self.activations: dict[str, IntermediateTensors] = {}
        self.execute_full_model = execute_full_model
        self.max_concurrent_batches = max_concurrent_batches
        self.pp_transport = pp_transport
        self._tick_events: deque[torch.cuda.Event] = deque()

    def remove_requests(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids | (output.preempted_req_ids or set()):
            self.activations.pop(req_id, None)

    @staticmethod
    def _split_activations(
        tensors: IntermediateTensors,
        req_ids: list[str],
        num_tokens: dict[str, int],
    ) -> dict[str, IntermediateTensors]:
        activations = {}
        offset = 0
        for req_id in req_ids:
            end = offset + num_tokens[req_id]
            activations[req_id] = tensors[offset:end]
            offset = end
        return activations

    @staticmethod
    def _merge_scheduled_batches(
        local: SchedulerOutput, decode: SchedulerOutput
    ) -> SchedulerOutput:
        assert local.num_scheduled_tokens.keys().isdisjoint(decode.num_scheduled_tokens)
        cached_local = local.scheduled_cached_reqs
        cached_decode = decode.scheduled_cached_reqs
        if cached_local.new_token_ids or cached_decode.new_token_ids:
            new_token_ids = (
                cached_local.new_token_ids or [[] for _ in cached_local.req_ids]
            ) + (cached_decode.new_token_ids or [[] for _ in cached_decode.req_ids])
        else:
            new_token_ids = []
        cached = CachedRequestData(
            req_ids=cached_local.req_ids + cached_decode.req_ids,
            new_token_ids=new_token_ids,
            new_block_ids=cached_local.new_block_ids + cached_decode.new_block_ids,
            num_computed_tokens=(
                cached_local.num_computed_tokens + cached_decode.num_computed_tokens
            ),
            num_output_tokens=(
                cached_local.num_output_tokens + cached_decode.num_output_tokens
            ),
        )
        mamba_checkpoints = local.mamba_prefill_checkpoints
        if decode.mamba_prefill_checkpoints:
            mamba_checkpoints = dict(mamba_checkpoints or {})
            for group_id, ckpts in decode.mamba_prefill_checkpoints.items():
                mamba_checkpoints[group_id] = {
                    **mamba_checkpoints.get(group_id, {}),
                    **ckpts,
                }
        return replace(
            local,
            scheduled_new_reqs=local.scheduled_new_reqs + decode.scheduled_new_reqs,
            scheduled_cached_reqs=cached,
            num_scheduled_tokens=(
                local.num_scheduled_tokens | decode.num_scheduled_tokens
            ),
            total_num_scheduled_tokens=(
                local.total_num_scheduled_tokens + decode.total_num_scheduled_tokens
            ),
            scheduled_spec_decode_tokens=(
                local.scheduled_spec_decode_tokens | decode.scheduled_spec_decode_tokens
            ),
            scheduled_encoder_inputs=(
                local.scheduled_encoder_inputs | decode.scheduled_encoder_inputs
            ),
            encoder_input_updates=(
                local.encoder_input_updates | decode.encoder_input_updates
            ),
            finished_req_ids=local.finished_req_ids | decode.finished_req_ids,
            preempted_req_ids=(
                (local.preempted_req_ids or set()) | (decode.preempted_req_ids or set())
            ),
            free_encoder_mm_hashes=(
                local.free_encoder_mm_hashes + decode.free_encoder_mm_hashes
            ),
            has_structured_output_requests=(
                local.has_structured_output_requests
                or decode.has_structured_output_requests
            ),
            pending_structured_output_tokens=(
                local.pending_structured_output_tokens
                or decode.pending_structured_output_tokens
            ),
            has_structured_output_spec_decode=(
                local.has_structured_output_spec_decode
                or decode.has_structured_output_spec_decode
            ),
            mamba_prefill_checkpoints=mamba_checkpoints,
        )

    def _receive_prefill_if_ready(
        self, stages: list[SchedulerOutput], pp: "GroupCoordinator"
    ) -> None:
        if pp.is_first_rank:
            return
        previous = stages[pp.rank_in_group - 1]
        if (
            previous.layer_group_idx == self.num_groups - 1
            and previous.total_num_scheduled_tokens > 0
        ):
            assert self.pp_transport is not None
            incoming = self.pp_transport.recv(pp)
            self.activations.update(
                self._split_activations(
                    incoming,
                    list(previous.num_scheduled_tokens),
                    previous.num_scheduled_tokens,
                )
            )

    def execute_model(self, output: SchedulerOutput) -> ModelRunnerOutput | None:
        if self._tick_events:
            # Include the preceding tick's sampling before retiring its inputs.
            self._tick_events[-1].record()
        if len(self._tick_events) == self.max_concurrent_batches:
            self._tick_events.popleft().synchronize()
        self._tick_events.append(torch.cuda.Event())
        pp = get_pp_group()
        stages = output.layered_prefill_outputs
        assert stages is not None
        local = stages[pp.rank_in_group]
        self.remove_requests(output)
        self.model_runner.update_pp_decode_requests()

        decode = output.layered_decode_output
        has_prefill = local.total_num_scheduled_tokens > 0
        has_decode = decode is not None and decode.total_num_scheduled_tokens > 0
        hidden_parts = None

        if has_prefill and has_decode and pp.is_first_rank:
            assert decode is not None
            self._execute_joint_step(stages, local, decode, pp)
            result = None
        else:
            result, hidden_parts = self._execute_disjoint_step(
                stages, local, decode, pp
            )

        completed = stages[-1]
        prefill_complete = (
            completed.layer_group_idx == self.num_groups - 1
            and completed.total_num_scheduled_tokens > 0
        )
        if prefill_complete or has_decode:
            completion = output.layered_completion_output
            if completion is None:
                completion = completed
            self._prepare_completion(completion, hidden_parts)
            return None
        assert result is None or isinstance(result, ModelRunnerOutput)
        return result

    def _execute_joint_step(
        self,
        stages: list[SchedulerOutput],
        local: SchedulerOutput,
        decode: SchedulerOutput,
        pp: "GroupCoordinator",
    ) -> None:
        from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

        group_idx = local.layer_group_idx
        assert group_idx is not None

        decode_incoming = None
        if not pp.is_first_rank:
            assert self.pp_transport is not None
            decode_incoming = self.pp_transport.recv(pp)

        joint_sched = self._merge_scheduled_batches(local, decode)
        self.model_runner.apply_step_state(joint_sched, advance_pp=False)

        decode_inter: dict[str, IntermediateTensors] | None = None
        if group_idx > 0:
            lower_slice: LayerSlice = ("lower", group_idx)
            with layer_group_context(
                self.model_runner.model, lower_slice, self.num_groups
            ):
                lower_result = self.model_runner.execute_model(
                    decode,
                    decode_incoming,
                    advance_pp=False,
                    layer_slice=lower_slice,
                    update_state=False,
                    preprocess_state=True,
                )
            assert isinstance(lower_result, IntermediateTensors)
            state = self.model_runner.execute_model_state
            assert state is not None
            decode_inter = self._split_activations(
                lower_result, state.input_batch.req_ids, decode.num_scheduled_tokens
            )

        joint_inputs: dict[str, IntermediateTensors] | None = None
        if group_idx > 0 or not pp.is_first_rank:
            joint_inputs = {
                req_id: self.activations.pop(req_id)
                for req_id in local.num_scheduled_tokens
            }
            if decode_inter is not None:
                joint_inputs.update(decode_inter)
            else:
                assert decode_incoming is not None
                decode_req_ids = sort_batch_req_ids(
                    decode.num_scheduled_tokens,
                    decode.scheduled_spec_decode_tokens,
                    self.model_runner.decode_query_len,
                )
                joint_inputs.update(
                    self._split_activations(
                        decode_incoming, decode_req_ids, decode.num_scheduled_tokens
                    )
                )

        with layer_group_context(self.model_runner.model, group_idx, self.num_groups):
            joint_result = self.model_runner.execute_model(
                joint_sched,
                joint_inputs,
                advance_pp=False,
                layer_slice=group_idx,
                update_state=False,
                preprocess_state=group_idx == 0,
            )

        if group_idx < self.num_groups - 1:
            assert isinstance(joint_result, IntermediateTensors)
            state = self.model_runner.execute_model_state
            assert state is not None
            parts = self._split_activations(
                joint_result,
                state.input_batch.req_ids,
                joint_sched.num_scheduled_tokens,
            )
            for req_id in local.num_scheduled_tokens:
                self.activations[req_id] = IntermediateTensors(
                    {k: v.clone() for k, v in parts[req_id].items()}
                )
            decode_inter = {
                req_id: parts[req_id] for req_id in decode.num_scheduled_tokens
            }
            upper_slice: LayerSlice = ("upper", group_idx)
            with layer_group_context(
                self.model_runner.model, upper_slice, self.num_groups
            ):
                upper_result = self.model_runner.execute_model(
                    decode,
                    decode_inter,
                    advance_pp=False,
                    layer_slice=upper_slice,
                    update_state=False,
                    preprocess_state=False,
                )
            if not pp.is_last_rank:
                assert (
                    isinstance(upper_result, IntermediateTensors)
                    and self.pp_transport is not None
                )
                state = self.model_runner.execute_model_state
                assert state is not None
                outgoing = {
                    k: v[: state.input_batch.num_tokens]
                    for k, v in upper_result.tensors.items()
                }
                self.pp_transport.send(outgoing, pp)
        elif not pp.is_last_rank:
            assert (
                isinstance(joint_result, IntermediateTensors)
                and self.pp_transport is not None
            )
            state = self.model_runner.execute_model_state
            assert state is not None
            parts = self._split_activations(
                joint_result,
                state.input_batch.req_ids,
                joint_sched.num_scheduled_tokens,
            )
            decode_req_ids = sort_batch_req_ids(
                decode.num_scheduled_tokens,
                decode.scheduled_spec_decode_tokens,
                self.model_runner.decode_query_len,
            )
            decode_outgoing = {
                key: torch.cat([parts[req_id][key] for req_id in decode_req_ids])
                for key in joint_result.tensors
            }
            self.pp_transport.send(decode_outgoing, pp)
            self.pp_transport.wait_sends()
            prefill_outgoing = {
                key: torch.cat(
                    [parts[req_id][key] for req_id in local.num_scheduled_tokens]
                )
                for key in joint_result.tensors
            }
            self.pp_transport.send(prefill_outgoing, pp)

        self._receive_prefill_if_ready(stages, pp)
        if self.pp_transport is not None:
            self.pp_transport.wait_sends()
        return None

    def _execute_disjoint_step(
        self,
        stages: list[SchedulerOutput],
        local: SchedulerOutput,
        decode: SchedulerOutput | None,
        pp: "GroupCoordinator",
    ) -> tuple[ModelRunnerOutput | None, dict[str, IntermediateTensors] | None]:
        inputs = None
        if local.num_scheduled_tokens and (
            local.layer_group_idx != 0 or not pp.is_first_rank
        ):
            inputs = {
                req_id: self.activations.pop(req_id)
                for req_id in local.num_scheduled_tokens
            }
        with layer_group_context(
            self.model_runner.model, local.layer_group_idx, self.num_groups
        ):
            result = self.model_runner.execute_model(local, inputs, advance_pp=False)

        prefill_outgoing: dict[str, torch.Tensor] | None = None
        if isinstance(result, IntermediateTensors):
            state = self.model_runner.execute_model_state
            assert state is not None
            req_ids = state.input_batch.req_ids
            if local.layer_group_idx == self.num_groups - 1:
                assert not pp.is_last_rank and self.pp_transport is not None
                parts = self._split_activations(
                    result, req_ids, local.num_scheduled_tokens
                )
                prefill_outgoing = {
                    key: torch.cat(
                        [parts[req_id][key] for req_id in local.num_scheduled_tokens]
                    )
                    for key in result.tensors
                }
            else:
                saved = IntermediateTensors(
                    {
                        k: v[: local.total_num_scheduled_tokens].clone()
                        for k, v in result.items()
                    }
                )
                self.activations.update(
                    self._split_activations(saved, req_ids, local.num_scheduled_tokens)
                )
            result = EMPTY_MODEL_RUNNER_OUTPUT

        completed = stages[-1]
        prefill_complete = (
            completed.layer_group_idx == self.num_groups - 1
            and completed.total_num_scheduled_tokens > 0
        )
        has_decode = decode is not None and decode.total_num_scheduled_tokens > 0
        hidden_parts: dict[str, IntermediateTensors] | None = None
        if has_decode:
            if prefill_complete and pp.is_last_rank:
                state = self.model_runner.execute_model_state
                assert state is not None and state.hidden_states is not None
                hidden_parts = self._split_activations(
                    IntermediateTensors(
                        {
                            "hidden_states": state.hidden_states[
                                : completed.total_num_scheduled_tokens
                            ].clone()
                        }
                    ),
                    state.input_batch.req_ids,
                    completed.num_scheduled_tokens,
                )
            assert self.execute_full_model is not None and decode is not None
            decode_result = self.execute_full_model(decode)
            assert decode_result is None
            if hidden_parts is not None:
                state = self.model_runner.execute_model_state
                assert state is not None and state.hidden_states is not None
                hidden_parts.update(
                    self._split_activations(
                        IntermediateTensors({"hidden_states": state.hidden_states}),
                        state.input_batch.req_ids,
                        decode.num_scheduled_tokens,
                    )
                )

        if prefill_outgoing is not None:
            assert self.pp_transport is not None
            if has_decode:
                self.pp_transport.wait_sends()
            self.pp_transport.send(prefill_outgoing, pp)

        self._receive_prefill_if_ready(stages, pp)
        if self.pp_transport is not None:
            self.pp_transport.wait_sends()
        assert result is None or isinstance(result, ModelRunnerOutput)
        return result, hidden_parts

    def _prepare_completion(
        self,
        completed: SchedulerOutput,
        hidden_parts: dict[str, IntermediateTensors] | None = None,
    ) -> None:
        runner = self.model_runner
        state = runner.execute_model_state
        if (
            state is not None
            and set(state.input_batch.req_ids) == completed.num_scheduled_tokens.keys()
            and hidden_parts is None
        ):
            if state.finished_req_ids != completed.finished_req_ids:
                runner.execute_model_state = state._replace(
                    finished_req_ids=completed.finished_req_ids
                )
            return
        num_computed_tokens_np = runner.req_states.num_computed_tokens_np
        reqs = completed.scheduled_cached_reqs
        for req_id, num_computed in zip(reqs.req_ids, reqs.num_computed_tokens):
            req_index = runner.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed
        np.minimum(
            num_computed_tokens_np,
            runner.req_states.prefill_len.np,
            out=runner.req_states.num_computed_prefill_tokens,
        )
        batch_state, _ = runner.gather_batch_req_state(completed, dummy_run=False)
        assert batch_state is not None
        desc = BatchExecutionDescriptor(
            CUDAGraphMode.NONE,
            completed.total_num_scheduled_tokens,
            len(completed.num_scheduled_tokens),
        )
        # Only fully computed rows participate in sampling and PP broadcast.
        # Other prefill rows remain in self.activations for the next iteration.
        batch = runner.prepare_inputs(completed, batch_state, desc, 0)
        if runner.lora_config:
            runner._set_active_loras(
                *runner.lora_state.make_lora_inputs(
                    batch.req_ids,
                    batch.idx_mapping_np,
                    batch.num_scheduled_tokens,
                    np.diff(batch.cu_num_logits_np),
                )
            )
        if state is None:
            from vllm.v1.worker.gpu.model_runner import ExecuteModelState

            state = ExecuteModelState(
                batch,
                None,
                None,
                None,
                None,
                None,
                completed.finished_req_ids,
                None,
                None,
                0,
            )
        hidden_states = state.hidden_states
        if hidden_parts is not None:
            hidden_states = torch.cat(
                [hidden_parts[req_id]["hidden_states"] for req_id in batch.req_ids]
            )
        runner.execute_model_state = state._replace(
            input_batch=batch,
            hidden_states=hidden_states,
            finished_req_ids=completed.finished_req_ids,
        )
