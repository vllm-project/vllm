# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

from collections import deque
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.distributed.pp_transport import BroadcastSpec, NcclBroadcast, PPBroadcast
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    sampled_tokens: torch.Tensor  # [num_reqs, sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]


@dataclass(slots=True)
class DeferredRecv:
    """Sampled-token receive posted when its outputs are consumed."""

    num_reqs: int
    sample_len: int
    recv_drafts: bool
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    need_sampled_mask: np.ndarray  # [num_reqs]
    gen_at_receive_np: np.ndarray  # [num_reqs]


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    The broadcasts (`broadcast_specs`) use the PP transport when it carries
    them, and otherwise a dedicated NCCL communicator (sibling of the PP
    `device_group`), so they do not serialize on the wire with the
    inter-stage hidden-state p2p ops.

    With NCCL broadcasts, PP2 non-last ranks post step T's receive only when
    step T+pp_size consumes it, after the previous step's main-stream work.
    Other pipeline sizes post immediately; deferral is validated only for two
    stages. Waiting for the current main stream would include its activation
    receive, while upstream stages need every non-last rank to join this
    broadcast before they can send that activation. The last rank orders step
    N's forward after its step N-pp_size broadcast when receives are deferred.
    Posted right after step T's forward, the receive kernel would occupy a CU
    until the last rank has sampled step T, i.e. through the whole forward of
    the next step, and GEMMs sized to fill the GPU would lose a wave to it.
    Every recorded receive is posted, in step order, so the collectives keep
    matching the last rank's. Copy-engine receives are posted
    at once: their wait holds no SMs, and the last rank's next send waits for
    them, so deferring them deadlocks a device sync on the last rank.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)
        self._main_stream_event = torch.cuda.Event()
        self._broadcast_ready = False
        self._defer_recvs = get_pp_group().world_size == 2

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | DeferredRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )
        self._broadcast_events: deque[torch.cuda.Event | None] = (
            deque([None] * ring_depth) if self.is_last_rank else deque()
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        n = max_num_reqs
        self.broadcast_specs: dict[str, dict[str, BroadcastSpec]] = {
            "sampled": {
                "tokens": (torch.int64, n * self.max_sample_len),
                "counts": (torch.int32, 2 * n),
            }
        }
        if num_speculative_steps > 0:
            self.broadcast_specs["drafts"] = {
                "drafts": (torch.int64, n * num_speculative_steps)
            }
        group = get_pp_group().make_sibling_device_group(group_desc="pp_broadcast")
        self.broadcasts: dict[str, PPBroadcast] = {
            name: NcclBroadcast(group, self.last_rank, specs, device)
            for name, specs in self.broadcast_specs.items()
        }
        # Whether sampled tokens were broadcast this step.
        self.sampled_tokens_broadcast = False
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False
        # The intermediate tensors this stage receives sharded across TP ranks.
        self.sequence_parallel: frozenset[str] = frozenset()

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def _sample_len(self, input_batch: InputBatch) -> int:
        # Width of the sampled-token broadcast. Must be the same on all ranks.
        return self.max_sample_len if input_batch.num_draft_tokens > 0 else 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def allocate_intermediate_tensors(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype,
        max_num_tokens: int,
        num_position_dims: int,
    ) -> IntermediateTensors:
        """What a non-first stage receives: the intermediate tensors its model
        declares, as it allocates them, plus the positions the first stage
        relays and the aux hidden states earlier stages take."""
        tensors = model.make_empty_intermediate_tensors(
            max_num_tokens, dtype, self.device
        )
        # A model declares a tensor sequence parallel by allocating one TP
        # rank's rows of it.
        rows = {k: t.shape[0] for k, t in tensors.items()}
        self.sequence_parallel = frozenset(
            k for k, n in rows.items() if n != max_num_tokens
        )
        if self.sequence_parallel:
            sp_rows = cdiv(max_num_tokens, get_tp_group().world_size)
            assert all(rows[k] == sp_rows for k in self.sequence_parallel), (
                f"Intermediate tensors of {rows} rows for {max_num_tokens} tokens"
            )
        if self.relay_positions:
            tensors[PP_POSITIONS_KEY] = torch.zeros(
                (max_num_tokens, num_position_dims),
                dtype=torch.int64,
                device=self.device,
            )
        if self.upstream_aux_keys:
            from vllm.model_executor.models.interfaces import get_eagle_decoder

            decoder = cast(torch.nn.Module, get_eagle_decoder(model))
            for key in self.upstream_aux_keys:
                tensors[key] = torch.zeros(
                    (max_num_tokens, decoder.config.hidden_size),
                    dtype=decoder.aux_hidden_state_dtype or dtype,
                    device=self.device,
                )
        return tensors

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def intermediate_tensor_inputs(
        self, persistent: IntermediateTensors, num_tokens: int
    ) -> IntermediateTensors:
        """Views of the persistent intermediate tensors for a batch padded to
        `num_tokens`: `cdiv(num_tokens, tp_size)` rows of the sequence-parallel
        ones."""
        sp_rows = cdiv(num_tokens, get_tp_group().world_size)
        return IntermediateTensors(
            {
                k: v[: sp_rows if k in self.sequence_parallel else num_tokens]
                for k, v in persistent.items()
            }
        )

    def copy_received(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors,
        num_tokens: int,
        num_tokens_padded: int,
    ) -> None:
        """Copy the received tokens into the persistent intermediate tensors.

        The previous stage sends the first `num_tokens` rows of each tensor, so
        every TP rank receives `min(cdiv(padded, tp_size), num_tokens)` rows of a
        sequence-parallel one, `padded` being that stage's padded batch size.
        Where that differs from this stage's count, every TP rank sees it and
        the rows are re-split for this stage's padding."""
        tp = get_tp_group()
        sp_rows = cdiv(num_tokens_padded, tp.world_size)
        for k, dst in persistent.items():
            src = received[k]
            if k not in self.sequence_parallel:
                src = src[:num_tokens]
            elif src.shape[0] != min(sp_rows, num_tokens):
                # The previous stage padded the batch to another size.
                src = tp.all_gather(src, 0)[:num_tokens]
                src = src[tp.rank_in_group * sp_rows :][:sp_rows]
            # Some PP transports receive into the persistent tensors.
            if src.data_ptr() != dst.data_ptr():
                dst[: src.shape[0]].copy_(src)

    def prepare_intermediate_tensors(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors | None,
        positions: torch.Tensor,
        input_batch: InputBatch,
    ) -> IntermediateTensors:
        """The model's intermediate tensors for this step: what the previous
        stage sent (nothing in dummy runs) copied into the persistent tensors,
        as views for the padded batch. CUDA graph padding can differ between
        stages, so only the unpadded tokens are copied."""
        if received is not None:
            num_tokens = input_batch.num_tokens
            self.copy_received(
                persistent, received, num_tokens, input_batch.num_tokens_after_padding
            )
            self.receive_positions(received, positions, num_tokens)
        return self.intermediate_tensor_inputs(
            persistent, input_batch.num_tokens_after_padding
        )

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor | None] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`. On
        the last rank, bound queued broadcasts to the same pipeline window.
        """
        if self.is_last_rank:
            broadcast_event = self._broadcast_events.popleft()
            self._broadcast_events.append(None)
            if broadcast_event is not None:
                self.main_stream.wait_event(broadcast_event)
            return None
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None
        if isinstance(slot, DeferredRecv):
            # Posted even if every row is excluded below, to keep the
            # collectives in step with the last rank's broadcasts.
            slot = self._post_recv(slot)

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        self.main_stream.wait_event(slot.event)
        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=slot.draft_tokens,
        )

    def broadcast_drafts(self, draft_tokens: torch.Tensor) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids."""
        assert self.is_last_rank
        if self.sampled_tokens_broadcast:
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                self.broadcasts["drafts"].send({"drafts": draft_tokens})
                draft_tokens.record_stream(self.broadcast_stream)
                if self._defer_recvs and isinstance(
                    self.broadcasts["sampled"], NcclBroadcast
                ):
                    self._broadcast_events[-1] = self.broadcast_stream.record_event()

    def receive(self, input_batch: InputBatch, recv_drafts: bool) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch. `recv_drafts` must match whether the last rank
        calls `broadcast_drafts` for this step."""
        assert not self.is_last_rank
        # At the next consume, this orders a deferred receive after this step's
        # main-stream work but before the next activation receive. Record it even
        # when this step has no broadcast so the event never skips a step.
        self._main_stream_event.record(self.main_stream)
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        recv = DeferredRecv(
            input_batch.num_reqs,
            self._sample_len(input_batch),
            recv_drafts,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
        )
        if (
            not self._broadcast_ready
            or not self._defer_recvs
            or not isinstance(self.broadcasts["sampled"], NcclBroadcast)
        ):
            # Post immediately until pp_broadcast is initialized, and whenever
            # this transport or pipeline size uses the immediate cadence.
            self._broadcast_ready = True
            self.queue[-1] = self._post_recv(recv)
        else:
            self.queue[-1] = recv
        return bool(need_sampled_mask.all())

    def _post_recv(self, recv: DeferredRecv) -> PendingRecv:
        """Post a recorded receive on the broadcast stream, after the latest
        main-stream event."""
        num_reqs = recv.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_event(self._main_stream_event)
            received = self.broadcasts["sampled"].recv(
                {
                    "tokens": (num_reqs, recv.sample_len),
                    "counts": (2, num_reqs),
                }
            )
            sampled_tokens, combined = received["tokens"], received["counts"]
            draft_tokens = None
            if recv.recv_drafts:
                draft_tokens = self.broadcasts["drafts"].recv(
                    {"drafts": (num_reqs, self.num_speculative_steps)}
                )["drafts"]
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(self.main_stream)
        return PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            recv.idx_mapping,
            recv.idx_mapping_np,
            recv.need_sampled_mask,
            recv.gen_at_receive_np,
            draft_tokens,
        )

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            self.sampled_tokens_broadcast = False
            return

        assert sampled_token_ids.dtype == torch.int64
        self.sampled_tokens_broadcast = True

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            # receive() allocates the same width on the other ranks.
            assert sampled_token_ids.shape[-1] == self._sample_len(input_batch)
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            self.broadcasts["sampled"].send(
                {"tokens": sampled_token_ids, "counts": combined}
            )
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)
            if self._defer_recvs and isinstance(
                self.broadcasts["sampled"], NcclBroadcast
            ):
                self._broadcast_events[-1] = self.broadcast_stream.record_event()
