# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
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

    Non-last ranks post step T's receive only when step T+pp_size consumes it,
    after the main stream's queued work. Posted right after step T's forward,
    the receive kernel would occupy a CU until the last rank has sampled step
    T, i.e. through the whole forward of the next step, and GEMMs sized to fill
    the GPU would lose a wave to it. The last rank does not wait for the late
    receive: a small broadcast completes at the root ahead of the receiver, and
    at most pp_size steps of broadcasts are outstanding. Every recorded receive
    is posted, in step order, so the collectives keep matching the last rank's.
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
        self._broadcast_ready = False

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
        # The model's SupportsPP.pp_intermediate_tensors_are_sequence_sharded.
        self.sequence_sharded = False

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

    def add_positions_buffer(
        self,
        intermediate_tensors: IntermediateTensors,
        max_num_tokens: int,
        num_dims: int,
    ) -> None:
        """Add the relayed positions to the persistent intermediate tensors,
        which every PP transport checks received tensors against."""
        if not self.relay_positions:
            return
        intermediate_tensors[PP_POSITIONS_KEY] = torch.zeros(
            (max_num_tokens, num_dims), dtype=torch.int64, device=self.device
        )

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

    def check_sequence_shard(
        self,
        intermediate_tensors: IntermediateTensors,
        num_tokens: int,
        num_tokens_after_padding: int,
    ) -> None:
        """Raise unless the previous stage split this batch over TP as this
        stage does. Its TP rank r sent rows [r * c, (r + 1) * c) of its padded
        batch, c = cdiv(padded tokens, TP), which line up with this stage's
        only if both stages pad the batch to the same c."""
        if not self.sequence_sharded:
            return
        tp_size = get_tensor_model_parallel_world_size()
        expected = min(cdiv(num_tokens_after_padding, tp_size), num_tokens)
        received = intermediate_tensors["hidden_states"].shape[0]
        if received != expected:
            raise RuntimeError(
                f"The previous PP stage sent {received} sequence-parallel rows of "
                f"hidden states for {num_tokens} tokens, but this stage pads the "
                f"batch to {num_tokens_after_padding} tokens and expects "
                f"{expected} rows per TP rank. Sequence-sharded PP stages must pad "
                "every batch alike; use the same CUDA graph mode on every stage."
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
        then filter out entries whose request was freed since `receive`.
        """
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

    def receive(self, input_batch: InputBatch, recv_drafts: bool) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch. `recv_drafts` must match whether the last rank
        calls `broadcast_drafts` for this step."""
        assert not self.is_last_rank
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
        if not self._broadcast_ready:
            # Initialize pp_broadcast now; a deferred first receive can block
            # an activation send behind a peer that has not joined it.
            self._broadcast_ready = True
            self.queue[-1] = self._post_recv(recv)
        else:
            self.queue[-1] = recv
        return bool(need_sampled_mask.all())

    def _post_recv(self, recv: DeferredRecv) -> PendingRecv:
        """Post a recorded receive on the broadcast stream, after the main
        stream's queued work."""
        num_reqs = recv.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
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
