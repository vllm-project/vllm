# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How the specialized decode installs its deferred RecoverSSM on the stock Kimi K3
objects, without changing their classes:

- the KDA layers (`install_layers`, before the specialized providers are built):
  verify records indexed by record slot (with a scratch row) and a verify that
  flushes the pending replays and writes the records to each request's record slot;
- the model runner state (`install_model_state`): the per-request pending replay
  counts (`DeferredRecoverSSMState`), reset per new request and bound, with the
  step's request slots, to the KDA metadata builders before their build;
- the KDA metadata builders (`install_builder`, on first bind): the
  `fp32_deferred` commit context, and each step's `recoverssm_deferred`."""

import sys
from types import MethodType
from typing import Any

import torch
from einops import rearrange

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.drs import drs_env_on
from vllm.v1.worker.gpu.input_batch import np1_claim
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders

from .context import (
    FP32_DEFERRED,
    KDADeferredCommitContext,
    KDARecoverSSMDeferred,
    allocate_records,
)
from .kernels import kda_recoverssm_verify

_R2D = "vllm.models.kimi_k3.nvidia.specialized_decode.runtime.r2d"


def _share_record_rows_enabled() -> bool:
    """K31_HP_RR (default 1 = on): the KDA builders of one model state share one
    record-row buffer, and a step stages it once (the builders' row slots are the
    same request slots: `bind` hands every builder the step's idx_mapping); the
    other builders' copies wrote the same values to their own buffers, which the
    verify reads from the address captured at build time."""
    import os

    try:
        return int(os.environ.get("K31_HP_RR", "1") or 0) > 0
    except ValueError:
        return False


_SHARE_RECORD_ROWS = _share_record_rows_enabled()
# (device, max_num_reqs, pending buffer id) -> [shared record rows, last staging key]
_SHARED_RECORD_ROWS: dict = {}


class DeferredRecoverSSMState(RecoverSSMState):
    """`pending` [max_num_reqs]: per request-state slot, the accepted tokens of its
    last verify not yet folded into its checkpoint, for the KDA metadata builders
    that defer the commit to the next verify (those `install_builder` set up);
    other builders never see it."""

    def __init__(self, max_num_reqs: int, device: torch.device) -> None:
        super().__init__()
        self.pending = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # bind() count: a step id for the builders' shared record rows.
        self._record_rows_step = 0

    def add_request(self, req_index: int) -> None:
        # A new or resumed request starts from a committed (prefilled) state.
        self.pending[req_index].fill_(0)
        # R2d: its state is in this owner's pool page until
        # the first R2d push.
        r2d = sys.modules.get(_R2D)
        if r2d is not None:
            r2d.mark_fresh(req_index)

    def prepare_weight_reload(self, runner, runtime):
        """Refresh captured KDA parameter copies only after a quiescent reload."""
        if (
            runtime is None
            or runtime.hybrid is not None
            or runtime.tp != 8
            or runtime.dcp != 8
            or runtime.q != 6
            or not runtime.single_replica
        ):
            return None
        from ..cutedsl.kda import commit

        def operands():
            # Mirror bind() and _join_step_peers(). A graph can reference both
            # the original per-builder stacks and any prefix of merged groups.
            current = {}
            pairs = []
            for groups in getattr(runner, "attn_groups", ()):
                for group in groups_with_metadata_builders(groups):
                    b = group.get_metadata_builder(0)
                    if (
                        not isinstance(b, KimiK3KDAMetadataBuilder)
                        or not b.use_recoverssm
                    ):
                        continue
                    ctx = b.recoverssm_context
                    if ctx is None:
                        continue
                    cfg = b.vllm_config.compilation_config
                    layers = [cfg.static_forward_context[n] for n in b.layer_names]
                    pairs.append((ctx.A_log, [layer.A_log for layer in layers]))
                    pairs.append(
                        (
                            ctx.dt_bias,
                            [
                                layer.dt_bias.view(
                                    layer.local_num_heads, layer.head_dim
                                )
                                for layer in layers
                            ],
                        )
                    )
                    current[id(ctx)] = (ctx, b.spec_state_indices_tensor)
            for (ids, slots, _), entry in commit._MERGED.items():
                if entry is None or current.keys().isdisjoint(ids):
                    continue
                if tuple(current[i][1].data_ptr() for i in ids) != slots:
                    raise RuntimeError("Stale KDA merge slots")
                contexts = [current[i][0] for i in ids]
                for target, name in zip(entry[1][6:8], ("A_log", "dt_bias")):
                    pairs.append(
                        (
                            target,
                            [row for ctx in contexts for row in getattr(ctx, name)],
                        )
                    )
            return pairs

        def validate(expected=None):
            dist = torch.distributed
            torch.cuda.synchronize(runtime.device)
            ok = torch.zeros((), dtype=torch.int32, device=runtime.device)
            try:
                if (
                    runner.execute_model_state is not None
                    or runner.req_states.req_id_to_index
                ):
                    raise RuntimeError("Drain requests before KDA weight reload")
                pairs = operands()
                signature = []
                for target, rows in pairs:
                    if target.shape[0] != len(rows) or any(
                        target.shape[1:] != row.shape
                        or target.dtype != row.dtype
                        or target.device != row.device
                        for row in rows
                    ):
                        raise RuntimeError("Incompatible KDA reload operands")
                    signature.extend(
                        (t.data_ptr(), t.shape, t.stride(), t.dtype, t.device)
                        for t in (target, *rows)
                    )
                if expected is not None and signature != expected:
                    raise RuntimeError("Reload replaced captured KDA buffers")
                ok.fill_(1)
            finally:
                dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=runtime.group)
            if not ok.item():
                raise RuntimeError("A peer rejected KDA weight reload")
            return pairs, signature

        _, original = validate()

        @torch.inference_mode()
        def refresh():
            pairs, _ = validate(original)
            # Stacks first. Merged operands read the refreshed stacks on this
            # same stream. Never replace storage held by a captured graph.
            for target, rows in pairs:
                torch.stack(rows, out=target)
            torch.cuda.synchronize(runtime.device)

        return refresh

    def bind(
        self,
        attn_groups: list[list[AttentionGroup]],
        idx_mapping: torch.Tensor | None,
        dense_slots=None,
    ) -> None:
        """Hand deferring builders the step's request slots (None: capture or
        dummy batches, whose rows own no request) and, once, the pending counts.
        Only ubatch 0's builders: the hybrid state does not support DBO."""
        self._record_rows_step += 1
        for group_list in attn_groups:
            for group in groups_with_metadata_builders(group_list):
                builder = group.get_metadata_builder(0)
                if not isinstance(builder, KimiK3KDAMetadataBuilder):
                    continue
                if not builder.use_recoverssm:
                    continue
                if getattr(builder, "recoverssm_pending", None) is not self.pending:
                    install_builder(builder, self.pending)
                builder.recoverssm_request_slots = idx_mapping
                if builder._prepare_single:
                    builder._dense_slots = dense_slots
                builder._record_rows_step = self._record_rows_step


def install_model_state(state: Any) -> None:
    """Install the deferred RecoverSSM on a `KimiK3ModelState` (no-op without
    RecoverSSM): its `recoverssm` becomes a `DeferredRecoverSSMState`, and its
    `add_request` / `prepare_attn` reset a new request's pending count after the
    base and bind the KDA builders before the metadata build."""
    if state.recoverssm is None:
        return
    deferred = DeferredRecoverSSMState(state.max_num_reqs, state.device)
    state.recoverssm = deferred
    base_add_request = state.add_request
    base_prepare_attn = state.prepare_attn

    def add_request(req_index, new_req_data) -> None:
        base_add_request(req_index, new_req_data)
        deferred.add_request(req_index)

    def prepare_attn(
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ) -> dict[str, Any]:
        deferred.bind(
            attn_groups,
            None if for_capture else input_batch.idx_mapping,
            None if for_capture else getattr(input_batch, "idx_mapping_np", None),
        )
        return base_prepare_attn(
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

    state.add_request = add_request
    state.prepare_attn = prepare_attn


class _DeferredStepCommit:
    """A step's commit context (the KDA metadata's `recoverssm_context`): the
    `fp32_deferred` context's commit with the step's deferred operands."""

    def __init__(
        self, context: KDADeferredCommitContext, deferred: KDARecoverSSMDeferred
    ) -> None:
        self.context, self.deferred = context, deferred

    def commit(self, *args, **kwargs) -> None:
        deferred = self.deferred
        self.context.commit(  # type: ignore[misc]
            *args,
            **kwargs,
            record_rows=deferred.record_rows,
            pending=deferred.pending,
            eager=deferred.eager,
        )


def install_builder(builder: KimiK3KDAMetadataBuilder, pending: torch.Tensor) -> None:
    """Set up a KDA metadata builder for the deferred RecoverSSM: the
    `fp32_deferred` commit context for Triton RecoverSSM layers (CuTe ones keep
    their own FP32-state commit), and a build that adds the step's
    `recoverssm_deferred` (None: not deferred) to the metadata."""
    pc = builder.vllm_config.parallel_config
    r2d = sys.modules.get(_R2D)
    builder._prepare_single = (
        builder.num_spec in (5, 7) and builder.vllm_config.cache_config.enable_prefix_caching
        and builder.kv_cache_spec.block_size in (1280, 1408)
        and pc.enable_expert_parallel and pc.data_parallel_size == 6
        and pc.tensor_parallel_size == pc.decode_context_parallel_size == 8
        and pc.pipeline_parallel_size == pc.prefill_context_parallel_size == 1
        and (r2d is None or r2d.MODE == "0") and not drs_env_on()
    )
    builder.recoverssm_pending = pending
    builder.recoverssm_request_slots = None
    if getattr(builder, "recoverssm_record_rows", None) is not None:
        return  # rebound to new pending counts
    stale = builder.recoverssm_context
    # A stock Triton context built before the first bind (no runner path does
    # today) would pin the stock commit: rebuild it as the deferred one.
    if (
        stale is not None
        and not isinstance(stale, KDADeferredCommitContext)
        and stale.backend == "triton"
    ):
        builder.recoverssm_context = None
    max_num_reqs = builder.vllm_config.scheduler_config.max_num_seqs
    # Each speculative row's record slot (staged, so FULL CUDA graphs read the
    # step's values; -1 past the real rows).
    if _SHARE_RECORD_ROWS:
        key = (str(builder.device), max_num_reqs, id(pending))
        if key not in _SHARED_RECORD_ROWS:
            _SHARED_RECORD_ROWS[key] = [
                torch.full(
                    (max_num_reqs,), -1, dtype=torch.int32, device=builder.device
                ),
                None,  # (step id, slots id, live, fill end) last staged
            ]
        builder.recoverssm_record_rows = _SHARED_RECORD_ROWS[key][0]
        builder._record_rows_shared = _SHARED_RECORD_ROWS[key]
    else:
        builder.recoverssm_record_rows = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=builder.device
        )
    base_get_context = builder._get_recoverssm_context
    base_build = builder.build

    def get_context():
        if builder.recoverssm_context is not None:
            return builder.recoverssm_context
        compilation_config = builder.vllm_config.compilation_config
        forward_context = compilation_config.static_forward_context
        layers = [forward_context[name] for name in builder.layer_names]
        if layers[0].recoverssm_backend != "triton":
            return base_get_context()
        context = KDADeferredCommitContext.create(
            layers,
            spec_query_len=1 + builder.vllm_config.num_speculative_tokens,
            max_num_reqs=max_num_reqs,
            prepare_single=builder._prepare_single,
        )
        builder.recoverssm_context = context
        return context

    def build(
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=None,
        num_decode_draft_tokens_cpu=None,
        fast_build=False,
    ):
        metadata = base_build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
        )
        deferred = None
        commit = metadata.recoverssm_commit
        if commit is not None and builder.recoverssm_pending is not None:
            context = metadata.recoverssm_context
            assert context is not None
            if context.backend == FP32_DEFERRED:
                assert isinstance(context, KDADeferredCommitContext)
                deferred = _build_deferred(
                    builder,
                    common_attn_metadata,
                    context,
                    metadata.num_spec_decodes,
                    commit.request_indices,
                    num_decode_draft_tokens_cpu,
                    commit.state_indices[:, 0],
                )
                step = _DeferredStepCommit(context, deferred)
                metadata.recoverssm_context = step  # type: ignore[assignment]
        metadata.recoverssm_deferred = deferred  # type: ignore[attr-defined]
        return metadata

    builder._get_recoverssm_context = get_context  # type: ignore[method-assign]
    builder.build = build  # type: ignore[method-assign]


def _spec_sequence_masks_cpu(
    builder: KimiK3KDAMetadataBuilder, m, num_decode_draft_tokens_cpu: torch.Tensor
) -> torch.Tensor:
    """The speculative rows of a RecoverSSM build with speculative rows (the
    builder's `spec_sequence_masks_cpu`)."""
    query_lens_cpu = m.query_start_loc_cpu.diff()
    masks = num_decode_draft_tokens_cpu >= 0
    masks |= (~m.is_prefilling) & (query_lens_cpu > 0)
    masks &= query_lens_cpu <= builder.num_spec + 1
    return masks


def _dense_near_mask(
    builder, m, n, live, indices, drafts, upper, block, r2d,
) -> list[bool] | None:
    """Full q6 or q8 decode in request order. None selects the general mask builder."""
    if (
        not 1 <= n <= 16 or n != live or n != m.num_reqs
        or indices is not None or builder.num_spec not in (5, 7)
        or upper is None or upper.device.type != "cpu" or upper.shape != (n,)
        or upper.dtype not in (torch.int32, torch.int64)
        or drafts.device.type != "cpu" or drafts.shape != (n,)
        or not isinstance(block, int) or not 0 < block < 2**63
        or (r2d is not None and r2d.MODE != "0") or drs_env_on()
    ):
        return None
    pc = builder.vllm_config.parallel_config
    window = builder.num_spec + 1
    starts = m.query_start_loc_cpu
    prefill = m.is_prefilling
    if not (
        pc.enable_expert_parallel and pc.data_parallel_size == 6
        and pc.tensor_parallel_size == pc.decode_context_parallel_size == 8
        and pc.pipeline_parallel_size == pc.prefill_context_parallel_size == 1
        and starts.device.type == "cpu" and starts.dtype in (torch.int32, torch.int64)
        and starts.tolist() == list(range(0, window * n + 1, window))
        and prefill is not None and prefill.device.type == "cpu"
        and prefill.dtype == torch.bool and prefill.tolist() == [False] * n
    ):
        return None

    # Every row satisfies (~is_prefilling & query_len > 0) and query_len
    # equals num_spec + 1. No gather or nonzero is needed. Keep the same
    # conservative margins and fall back on out-of-range int64 arithmetic.
    ends = upper.tolist()
    margin = 2 * window
    before = window + margin
    if min(ends) < 0 or max(ends) > 2**63 - 1 - margin:
        return None
    return [u < before or (u - before) // block != (u + margin) // block for u in ends]


def _real_record_slots(builder, n):
    # Only full, distinct real slots can omit the other rows from the fold.
    # A dummy slot may still have a live state page during graph preparation.
    import numpy as np

    mapping = getattr(builder, "_dense_slots", None)
    if (
        not isinstance(mapping, np.ndarray)
        or mapping.shape != (n,) or mapping.dtype.kind not in "iu"
    ):
        return False
    slots = mapping.tolist()
    return (
        min(slots) >= 0 and max(slots) < builder.recoverssm_pending.numel()
        and len(set(slots)) == n
    )


def _build_deferred(
    builder: KimiK3KDAMetadataBuilder,
    m,
    context: KDADeferredCommitContext,
    num_spec_decodes: int,
    spec_request_indices: torch.Tensor | None,
    num_decode_draft_tokens_cpu: torch.Tensor,
    state_indices: torch.Tensor,
) -> KDARecoverSSMDeferred:
    """Stage the speculative rows' record slots; with prefix caching (align),
    mark the rows to commit after sampling: those whose window, up to the next
    step's, may reach a mamba block boundary (the boundary state and the next
    block's checkpoint must hold committed states), from the host's upper
    bound of each sequence length with a margin for rejected drafts."""
    pending = builder.recoverssm_pending
    assert pending is not None
    rows = builder.recoverssm_record_rows
    slots = builder.recoverssm_request_slots
    shared = (
        getattr(builder, "_record_rows_shared", None) if _SHARE_RECORD_ROWS else None
    )
    stage_key = None
    if shared is not None and slots is not None and spec_request_indices is None:
        live = min(num_spec_decodes, slots.shape[0])
        stage_key = (
            getattr(builder, "_record_rows_step", None),
            id(slots),
            live,
            max(m.num_reqs, num_spec_decodes),
        )
    if stage_key is not None and stage_key[0] is not None and shared[1] == stage_key:
        live = stage_key[2]  # this step's earlier builder staged the same rows
    else:
        live = 0
        if slots is not None:
            if spec_request_indices is not None:
                slots = slots[spec_request_indices]
            live = min(num_spec_decodes, slots.shape[0])
            if not np1_claim(("rows", rows.data_ptr()), live, slots.data_ptr()):
                rows[:live].copy_(slots[:live], non_blocking=True)
        rows[live : max(m.num_reqs, num_spec_decodes)].fill_(-1)
        if shared is not None:
            shared[1] = stage_key
    eager = None
    # R2d exact mode: no align-mode eager commits (decode-time boundary
    # checkpoints would fold accepted tokens into the stale owner page).
    r2d = sys.modules.get(_R2D)
    if builder.vllm_config.cache_config.enable_prefix_caching and not (
        r2d is not None and r2d.exact()
    ):
        assert isinstance(builder.kv_cache_spec, MambaSpec)
        block = builder.kv_cache_spec.block_size
        margin = 2 * (builder.num_spec + 1)
        upper = m.seq_lens_cpu_upper_bound
        dense = _dense_near_mask(
            builder, m, num_spec_decodes, live, spec_request_indices,
            num_decode_draft_tokens_cpu, upper, block, r2d,
        )
        if dense is not None:
            if any(dense):
                if (
                    2 <= num_spec_decodes <= 16
                    and hasattr(context, "_single_masks")
                    and num_spec_decodes in context._single_masks
                    and block in (1280, 1408)
                    and dense.count(True) == 1
                    and not torch.cuda.is_current_stream_capturing()
                    and _real_record_slots(builder, num_spec_decodes)
                ):
                    eager = context._single_masks[num_spec_decodes][dense.index(True)]
                else:
                    eager = async_tensor_h2d(
                        dense, dtype=torch.int32, device=state_indices.device
                    )
        else:
            query_lens = m.query_start_loc_cpu.diff()
            masks = _spec_sequence_masks_cpu(builder, m, num_decode_draft_tokens_cpu)
            spec_rows = masks.nonzero(as_tuple=True)[0]
            if upper is None:
                near = torch.ones(num_spec_decodes, dtype=torch.bool)
            else:
                end = upper[spec_rows].to(torch.int64)
                low = end - query_lens[spec_rows].to(torch.int64) - margin
                high = end + margin
                near = (low < 0) | (low.clamp(min=0) // block != high // block)
            if bool(near.any()):
                if drs_env_on() and torch.cuda.is_current_stream_capturing():
                    # K31_DRS composite of a boundary step: the same values from
                    # device fills (a captured host copy would replay stale data);
                    # the composite's key holds the near pattern.
                    eager = torch.empty(
                        near.shape[0], dtype=torch.int32, device=state_indices.device
                    )
                    for j, v in enumerate(near.tolist()):
                        eager[j : j + 1].fill_(int(v))
                else:
                    eager = async_tensor_h2d(
                        near.to(torch.int32), device=state_indices.device
                    )
    deferred = KDARecoverSSMDeferred(
        record_rows=rows,
        pending=pending,
        eager=eager,
        context=context,
        state_indices=state_indices[:num_spec_decodes],
    )
    _join_step_peers(builder, deferred)
    return deferred


# K31_S24FM: the deferred RecoverSSM of the current step's KDA cache groups.
_STEP_PEERS: dict = {"step": None, "peers": []}


def _join_step_peers(builder, deferred) -> None:
    """K31_S24FM=1: record `deferred` with the other KDA cache groups of its step
    (the builders bound with the same step id) and prepare their one-launch flush
    (concatenated operands, compiled kernel) now, outside graph capture. Records
    from different record-row buffers are not merged."""
    from ..cutedsl.kda import commit as sdec_commit

    if not sdec_commit.merge_enabled():
        return
    step = getattr(builder, "_record_rows_step", None)
    if step is None or deferred.state_indices.shape[0] == 0:
        return
    # Only the staged (graph) slot buffer: its address is the same every step.
    staged = getattr(builder, "spec_state_indices_tensor", None)
    if staged is None or deferred.state_indices.data_ptr() != staged.data_ptr():
        return
    if _STEP_PEERS["step"] != step:
        _STEP_PEERS["step"], _STEP_PEERS["peers"] = step, []
    peers = _STEP_PEERS["peers"]
    if peers and (
        peers[0].record_rows is not deferred.record_rows
        or peers[0].pending is not deferred.pending
    ):
        return
    peers.append(deferred)
    for peer in peers:
        peer.peers = peers
    contexts = [p.context for p in peers]
    slots = [p.state_indices for p in peers]
    if len(peers) > 1:
        sdec_commit.prepare_merged(contexts, slots, config=builder.vllm_config)


def install_layers(layers) -> None:
    """Before the specialized providers read them: give every Triton RecoverSSM KDA
    layer of `layers` (decoder layers) verify records indexed by record slot and
    the deferred verify (`deferred_recoverssm_verify`). CuTe RecoverSSM layers
    keep their own FP32-state commit and are left as they are."""
    for decoder in layers:
        attn: Any = getattr(decoder, "self_attn", None)
        records = getattr(attn, "recoverssm_records", None)
        if records is None or attn.recoverssm_backend != "triton":
            continue
        if getattr(attn, "deferred_recoverssm", False):
            continue
        rows, heads, window, head_dim = records.correction.shape
        attn.recoverssm_records = allocate_records(
            rows,
            heads,
            window,
            head_dim,
            records.key_gate.dtype,
            records.key_gate.device,
        )
        attn._recoverssm_verify = MethodType(deferred_recoverssm_verify, attn)
        attn.deferred_recoverssm = True


def deferred_recoverssm_verify(
    self,
    m,
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    conv_weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """`KimiK3DeltaAttention._recoverssm_verify` of a Triton RecoverSSM layer
    under the deferred RecoverSSM: a deferred step's verify does not replay the
    last step's accepted tokens, so it folds them into the checkpoints first (every
    layer, once per step), and writes its records to the request slots. Other steps
    run the stock verify."""
    deferred = getattr(m, "recoverssm_deferred", None)
    if deferred is None:
        return type(self)._recoverssm_verify(
            self, m, mixed_qkv, raw_g, raw_beta, conv_weight, query_start_loc, out
        )
    num_tokens = mixed_qkv.shape[0]
    if out is None:
        out = mixed_qkv.new_empty((1, num_tokens, self.local_num_heads, self.head_dim))
    assert m.spec_state_indices_tensor is not None
    assert m.num_accepted_tokens is not None
    state_indices = m.spec_state_indices_tensor[: m.num_spec_decodes, 0]
    records = self.recoverssm_records
    assert records is not None
    conv_state, state = self.kv_cache[:2]
    deferred.flush()
    record_indices = deferred.record_rows[: m.num_spec_decodes]
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    mixed_qkv = causal_conv1d_update(
        mixed_qkv,
        conv_state,
        conv_weight,
        self.conv1d.bias,
        activation="silu",
        conv_state_indices=state_indices,
        num_accepted_tokens=m.num_accepted_tokens,
        query_start_loc=query_start_loc,
        max_query_len=self.spec_query_len,
        validate_data=False,
        out=torch.empty_like(mixed_qkv),
    )
    q, k, v = (
        rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
        for x in mixed_qkv.split(self.local_projection_size, dim=-1)
    )
    return kda_recoverssm_verify(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=self.A_log,
        dt_bias=self.dt_bias,
        lower_bound=self.gate_lower_bound,
        checkpoint_state=state,
        records=records,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        spec_query_len=self.spec_query_len,
        out=out,
        record_indices=record_indices,
    )
