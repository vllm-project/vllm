# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode import tree as spec_tree_mod
from vllm.v1.worker.gpu.spec_decode import tree_dyn
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count


class TargetDependentARSpeculator(AutoRegressiveSpeculator):
    """Autoregressive (AR) drafting that depends on target model state.

    Base for Eagle, MTP, and Gemma4 drafters, which consume the target's
    hidden states (and, for Gemma4, its KV cache) at each draft step.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        self.hidden_states = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )
        self.sample_src_positions = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )

        self.inputs_embeds: torch.Tensor | None = None
        self._tree_ws: tree_dyn.DynamicTreeWorkspace | None = None
        if self._tree_C and self._tree_dynamic:
            _t = spec_tree_mod.parse_tree_spec(
                self.speculative_config.speculative_token_tree
            )
            self._tree_ws = tree_dyn.DynamicTreeWorkspace(
                self.max_num_reqs,
                _t.num_nodes,
                _t.max_depth,
                _t.width,
                self._tree_C,
                self.hidden_size,
                self.dtype,
                device,
            )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            self.vllm_config.get_decode_cudagraph_query_lens(
                self.vllm_config.uniform_decode_query_len
            ),
            # Draft prefill shares the target's padded attention metadata.
            varlen_decode=self.enable_adaptive_verification,
        )
        super().init_cudagraph_manager(cudagraph_mode)

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        if not self.supports_mm_inputs:
            return

        self.inputs_embeds = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=self.device
        )

    def _prefill_capture_inputs(
        self,
    ) -> tuple[InputBuffers, list[list[AttentionGroup]]]:
        attn_groups = (
            self.target_attn_groups
            if self.can_reuse_target_attn_metadata
            else self.attn_groups
        )
        return self.target_input_buffers, attn_groups

    def _prepare_decode_inputs(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,
    ) -> None:
        _prepare_decode_inputs_kernel[(num_reqs + 1,)](
            self.draft_tokens[:num_reqs, 0],
            self.draft_tokens.stride(0),
            input_batch.seq_lens,
            num_rejected,
            self.input_buffers.input_ids,
            self.input_buffers.positions,
            self.sample_src_positions,
            self.input_buffers.query_start_loc,
            self.input_buffers.seq_lens,
            self.max_model_len,
            self.max_num_reqs,
            BLOCK_SIZE=1024,
            ADVANCE_DRAFT_POSITIONS=self.advance_draft_positions,
        )

    def supports_batch_sharded_draft_logits(self) -> bool:
        # Every draft logits write goes through sample_draft.
        return True

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # num_layers x [num_tokens, hidden_size]
        aux_hidden_states: list[torch.Tensor] | None,
        # [num_reqs]
        num_sampled: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        # [max_num_reqs]
        last_sampled: torch.Tensor,
        # [max_num_reqs]
        next_prefill_tokens: torch.Tensor,
        # [max_num_reqs]
        temperature: torch.Tensor,
        # [max_num_reqs]
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if num_speculative_tokens is None:
            num_speculative_tokens = self.num_speculative_steps
        num_tokens = input_batch.num_tokens
        num_tokens_padded = input_batch.num_tokens_after_padding
        max_query_len = input_batch.num_scheduled_tokens.max()
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + num_speculative_tokens, self.max_model_len
        )

        # NOTE(woosuk): To avoid CPU-GPU synchronization without CPU knowing the
        # number of rejected tokens, we maintain the size of input_ids and
        # hidden_states the same as the target model's. This means, we pad each
        # request's query length to include any rejected positions. By doing so,
        # we can also reuse the attention metadata (e.g., query_start_loc,
        # seq_lens) of the target model.
        if aux_hidden_states:
            assert self.method == "eagle3"
            hidden_states = self.model.combine_hidden_states(
                torch.cat(aux_hidden_states, dim=-1)
            )
        else:
            hidden_states = last_hidden_states
        self._copy_request_inputs(
            num_reqs,
            input_batch.idx_mapping,
            temperature,
            seeds,
            dummy_run=dummy_run,
        )

        # Get the input ids and last token indices for the speculator.
        prepare_prefill_inputs(
            self.last_token_indices,
            self.current_draft_step,
            self.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
        )

        if self.pcp_manager is not None:
            self.pcp_manager.prepare_draft_prefill(
                input_batch, self.input_buffers.input_ids[:num_tokens_padded]
            )
            prefill = self.pcp_manager.draft_prefill_batch
            if prefill is not None:
                num_tokens = prefill.num_tokens
                num_tokens_padded = prefill.num_tokens_after_padding
        self.hidden_states[:num_tokens_padded].copy_(hidden_states)

        # When all requests are decoding (no true prefills), each has
        # num_speculative_steps + 1 tokens, enabling FULL graph replay.
        uniform_token_count = get_uniform_decode_token_count(
            num_reqs,
            # Use the actual number of tokens without padding added by
            # the target model during FULL cudagraph.
            num_tokens,
            max_query_len,
            input_batch.decode_graph_eligible,
        )
        prefill_batch_desc, prefill_batch_sync = dispatch_cg_and_sync_dp(
            self.prefill_cudagraph_manager,
            num_reqs,
            num_tokens_padded,
            uniform_token_count,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            max_query_len=(
                int(max_query_len) if input_batch.decode_graph_eligible else None
            ),
            need_eager=is_profile,
            dp_sync_state=dp_sync_state,
            parallel_config=self.vllm_config.parallel_config,
        )
        num_tokens_across_dp = (
            prefill_batch_sync.num_tokens_across_dp
            if prefill_batch_sync is not None
            else None
        )

        self._prepare_eplb_forward(num_tokens)

        if not skip_attn_for_dummy_run:
            attn_metadata, slot_mappings = self._build_drafter_attn_metadata(
                input_batch,
                attn_metadata,
                slot_mappings,
                prefill_batch_desc.cg_mode,
                for_capture=dummy_run
                and prefill_batch_desc.cg_mode == CUDAGraphMode.FULL,
            )

        self.on_prefill_begin(num_reqs)
        if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Replay the full graph for draft prefill.
            assert self.prefill_cudagraph_manager is not None
            self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)
        else:
            # The target model's attention metadata and slot mappings
            # can directly be used for draft prefill, because of the
            # identical batch shape and KV cache layout.
            self._prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
                skip_sample=num_speculative_tokens == 0,
            )
        self.on_prefill_end(num_reqs)

        if num_speculative_tokens <= 1:
            if num_speculative_tokens == 0:
                self.draft_tokens[:num_reqs].fill_(-1)
            return self.draft_tokens[:num_reqs]

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

        tree = spec_tree_mod.active_tree()
        if tree is not None and not tree.is_chain and not dummy_run:  # q38 round 19
            self.on_multi_step_decode_begin(num_reqs)
            if getattr(tree, "is_dynamic", False):
                self._tree_levels_dynamic(
                    tree, num_reqs, input_batch.seq_lens_cpu_upper_bound
                )
            else:
                self._tree_levels(tree, num_reqs, input_batch.seq_lens_cpu_upper_bound)
            self.on_multi_step_decode_end(num_reqs)
            return self.draft_tokens[:num_reqs]

        self._run_multi_step_decode(
            input_batch,
            num_rejected,
            num_reqs,
            dummy_run and skip_attn_for_dummy_run,
            dp_sync_state,
            input_batch.seq_lens_cpu_upper_bound,
            is_profile,
            num_speculative_tokens,
        )

        return self.draft_tokens[:num_reqs]

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_buffers: InputBatch | InputBuffers = self.input_buffers
        is_padding = None
        if self.pcp_manager is not None:
            input_buffers, is_padding = self.pcp_manager.get_draft_input_buffers(
                self.input_buffers, num_tokens
            )
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
            is_padding=is_padding,
        ):
            inputs_embeds = None
            if self.supports_mm_inputs:
                assert self.inputs_embeds is not None
                # Merge multimodal embeddings with input ids.
                mm_embeds, is_mm_embed = mm_inputs or (None, None)
                num_input_tokens = (
                    is_mm_embed.shape[0] if is_mm_embed is not None else num_tokens
                )
                self.inputs_embeds[:num_input_tokens] = self.model.embed_input_ids(
                    input_buffers.input_ids[:num_input_tokens],
                    multimodal_embeddings=mm_embeds,
                    is_multimodal=is_mm_embed,
                )
                inputs_embeds = self.inputs_embeds[:num_tokens]

            model_inputs = dict(
                input_ids=input_buffers.input_ids[:num_tokens],
                positions=input_buffers.positions[:num_tokens],
                hidden_states=self.hidden_states[:num_tokens],
                inputs_embeds=inputs_embeds,
            )
            if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
                # Draft prefill with PIECEWISE cudagraph (compiled PW or breakable),
                # chosen inside run_pw_graph.
                assert self.prefill_cudagraph_manager is not None
                ret_hidden_states = self.prefill_cudagraph_manager.run_pw_graph(
                    self.model, model_inputs
                )
            else:
                # Eager (NONE): call the raw model directly.
                ret_hidden_states = self.model(**model_inputs)
        # Some MTP models declare a single-tensor contract but return
        # (logits_hidden, feedback_hidden) for final-norm correctness.
        if isinstance(ret_hidden_states, tuple):
            last_hidden_states, hidden_states = ret_hidden_states
        else:
            last_hidden_states = ret_hidden_states
            hidden_states = ret_hidden_states
        return last_hidden_states, hidden_states

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
    ) -> None:
        last_token_indices = self.last_token_indices[:num_reqs]
        positions = self.input_buffers.positions[last_token_indices]
        # The output hidden state at position P (= positions) and the token id
        # at P+1 are used to draft the token at P+2. Sampling keys a draw by the
        # position before the sampled token, so the net adjustment is +1.
        sample_src_positions = positions + 1
        idx_mapping = self.idx_mapping[:num_reqs]

        last_hidden_states, hidden_states = self._run_model(
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            mm_inputs=mm_inputs,
        )
        if self.pcp_manager is not None:
            last_hidden_states, hidden_states = self.pcp_manager.restore_draft_prefill(
                last_hidden_states, hidden_states
            )
        if skip_sample:
            # No drafts are needed; this pass only keeps the drafter KV in sync.
            return

        sample_hidden_states = last_hidden_states[last_token_indices]
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            sample_hidden_states,
            sample_src_positions,
            idx_mapping,
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )
        if last_hidden_states is hidden_states:
            self.hidden_states[:num_reqs] = sample_hidden_states
        else:
            self.hidden_states[:num_reqs] = hidden_states[last_token_indices]
        self.input_buffers.positions[:num_reqs] = positions
        self.sample_src_positions[:num_reqs] = sample_src_positions

    def _decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        self._prepare_eplb_forward(num_reqs)

        idx_mapping = self.idx_mapping[:num_reqs]
        # Run the draft model forward pass.
        last_hidden_states, hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )

        # Sample the draft tokens.
        sample_hidden_states = last_hidden_states[:num_reqs]
        sample_src_positions = self.sample_src_positions[:num_reqs]
        draft_tokens = self.sample_draft(
            sample_hidden_states,
            sample_src_positions,
            idx_mapping,
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )

        # Update the inputs for the next step.
        update_draft_inputs(
            draft_tokens,
            self.current_draft_step,
            hidden_states,
            self.draft_tokens,
            self.hidden_states,
            self.input_buffers,
            self.sample_src_positions,
            num_reqs,
            self.max_model_len_gpu,
            num_speculative_steps,
            advance_draft_positions=self.advance_draft_positions,
        )

    def _tree_levels(
        self, tree, num_reqs: int, seq_lens_cpu_upper_bound: torch.Tensor
    ) -> None:
        """Draft a static tree level by level.

        Step 0 (the draft prefill on the accepted path) has left per request its
        feedback hidden state in self.hidden_states[:num_reqs], the position p0 of the
        last accepted token in input_buffers.positions[:num_reqs] and the drafter's
        top-C tokens there in self._tree_topk. Level d runs the drafter once on every
        depth-d node that has children: one query row per node at position p0 + d, input
        = (its parent's feedback hidden, its token); with MTP index sharing every row
        attends to step 0's frozen sparse indices (the context up to the last accepted
        token), so siblings need no mask and their colliding cache writes are never read
        (the next step 0 rewrites the accepted positions). The children of a node are
        its top-ranked tokens. Eager; leaves cost no forward.
        """
        dev = self.device
        nv, depth = tree.num_nodes, tree.max_depth
        c = max(1, tree.max_children)
        tok = torch.zeros(num_reqs, nv, dtype=torch.int64, device=dev)
        fb = {0: self.hidden_states[:num_reqs].clone()}
        top = {0: self._tree_topk[:num_reqs].clone()}
        p0 = self.input_buffers.positions[:num_reqs].clone()
        idx = self.idx_mapping[:num_reqs].clone()
        attns = (
            list(self.model.model._iter_qsa_attentions())
            if getattr(self, "share_mtp_topk_indices", False)
            else []
        )
        frozen = [a.topk_indices_buffer[:num_reqs].clone() for a in attns]
        plan = getattr(self, "_tree_plan", None)
        if plan is None:
            # static per-level node lists as device index tensors: indexing a CUDA
            # tensor with a Python list copies
            # the list to the GPU synchronously (one cudaStreamSynchronize per level, ~8
            # ms of lost overlap per step)
            plan = self._tree_plan = {
                d: torch.tensor(
                    [n for n in tree.levels[d] if tree.children[n]],
                    dtype=torch.long,
                    device=dev,
                )
                for d in range(1, depth + 1)
            }
        for d in range(1, depth + 1):
            for n in tree.levels[d]:
                tok[:, n] = top[tree.parent[n]][:, tree.rank[n]]
            expand = [n for n in tree.levels[d] if tree.children[n]]
            if not expand:
                break
            w = len(expand)
            rows = num_reqs * w
            self.idx_mapping[:rows] = idx.repeat_interleave(w)
            self.input_buffers.input_ids[:rows] = (
                tok.index_select(1, plan[d])
                .reshape(-1)
                .to(self.input_buffers.input_ids.dtype)
            )
            self.hidden_states[:rows] = torch.stack(
                [fb[tree.parent[n]] for n in expand], 1
            ).reshape(rows, -1)
            pos = (p0 + d).repeat_interleave(w)
            self.input_buffers.positions[:rows] = pos
            self.input_buffers.seq_lens[:rows] = (pos + 1).to(
                self.input_buffers.seq_lens.dtype
            )
            self.input_buffers.query_start_loc[: rows + 1] = torch.arange(
                rows + 1, dtype=self.input_buffers.query_start_loc.dtype, device=dev
            )
            self.draft_is_prefilling[:rows] = False
            # One level = `rows` independent one-token queries, the shape of the chain's
            # draft decode steps: replay
            # their FULL graph (_generate_draft: forward, sample_draft, which keeps the
            # top-C in self._tree_topk, and
            # update_draft_inputs, which leaves the feedback hidden states in
            # self.hidden_states; current_draft_step
            # = 1 is a non-final step). Without a FULL graph for `rows`, the
            # draft-prefill manager's PIECEWISE graphs
            # (or eager) run the forward and the top-C is taken here.
            desc, _ = dispatch_cg_and_sync_dp(
                self.decode_cudagraph_manager,
                rows,
                rows,
                1,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
            )
            if self.decode_cudagraph_manager is not None:
                desc = self.decode_cudagraph_manager.specialize_spec_tokens(
                    desc, self.num_speculative_steps
                )
            # the FULL graph's sample_draft gives a top-C only on the dense path; with
            # local argmax (q38 P52's
            # sparse head) it gives top-1, enough when every node of this level has at
            # most one child
            need_topc = (
                self.use_local_argmax_reduction
                and max(len(tree.children[n]) for n in expand) > 1
            )
            full = (
                desc.cg_mode == CUDAGraphMode.FULL
                and self.num_speculative_steps > 2
                and not need_topc
            )
            if not full:
                desc, _ = dispatch_cg_and_sync_dp(
                    self.prefill_cudagraph_manager,
                    rows,
                    rows,
                    None,
                    dp_size=self.dp_size,
                    dp_rank=self.dp_rank,
                    max_query_len=None,
                )
                if desc.cg_mode == CUDAGraphMode.FULL:
                    desc = BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.NONE, num_tokens=rows, num_reqs=None
                    )
            self.block_tables.gather_block_tables(
                self.idx_mapping[:rows], num_reqs_padded=desc.num_reqs or rows
            )
            slot_mappings = self.block_tables.compute_slot_mappings(
                self.idx_mapping[:rows],
                self.input_buffers.query_start_loc[: rows + 1],
                self.input_buffers.positions[:rows],
                desc.num_tokens,
            )
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            attn_metadata = self._build_uniform_attn_metadata(
                desc,
                rows,
                1,
                seq_lens_cpu_upper_bound[:num_reqs].repeat_interleave(w),
                d,
            )
            for a, f in zip(attns, frozen):
                a.topk_indices_buffer[:rows].copy_(f.repeat_interleave(w, dim=0))
            self._prepare_eplb_forward(rows)
            if full:
                self.current_draft_step.fill_(1)
                self.decode_cudagraph_manager.run_fullgraph(desc)
                t = self._tree_topk[:rows].view(num_reqs, w, c)
                h = self.hidden_states[:rows].view(num_reqs, w, -1)
            else:
                last_hidden, hidden = self._run_model(
                    desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    None,
                    desc.cg_mode,
                )
                logits = self.compute_draft_logits(last_hidden[:rows], d)
                t = logits.topk(c, dim=-1).indices.view(num_reqs, w, c)
                h = hidden[:rows].view(num_reqs, w, -1)
            for i, n in enumerate(expand):
                top[n] = t[:, i]
                fb[n] = h[:, i].clone()
        self.idx_mapping[:num_reqs] = idx
        self.draft_tokens[:num_reqs, : nv - 1] = tok[:, 1:]

    def _tree_level_forward(
        self,
        rows: int,
        d: int,
        seq_ub: torch.Tensor,
        attns,
        frozen,
        w: int,
        need_topc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Run one draft level of one-token queries.

        Query inputs occupy self.idx_mapping, input_buffers and self.hidden_states.
        Use the chain's FULL
        draft-decode graph when it covers `rows` (top-C tokens and, on the dense path of
        a dynamic tree, their log-probabilities stashed by sample_draft), else the
        draft-prefill manager's PIECEWISE graphs or eager with the dense head here.
        Returns (top-C tokens [rows, C], log-probs or None, feedback hidden states
        [rows, H]) as views of persistent buffers (copy before the next level).
        """
        c = self._tree_C
        desc, _ = dispatch_cg_and_sync_dp(
            self.decode_cudagraph_manager,
            rows,
            rows,
            1,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
        )
        if self.decode_cudagraph_manager is not None:
            desc = self.decode_cudagraph_manager.specialize_spec_tokens(
                desc, self.num_speculative_steps
            )
        full = (
            desc.cg_mode == CUDAGraphMode.FULL
            and self.num_speculative_steps > 2
            and not need_topc
        )
        if not full:
            desc, _ = dispatch_cg_and_sync_dp(
                self.prefill_cudagraph_manager,
                rows,
                rows,
                None,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                max_query_len=None,
            )
            if desc.cg_mode == CUDAGraphMode.FULL:
                desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE, num_tokens=rows, num_reqs=None
                )
        self.block_tables.gather_block_tables(
            self.idx_mapping[:rows], num_reqs_padded=desc.num_reqs or rows
        )
        slot_mappings = self.block_tables.compute_slot_mappings(
            self.idx_mapping[:rows],
            self.input_buffers.query_start_loc[: rows + 1],
            self.input_buffers.positions[:rows],
            desc.num_tokens,
        )
        slot_mappings_by_layer = build_slot_mappings_by_layer(
            slot_mappings, self.kv_cache_config
        )
        attn_metadata = self._build_uniform_attn_metadata(desc, rows, 1, seq_ub, d)
        for a, f in zip(attns, frozen):
            a.topk_indices_buffer[:rows].copy_(f.repeat_interleave(w, dim=0))
        self._prepare_eplb_forward(rows)
        if full:
            self.current_draft_step.fill_(1)
            self.decode_cudagraph_manager.run_fullgraph(desc)
            lp = self._tree_topp[:rows] if self._tree_dynamic else None
            return self._tree_topk[:rows], lp, self.hidden_states[:rows]
        last_hidden, hidden = self._run_model(
            desc.num_tokens, attn_metadata, slot_mappings_by_layer, None, desc.cg_mode
        )
        logits = self.compute_draft_logits(last_hidden[:rows], d).float()
        top = logits.topk(c, dim=-1)
        return (
            top.indices,
            top.values - torch.logsumexp(logits, dim=-1, keepdim=True),
            hidden[:rows],
        )

    def _tree_levels_dynamic(
        self, spec, num_reqs: int, seq_lens_cpu_upper_bound: torch.Tensor
    ) -> None:
        """Expand the most probable candidates at each depth.

        Candidates are the root's top-K children (step 0) and, level by level, the top-K
        children of the W most probable candidates of the deepest level (each expanded
        candidate is one drafter query row, as in _tree_levels); the N most probable
        candidates (cumulative draft log-probability, minus a tiny depth term so a child
        never ties its parent) form an ancestor-closed tree, ordered depth-first with
        the more probable child first. Writes the draft tokens and the per-request
        topology rows (self.tree_topo_req, read by the next verify). The bookkeeping
        (candidates, each level's inputs, the selection) runs in fused kernels
        (spec_decode/tree_dyn.py; tree.select_dynamic_tree is the torch reference of the
        selection). No host sync.
        """
        n_sel, depth_max, wid = spec.num_nodes - 1, spec.max_depth, spec.width
        ws = self._tree_ws
        if n_sel > ws.m:
            raise ValueError(
                f"dynamic tree {spec}: {n_sel} nodes but only {ws.m} candidates "
                f"(K={ws.k}, W={wid})"
            )
        b = num_reqs
        rows = b * wid
        ws.req[:b] = self.idx_mapping[:b]
        ws.p0[:b] = self.input_buffers.positions[:b]
        attns = (
            list(self.model.model._iter_qsa_attentions())
            if getattr(self, "share_mtp_topk_indices", False)
            else []
        )
        frozen = [a.topk_indices_buffer[:b].clone() for a in attns]
        seq_ub = seq_lens_cpu_upper_bound[:b].repeat_interleave(wid)
        ib = self.input_buffers
        bufs = (
            self.hidden_states,
            ib.input_ids,
            ib.positions,
            ib.seq_lens,
            self.idx_mapping,
            ib.query_start_loc,
        )
        tree_dyn.dyn_init(ws, b, self._tree_topk, self._tree_topp, *bufs)
        self.draft_is_prefilling[:rows] = False
        for d in range(1, depth_max):
            ctok, clp, h = self._tree_level_forward(
                rows, d, seq_ub, attns, frozen, wid, need_topc=False
            )
            if h.data_ptr() != self.hidden_states.data_ptr():
                self.hidden_states[:rows] = (
                    h  # PIECEWISE / eager level: its feedback states into the buffer
                )
            tree_dyn.dyn_next(ws, b, d, ctok, clp, *bufs)
        tree_dyn.dyn_select(ws, b, self.tree_topo_req, self.draft_tokens)
        self.idx_mapping[:b] = ws.req[:b]


@triton.jit
def _prepare_prefill_inputs_kernel(
    last_token_indices_ptr,
    draft_current_step_ptr,
    draft_input_ids_ptr,
    draft_positions_ptr,
    draft_query_start_loc_ptr,
    draft_seq_lens_ptr,
    target_input_ids_ptr,
    target_positions_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + req_idx)

    # Get the true query length and next token after accounting for rejected tokens.
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    query_len -= num_rejected

    num_sampled = tl.load(num_sampled_ptr + req_idx)
    if num_sampled > 0:
        next_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    else:
        # Chunked prefilling.
        # Get the next prefill token.
        next_token = tl.load(next_prefill_tokens_ptr + req_state_idx)

    # Shift target_input_ids by one.
    for i in range(1, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        input_ids = tl.load(target_input_ids_ptr + query_start + block, mask=mask)
        tl.store(draft_input_ids_ptr + query_start + block - 1, input_ids, mask=mask)

    last_token_index = query_start + query_len - 1
    tl.store(last_token_indices_ptr + req_idx, last_token_index)
    tl.store(draft_input_ids_ptr + last_token_index, next_token)

    # Copy positions.
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        target_pos = tl.load(target_positions_ptr + query_start + block, mask=mask)
        tl.store(draft_positions_ptr + query_start + block, target_pos, mask=mask)

    # Copy query start locations.
    tl.store(draft_query_start_loc_ptr + req_idx, query_start)
    # Copy sequence lengths.
    tl.store(draft_seq_lens_ptr + req_idx, seq_len)
    if req_idx == (num_reqs - 1):
        # Reset the current draft step to 0.
        tl.store(draft_current_step_ptr, 0)
        # Pad query_start_loc for CUDA graphs.
        for i in range(num_reqs, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs + 1
            tl.store(draft_query_start_loc_ptr + block, query_end, mask=mask)
        # Pad seq_lens for CUDA graphs.
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(draft_seq_lens_ptr + block, 0, mask=mask)
        # Pad last_token_indices for CUDA graphs.
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(last_token_indices_ptr + block, 0, mask=mask)


def prepare_prefill_inputs(
    # [num_reqs]
    last_token_indices: torch.Tensor,
    current_draft_step: torch.Tensor,
    input_buffers: InputBuffers,
    input_batch: InputBatch,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [max_num_reqs]
    last_sampled: torch.Tensor,
    # [max_num_reqs]
    next_prefill_tokens: torch.Tensor,
    max_num_reqs,
) -> torch.Tensor:
    num_reqs = input_batch.num_reqs
    _prepare_prefill_inputs_kernel[(num_reqs,)](
        last_token_indices,
        current_draft_step,
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_batch.query_start_loc,
        input_batch.seq_lens,
        max_num_reqs,
        BLOCK_SIZE=1024,
    )
    return last_token_indices


@triton.jit
def _prepare_decode_inputs_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    target_seq_lens_ptr,
    num_rejected_ptr,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_model_len,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_idx == num_reqs:
        # Compute query_start_loc. Pad it with the last query_start_loc
        # for CUDA graphs.
        for i in range(0, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            q = tl.where(block < num_reqs, block, num_reqs)
            mask = block < max_num_reqs + 1
            tl.store(query_start_loc_ptr + block, q, mask=mask)
        # Pad seq_lens for CUDA graphs.
        for i in range(req_idx, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    # draft token -> input id.
    draft_token = tl.load(draft_tokens_ptr + req_idx * draft_tokens_stride)
    tl.store(input_ids_ptr + req_idx, draft_token)

    # Advance the draft sampling key.
    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)

    target_seq_len = tl.load(target_seq_lens_ptr + req_idx)
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    seq_len = target_seq_len - num_rejected
    if ADVANCE_DRAFT_POSITIONS:
        # Compute position and seq_lens.
        # NOTE(woosuk): To prevent out-of-range access, we clamp these values
        # if they reach the max model length.
        position = tl.load(positions_ptr + req_idx)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + req_idx, position)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
    tl.store(seq_lens_ptr + req_idx, seq_len)


@triton.jit
def _update_draft_inputs_kernel(
    output_draft_tokens_ptr,
    output_draft_tokens_stride,
    next_input_hidden_states_ptr,
    next_input_hidden_states_stride,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    current_draft_step_ptr,
    hidden_states_ptr,
    hidden_states_stride,
    hidden_size,
    max_model_len_ptr,  # scalar
    num_speculative_steps,
    BLOCK_SIZE: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
):
    req_idx = tl.program_id(0)

    # Write the sampled draft token into self.draft_tokens[req_idx, step].
    draft_token = tl.load(draft_tokens_ptr + req_idx)
    step = tl.load(current_draft_step_ptr)
    tl.store(
        output_draft_tokens_ptr + req_idx * output_draft_tokens_stride + step,
        draft_token,
    )

    if step >= num_speculative_steps - 1:
        # This is the final step. Skip updating draft forward inputs.
        return

    # Advance the draft sampling key.
    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)

    # Write the sampled draft token into the input ids tensor for the next
    # forward pass.
    tl.store(input_ids_ptr + req_idx, draft_token)

    # Copy hidden states into the input hidden states tensor for the next
    # forward pass.
    for i in range(0, hidden_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < hidden_size
        hidden_states = tl.load(
            hidden_states_ptr + req_idx * hidden_states_stride + block,
            mask=mask,
        )
        tl.store(
            next_input_hidden_states_ptr
            + req_idx * next_input_hidden_states_stride
            + block,
            hidden_states,
            mask=mask,
        )

    if ADVANCE_DRAFT_POSITIONS:
        # Increment position and seq_lens.
        # NOTE(woosuk): To prevent out-of-range access, we clamp these values
        # if they reach the max model length.
        max_model_len = tl.load(max_model_len_ptr)
        position = tl.load(positions_ptr + req_idx)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + req_idx, position)

        seq_len = tl.load(seq_lens_ptr + req_idx)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
        tl.store(seq_lens_ptr + req_idx, seq_len)


def update_draft_inputs(
    draft_tokens: torch.Tensor,
    current_draft_step: torch.Tensor,
    hidden_states: torch.Tensor,
    output_draft_tokens: torch.Tensor,
    next_input_hidden_states: torch.Tensor,
    input_buffers: InputBuffers,
    sample_src_positions: torch.Tensor,
    num_reqs: int,
    max_model_len: torch.Tensor,  # scalar device tensor, loaded inside the kernel
    num_speculative_steps: int,
    advance_draft_positions: bool = True,
):
    _, hidden_size = hidden_states.shape
    _update_draft_inputs_kernel[(num_reqs,)](
        output_draft_tokens,
        output_draft_tokens.stride(0),
        next_input_hidden_states,
        next_input_hidden_states.stride(0),
        input_buffers.input_ids,
        input_buffers.positions,
        sample_src_positions,
        input_buffers.seq_lens,
        draft_tokens,
        current_draft_step,
        hidden_states,
        hidden_states.stride(0),
        hidden_size,
        max_model_len,
        num_speculative_steps,
        BLOCK_SIZE=1024,
        ADVANCE_DRAFT_POSITIONS=advance_draft_positions,
    )
