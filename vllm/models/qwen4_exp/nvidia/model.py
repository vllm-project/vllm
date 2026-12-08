# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.utils.torch_utils import aux_stream, current_stream
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import (
    BlockOutput,
    GatedResidual,
    GatedSharedMoEOutput,
    HyperConnectionConfig,
)
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .mega_moe import Qwen4ExpMegaMoeBlock
from .ops.cute_dsl.hc_down_silu import request_hc_down_silu_warmup
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return `None` for weights excluded from Qwen4Exp ModelOpt-FP4."""
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its `attn` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent `_k_scale`/`_v_scale` buffers.
    """
    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    # Set during super().__init__ by _run_shared_expert_outside_moe, which a
    # fused shared expert skips.
    defer_shared_add = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        if self.defer_shared_add:
            assert self.shared_expert is not None
            self._shared_stream = (
                None if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM else aux_stream()
            )
            self._shared_events = (torch.cuda.Event(), torch.cuda.Event())
        if self.replicate_shared_expert and not self.is_sequence_parallel:
            # Reduce routed outputs before adding replicated shared outputs.
            # SP then slices the result to avoid summing shared outputs again via RS.
            self.experts.moe_config.skip_final_all_reduce = False
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)

    def _run_shared_expert_outside_moe(self, vllm_config: VllmConfig) -> bool:
        # TP1 only: at larger TP the MoE runner all-reduces the routed and
        # shared partial sums together.
        self.defer_shared_add = (
            self.tp_size == 1
            and self.ep_size == 1
            and not self.is_sequence_parallel
            and vllm_config.parallel_config.data_parallel_size == 1
            # One event pair; the MoE runner keeps one per DBO ubatch.
            and not vllm_config.parallel_config.use_ubatching
            and not is_hc_sequence_parallel_enabled(vllm_config)
            and vllm_config.model_config.hf_text_config.shared_expert_intermediate_size
            > 0
        )
        return self.defer_shared_add

    def _ungated_shared_expert(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mlp = self.shared_expert
        assert mlp is not None and mlp.expert_gate is not None
        gate_up, _ = mlp.gate_up_proj(x)
        out = maybe_fused_act_quant(mlp.act_fn, gate_up, mlp.down_proj)
        out, _ = mlp.down_proj(out)
        gate, _ = mlp.expert_gate(x)
        return out, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> BlockOutput:
        if not self.defer_shared_add:
            return super().forward(hidden_states, already_sequence_parallel)

        stream = self._shared_stream
        if hidden_states.shape[0] > envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD:
            stream = None
        if stream is not None:
            main = current_stream()
            input_ready, output_ready = self._shared_events
            input_ready.record(main)
            with torch.cuda.stream(stream):
                input_ready.wait(stream)
                shared, shared_gate = self._ungated_shared_expert(hidden_states)
                output_ready.record(stream)
        else:
            shared, shared_gate = self._ungated_shared_expert(hidden_states)
        routed = self.experts(hidden_states=hidden_states, router_logits=hidden_states)
        if stream is not None:
            output_ready.wait(main)
        return GatedSharedMoEOutput(routed, shared, shared_gate)


def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:
    """Compressed blocks selected per query row."""
    return config.indexer_budget // config.indexer_compress_ratio


_Q38_WARM = __import__("os").environ.get("Q38_L2WARM", "0") == "1"
_Q38_ONEXT = __import__("os").environ.get("Q38_ONEXT", "0") == "1"
_Q38_ONEXT_HC = __import__("os").environ.get("Q38_ONEXT_HC", "0") == "1"
_Q38_LAYERS = {}
_Q38_INEXT = __import__("os").environ.get("Q38_INEXT", "0") == "1"
# r22 s1 (S1-1): Q38_INEXT_LATE=1 captures the INEXT warm after the HC combine+norm /
# down / up chain (same dependency: the event recorded after o_proj). At V12 the graph
# executor used 8 internal streams (V8 / V16: 11) and queued the HC combine+norm behind
# the 10 us warm on one stream in every layer (0.54 ms / step).
_Q38_INEXT_LATE = __import__("os").environ.get("Q38_INEXT_LATE", "0") == "1"


def _q38_qsa_progs() -> int:
    """P40: CTA count of the P17 warm in QSA layers (0 = Q38_L2WARM_PROGS)."""
    return int(__import__("os").environ.get("Q38_L2WARM_PROGS_QSA", "0"))


def _q38_inext_plan(layer):
    """P40: warm plan for the first Q38_INEXT_MB MB of layer L+1's input projection
    weight (evict_last).
    """
    import os

    from vllm.q38_l2warm import L2Warm

    nxt = _Q38_LAYERS.get(layer.layer_idx + 1)
    if nxt is None or getattr(nxt, "_q38_root", None) != getattr(
        layer, "_q38_root", None
    ):
        return None
    if nxt.layer_type == "linear_attention":
        w = getattr(nxt.linear_attn.in_proj_qkvz, "weight", None)
    else:
        w = getattr(getattr(nxt.self_attn, "qkv_proj", None), "weight", None)
    if w is None or not w.is_cuda or not w.is_contiguous() or w.element_size() != 1:
        return None
    nbytes = min(int(float(os.environ.get("Q38_INEXT_MB", "8")) * 1e6), w.numel())
    plan = L2Warm(
        [w.reshape(-1).view(torch.uint8)[:nbytes]],
        nprog=int(os.environ.get("Q38_INEXT_PROGS", "64")),
        evict_last=True,
    )
    print(
        f"q38 P40 inext: layer {layer.layer_idx} -> {nxt.layer_idx} ({nxt.layer_type}) "
        f"{plan.nbytes / 1e6:.2f} MB, {plan.nprog} CTAs",
        flush=True,
    )
    return plan


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.layer_idx = extract_layer_index(prefix)
        _Q38_LAYERS[self.layer_idx] = self
        self._q38_root = prefix.rsplit(".", 1)[0]
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
                use_sequence_parallel=self.use_hc_sequence_parallel,
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.use_hc_sequence_parallel,
                overlap_ba_proj=True,
            )
        elif layer_type == "indexed_attention":
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
            else:
                if topk_indices_buffer is None:
                    raise ValueError("QSA layers require a shared top-k buffer")
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    topk_indices_buffer=topk_indices_buffer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        self.mlp: Qwen4ExpSparseMoeBlock | Qwen4ExpMegaMoeBlock
        if vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS:
            self.mlp = Qwen4ExpMegaMoeBlock(vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                reduce_results=not self.use_hc_sequence_parallel,
            )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:
        if prev_block_output is None:
            assert prev_injection is None
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if _Q38_WARM and not hasattr(self, "_q38_warm_built"):
            self._q38_build_warm()
        q38_postz = (
            _Q38_POSTZ
            and self.layer_type == "linear_attention"
            and block_input.shape[0] <= _Q38_POSTZ_MAXM
            and getattr(self, "_q38_postz_plan", None) is not None
        )
        if self.layer_type == "linear_attention":
            if q38_postz:
                from vllm.q38_mxfp8_gemv import set_postz

                set_postz(self._q38_postz_plan)
            try:
                attn_out = self.linear_attn(hidden_states=block_input)
            finally:
                if q38_postz:
                    set_postz(None)
        elif self.layer_type == "indexed_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        q38_inext = None
        q38_inext_ev = None
        if (
            _Q38_INEXT
            and block_input.shape[0] <= _Q38_NEXT_MAXM
            and getattr(self, "_q38_inext_plan", None) is not None
        ):
            if _Q38_INEXT_LATE:
                # r22 s1 (S1-1): record the fork point (after o_proj / z join) now,
                # capture the warm after the HC chain
                q38_inext_ev = torch.cuda.Event()
                q38_inext_ev.record()
            else:
                from vllm.q38_l2warm import fork_warm

                q38_inext = fork_warm(self._q38_inext_plan, key="inext")
        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel:
            attn_out = sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if q38_inext_ev is not None:
            from vllm.q38_l2warm import fork_warm_after

            q38_inext = fork_warm_after(self._q38_inext_plan, q38_inext_ev, key="inext")
        if self.use_sequence_parallel:
            # MoE consumes local tokens and returns complete local outputs.
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            onext = (
                (_Q38_ONEXT or _Q38_ONEXT_HC)
                and block_input.shape[0] <= _Q38_NEXT_MAXM
                and getattr(self, "_q38_onext_plan", None) is not None
            )
            if onext:
                from vllm.q38_l2warm import set_pending

                set_pending(self._q38_onext_plan)
            mlp_out = self.mlp(block_input)
            if onext:
                from vllm.q38_l2warm import take_event

                self._q38_onext_ev = take_event()
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                # Only sum partial outputs. Reduced outputs already include all ranks.
                mlp_out = (
                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        prev = _Q38_LAYERS.get(self.layer_idx - 1)
        ev = getattr(prev, "_q38_onext_ev", None)
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
            prev._q38_onext_ev = None
        if _Q38_WARM:
            attn = (
                self.linear_attn
                if self.layer_type == "linear_attention"
                else self.self_attn
            )
            side = getattr(attn, "_q38_side", None)
            if side is not None:
                torch.cuda.current_stream().wait_stream(side)
                attn._q38_side = None
            for s in getattr(attn, "_q38_e1_sides", None) or ():  # r22 E1 extra warms
                torch.cuda.current_stream().wait_stream(s)
            attn._q38_e1_sides = None
        if q38_inext is not None:
            torch.cuda.current_stream().wait_stream(q38_inext)
        if _Q38_POSTZ:
            from vllm.q38_mxfp8_gemv import postz_join

            postz_join()
        return hidden_states, mlp_out, injection

    def _q38_build_warm(self) -> None:
        import os

        from vllm.q38_l2warm import L2Warm

        self._q38_warm_built = True
        if hasattr(self.mlp, "gate"):
            self.mlp_hyper_connection._q38_router_w = getattr(
                self.mlp.gate, "weight", None
            )
        attn = (
            self.linear_attn
            if self.layer_type == "linear_attention"
            else self.self_attn
        )
        oproj = getattr(attn, "out_proj", None) or getattr(attn, "o_proj", None)
        sel = os.environ.get("Q38_L2WARM_SET", "oh")
        if self.layer_type != "linear_attention":
            sel = os.environ.get("Q38_L2WARM_SET_QSA", sel)
        ts = (
            [getattr(oproj, "weight", None), getattr(oproj, "q38_ws", None)]
            if "o" in sel
            else []
        )
        if "h" in sel:
            hc = self.mlp_hyper_connection
            down = getattr(hc, "input_mix_weight_down_block_inject", None) or getattr(
                hc, "input_mix_weight_down", None
            )
            ts += [getattr(down, "weight", None), hc.input_mix_weight_up.weight]
        if "r" in sel and hasattr(self.mlp, "gate"):
            ts.append(getattr(self.mlp.gate, "weight", None))
            se = getattr(self.mlp, "shared_expert", None)
            if se is not None:
                ts += [
                    getattr(se.gate_up_proj, "weight", None),
                    getattr(se.gate_up_proj, "q38_ws", None),
                    getattr(se.down_proj, "weight", None),
                ]
        attn._q38_plan = L2Warm(
            ts, nprog=_q38_qsa_progs() if self.layer_type != "linear_attention" else 0
        )
        if _q38_qsa_progs() and self.layer_type != "linear_attention":
            print(
                f"q38 P40 qsa warm: layer {self.layer_idx} "
                f"{attn._q38_plan.nbytes / 1e6:.2f} MB, "
                f"{attn._q38_plan.nprog} CTAs",
                flush=True,
            )
        nxt = _Q38_LAYERS.get(self.layer_idx + 1)
        if nxt is not None and getattr(nxt, "_q38_root", None) != getattr(
            self, "_q38_root", None
        ):
            nxt = None
        ts_next = []
        if _Q38_ONEXT_HC and nxt is not None:
            hcn = nxt.attn_hyper_connection
            dn = getattr(hcn, "input_mix_weight_down_block_inject", None) or getattr(
                hcn, "input_mix_weight_down", None
            )
            ts_next += [getattr(dn, "weight", None), hcn.input_mix_weight_up.weight]
        if _Q38_ONEXT and nxt is not None and nxt.layer_type == "linear_attention":
            op = nxt.linear_attn.out_proj
            ts_next += [getattr(op, "weight", None), getattr(op, "q38_ws", None)]
        if ts_next:
            self._q38_onext_plan = L2Warm(
                ts_next,
                nprog=int(os.environ.get("Q38_ONEXT_PROGS", "64")),
                evict_last=True,
            )
        if _Q38_INEXT:
            self._q38_inext_plan = _q38_inext_plan(self)
        attn._q38_e1 = _q38_e1_plans(self)
        if (
            _Q38_POSTZ
            and self.layer_type == "linear_attention"
            and hasattr(self.mlp, "gate")
        ):
            ts = [getattr(self.mlp.gate, "weight", None)]
            se = getattr(self.mlp, "shared_expert", None)
            if se is not None:
                ts += [
                    getattr(se.gate_up_proj, "weight", None),
                    getattr(se.gate_up_proj, "q38_ws", None),
                    getattr(se.down_proj, "weight", None),
                    getattr(se.down_proj, "q38_ws", None),
                ]
            self._q38_postz_plan = L2Warm(
                ts, nprog=int(os.environ.get("Q38_POSTZ_PROGS", "128")), evict_last=True
            )
            if self.layer_idx == 0:
                print(
                    f"q38 P47 postz warm: {self._q38_postz_plan.nbytes / 1e6:.2f} MB "
                    "per GDN layer, "
                    f"{self._q38_postz_plan.nprog} CTAs",
                    flush=True,
                )


_Q38_POSTZ = __import__("os").environ.get("Q38_POSTZ", "0") == "1"  # q38 P47

# r22 E1 (plan v6): extra routing-independent L2 warms issued in the dense / latency
# windows at the P17 fork point (after in_proj in GDN layers, after qkv in QSA layers),
# each on its own side stream (dedicated with Q38_SIDE_DEDICATED=1) and joined at the
# end of the decoder layer. Exact "1" compares only (no substring flags). Weights are
# read, never written. Q38_E1A=1  group (a): this layer's router + shared expert
# (gate_up / down weights and scales), Q38_E1A_PROGS (32) CTAs Q38_E1B=1  group (b): the
# next layer's attention-side HC down / up + the next layer's o_proj (weights and
# scales),
#              evict_last, Q38_E1B_PROGS (96) CTAs
# Q38_E1C=1  group (c): the input projection (GDN in_proj_qkvz / QSA qkv_proj) of layer
# L + Q38_E1C_AHEAD (2), bytes [Q38_E1C_OFF_MB (0), + Q38_E1C_MB (12)) MB, evict_last,
# Q38_E1C_PROGS (40) CTAs
_Q38_E1A = __import__("os").environ.get("Q38_E1A", "0") == "1"
_Q38_E1B = __import__("os").environ.get("Q38_E1B", "0") == "1"
_Q38_E1C = __import__("os").environ.get("Q38_E1C", "0") == "1"


def _q38_e1_plans(layer):
    import os

    from vllm.q38_l2warm import L2Warm

    def wts(m):
        return (
            [getattr(m, "weight", None), getattr(m, "q38_ws", None)]
            if m is not None
            else []
        )

    def peer(off):
        n = _Q38_LAYERS.get(layer.layer_idx + off)
        return (
            n
            if n is not None
            and getattr(n, "_q38_root", None) == getattr(layer, "_q38_root", None)
            else None
        )

    plans = []
    if _Q38_E1A and hasattr(layer.mlp, "gate"):
        ts = [getattr(layer.mlp.gate, "weight", None)]
        se = getattr(layer.mlp, "shared_expert", None)
        if se is not None:
            ts += wts(se.gate_up_proj) + wts(se.down_proj)
        plans.append(
            (
                L2Warm(
                    ts,
                    nprog=int(os.environ.get("Q38_E1A_PROGS", "32")),
                    evict_last=True,
                ),
                "e1a",
            )
        )
    nxt = peer(1)
    if _Q38_E1B and nxt is not None:
        hcn = nxt.attn_hyper_connection
        dn = getattr(hcn, "input_mix_weight_down_block_inject", None) or getattr(
            hcn, "input_mix_weight_down", None
        )
        ts = [getattr(dn, "weight", None), hcn.input_mix_weight_up.weight]
        na = nxt.linear_attn if nxt.layer_type == "linear_attention" else nxt.self_attn
        ts += wts(getattr(na, "out_proj", None) or getattr(na, "o_proj", None))
        plans.append(
            (
                L2Warm(
                    ts,
                    nprog=int(os.environ.get("Q38_E1B_PROGS", "96")),
                    evict_last=True,
                ),
                "e1b",
            )
        )
    far = peer(int(os.environ.get("Q38_E1C_AHEAD", "2")))
    if _Q38_E1C and far is not None:
        if far.layer_type == "linear_attention":
            w = getattr(far.linear_attn.in_proj_qkvz, "weight", None)
        else:
            w = getattr(getattr(far.self_attn, "qkv_proj", None), "weight", None)
        if w is not None and w.is_cuda and w.is_contiguous() and w.element_size() == 1:
            off = int(float(os.environ.get("Q38_E1C_OFF_MB", "0")) * 1e6)
            nb = int(float(os.environ.get("Q38_E1C_MB", "12")) * 1e6)
            seg = w.reshape(-1).view(torch.uint8)[off : off + nb]
            plans.append(
                (
                    L2Warm(
                        [seg],
                        nprog=int(os.environ.get("Q38_E1C_PROGS", "40")),
                        evict_last=True,
                    ),
                    "e1c",
                )
            )
    plans = [(p, k) for p, k in plans if p.regs]
    if plans and layer.layer_idx in (0, 3):
        print(
            f"q38 E1 warms: layer {layer.layer_idx} ({layer.layer_type}) "
            + ", ".join(
                f"{k} {p.nbytes / 1e6:.2f} MB / {p.nprog} CTAs" for p, k in plans
            ),
            flush=True,
        )
    return plans or None


# r21 dense: INEXT / ONEXT side-stream warms up to Q38_NEXT_MAXM rows (default 16 =
# round 19; the GDN / QSA warms read Q38_L2WARM_MAXM)
_Q38_NEXT_MAXM = int(__import__("os").environ.get("Q38_NEXT_MAXM", "16"))
_Q38_POSTZ_MAXM = min(
    16, int(__import__("os").environ.get("Q38_POSTZ_MAXM", "16"))
)  # q38 P49


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, (Qwen4ExpSparseMoeBlock, Qwen4ExpMegaMoeBlock)
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class Qwen4ExpModel(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type == "indexed_attention"
            and getattr(config, "indexer_n_heads", None) is not None
        )
        # Reserved for all QSA layers to reuse; on the model, not a local, so
        # the MTP proposer shares it with the draft.
        self.topk_indices_buffer: torch.Tensor | None
        if self._qsa_layer_ids:
            self.topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_qsa_topk_buffer_width(config),
                dtype=torch.int32,
            )
        else:
            self.topk_indices_buffer = None
        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None
        # q38 r20 DFlash2: layers whose entry stream (the completed output of the layer
        # before) the forward also returns, averaged over the hyper-connection streams
        # (set_aux_hidden_state_layers)
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def process_weights_after_loading(self) -> None:
        buffers = (self.topk_indices_buffer, self._mtp_hidden_buffer)
        if all(buffer is None or not buffer.is_meta for buffer in buffers):
            return
        # A PP stage may have no resident weights. Pinned PLE tables live on CPU.
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            return
        for buffer in buffers:
            if buffer is not None and buffer.is_meta:
                torch.utils.swap_tensors(
                    buffer, torch.empty_like(buffer, device=device)
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @staticmethod
    def _start_layer_ple_prefetch(
        layer: nn.Module,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> None:
        """Start a layer's PLE prefetch when the required inputs exist."""
        ple: Qwen4ExpPLELayer | None = getattr(layer, "ple", None)
        if ple is None:
            return
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        ple.start_prefetch(input_ids, query_start_loc, ngram_context)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = sp_shard(hidden_states)
            # Expand only the local token rows when SP is enabled. cat hits a
            # vectorized copy path; repeat lowers to a slow broadcast copy.
            hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []
        if self.start_layer < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[self.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            if (
                self.aux_hidden_state_layers
                and layer_idx + 1 in self.aux_hidden_state_layers
            ):
                # q38 r20 DFlash2: the drafter was trained on completed, zero-based
                # layer outputs averaged over the hyper-connection streams (its SGLang
                # capture patch). Here the layer's MLP combine is still pending (delayed
                # into the next layer's mix): materialize it aside, the main path is
                # unchanged.
                assert not self.use_hc_sequence_parallel, (
                    "DFlash2 capture: HC sequence parallel not supported"
                )
                done = (
                    layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    if block_output is not None
                    else hidden_states
                )
                aux_hidden_states.append(
                    done.unflatten(
                        -1, (self.config.hc_count, self.config.hidden_size)
                    ).mean(dim=-2)
                )

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                # Gather LM-head and MTP states together when both are needed.
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
):
    # The QSA indexer is not listed: quant configs read this mapping before the
    # model is built, and `Qwen4ExpQSAAttention` fuses `indexer.index_qk_proj`
    # into `qkv_proj` only when it is quantized like q/k/v.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        if self.model_config.dtype == torch.bfloat16:
            # Precompile the fused HC down+SiLU kernels for every CUDA-graph
            # capture size in the fused dispatch range, so no CuTe-DSL JIT
            # happens during graph capture.
            request_hc_down_silu_warmup(
                vllm_config.compilation_config.cudagraph_capture_sizes or (),
                self.config.hc_lowrank,
                self.config.hc_count,
                self.config.hidden_size * self.config.hc_count,
            )

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # q38 r20 DFlash2 (target_layer_ids + 1, vLLM's entry-stream convention)
        self.model.aux_hidden_state_layers = tuple(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
            vllm_config.cache_config.use_replayssm,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        cache_config = vllm_config.cache_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
            cache_config.replayssm_buffer_len if cache_config.use_replayssm else None,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    SupportsHCSP,
    Qwen4ExpMixtureOfExperts,
    SupportsReplaySSM,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "qkv_proj": Qwen4ExpForCausalLM.packed_modules_mapping["qkv_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = ()
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def process_weights_after_loading(self) -> None:
        if self.use_deepstack and self.deepstack_input_embeds[0].is_meta:
            self.deepstack_input_embeds = [
                torch.zeros_like(embed, device=self.visual.device)
                for embed in self.deepstack_input_embeds
            ]

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # q38 r20 DFlash2: the decoder is Qwen4ExpModel (no EagleModelMixin), so
        # delegate to the language model
        self.language_model.set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.language_model.get_eagle3_default_aux_hidden_state_layers()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> MambaStateShapes:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
