# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.
"""

import functools
from collections.abc import Iterable
from typing import NamedTuple

import torch
from torch import nn

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import override_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset, dbo_enabled

from ..configs import ErgoConfig
from .akr_glue import (
    BOUNDARY_MAX_ROWS,
    ROUTES,
    check_package,
    prepared,
    replicated_vocab_table_enabled,
)
from .akr_spec import ROUTES as spec_routes
from .akr_spec import install_lm_head_method, model_state_cls, register_drafter
from .attention import (
    ULYSSES_MIN_TOKENS,
    ULYSSES_PULL_MIN_TOKENS,
    ErgoAttention,
)
from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config
from .norm import ErgoResidual
from .ops.moe import ROUTES as moe_routes
from .ops.norm import AllReduceBoundary, residual_norm
from .ops.sequence_parallel import sp_select_rows
from .ops.ulysses_exchange import UlyssesExchange
from .sampled_rows import SampledRows

logger = init_logger(__name__)

# From this many rows the FlyDSL aux store beats a strided `copy_`.
AUX_STORE_KERNEL_MIN_ROWS = 1024
# Smallest step that runs fused-EP MoE on a sharded stream.
FUSED_EP_MIN_TOKENS = 1024
# The same by TP size, for eager steps with prompt tokens.
FUSED_EP_EAGER_MIN_TOKENS = {8: 512}
# Smallest step that shards the stream when no sharded feature serves it and
# the stock all-reduce reduces the unsharded steps.
SP_ALONE_MIN_TOKENS = 1024


def sequence_parallel_supported(vllm_config: VllmConfig) -> bool:
    """Whether large forwards may shard the residual stream by token across
    the TP ranks."""
    pc = vllm_config.parallel_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and pc.enable_expert_parallel
        and pc.tensor_parallel_size > 1
        and pc.data_parallel_size == 1
        and pc.pipeline_parallel_size == 1
        and pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == 1
        and not pc.use_sequence_parallel_moe
        # QuickReduce only implements all-reduce.
        and envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION == "NONE"
    )


def ulysses_prefill_enabled(vllm_config: VllmConfig) -> bool:
    """Whether the sequence-parallel steps run Ulysses attention: two all-to-all
    exchanges swap tokens for heads, and full QKV and O weights replace the
    all-gather and reduce-scatter around attention."""
    extra = vllm_config.additional_config
    mode = extra.get("ulysses_prefill", "off") if isinstance(extra, dict) else "off"
    if mode not in ("off", "full"):
        raise ValueError(f'ulysses_prefill must be "off" or "full", got {mode!r}.')
    if mode == "off":
        return False
    if not sequence_parallel_supported(vllm_config):
        logger.warning(
            "Ergo ulysses_prefill is ignored: it needs sequence parallelism "
            "(TP > 1 with expert parallelism, VLLM_RESIDUAL_SP_MIN_TOKENS > 0, no "
            "QuickReduce quantization, DP / PP / context parallel 1)."
        )
        return False
    return True


class StepSharding(NamedTuple):
    """How one step runs: `sharded` splits the residual stream by token across
    the TP ranks; `fused_ep` runs a sharded step's MoE as fused EP."""

    sharded: bool = False
    fused_ep: bool = False


NOT_SHARDED = StepSharding()


class ErgoShardingPlan:
    """Which steps shard the residual stream by token, and which sharded
    features serve them.

    A step shards when a feature serves it (fused-EP MoE from `fused_ep_min`
    tokens, Ulysses attention from `ulysses_min`) or, when none does, from
    `sp_alone_min` tokens: 1024, and above the rows the fused all-reduce
    boundaries serve. A set `VLLM_RESIDUAL_SP_MIN_TOKENS` replaces
    `sp_alone_min` and floors the feature minimums; 0 never shards.

    Below 1024 tokens, decode steps and steps in CUDA graphs stay unsharded.
    """

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.supported = sequence_parallel_supported(vllm_config)
        self.tp = vllm_config.parallel_config.tensor_parallel_size
        self.floor = (
            envs.VLLM_RESIDUAL_SP_MIN_TOKENS
            if envs.is_set("VLLM_RESIDUAL_SP_MIN_TOKENS")
            else None
        )
        # The rows of the largest decode step, or of the largest prefill step in a
        # CUDA graph.
        self.max_graph_tokens = (
            vllm_config.scheduler_config.max_num_seqs
            * vllm_config.uniform_decode_query_len
        )
        compilation = vllm_config.compilation_config
        if compilation.use_breakable_cudagraph:
            self.max_graph_tokens = max(
                self.max_graph_tokens, compilation.max_cudagraph_capture_size or 0
            )
        self.fused_ep_min = self._fused_ep_min(vllm_config)
        self.ulysses_min = (
            ULYSSES_MIN_TOKENS if ulysses_prefill_enabled(vllm_config) else None
        )
        self.sp_alone_min = SP_ALONE_MIN_TOKENS

    def above_graphs(self, minimum: int, default: int) -> int:
        """The smallest step from `minimum` tokens on that is no decode step and in
        no CUDA graph; at most `default`."""
        return min(default, max(minimum, self.max_graph_tokens + 1))

    def _fused_ep_min(self, vllm_config: VllmConfig) -> int | None:
        akr = vllm_config.kernel_config.amd_kernels
        if not (akr.enabled and akr.ergo_fused_ep_prefill):
            return None
        if not self.supported:
            reason = (
                "it needs the token-sharded stream (TP > 1 with expert "
                "parallelism, VLLM_RESIDUAL_SP_MIN_TOKENS > 0, no QuickReduce "
                "quantization, DP / PP / context parallel 1)"
            )
        elif vllm_config.parallel_config.enable_eplb:
            reason = "unsupported with EPLB"
        elif not moe_routes.on("moe_fused_ep"):
            reason = "the moe_fused_ep route is disabled"
        else:
            minimum = FUSED_EP_EAGER_MIN_TOKENS.get(self.tp, FUSED_EP_MIN_TOKENS)
            return self.above_graphs(minimum, FUSED_EP_MIN_TOKENS)
        logger.warning("Ergo ergo_fused_ep_prefill is ignored: %s.", reason)
        return None

    def decline_fused_ep(self, reason: str) -> None:
        if self.fused_ep_min is not None:
            logger.warning("Ergo fused-EP prefill MoE is off: %s.", reason)
            self.fused_ep_min = None

    def disable(self, reason: str) -> None:
        if self.supported:
            logger.warning("Ergo sequence parallelism disabled: %s.", reason)
        self.supported = False
        self.fused_ep_min = self.ulysses_min = None

    def for_step(self, num_tokens: int) -> StepSharding:
        if not self.supported:
            return NOT_SHARDED
        floor = max(self.tp, self.floor or 0)

        def runs(minimum: int | None) -> bool:
            return minimum is not None and num_tokens >= max(minimum, floor)

        fused_ep = runs(self.fused_ep_min)
        alone = self.sp_alone_min if self.floor is None else self.floor
        return StepSharding(fused_ep or runs(self.ulysses_min) or runs(alone), fused_ep)


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
        plan: ErgoShardingPlan,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = non_expert_linear_quant_config(quant_config)
        self.attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
        )
        self.post_attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
                plan=plan,
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
            )
        self.post_ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_ffn_residual = ErgoResidual(hidden_size)
        self.layer_id = layer_id
        # `--monokernel`: the launch that runs this MoE layer on the steps it
        # serves, set after loading (`mono.runtime.ErgoMono`)
        self.mono = None
        self.attn_boundary: AllReduceBoundary | None = None
        self.ffn_boundary: AllReduceBoundary | None = None

    def defer_reductions(self, attn: bool, ffn: bool) -> None:
        """Have `wo` (`attn`) and the FFN's row-parallel outputs (`ffn`) return
        their TP partials, which the boundaries reduce."""
        if attn:
            self.attention.wo.reduce_results = False
            self.attn_boundary = AllReduceBoundary("ergo_boundary_attn")
        if not ffn:
            return
        ffn_module = self.feed_forward
        if isinstance(ffn_module, ErgoMoE):
            # Without EP the routes are reduced with the shared row in the
            # experts' hook.
            if ffn_module.tp_experts or ffn_module.is_sequence_parallel:
                return
            ffn_module.experts.routed_experts.moe_config.skip_final_all_reduce = True
            ffn_module.shared_down_proj.reduce_results = False
        else:
            ffn_module.down.reduce_results = False
        self.ffn_boundary = AllReduceBoundary("ergo_boundary_ffn")

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: RMSNorm,
        next_input: torch.Tensor | None = None,
        step: StepSharding = NOT_SHARDED,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head), into
        `next_input` when given. On a sharded `step`, all of them hold the current
        rank's tokens and the branches arrive reduce-scattered."""
        sequence_parallel = step.sharded
        if self.mono is not None and not sequence_parallel:
            out = self.mono(self, positions, residual, attention_input)
            if out is not None:
                return out
        branch = self.attention(positions, attention_input, sequence_parallel)
        return self._after_attention(branch, residual, next_norm, next_input, step)

    def forward_sampled(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: RMSNorm,
        sampled: SampledRows,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` of a sharded step on the peer pull, for the last layer: K and V
        of every row, and the outputs of `sampled.rows`, the same on every rank."""
        q = self.attention.store_kv(positions, attention_input)
        residual = sp_select_rows(residual, sampled.rows)
        with override_forward_context(sampled.forward_context):
            branch = self.attention.attend_sampled(q, sampled)
            return self._after_attention(branch, residual, next_norm)

    def _after_attention(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        next_norm: RMSNorm,
        next_input: torch.Tensor | None = None,
        step: StepSharding = NOT_SHARDED,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer from the attention's output `branch` on."""
        sequence_parallel = step.sharded
        attn_boundary = None if sequence_parallel else self.attn_boundary
        ffn_boundary = None if sequence_parallel else self.ffn_boundary
        residual, ffn_input = (attn_boundary or residual_norm)(
            branch,
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.variance_epsilon,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(
                ffn_input, sequence_parallel, fused_ep=step.fused_ep
            )
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input, sequence_parallel)
        return (ffn_boundary or residual_norm)(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
            next_input=next_input,
        )


class ErgoModel(nn.Module, EagleModelMixin, WeightReloadValidator):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        check_package()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.plan = ErgoShardingPlan(vllm_config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                vllm_config,
                layer_id,
                prefix=f"{prefix}.layers.{layer_id}",
                plan=self.plan,
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=torch.float32
        )
        # `--monokernel`: built after loading (`mono.runtime.ErgoMonoModelState`)
        self.mono = None
        parallel_config = vllm_config.parallel_config
        self.num_ubatches = (
            parallel_config.num_ubatches if parallel_config.enable_dbo else 1
        )
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        attn, ffn = (ROUTES.on(f"ergo_boundary_{r}") for r in ("attn", "ffn"))
        multi_rank = parallel_config.tensor_parallel_size > 1
        sp = self.plan.supported
        if multi_rank and (attn or ffn or sp):
            for layer in self.layers:
                layer.defer_reductions(attn or sp, ffn or sp)
        self.ulysses_prefill = self.plan.ulysses_min is not None
        for layer in self.layers:
            layer.attention.ulysses = self.ulysses_prefill
        # Built once, after the first load: a reload keeps it.
        self.ulysses_exchange_built = False
        self.use_ubatching = parallel_config.use_ubatching
        self.vocab_table = None
        self.use_vocab_table = ROUTES.on("ergo_vocab_embed")
        if self.use_vocab_table and not replicated_vocab_table_enabled():
            logger.info(
                "amd_kernels ergo_vocab_embed: stock path (needs "
                "kernel_config.amd_kernels.ergo_replicated_vocab_table)"
            )
            self.use_vocab_table = False
        self.use_aux_staging = ROUTES.on("ergo_aux_staging")
        # Persistent outputs of `ergo_aux_staging`, allocated at the first
        # forward outside graph capture.
        self.aux_staging: torch.Tensor | None = None
        self.final_staging: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        self._prepare_boundaries()
        if self.ulysses_prefill:
            nbytes = sum(
                w.nbytes for m in self.layers for w in m.attention.ulysses_weights
            )
            logger.info_once(
                "Ergo Ulysses prefill: full QKV/O weights %.2f GiB.", nbytes / 2**30
            )
            if self.use_ubatching:
                # Microbatched steps use RCCL, and the profile run is not
                # microbatched: RCCL's buffers must exist at KV sizing.
                logger.info_once("Ergo Ulysses exchanges use RCCL: DBO.")
            elif not self.ulysses_exchange_built:
                self.ulysses_exchange_built = True
                attn = self.layers[0].attention
                exchange = UlyssesExchange.build(
                    self.max_num_tokens,
                    attn.wqkv.num_heads,
                    attn.wqkv.num_kv_heads,
                    attn.q_norm.weight,
                    # Layer 0 rotates where any layer does.
                    attn.rotary_emb and attn.rotary_emb.cos_sin_cache,
                    attn.ulysses_weights[0].dtype,
                )
                if exchange is not None:
                    # For steps that are sharded anyway: `plan.ulysses_min` stays.
                    ulysses_min = self.plan.above_graphs(
                        ULYSSES_PULL_MIN_TOKENS.get(self.plan.tp, ULYSSES_MIN_TOKENS),
                        ULYSSES_MIN_TOKENS,
                    )
                    for layer in self.layers:
                        layer.attention.ulysses_exchange = exchange
                        layer.attention.ulysses_min_tokens = ulysses_min
        if self.plan.fused_ep_min is None:
            for layer in self.layers:
                if isinstance(layer.feed_forward, ErgoMoE):
                    layer.feed_forward.release_fused_ep()
        if self.use_vocab_table:
            self._prepare_vocab_table()

    def _prepare_boundaries(self) -> None:
        layers = [m for m in self.layers if m.attn_boundary or m.ffn_boundary]
        if not layers or (layers[0].attn_boundary or layers[0].ffn_boundary).comms:
            return  # off, or a reload
        for layer in layers:
            ffn = layer.feed_forward
            if isinstance(ffn, ErgoMoE) and ffn.experts._fused_output_is_reduced:
                # An experts kernel that reduces its own output has no partial.
                if ROUTES.on("ergo_boundary_ffn"):
                    ROUTES.fail("ergo_boundary_ffn", "the experts reduce their output")
                self.plan.disable("the experts reduce their output")
                if self.ulysses_prefill:
                    self.ulysses_prefill = False
                    for m in self.layers:
                        m.attention.ulysses = False
                        m.attention.ulysses_weights = None
                ffn.experts.routed_experts.moe_config.skip_final_all_reduce = False
                ffn.shared_down_proj.reduce_results = True
                layer.ffn_boundary = None
        layers = [
            m
            for m in layers
            if any(
                b is not None and ROUTES.on(b.route)
                for b in (m.attn_boundary, m.ffn_boundary)
            )
        ]
        if not layers:
            return  # only sequence parallelism defers the reductions
        from amd_kernels.norm import prepare_ergo_boundary_comm

        tp = get_tp_group()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        comms = []
        for _ in range(self.num_ubatches):
            comm = prepared(
                "ergo_boundary",
                prepare_ergo_boundary_comm(
                    tp.rank_in_group,
                    tp.cpu_group,
                    device,
                    hidden=self.config.hidden_size,
                ),
            )
            if comm is None:
                # The boundaries keep reducing the partials on the stock path.
                return
            comms.append(comm)
        for layer in layers:
            for boundary in (layer.attn_boundary, layer.ffn_boundary):
                if boundary is not None and ROUTES.on(boundary.route):
                    boundary.comms = comms
        # The steps the boundaries serve stay unsharded unless a feature serves
        # them.
        self.plan.sp_alone_min = max(
            SP_ALONE_MIN_TOKENS, BOUNDARY_MAX_ROWS.get(self.plan.tp, 0) + 1
        )
        self._warm_up_boundaries(layers[-1])

    @torch.inference_mode()
    def _warm_up_boundaries(self, layer: ErgoDecoderLayer) -> None:
        """Compile every variant the routes run (collective: every rank makes
        the same calls) before graph capture."""
        hidden = self.config.hidden_size
        weight = layer.post_ffn_norm.weight
        for boundary in (layer.attn_boundary, layer.ffn_boundary):
            if boundary is None or not boundary.comms:
                continue
            for comm in boundary.comms:
                # Below and from the combined variant's first row count.
                for rows, with_shared in ((1, False), (1, True), (32, True)):
                    x = torch.zeros(
                        rows, hidden, dtype=torch.bfloat16, device=weight.device
                    )
                    residual = torch.zeros(
                        rows, hidden, dtype=torch.float32, device=weight.device
                    )
                    comm.allreduce_residual_norm(
                        x,
                        residual,
                        weight,
                        weight,
                        weight,
                        weight,
                        1e-6,
                        x.clone() if with_shared else None,
                        weight if with_shared else None,
                    )
        torch.accelerator.synchronize()

    def _prepare_vocab_table(self) -> None:
        from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import (
            VocabTable,
            warmup_vocab_embed_rmsnorm,
        )

        shard = self.embed_tokens.weight.data
        vocab = self.config.vocab_size
        if self.vocab_table is None:
            if shard.shape[0] * get_tensor_model_parallel_world_size() != vocab:
                ROUTES.fail("ergo_vocab_embed", "padded vocabulary shards")
                self.use_vocab_table = False
                return
            table = tensor_model_parallel_all_gather(shard.contiguous(), dim=0)
            self.vocab_table = VocabTable(table)
        else:
            self.vocab_table.table.copy_(
                tensor_model_parallel_all_gather(shard.contiguous(), dim=0)
            )
        norm = self.layers[0].attention_norm
        warmup_vocab_embed_rmsnorm(self.vocab_table, norm.weight, norm.variance_epsilon)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def pulls_exchanges(self, num_tokens: int) -> bool:
        """Whether a step of `num_tokens` tokens is sharded and runs its Ulysses
        exchanges on the peer pull."""
        return (
            self.plan.for_step(num_tokens).sharded
            and self.layers[0].attention.exchange_for(num_tokens) is not None
        )

    def _staging(
        self, num_tokens: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """This micro-batch's rows of the aux buffer and, under DBO, of the
        output buffer (`ergo_aux_staging`); None where they do not hold it."""
        start = dbo_current_ubatch_token_offset()
        if not self.use_aux_staging or start + num_tokens > self.max_num_tokens:
            return None, None
        width = len(self.aux_hidden_state_layers) * self.config.hidden_size
        # Allocated at the first eager forward that needs them (the profile
        # run), never under graph capture.
        if not torch.cuda.is_current_stream_capturing():
            new = functools.partial(
                torch.empty, dtype=self.dtype, device=self.norm.weight.device
            )
            if width and (
                self.aux_staging is None or self.aux_staging.shape[1] != width
            ):
                self.aux_staging = new(self.max_num_tokens, width)
            if self.num_ubatches > 1 and self.final_staging is None:
                self.final_staging = new(self.max_num_tokens, self.config.hidden_size)
        rows = slice(start, start + num_tokens)
        aux = self.aux_staging
        final = self.final_staging if dbo_enabled() else None
        return (
            aux[rows] if width and aux is not None and aux.shape[1] == width else None,
            None if final is None else final[rows],
        )

    def validate_weight_reload(self) -> None:
        """Refuses a reload before any weight is written (`reload_weights`
        resets the layers before it calls `load_weights`)."""
        if self.mono is not None:
            # built after the first load (`ErgoMonoModelState`)
            raise NotImplementedError(
                "Ergo --monokernel keeps copies of weights it derives once "
                "after loading (the MXFP8 shared expert, TP-sharded experts); "
                "reloading or updating weights (e.g. for RL) is not supported. "
                "--monokernel refuses a weight-transfer config at startup; "
                "restart the engine (without --monokernel to update weights)."
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        sample_rows: torch.Tensor | None = None,
        sampled: SampledRows | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """With `sample_rows`, a step on the Ulysses peer pull gathers only what
        the runner reads: the final states are valid in those rows alone, and
        each aux state is the current rank's `sp_shard` rows
        (`akr_spec.ShardedContext`). With `sampled`, the same rows prepared for it,
        the last layer runs on them alone."""
        num_tokens = positions.shape[-1]
        if inputs_embeds is None and self.vocab_table is not None:
            from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import (
                vocab_embed_rmsnorm,
            )

            # amd_kernels route `ergo_vocab_embed`
            norm = self.layers[0].attention_norm
            residual, hidden_states = vocab_embed_rmsnorm(
                input_ids, self.vocab_table, norm.weight, norm.variance_epsilon
            )
        else:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            residual = inputs_embeds.float()
            hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        aux_rows, out_rows = self._staging(num_tokens)
        step = self.plan.for_step(num_tokens)
        sequence_parallel = step.sharded
        if sequence_parallel:
            residual = sp_shard(residual)
            hidden_states = sp_shard(hidden_states)
        if not self.pulls_exchanges(num_tokens):
            sample_rows = sampled = None
        aux_hidden_states: list[torch.Tensor] = []
        hidden = self.config.hidden_size
        for layer_id, layer in enumerate(self.layers):
            # The aux state of layer i is the output of layer i - 1.
            if layer_id in self.aux_hidden_state_layers:
                if sequence_parallel and sample_rows is None:
                    aux = sp_all_gather(residual.to(self.dtype))[:num_tokens]
                    if aux_rows is not None:
                        j = len(aux_hidden_states)
                        aux = aux_rows[:, j * hidden : (j + 1) * hidden].copy_(aux)
                    aux_hidden_states.append(aux)
                elif aux_rows is None:
                    aux_hidden_states.append(residual.to(self.dtype))
                else:
                    # amd_kernels route `ergo_aux_staging`
                    j = len(aux_hidden_states)
                    rows = residual.shape[0]
                    aux = aux_rows[:rows, j * hidden : (j + 1) * hidden]
                    aux_hidden_states.append(store_aux_hidden_state(residual, aux))
            last = layer_id + 1 == len(self.layers)
            next_norm = self.norm if last else self.layers[layer_id + 1].attention_norm
            if last and sampled is not None:
                residual, hidden_states = layer.forward_sampled(
                    positions, residual, hidden_states, next_norm, sampled
                )
                continue
            # Under DBO the micro-batches' outputs land in one buffer.
            residual, hidden_states = layer(
                positions,
                residual,
                hidden_states,
                next_norm,
                out_rows if last and not sequence_parallel else None,
                step,
            )
        if sample_rows is not None:
            if sampled is None:
                hidden_states = sp_select_rows(hidden_states, sample_rows)
            rows = hidden_states
            hidden_states = rows.new_empty(num_tokens, rows.shape[1])
            hidden_states[sample_rows] = rows
        elif sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
            if out_rows is not None:
                hidden_states = out_rows.copy_(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


def store_aux_hidden_state(residual: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """`out = residual.to(out.dtype)` into a column slice of the aux buffer."""
    if residual.shape[0] >= AUX_STORE_KERNEL_MIN_ROWS:
        from amd_kernels.decoder.aux_hidden_store_bf16_h8192 import (
            aux_hidden_store,
        )

        return aux_hidden_store(residual, out)
    return out.copy_(residual)


@functools.cache
def _mono_model_state_cls(mono: type, base: type) -> type:
    """The mono's model state on top of the routes' (the DSpark drafter routes'
    warm-up and health check): both extend DefaultModelState."""
    return type("ErgoMonoRocmModelState", (mono, base), {})


class ErgoForCausalLM(nn.Module, SupportsEagle3, MixtureOfExperts):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
            ".expert_output_norm.scale": (
                ".experts.routed_experts.expert_output_norm_scale"
            ),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.use_mono = vllm_config.kernel_config.monokernel
        if self.use_mono:
            from .mono.runtime import config_refusals

            if reasons := config_refusals(vllm_config):
                raise ValueError("Ergo --monokernel: " + "; ".join(reasons))
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        if self.use_mono:
            from .mono.runtime import expert_refusals

            # before the weights load
            if reasons := expert_refusals(self.model):
                raise ValueError("Ergo --monokernel: " + "; ".join(reasons))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}lm_head",
        )
        install_lm_head_method(self.lm_head)
        spec = vllm_config.speculative_config
        if spec is not None and spec.method == "dspark" and spec_routes.routes():
            # The draft loads after this target: build it with the drafter
            # routes.
            register_drafter()
        self.logits_processor = LogitsProcessor(config.vocab_size)

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        sample_rows: torch.Tensor | None = None,
        sampled: SampledRows | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, inputs_embeds, sample_rows, sampled)

    def get_model_state_cls(self):
        # the DSpark drafter routes' warm-up and health check (see akr_spec)
        base = model_state_cls()
        if not self.use_mono:
            return base
        from .mono.runtime import ErgoMonoModelState

        return _mono_model_state_cls(ErgoMonoModelState, base)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # The router and shared-expert weights are stored `[in, out]`.
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.model.validate_weight_reload()
        return AutoWeightsLoader(self).load_weights(
            self._transpose_in_out(weights), mapper=self.hf_to_vllm_mapper
        )
