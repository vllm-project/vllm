# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import atexit
import os

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import maybe_prefix

# Select the calibrated candidate head or collect training rows in eager mode.
_SPARSE_HEAD_PATH = os.environ.get("VLLM_DFLASH_SPARSE_HEAD", "")
_CALIBRATION_DIR = os.environ.get("VLLM_DFLASH_CALIBRATION_DIR", "")
_calibration_buffer = {"buf": [], "rows": 0, "part": 0}


def flush_dflash_calibration():
    if not _calibration_buffer["buf"]:
        return
    h = torch.cat([x for x, _ in _calibration_buffer["buf"]]).cpu()
    tok = torch.cat([t for _, t in _calibration_buffer["buf"]]).cpu()
    os.makedirs(_CALIBRATION_DIR, exist_ok=True)
    torch.save(
        {"h": h, "tok": tok},
        os.path.join(
            _CALIBRATION_DIR, f"part_{os.getpid()}_{_calibration_buffer['part']:05d}.pt"
        ),
    )
    _calibration_buffer.update(buf=[], rows=0, part=_calibration_buffer["part"] + 1)


def _collect_dflash_calibration(hidden_states, top_ids):
    _calibration_buffer["buf"].append(
        (
            hidden_states.detach().to(torch.bfloat16).clone(),
            top_ids[:, 0].to(torch.int32),
        )
    )
    _calibration_buffer["rows"] += hidden_states.shape[0]
    if _calibration_buffer["rows"] >= 4096:
        flush_dflash_calibration()


if _CALIBRATION_DIR:
    atexit.register(flush_dflash_calibration)


@triton.jit
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
    mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    x_row = x_ptr + row * x_stride_row
    accumulator = (
        tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)

    for tap in tl.static_range(1, TAPS):
        tap_mask = mask & (position >= tap)
        coefficient = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_stride_tap + groups,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + (row - tap) * x_stride_row + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += coefficient * x

    tl.store(
        output_ptr + row * output_stride_row + channels,
        accumulator,
        mask=mask,
    )


def dflash2_grouped_conv_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """DFlash2 grouped convolution adapted from LightSeek TokenSpeed PR #1399."""
    num_rows, num_channels = x.shape
    output = torch.empty_like(x)
    if num_rows == 0:
        return output

    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _dflash2_grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
        num_warps=4,
    )
    return output


def dflash2_grouped_conv_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="dflash2_grouped_conv",
    op_func=dflash2_grouped_conv_impl,
    fake_impl=dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.ops.vllm.dflash2_grouped_conv(x, delta, base, block_size, group_size)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    if hidden_states.is_cuda:
        return dflash2_grouped_conv(hidden_states, delta, base, block_size, group_size)

    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2)


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash.config import (
            DFlashSpeculatorConfig,
        )

        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        speculator_config = speculative_config.speculator_config
        assert isinstance(speculator_config, DFlashSpeculatorConfig)
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            block_size=speculator_config.num_query_tokens,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


@triton.jit
def _dflash2_score_edges_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    output_ptr,
    anchor_stride,
    vocab_size,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    position = tl.program_id(0)
    req_idx = position // NUM_STEPS
    step = position % NUM_STEPS
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    k_mask = k < TOP_K
    r_mask = r < RANK
    candidate_ids = tl.load(
        candidate_ptr + position * TOP_K + k, mask=k_mask, other=0
    ).to(tl.int64)
    if step == 0:
        # The predecessor for the first step is the anchor token.
        anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
        anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
        predecessor_ids = tl.zeros_like(candidate_ids) + anchor
    else:
        predecessor_ids = tl.load(
            candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0
        ).to(tl.int64)

    unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
    hidden = tl.load(hidden_ptr + position * RANK + r, mask=r_mask, other=0.0)
    mask = k_mask[:, None] & r_mask[None, :]
    predecessors = tl.load(
        predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    successors = tl.load(
        successor_ptr + candidate_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
    edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
    tl.store(
        output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
        unary[None, :].to(tl.float32) + edges.to(tl.float32),
        mask=k_mask[:, None] & k_mask[None, :],
    )


def _score_edges_output(candidate_ids: torch.Tensor) -> torch.Tensor:
    num_reqs, steps, top_k = candidate_ids.shape
    return candidate_ids.new_empty((num_reqs, steps, top_k, top_k), dtype=torch.float32)


def dflash2_score_edges_impl(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    output = _score_edges_output(candidate_ids)
    num_reqs, steps, top_k = candidate_ids.shape
    if num_reqs * steps == 0:
        return output
    vocab_size, rank = predecessor_table.shape
    _dflash2_score_edges_kernel[(num_reqs * steps,)](
        predecessor_table,
        successor_table,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids,
        output,
        anchor_token_ids.stride(0),
        vocab_size,
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
        num_warps=4,
    )
    return output


def dflash2_score_edges_fake(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    return _score_edges_output(candidate_ids)


direct_register_custom_op(
    op_name="dflash2_score_edges",
    op_func=dflash2_score_edges_impl,
    fake_impl=dflash2_score_edges_fake,
)


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    if candidate_ids.is_cuda:
        return torch.ops.vllm.dflash2_score_edges(
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )
    return _score_edges_reference(
        predecessor_table,
        successor_table,
        candidate_ids,
        unary_logits,
        hidden,
        anchor_token_ids,
        top_k,
    )


def _score_edges_reference(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    # A request still in chunked prefill anchors on its next prompt token, which
    # can lie past the draft vocabulary (an audio placeholder, say). Its draft is
    # discarded, so only keep the codebook lookup in range.
    anchor_token_ids = anchor_token_ids.clamp(0, predecessor_table.shape[0] - 1)
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits.float()[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        # Without its own tag the selector shares the draft head's compile cache.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(draft_config["selector_top_k"]),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
                quant_config=self.quant_config,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids) * self.input_embedding_scale


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = DFlash2SpeculatorConfig

    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        # Candidates index the selector codebooks, which have the draft's
        # vocabulary; the target's vocabulary can be larger.
        self.candidate_logits_processor = LogitsProcessor(
            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.model.candidate_selector.top_k
        sph = self._get_sparse_head() if _SPARSE_HEAD_PATH else None
        if sph is not None:
            ids, values = sph.top_k(hidden_states, k)
            proc = self.candidate_logits_processor
            if proc.scale != 1.0:
                values = values * proc.scale
            if proc.soft_cap is not None:
                values = torch.tanh(values / proc.soft_cap) * proc.soft_cap
        else:
            ids, values = self.candidate_logits_processor.get_top_k_tokens(
                self.lm_head, hidden_states, k
            )
        if _CALIBRATION_DIR and not torch.cuda.is_current_stream_capturing():
            _collect_dflash_calibration(hidden_states, ids)
        return ids, values

    def refresh_derived_weights(self) -> None:
        """Repack an active SPH4 head after the target reloads its weights."""
        sparse_head = getattr(self, "_sparse_head", None)
        if sparse_head is not None:
            vocab = self.candidate_logits_processor.vocab_size
            sparse_head.refresh_weights(self.lm_head.weight[:vocab])

    def _get_sparse_head(self):
        """Build calibrated candidates from the BF16 head during graph warmup."""
        sph = getattr(self, "_sparse_head", None)
        if sph is None:
            from vllm.logger import init_logger
            from vllm.model_executor.layers.dflash_sparse_head import SparseNvfp4Head

            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Build the DFlash2 sparse head before CUDA graph capture."
                )
            if self.candidate_logits_processor.scale <= 0:
                raise ValueError("SPH4 requires a positive logits scale.")
            if self.lm_head.tp_size != 1:
                raise ValueError(
                    "The DFlash2 sparse head requires an unsharded lm_head (TP=1)."
                )
            w = getattr(self.lm_head, "weight", None)
            if (
                not isinstance(w, torch.Tensor)
                or w.dtype != torch.bfloat16
                or w.dim() != 2
            ):
                raise RuntimeError(
                    "The DFlash2 sparse head requires a shared BF16 lm_head. "
                    "Disable draft_lm_head_quantization."
                )
            vocab = self.candidate_logits_processor.vocab_size
            sph = self._sparse_head = SparseNvfp4Head(
                w[:vocab],
                _SPARSE_HEAD_PATH,
                group=int(os.environ.get("VLLM_DFLASH_SPARSE_GROUP", "32")),
            )
            init_logger(__name__).info(
                "DFlash2 sparse head: rank %d, %d static rows, %d dynamic rows",
                sph.rank,
                sph.n_static,
                sph.n_dyn,
            )
        return sph
