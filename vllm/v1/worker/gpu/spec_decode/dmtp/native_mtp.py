# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The target's native MTP layer, run as DMTP's T1 proposer.

A native row consumes the target hidden at position i and
the token at position i + 1; its post-norm output scores token i + 2. The row
for the last committed position produces T1 for the next round and is the
hidden state the DMTP draft's T1 residual conditions on.

Qwen4 consumes the target's pre-mixer HC streams. Its native MTP produces
a mixed stream for the shared LM head and T1 conditioner.

The layer reuses vLLM's native MTP predictor, so its attention is a regular
draft attention layer whose KV cache the KV cache manager allocates and frees
with the rest of the request. Native row j sits at the same position as
target row j, so a round reuses the target batch's query layout, block tables
and slot mappings. Rejected rows write KV just as the target's rejected rows
do, and the next round rewrites those positions before reading them.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from vllm.compilation.backends import set_model_tag
from vllm.config import (
    VllmConfig,
    get_layers_from_vllm_config,
    set_current_vllm_config,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import set_default_torch_dtype

NATIVE_MTP_PREFIX = "dmtp_native_mtp"
_CHECKPOINT_PREFIXES = (
    "mtp.",
    "model.mtp.",
    "model.language_model.mtp.",
    "language_model.mtp.",
    "model.language_model.model.mtp.",
)


def _mtp_weight_name(name: str) -> str | None:
    for prefix in _CHECKPOINT_PREFIXES:
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return None


def _attn_layer_names(vllm_config: VllmConfig) -> set[str]:
    return set(
        get_layers_from_vllm_config(
            vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
    )


def _native_weights(vllm_config: VllmConfig) -> Iterator[tuple[str, torch.Tensor]]:
    """The target checkpoint's `mtp.*` tensors, with the prefix stripped."""
    model_config = vllm_config.model_config
    root = Path(model_config.model)
    if not root.is_dir():
        # Already downloaded with the target; this resolves the cached snapshot.
        root = Path(
            download_weights_from_hf(
                model_config.model,
                vllm_config.load_config.download_dir,
                ["*.safetensors", "model.safetensors.index.json"],
                model_config.revision,
            )
        )
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError(f"DMTP reads the native MTP weights via {index}.")
    weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
    shards = sorted(
        {
            shard
            for name, shard in weight_map.items()
            if _mtp_weight_name(name) is not None
        }
    )
    if not shards:
        raise ValueError("The target checkpoint has no native MTP (`mtp.*`) weights.")
    for shard in shards:
        with safe_open(str(root / shard), framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118
                if (native_name := _mtp_weight_name(name)) is not None:
                    yield native_name, f.get_tensor(name)


@triton.jit
def _prepare_native_rows_kernel(
    target_ids,
    target_positions,
    query_start_loc,
    idx_mapping,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    output_ids,
    output_positions,
    last_indices,
    POSITION_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(query_start_loc + req)
    end = tl.load(query_start_loc + req + 1)
    last = end - tl.load(num_rejected + req) - 1
    slot = tl.load(idx_mapping + req)
    sampled = tl.load(num_sampled + req) > 0
    anchor = tl.load(last_sampled + slot, mask=sampled, other=0)
    anchor += tl.load(next_prefill_tokens + slot, mask=~sampled, other=0)
    for offset in range(0, end - start, BLOCK):
        rows = start + offset + tl.arange(0, BLOCK)
        mask = rows < end
        # The rejected tail must not borrow the next request's first token.
        successors = tl.load(target_ids + tl.minimum(rows + 1, end - 1), mask=mask)
        ids = tl.where(rows == last, anchor, successors)
        pos = tl.load(target_positions + rows, mask=mask) + POSITION_OFFSET
        tl.store(output_ids + rows, ids, mask=mask)
        tl.store(output_positions + rows, pos, mask=mask)
    tl.store(last_indices + req, last)


class NativeMTP:
    """The native MTP predictor plus the per-round row buffers it reads."""

    def __init__(
        self,
        model: nn.Module,
        attn_layer_names: set[str],
        max_num_reqs: int,
        max_num_tokens: int,
    ):
        self.model = model
        # The predictor's attention layers, which own KV cache manager blocks.
        self.attn_layer_names = attn_layer_names
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        hc_count = getattr(model, "hc_count", 1)
        hidden = model.config.hidden_size * hc_count
        self.position_offset = 0 if hc_count > 1 else 1
        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.hidden = torch.zeros(max_num_tokens, hidden, dtype=dtype, device=device)
        self.last_indices = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.token_indices = torch.arange(max_num_tokens, device=device)

    @classmethod
    def from_target(
        cls,
        vllm_config: VllmConfig,
        target_embed: nn.Module,
        device: torch.device,
        max_num_reqs: int,
        max_num_tokens: int,
    ) -> "NativeMTP":
        """Build the predictor from the target checkpoint's `mtp.*` weights.

        Must run before the speculator collects its draft attention layers, so
        the predictor's attention is registered as a draft KV cache layer.
        """
        model_config = vllm_config.model_config
        target_config = model_config.hf_text_config
        qwen4 = str(target_config.model_type).startswith("qwen4_exp")
        before = _attn_layer_names(vllm_config)
        model: nn.Module
        loader_model: nn.Module
        with (
            set_current_vllm_config(vllm_config),
            set_model_tag(NATIVE_MTP_PREFIX),
            set_default_torch_dtype(model_config.dtype),
            torch.device(device),
        ):
            if qwen4:
                from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP

                loader_model = Qwen4ExpMTP(
                    vllm_config=vllm_config, prefix=NATIVE_MTP_PREFIX
                )
                model = loader_model.model
            else:
                model = Qwen3_5MultiTokenPredictor(
                    vllm_config=vllm_config, prefix=NATIVE_MTP_PREFIX
                )
                loader_model = model
        if vllm_config.load_config.load_format == "dummy":
            for name, param in model.named_parameters():
                if not name.startswith("embed_tokens."):
                    param.data.normal_(0, 0.02)
        else:
            weights = _native_weights(vllm_config)
            if qwen4:
                loaded = loader_model.load_weights(
                    (f"mtp.{name}", weight) for name, weight in weights
                )
                loaded = {name.removeprefix("model.") for name in loaded}
            else:
                loaded = model.load_weights(weights)
            expected = {
                name
                for name, _ in model.named_parameters()
                if not name.startswith("embed_tokens.")
            }
            if missing := expected - loaded:
                raise ValueError(f"Native MTP weights missing: {sorted(missing)}")
        process_weights_after_loading(loader_model, model_config, device)
        # The checkpoint has no MTP embedding: the predictor reads the target's.
        model.embed_tokens = target_embed
        attn_layer_names = _attn_layer_names(vllm_config) - before
        if not attn_layer_names:
            raise RuntimeError("The native MTP predictor registered no attention.")
        return cls(model.eval(), attn_layer_names, max_num_reqs, max_num_tokens)

    def prepare(
        self,
        target_input_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden: torch.Tensor,
        query_start_loc: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_tokens: int,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
    ) -> None:
        """Device-only bookkeeping for one round (no host sync).

        Target row j of a request (at position i) pairs with the token at
        i + 1: the next target input row, or for the last accepted row the
        verifier's bonus / correction token (the next prompt token during a
        chunked prefill).
        """
        n, t = num_reqs, num_tokens
        if target_input_ids.is_cuda:
            _prepare_native_rows_kernel[(n,)](
                target_input_ids,
                target_positions,
                query_start_loc,
                idx_mapping,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                self.input_ids,
                self.positions,
                self.last_indices,
                POSITION_OFFSET=self.position_offset,
                BLOCK=128,
            )
            self.hidden[:t].copy_(target_hidden[:t])
            return

        offsets = query_start_loc[: n + 1].long()
        ends = offsets[1:] - num_rejected[:n].long()
        slots = idx_mapping[:n].long()
        anchors = torch.where(
            num_sampled[:n] > 0,
            last_sampled.view(-1)[slots],
            next_prefill_tokens.view(-1)[slots],
        )
        indices = self.token_indices[:t]
        rows = torch.searchsorted(offsets[1:].contiguous(), indices, right=True)
        successors = target_input_ids[torch.minimum(indices + 1, offsets[1:][rows] - 1)]
        self.input_ids[:t] = torch.where(
            indices == ends[rows] - 1, anchors[rows], successors
        )
        self.hidden[:t] = target_hidden[:t]
        # Qwen4 native MTP uses the target-aligned position, as in its regular
        # MTP proposer. Dense DMTP uses the successor's RoPE position.
        self.positions[:t] = target_positions[:t] + self.position_offset
        self.last_indices[:n] = ends - 1

    def forward(self, num_reqs: int, num_tokens: int) -> torch.Tensor:
        """Run the prepared rows under the caller's forward context; returns
        the hidden of each request's last accepted row, [num_reqs, hidden]."""
        out = self.model(
            self.input_ids[:num_tokens],
            self.positions[:num_tokens],
            self.hidden[:num_tokens],
        )
        # Qwen4 MTP returns both the LM-head input and the HC streams for a
        # subsequent native-MTP step. DMTP's residual conditions on the former.
        if isinstance(out, tuple):
            out = out[0]
        return out[self.last_indices[:num_reqs]]
