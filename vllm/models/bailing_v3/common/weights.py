# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint loading shared by Bailing V3 and its MTP head."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.utils import (
    get_spec_layer_idx_from_weight_name,
    is_pp_missing_parameter,
)

from .quantization import (
    _maybe_pad_block_fp8_shared_expert_checkpoint_tensor,
    _maybe_remap_ling_mxfp4_weight_names,
)

if TYPE_CHECKING:
    from .model import BailingMoeV3ForCausalLM
    from .mtp import BailingMoeV3MTPModel


def make_expert_mapping(
    model: nn.Module, num_experts: int
) -> list[tuple[str, str, int, str]]:
    return fused_moe_make_expert_params_mapping(
        model,
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=num_experts,
    )


def merge_ling_mla_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Merge Ling's split `w_kc`/`w_vc` into `kv_b_proj.weight`."""
    pending: dict[str, tuple[str, torch.Tensor]] = {}
    completed: set[str] = set()
    fused = ".kv_b_proj.weight"
    for name, weight in weights:
        if not name.endswith((".w_kc", ".w_vc", fused)):
            yield name, weight
            continue

        # Transforms run before WeightsMapper renames attention to self_attn.
        if name.endswith(fused):
            prefix, part = name.removesuffix(fused), None
        else:
            prefix, _, part = name.rpartition(".")
        if prefix == "attention" or prefix.endswith(".attention"):
            prefix = prefix.removesuffix("attention") + "self_attn"
        target = prefix + fused
        if target in completed or (part is None and target in pending):
            raise ValueError(f"Duplicate Ling MLA projection: {name} -> {target}")

        if part is not None:
            if target not in pending:
                pending[target] = (part, weight)
                continue
            other_part, other = pending.pop(target)
            if part == other_part:
                raise ValueError(f"Duplicate Ling MLA projection: {name}")
            key, value = (weight, other) if part == "w_kc" else (other, weight)
            if key.ndim != 3 or value.ndim != 3:
                raise ValueError(f"Expected rank-3 Ling MLA projections: {target}")
            if key.shape[0] != value.shape[0] or key.shape[2] != value.shape[1]:
                raise ValueError(
                    f"Incompatible Ling MLA shapes for {target}: "
                    f"{key.shape} and {value.shape}"
                )
            if key.dtype != value.dtype:
                raise ValueError(
                    f"Incompatible Ling MLA dtypes for {target}: "
                    f"{key.dtype} and {value.dtype}"
                )
            weight = torch.cat((key, value.transpose(1, 2)), dim=1).flatten(0, 1)
        completed.add(target)
        yield target, weight
    if pending:
        raise ValueError(
            "Incomplete Ling MLA split projections: " + ", ".join(sorted(pending))
        )


def load_bailing_param(
    param: nn.Parameter,
    name: str,
    weight: torch.Tensor,
    shard: int | tuple[int, str] | None,
) -> None:
    loader: Callable[..., None] = getattr(param, "weight_loader", default_weight_loader)
    if shard is None:
        loader(param, weight)
    elif isinstance(shard, int):
        loader(param, weight, shard)
    else:
        loader(param, weight, name, expert_id=shard[0], shard_id=shard[1])


def load_bailing_weights(
    model: BailingMoeV3ForCausalLM | BailingMoeV3MTPModel,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    is_mtp: bool,
) -> set[str]:
    config = model.config
    weights = model.hf_to_vllm_mapper.apply(weights)
    weights = _maybe_remap_ling_mxfp4_weight_names(weights, model.quant_config)
    params = dict(model.named_parameters(remove_duplicate=False))
    loaded: set[str] = set()
    # MLA uses a fused projection even when it is absent from the text
    # model's quantization mapping.
    packed = model.packed_modules_mapping.copy()
    packed.setdefault("fused_qkv_a_proj", ["q_a_proj", "kv_a_proj_with_mqa"])
    stacked = [
        (f".{target}", f".{source}", i)
        for target, sources in packed.items()
        for i, source in enumerate(sources)
    ]
    experts = model.get_expert_mapping()

    def load_param(
        name: str,
        weight: torch.Tensor,
        shard: int | tuple[int, str] | None = None,
    ) -> bool:
        # MTP resolves KV scales after mapping the checkpoint projection.
        if is_mtp:
            mapped = maybe_remap_kv_scale_name(name, params)
            if mapped is None:
                return False
            name = mapped
        if name not in params or (not is_mtp and is_pp_missing_parameter(name, model)):
            return False
        load_bailing_param(params[name], name, weight, shard)
        loaded.add(name)
        return True

    for name, weight in weights:
        if is_mtp:
            if "rotary_emb.inv_freq" in name:
                continue
            if name == "model.word_embeddings.weight":
                load_param("model.embed_tokens.weight", weight)
                continue
            if name == "lm_head.weight":
                for i in range(config.num_nextn_predict_layers):
                    idx = config.num_hidden_layers + i
                    load_param(f"model.layers.{idx}.shared_head.head.weight", weight)
                continue
            if (
                not name.startswith("model.layers.")
                or get_spec_layer_idx_from_weight_name(config, name) is None
            ):
                continue
            name = name.replace(
                "mlp.gate.e_score_correction_bias", "mlp.gate.expert_bias"
            )
        else:
            if (
                name.startswith("model.layers.")
                and int(name.split(".", 3)[2]) >= config.num_hidden_layers
            ):
                continue
            mapped = maybe_remap_kv_scale_name(name, params)
            if mapped is None:
                continue
            name = mapped

        weight = _maybe_pad_block_fp8_shared_expert_checkpoint_tensor(
            model.quant_config, config, name, weight
        )
        if ".mlp.experts." in name:
            for target, source, expert_id, shard_id in experts:
                if source in name and load_param(
                    name.replace(source, target), weight, (expert_id, shard_id)
                ):
                    break
            continue

        for target, source, index in stacked:
            if source in name and load_param(
                name.replace(source, target), weight, index
            ):
                break
        else:
            load_param(name, weight)
    return loaded
