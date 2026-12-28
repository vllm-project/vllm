# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vendor-neutral HYV4 Flash Engram setup and checkpoint loading."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import Any

import regex as re
import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    is_pp_missing_parameter,
)
from vllm.models.hy_v4.weight_utils import HYV4_WEIGHTS_MAPPER

from .engram import FlashEngram, FlashNgramHashState, loads_dummy_weights

_EXPERT_WEIGHT = re.compile(
    r"(.*)\.experts\.(?:(\d+)\.)?(gate_proj|up_proj|down_proj|gate_up_proj)"
    r"(\.weight(?:_packed|_scale(?:_inv|_2)?|_shape)?"
    r"|\.input_scale|_packed|_scale(?:_inv)?)?"
)


class HYV4FlashModelMixin(nn.Module):
    """Engram layers and audited checkpoint loading for `HYV4FlashModel`.

    Listed before the vendor `HYV4Model` base, which provides `config`,
    `layers` and `get_expert_mapping`.
    """

    config: Any
    layers: Any
    get_expert_mapping: Callable[[], list[tuple[str, str, int, str]]]

    def init_engram(self, vllm_config: VllmConfig, prefix: str) -> None:
        self.loaded_parts: dict[str, set[Any]] = {}
        self.engram_hash: FlashNgramHashState | None = None
        self.engram_prefetch_stream: torch.cuda.Stream | None = None
        self.local_engram_layer_ids = [
            layer_id
            for layer_id in self.config.engram_layer_ids or ()
            if self.start_layer <= layer_id - 1 < self.end_layer
        ]
        if self.local_engram_layer_ids:
            engram_config = vllm_config.engram_config
            if engram_config is None:
                raise ValueError("HYV4 Flash Engram requires an EngramConfig")
            self.engram_hash = FlashNgramHashState(
                self.config, dummy=loads_dummy_weights(vllm_config)
            )
            # A shared stream serializes host-table reads across Engram layers.
            self.engram_prefetch_stream = (
                torch.cuda.Stream(device=vllm_config.device_config.device)
                if engram_config.cpu_offload
                else None
            )
            for layer_id in self.local_engram_layer_ids:
                self.layers[layer_id - 1].engram_layer = FlashEngram(
                    vllm_config,
                    self.engram_hash.layout,
                    layer_id,
                    f"{prefix}.layers.{layer_id - 1}.engram_layer",
                    prefetch_stream=self.engram_prefetch_stream,
                )
        self.token_lookback_depth = (
            self.config.engram_max_ngram_size - 1
            if self.config.engram_layer_ids is not None
            else 0
        )

    @eager_break_during_capture
    def prepare_engram_lookups(self, hashes: torch.Tensor, dtype: torch.dtype) -> None:
        stream = self.engram_prefetch_stream
        assert stream is not None
        stream.wait_stream(torch.cuda.current_stream(hashes.device))
        for hash_index, layer_id in enumerate(self.config.engram_layer_ids):
            if layer_id not in self.local_engram_layer_ids:
                continue
            self.layers[layer_id - 1].engram_layer.prepare_lookup(
                hashes[hash_index], dtype
            )

    def _record_part(self, name: str, part: Any) -> None:
        parts = self.loaded_parts.setdefault(name, set())
        if part in parts or (None in parts) or (part is None and parts):
            raise ValueError(f"Duplicate Flash checkpoint weight or shard: {name}")
        parts.add(part)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        expert_mapping: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
        for param_name, weight_name, expert_id, shard in self.get_expert_mapping():
            expert_mapping[weight_name].append((param_name, expert_id, shard))
        loaded: set[str] = set()
        for name, value in HYV4_WEIGHTS_MAPPER.apply(weights):
            if is_pp_missing_parameter(name, self):
                continue
            engram = re.fullmatch(r"layers\.(\d+)\.engram_layer\.(.+)", name)
            if engram is not None:
                assert self.engram_hash is not None
                layer, leaf = engram.groups()
                if int(layer) + 1 not in (self.config.engram_layer_ids or ()):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                if leaf == "lookup_table":
                    self._record_part(name, None)
                    self.engram_hash.load_lookup(value)
                    continue
                filled = self.layers[int(layer)].engram_layer.load_weight(leaf, value)
                if filled is not None:
                    local_name, part = filled
                    target = f"layers.{layer}.engram_layer.{local_name}"
                    self._record_part(target, part)
                    loaded.add(target)
                continue
            expert = _EXPERT_WEIGHT.fullmatch(name)
            if expert:
                prefix, expert_id, projection, suffix = expert.groups()
                projections = (
                    ("gate_proj", "up_proj")
                    if projection == "gate_up_proj"
                    else (projection,)
                )
                suffix = (suffix or "").removeprefix(".weight")
                is_shape = suffix == "_shape"
                if is_shape and (
                    expert_id is None
                    or len(projections) != 1
                    or value.shape != (2,)
                    or value.dtype not in (torch.int32, torch.int64)
                ):
                    raise ValueError(
                        f"Flash expert weight_shape requires a per-expert, "
                        f"unfused projection with two integers: {name}"
                    )
                if expert_id is None:
                    if value.ndim != 3 or value.shape[0] != self.config.num_experts:
                        raise ValueError(
                            f"Invalid packed expert shape for {name}: {value.shape}"
                        )
                    expert_ids = list(range(self.config.num_experts))
                else:
                    expert_ids = [int(expert_id)]
                for index in expert_ids:
                    if not 0 <= index < self.config.num_experts:
                        raise ValueError(f"Expert index out of range: {name}")
                    tensor = value[index] if expert_id is None else value
                    # A per-tensor NVFP4 scale is a scalar and a compressed-tensors
                    # weight_shape is an [N, K] vector. Neither is split.
                    pieces = (
                        (tensor,)
                        if is_shape or len(projections) == 1
                        else tensor.chunk(len(projections), dim=-2)
                    )
                    for projection, piece in zip(projections, pieces):
                        mapping = expert_mapping.get(f"experts.{index}.{projection}.")
                        if not mapping:
                            raise ValueError(f"Unknown Flash expert weight: {name}")
                        # ModelOpt NVFP4: weight_scale_2 and input_scale per expert
                        leaf = (
                            "input_scale"
                            if suffix == ".input_scale"
                            else f"weight{suffix}"
                        )
                        for param_name, mapped_expert, shard in mapping:
                            target = f"{prefix}.{param_name}{leaf}"
                            if target not in parameters:
                                raise ValueError(
                                    f"Missing Flash expert parameter {target} "
                                    f"for checkpoint weight {name}"
                                )
                            parameter = parameters[target]
                            success = parameter.weight_loader(
                                parameter,
                                piece,
                                target,
                                shard_id=shard,
                                expert_id=mapped_expert,
                                return_success=True,
                            )
                            if success:
                                self._record_part(target, (mapped_expert, shard))
                                loaded.add(target)
                continue
            if name not in parameters:
                raise ValueError(f"Unknown Flash checkpoint weight: {name}")
            parameter = parameters[name]
            weight_shard = getattr(value, "shard_id", None)
            self._record_part(name, weight_shard)
            loader: Any = getattr(parameter, "weight_loader", default_weight_loader)
            if weight_shard is None:
                loader(parameter, value)
            else:
                loader(parameter, value, weight_shard)
            loaded.add(name)
        return loaded

    def verify_loaded_parts(self) -> None:
        for layer_id in self.local_engram_layer_ids:
            prefix = f"layers.{layer_id - 1}.engram_layer."
            required = {
                prefix + "lookup_table",
                prefix + "multi_head_embedding.embedding.weight",
            }
            embedding = self.layers[layer_id - 1].engram_layer.multi_head_embedding
            if embedding.fp8:
                required.add(prefix + "multi_head_embedding.embedding.weight_scale_inv")
            missing = required - self.loaded_parts.keys()
            if missing:
                raise ValueError(
                    f"Missing Engram checkpoint weights: {sorted(missing)}"
                )
        for name, parts in self.loaded_parts.items():
            if None in parts:
                continue
            module_name, _, leaf = name.rpartition(".")
            module = self.get_submodule(module_name)
            expected: set[Any]
            if leaf.startswith(("w13_", "w2_")):
                expert_map = module.expert_map_manager.expert_map
                local_ids = (
                    range(self.config.num_experts)
                    if expert_map is None
                    else (expert_map >= 0).nonzero().flatten().tolist()
                )
                shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
                expected = {(i, s) for i in local_ids for s in shards}
            elif hasattr(module, "output_sizes"):
                expected = set(range(len(module.output_sizes)))
            else:
                # Engram stacks one checkpoint tensor per parameter row.
                expected = set(range(getattr(module, leaf).shape[0]))
            # NVFP4 per-tensor scales (input_scale, weight_scale_2) also load for
            # experts another expert-parallel rank owns.
            per_tensor = leaf.endswith(("_input_scale", "_weight_scale_2"))
            if (
                leaf.startswith(("w13_", "w2_"))
                and leaf.endswith("_input_scale")
                and getattr(module.quant_method, "use_global_sf", False)
            ):
                # Global input scales: every expert's row feeds one amax reduction.
                expected = {
                    (i, s)
                    for i in range(module.expert_map_manager.global_num_experts)
                    for s in shards
                }
            if not (expected <= parts if per_tensor else parts == expected):
                raise ValueError(f"Incomplete Flash checkpoint shards: {name}")


class HYV4FlashForCausalLMMixin(nn.Module):
    """Audited weight loading and V2 model state for `HYV4FlashForCausalLM`.

    Listed before the vendor `HYV4ForCausalLM` base.
    """

    config: Any
    model: HYV4FlashModelMixin
    hf_to_vllm_mapper: WeightsMapper

    def init_weight_loading(self, vllm_config: VllmConfig) -> None:
        self.token_lookback_depth = self.model.token_lookback_depth
        self._weight_loading_depth = 0
        self._seen_weights: set[str] = set()
        self._loaded_weights: set[str] = set()
        self._load_config = vllm_config.load_config

    @staticmethod
    def get_model_state_cls():
        from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

        return DeepseekV41ModelState

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )

    @contextmanager
    def weight_loading_session(self):
        """Audit the complete stream, including interleaved VL tower weights."""
        outermost = self._weight_loading_depth == 0
        if outermost:
            self.model.loaded_parts.clear()
            self._seen_weights.clear()
            self._loaded_weights.clear()
        self._weight_loading_depth += 1
        try:
            yield
            if outermost:
                required = {
                    name
                    for name, _ in self.named_parameters()
                    if name.endswith((".weight", ".w13_weight", ".w2_weight"))
                }
                missing = required - self._loaded_weights
                if missing:
                    raise ValueError(
                        f"Missing Flash checkpoint weights: {sorted(missing)}"
                    )
                loaded = self._loaded_weights.copy()
                # Fused packed compressed-tensors checkpoints (e.g. W4A8
                # gate_up_proj_packed / down_proj_packed) do not store unused
                # per-expert weight_shape metadata tensors.
                for name, _ in self.named_parameters():
                    if (
                        name.endswith((".w13_weight_shape", ".w2_weight_shape"))
                        and name.replace("_weight_shape", "_weight_packed") in loaded
                    ):
                        loaded.add(name)
                DefaultModelLoader(self._load_config).track_weights_loading(
                    self, loaded, quantized=True
                )
                self.model.verify_loaded_parts()
        finally:
            self._weight_loading_depth -= 1
            if outermost:
                self._seen_weights.clear()
                self._loaded_weights.clear()

    def _target_weights(self, weights):
        for name, value in weights:
            if name in self._seen_weights:
                raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
            self._seen_weights.add(name)
            engram = re.fullmatch(
                r"model\.layers\.(\d+)\.(engram|engram_layer)\.(.+)", name
            )
            if engram is not None:
                layer_number, prefix, leaf = engram.groups()
                layer_id = int(layer_number) + (prefix == "engram_layer")
                if layer_id not in (self.config.engram_layer_ids or ()):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                name = f"model.layers.{layer_id - 1}.engram_layer.{leaf}"
            skip = False
            if name.startswith("model.layers."):
                layer = name.removeprefix("model.layers.").split(".", 1)[0]
                first = self.config.num_hidden_layers
                if layer.isdigit() and first <= int(layer) < (
                    first + self.config.num_nextn_predict_layers
                ):
                    continue
            for prefix, count in (
                ("model.mtp_layers.", self.config.num_nextn_predict_layers),
                (
                    "model.dfly_layers.",
                    getattr(self.config, "dfly_num_hidden_layers", 0),
                ),
            ):
                if name.startswith(prefix):
                    local = name[len(prefix) :]
                    layer = local.removeprefix("layers.").split(".", 1)[0]
                    declared = count > 0 and layer.isdigit() and 0 <= int(layer) < count
                    if prefix == "model.dfly_layers." and count > 0:
                        declared |= local.startswith(
                            (
                                "mtp_fusion.",
                                "hidden_correction.",
                                "logit_correction.",
                                "lm_head.",
                                "final_norm.",
                                "norm.",
                                "embed_tokens.",
                                "confidence_head.",
                            )
                        )
                    if not declared:
                        raise ValueError(f"Undeclared auxiliary Flash weight: {name}")
                    skip = True
                    break
            if not skip:
                yield name, value

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.weight_loading_session():
            loaded = AutoWeightsLoader(self).load_weights(
                self._target_weights(weights), mapper=self.hf_to_vllm_mapper
            )
            self._loaded_weights.update(loaded)
            return loaded
