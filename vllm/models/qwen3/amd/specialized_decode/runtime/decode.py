# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 ROCm dense specialized decode runtime."""

from __future__ import annotations

import contextlib

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform

from . import backend
from .cache import KVCacheBinding, cache_backend, gather_kv_bindings
from .guards import decide_step, layer_attn_metadata
from .weights import _head_dim, build_layer_bindings, final_norm, rope_cache


class SpecializedDecode:
    def __init__(self, owner, config):
        self.owner = owner
        self.config = config
        if not backend.available():
            raise ValueError(
                "Qwen3 RDNA dense specialized decode ops are missing for "
                f"{backend.arch()}"
            )
        self._check_lib_shape()
        self._handle = None
        self._keep: list[torch.Tensor] = []
        self._kv_binding = None
        self._kv_signature = None
        self._out = None
        self._steps = 0
        self._eager_step_eligible = False
        self._create()

    def _check_lib_shape(self) -> None:
        shape = backend.shape()
        model_config = self.owner.config
        expected_qk_norm = bool(shape.pop("qk_norm"))
        if expected_qk_norm != self.config.qk_norm:
            raise ValueError("Qwen3 RDNA dense specialized decode qk_norm mismatch")
        checks = {
            "hidden_size": model_config.hidden_size,
            "intermediate_size": model_config.intermediate_size,
            "num_attention_heads": model_config.num_attention_heads,
            "num_key_value_heads": model_config.num_key_value_heads,
            "head_dim": _head_dim(model_config),
        }
        for key, expected in shape.items():
            got = checks[key]
            if got != expected:
                raise ValueError(
                    "Qwen3 RDNA dense specialized decode expects "
                    f"{key}={expected}, got {got}"
                )
        if abs(model_config.rms_norm_eps - self.config.rms_norm_eps) > 1e-12:
            raise ValueError(
                "Qwen3 RDNA dense specialized decode expects "
                f"rms_norm_eps={self.config.rms_norm_eps}, got "
                f"{model_config.rms_norm_eps}"
            )
        if self.owner.vllm_config.model_config.max_model_len > backend.max_ctx():
            raise ValueError(
                "Qwen3 RDNA dense specialized decode max_model_len exceeds "
                "kernel library support"
            )

    def _create(self) -> None:
        model = self.owner.model
        model_config = self.owner.config
        backends = {cache_backend(layer.self_attn.attn) for layer in model.layers}
        if (
            len(model.layers) != self.config.num_hidden_layers
            or len(backends) != 1
            or None in backends
        ):
            raise ValueError(
                "Qwen3 MonoKernel requires 28 layers with one compatible ROCm backend"
            )
        layers = build_layer_bindings(self.owner, self.config.qk_norm, self._keep)
        norm = final_norm(self.owner, self._keep)
        rope = rope_cache(self.owner, self._keep)
        embed = model.embed_tokens.weight
        if embed.dtype != torch.bfloat16:
            raise ValueError("Qwen3 RDNA dense specialized decode requires BF16 embed")
        if not embed.is_contiguous():
            embed = embed.contiguous()
            self._keep.append(embed)
        if self.owner.vllm_config.model_config.max_model_len > rope.shape[0]:
            raise ValueError("Qwen3 MonoKernel max_model_len exceeds the RoPE cache")
        self._handle = backend.create(
            layers=layers,
            embed=embed,
            out_norm=norm,
            rope_cache=rope,
            max_pos=min(rope.shape[0], backend.max_ctx()),
            int8_weights=self.config.int8_weights,
        )
        self._out = torch.empty(
            (1, model_config.hidden_size),
            dtype=torch.bfloat16,
            device=embed.device,
        )

    @staticmethod
    def _binding_signature(binding: KVCacheBinding) -> tuple:
        return (
            binding.key_ptrs,
            binding.value_ptrs,
            binding.block_size,
            binding.num_blocks,
            binding.rdna_kv,
        )

    def _bind(self, bindings: KVCacheBinding) -> bool:
        assert self._handle is not None
        rc = backend.bind(
            self._handle,
            bindings.key_ptrs,
            bindings.value_ptrs,
            bindings.block_size,
            bindings.num_blocks,
            bindings.rdna_kv,
        )
        if rc:
            self.close()
            return False
        self._kv_binding = bindings
        self._kv_signature = self._binding_signature(bindings)
        return True

    def release_cache_binding(self) -> None:
        self._kv_binding = None
        self._kv_signature = None

    def bind_caches(self) -> None:
        if self._handle is None or self._out is None:
            raise RuntimeError("Qwen3 MonoKernel cannot bind KV to a closed handle")
        kv0 = self.owner.model.layers[0].self_attn.attn.kv_cache
        if not isinstance(kv0, torch.Tensor) or kv0.numel() == 0:
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                "kv_cache_unallocated"
            )
        bindings = gather_kv_bindings(
            self.owner.model,
            self.owner.config.num_key_value_heads,
            _head_dim(self.owner.config),
            expected_device=self._out.device,
        )
        if bindings is None:
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                "kv_cache_layout"
            )
        signature = self._binding_signature(bindings)
        if self._kv_signature is not None:
            if signature != self._kv_signature:
                raise RuntimeError(
                    "Qwen3 RDNA dense specialized decode does not support "
                    "KV cache rebinding"
                )
            return
        if current_platform.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                "graph_capture_before_bind"
            )
        if not self._bind(bindings):
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: bind_failed"
            )

    def prepare_eager_step(self, eligible: bool) -> None:
        self._eager_step_eligible = eligible

    def maybe_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if not self.config.full_decode_graph:
            eligible = self._eager_step_eligible
            self._eager_step_eligible = False
            if not eligible:
                return None
        context = get_forward_context()
        metadata = context.attn_metadata
        layer_name = self.owner.model.layers[0].self_attn.attn.layer_name
        layer_metadata = layer_attn_metadata(metadata, layer_name)
        slot_mapping = layer_attn_metadata(context.slot_mapping, layer_name)
        if self.config.full_decode_graph:
            if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
                return None
            assert self._kv_signature is not None and self._handle is not None
            assert self._out is not None and layer_metadata is not None
            assert context.is_padding is not None and slot_mapping is not None
            if backend.launch(
                self._handle,
                input_ids,
                positions,
                layer_metadata.block_table,
                slot_mapping,
                layer_metadata.seq_lens,
                self._out,
                is_padding=context.is_padding,
            ):
                raise RuntimeError("Qwen3 RDNA dense graph capture launch failed")
            return self._out
        decision = decide_step(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            metadata=layer_metadata,
            slot_mapping=slot_mapping,
        )
        if not decision.use_specialized:
            return None
        assert input_ids is not None and positions is not None
        if self._handle is None or self._kv_signature is None:
            raise RuntimeError("Qwen3 MonoKernel eager decode before KV binding")
        assert self._out is not None
        assert decision.block_table is not None
        assert decision.slot_mapping is not None
        assert decision.seq_lens is not None
        if backend.launch(
            self._handle,
            input_ids,
            positions,
            decision.block_table,
            decision.slot_mapping,
            decision.seq_lens,
            self._out,
        ):
            raise RuntimeError("Qwen3 RDNA dense specialized decode launch failed")
        self._steps += 1
        return self._out

    def check_status(self) -> None:
        if self._handle is not None and (status := backend.status(self._handle)):
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode reported native failure "
                f"(status={status})"
            )

    def close(self) -> None:
        if self._handle is not None:
            backend.free(self._handle)
            self._handle = None
        self.release_cache_binding()

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()
