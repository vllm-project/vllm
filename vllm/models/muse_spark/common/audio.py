# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Waveform AutoEncoder for MuseSpark raw audio input.

Each patch of 1920 samples (80 ms @ 24 kHz) yields one latent token.
"""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.utils import maybe_prefix

from .varlen_causal_conv import varlen_depthwise_causal_conv


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Group consecutive timesteps: [B, T, D] -> [B, T // p, p * D]."""
    b, t, d = x.shape
    assert t % patch_size == 0, f"t={t} is not divisible by patch_size={patch_size}"
    return x.reshape(b, t // patch_size, patch_size * d)


class Patchifier(nn.Module):
    """Patchify -> Linear -> RMSNorm."""

    def __init__(
        self,
        patch_size: int,
        d_input: int,
        d_output: int,
        prefix: str = "",
        disable_tp: bool = True,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.linear = ColumnParallelLinear(
            input_size=d_input * patch_size,
            output_size=d_output,
            bias=True,
            gather_output=True,
            prefix=maybe_prefix(prefix, "linear"),
            disable_tp=disable_tp,
        )
        self.norm = RMSNorm(d_output, eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = patchify(x, self.patch_size)
        x, _ = self.linear(x)
        return self.norm(x)

    def forward_varlen(self, x: torch.Tensor) -> torch.Tensor:
        """Patchify packed sequences: [total_tokens, d_input] -> patches."""
        p = self.patch_size
        x = x.reshape(x.shape[0] // p, p * x.shape[1])
        x, _ = self.linear(x)
        return self.norm(x)


class DepthwiseCausalConv(nn.Module):
    """Depthwise causal 1-D convolution with optional streaming cache."""

    def __init__(self, d_model: int, kernel_size: int) -> None:
        super().__init__()
        self._kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            bias=True,
            groups=d_model,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """[B, T, D] -> [B, T, D]; `cache` is [B, D, kernel_size - 1] or None."""
        x = x.permute(0, 2, 1)  # [B, D, T]

        if cache is None:
            x = F.pad(x, (self._kernel_size - 1, 0))
            x = self.conv(x)
            new_cache = None
        else:
            x = torch.cat((cache, x), dim=-1)
            if torch.cuda.is_current_stream_capturing():
                # CUDA-graph safe: in-place update.
                cache.copy_(x[:, :, -self._kernel_size + 1 :])
                new_cache = cache
            else:
                new_cache = x[:, :, -self._kernel_size + 1 :]
            x = self.conv(x)

        # The downstream fused RMSNorm kernel requires a contiguous buffer.
        x = x.permute(0, 2, 1).contiguous()  # [B, T, D]
        return x, new_cache

    def forward_varlen(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """[total_tokens, D] -> [total_tokens, D] for packed sequences."""
        return varlen_depthwise_causal_conv(
            x,
            self.conv.weight.squeeze(1),
            self.conv.bias,
            cu_seqlens,
            max_seqlen,
        )


class Block(nn.Module):
    """DepthwiseCausalConv -> RMSNorm -> FFN (GELU) with a residual."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        kernel_size: int,
        prefix: str = "",
        disable_tp: bool = True,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self._d_model = d_model
        self._kernel_size = kernel_size
        self.conv = DepthwiseCausalConv(d_model, kernel_size)
        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.linear1 = ColumnParallelLinear(
            input_size=d_model,
            output_size=d_hidden,
            bias=True,
            prefix=maybe_prefix(prefix, "linear1"),
            disable_tp=disable_tp,
        )
        self.linear2 = RowParallelLinear(
            input_size=d_hidden,
            output_size=d_model,
            bias=True,
            prefix=maybe_prefix(prefix, "linear2"),
            disable_tp=disable_tp,
        )
        self.activation = nn.GELU()

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def kernel_size(self) -> int:
        return self._kernel_size

    def forward(
        self,
        inputs: torch.Tensor,
        cache: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = inputs
        if cu_seqlens is None:
            x, cache = self.conv(x, cache)
        else:
            x = self.conv.forward_varlen(x, cu_seqlens, max_seqlen)
            cache = None
        x = self.norm(x)
        x, _ = self.linear1(x)
        x = self.activation(x)
        x, _ = self.linear2(x)
        return x + inputs, cache


class AutoEncoder(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        patch_size: int = 1920,
        kernel_size: int = 7,
        data_channels: int = 1,
        patchify_sizes: tuple[int, ...] = (16, 6, 5, 4),
        d_models: tuple[int, ...] = (256, 512, 1024, 2048),
        n_layers: tuple[int, ...] = (2, 2, 2, 2),
        prefix: str = "",
        disable_tp: bool = True,
        norm_eps: float = 1e-6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.kernel_size = kernel_size
        self.data_channels = data_channels

        d_model_list = [data_channels] + list(d_models)
        self.stages = nn.Sequential(
            *[
                self._make_stage(
                    d_input=d_model_list[stage_id],
                    d_model=d_model_list[stage_id + 1],
                    patch_size=patchify_sizes[stage_id],
                    n_layers_count=n_layers[stage_id],
                    s_kernel=kernel_size,
                    prefix=maybe_prefix(prefix, f"stages.{stage_id}"),
                    disable_tp=disable_tp,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                )
                for stage_id in range(len(n_layers))
            ]
        )

        self.norm = RMSNorm(d_model_list[-1], eps=norm_eps)
        self.o_proj = ColumnParallelLinear(
            input_size=d_model_list[-1],
            output_size=latent_channels,
            bias=True,
            gather_output=True,
            prefix=maybe_prefix(prefix, "o_proj"),
            disable_tp=disable_tp,
        )
        self.dual_norm = RMSNorm(latent_channels, eps=norm_eps)

    @staticmethod
    def _make_stage(
        d_input: int,
        d_model: int,
        patch_size: int,
        n_layers_count: int,
        s_kernel: int,
        prefix: str = "",
        disable_tp: bool = True,
        norm_eps: float = 1e-6,
        mlp_ratio: float = 4.0,
    ) -> nn.Sequential:
        layers: list[nn.Module] = [
            Patchifier(
                patch_size,
                d_input,
                d_model,
                prefix=maybe_prefix(prefix, "0"),
                disable_tp=disable_tp,
                norm_eps=norm_eps,
            )
        ]
        for i in range(n_layers_count):
            layers.append(
                Block(
                    d_model,
                    int(d_model * mlp_ratio),
                    kernel_size=s_kernel,
                    prefix=maybe_prefix(prefix, str(i + 1)),
                    disable_tp=disable_tp,
                    norm_eps=norm_eps,
                )
            )
        return nn.Sequential(*layers)

    def _encode_prefill_varlen(
        self, x: torch.Tensor, lengths: list[int]
    ) -> torch.Tensor:
        """Prefill encoding for packed variable-length waveforms."""
        stage_lengths = list(lengths)
        all_cu: list[int] = []
        cu_ranges: list[tuple[int, int]] = []
        max_lens: list[int] = []
        for stage in self.stages:
            patchifier = stage[0]
            assert isinstance(patchifier, Patchifier)
            p = patchifier.patch_size
            stage_lengths = [length // p for length in stage_lengths]
            start = len(all_cu)
            all_cu.append(0)
            total = 0
            for length in stage_lengths:
                total += length
                all_cu.append(total)
            cu_ranges.append((start, len(all_cu)))
            max_lens.append(max(stage_lengths))
        cu_all = torch.tensor(all_cu, dtype=torch.int32, device=x.device)
        plans = [
            (cu_all[start:end], max_len)
            for (start, end), max_len in zip(cu_ranges, max_lens)
        ]
        for stage, (cu_seqlens, max_seqlen) in zip(self.stages, plans):
            for block in stage:
                if isinstance(block, Patchifier):
                    x = block.forward_varlen(x)
                elif isinstance(block, Block):
                    x, _ = block(
                        x,
                        None,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                    )
        x = self.norm(x)
        x, _ = self.o_proj(x)
        return self.dual_norm(x)

    def forward(self, wavs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode raw waveforms into [num_tokens, latent_channels] embeddings."""
        if not wavs:
            return []

        flat_wavs = []
        lengths = []
        for wav in wavs:
            wav = wav.reshape(-1, self.data_channels)
            pad = (-wav.shape[0]) % self.patch_size
            if pad:
                wav = F.pad(wav, (0, 0, 0, pad))
            flat_wavs.append(wav)
            lengths.append(wav.shape[0])
        token_counts = [length // self.patch_size for length in lengths]
        flat = torch.cat(flat_wavs, dim=0)
        params = next(self.parameters())
        flat = flat.to(device=params.device, dtype=params.dtype)
        embed = self._encode_prefill_varlen(flat, lengths)
        return list(embed.split(token_counts))
