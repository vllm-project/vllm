# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HuggingFace PreTrainedConfig for 1-stage and 2-stage H-Net models."""

import re
from typing import Any

from transformers import PreTrainedConfig


def _parse_innermost_layers(arch_layout: list[Any]) -> tuple[int, int]:
    """Return `(stage_depth, num_innermost_layers)` from H-Net `arch_layout`."""
    cur: Any = arch_layout
    depth = 0
    while isinstance(cur, list) and len(cur) == 3 and isinstance(cur[1], list):
        cur = cur[1]
        depth += 1
    spec = cur[0] if isinstance(cur, list) else str(cur)
    total = sum(int(n) for n in re.findall(r"[tTmM](\d+)", str(spec)))
    return depth, max(1, total)


class HNetConfig(PreTrainedConfig):
    """Configuration for 1-Stage and 2-Stage H-Net checkpoints."""

    model_type = "hnet"

    def __init__(
        self,
        arch_layout: list[Any] | None = None,
        d_model: list[int] | None = None,
        d_intermediate: list[int] | None = None,
        d_model_stages: list[int] | None = None,
        d_intermediate_stages: list[int] | None = None,
        vocab_size: int = 256,
        ssm_cfg: dict[str, Any] | None = None,
        attn_cfg: dict[str, Any] | None = None,
        max_position_embeddings: int = 32768,
        tie_embeddings: bool = False,
        bos_token_id: int = 254,
        eos_token_id: int = 255,
        pad_token_id: int = 0,
        **kwargs: Any,
    ) -> None:
        self.arch_layout = arch_layout or ["m4", ["T24"], "m4"]
        self.d_model_stages = list(d_model_stages or d_model or [1024, 2048])
        self.d_intermediate_stages = list(
            d_intermediate_stages or d_intermediate or [0, 5504]
        )
        self.vocab_size = int(vocab_size)
        self.ssm_cfg = ssm_cfg or {
            "chunk_size": 256,
            "d_conv": 4,
            "d_state": 128,
            "expand": 2,
        }
        self.attn_cfg = attn_cfg or {
            "num_heads": [16] * len(self.d_model_stages),
            "rotary_emb_dim": [32, 64][: len(self.d_model_stages)],
            "window_size": [1023] * (len(self.d_model_stages) - 1) + [-1],
        }
        stage_depth, n_glob = _parse_innermost_layers(self.arch_layout)
        self.num_stages = stage_depth
        self.hidden_size = int(self.d_model_stages[-1])
        self.num_hidden_layers = int(n_glob)
        self.num_attention_heads = int(self.attn_cfg["num_heads"][-1])
        self.num_key_value_heads = self.num_attention_heads
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.max_position_embeddings = int(max_position_embeddings)
        tie_val = bool(kwargs.pop("tie_word_embeddings", tie_embeddings))
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_val,
            **kwargs,
        )
