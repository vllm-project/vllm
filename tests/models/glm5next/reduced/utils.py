# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dummy-weight GLM-5.3 and GLM-5.3-Flash engines with a cut decoder stack.

Only the layer count changes: the indexer, kpool, block size and MTP settings
stay the checkpoint's.
"""

import random
from functools import cache
from typing import Any

from vllm.inputs import TokensPrompt
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

GLM5 = "zai-org/GLM-5.3"
GLM5_FLASH = "zai-org/GLM-5.3-Flash"


@cache
def _hf_config(model: str) -> dict[str, Any]:
    config = get_hf_file_to_dict("config.json", model)
    assert config is not None, f"no config.json for {model}"
    return config


def reduced_hf_overrides(
    model: str, num_layers: int = 4, linear_num_heads: int | None = None
) -> dict[str, Any]:
    config = _hf_config(model)
    text_config = config.get("text_config", config)
    total_layers = text_config["num_hidden_layers"]
    overrides: dict[str, Any] = {"num_hidden_layers": num_layers}
    for key, value in text_config.items():
        if isinstance(value, list) and len(value) == total_layers:
            overrides[key] = value[:num_layers]
    if linear_num_heads is not None:
        # The KDA state page sets the attention block size: 16 heads (one TP4
        # rank) give 1152-token blocks, 8 heads (one TP8 rank) give 640.
        overrides["linear_num_heads"] = linear_num_heads
    return {"text_config": overrides} if "text_config" in config else overrides


def reduced_llm_kwargs(
    model: str,
    *,
    num_layers: int = 4,
    linear_num_heads: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    llm_kwargs: dict[str, Any] = dict(
        model=model,
        load_format="dummy",
        hf_overrides=reduced_hf_overrides(model, num_layers, linear_num_heads),
        skip_tokenizer_init=True,
        enable_prefix_caching=True,
        seed=0,
    )
    if model == GLM5_FLASH:
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm_kwargs.update(kwargs)
    return llm_kwargs


def random_prompt(
    rng: random.Random, num_tokens: int, prefix: list[int] | None = None
) -> TokensPrompt:
    token_ids = list(prefix or [])
    token_ids += [
        rng.randrange(100, 150000) for _ in range(num_tokens - len(token_ids))
    ]
    return TokensPrompt(prompt_token_ids=token_ids)
