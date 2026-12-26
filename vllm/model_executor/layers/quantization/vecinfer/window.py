# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-precision tail for VecInfer.

A token is quantized only after it is more than `window` tokens behind the
newest token of its request. Until then its key and value stay in this buffer,
so decode attends to the recent tail at full precision.
"""

import torch

DEFAULT_WINDOW = 128


class RecentWindow:
    """Per-request keys and values that have not yet left the window.

    `append` takes the tokens of one step and returns the tokens that just
    aged out, oldest first. Those are the tokens the store kernel quantizes.
    """

    def __init__(self, window: int = DEFAULT_WINDOW):
        if window < 1:
            raise ValueError(f"window must be positive, got {window}")
        self.window = window
        self._keys: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self._keys)

    def append(
        self, keys: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Append `[num_tokens, num_kv_heads, head_dim]` keys and values.

        Returns the aged-out keys and values, or None when nothing aged out.
        """
        if keys.shape != values.shape or keys.ndim != 3:
            raise ValueError(
                f"keys and values must share shape [T, H, D], got "
                f"{tuple(keys.shape)} and {tuple(values.shape)}"
            )
        aged_k: list[torch.Tensor] = []
        aged_v: list[torch.Tensor] = []
        for key, value in zip(keys.unbind(0), values.unbind(0)):
            self._keys.append(key)
            self._values.append(value)
            if len(self._keys) > self.window:
                aged_k.append(self._keys.pop(0))
                aged_v.append(self._values.pop(0))
        if not aged_k:
            return None
        return torch.stack(aged_k), torch.stack(aged_v)

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current full-precision tail, oldest first. Empty when nothing is held."""
        if not self._keys:
            empty = torch.empty(0)
            return empty, empty
        return torch.stack(self._keys), torch.stack(self._values)
