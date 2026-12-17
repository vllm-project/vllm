# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 implementation for AMD gfx950."""


def verify_device() -> None:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        raise NotImplementedError("Mistral Large 5 on ROCm requires gfx950.")
