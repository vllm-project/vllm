# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 on the CPU platform: the NVIDIA model with every Triton / CUDA
op replaced by a PyTorch reference (`ops`), BF16 routed experts (released
NVFP4 / MXFP8 experts are dequantized at load) and CPU metadata builders for
the KV and short-conv caches. TP=1, no LoRA or speculative decoding; the
vision tower is not ported (serve with `--limit-mm-per-prompt '{"image": 0}'`).
"""
