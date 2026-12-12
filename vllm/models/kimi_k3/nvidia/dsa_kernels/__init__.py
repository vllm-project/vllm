# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA kernels of the Kimi K3.1 DSA decode under DCP (the specialized decode backend):
DcpExchange (dcp_exchange: an NCCL-free exact DCP top-k and O exchange over symmetric
memory) and the DSA sparse core (dsa_core). Each is a torch extension built at first
use by `vllm.utils.jit_extension` (digest-keyed, under `$VLLM_CACHE_ROOT`)."""
