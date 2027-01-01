# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4's low-latency TP decode on GB300, chosen per deployment with
`additional_config["decode_backend"]` (see `config.py`): the fused
all-reduce + RMSNorm boundaries between layers and between attention and the
MoE. The few-token kernels that apply on their own live in `..ops`."""
