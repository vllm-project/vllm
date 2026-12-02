# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extension points for specialized (model- and hardware-specific) backends.

Selection: `selection.py` (`--additional-config` `decode_backend` /
`prefill_backend`). Process-level hooks: `plugin.py`. Registration points for
attention, MLA and indexer implementations: `slots.py`. Worker start-up hooks:
`startup.py`. Per-step hooks are `ModelState` methods
(`vllm/v1/worker/gpu/model_states/interface.py`); the spec-decode verifier
capability is in `vllm/v1/worker/gpu/spec_decode/verifier.py`.

With no backend selected (the default) no backend module is imported, every slot
is empty and every hook keeps vLLM's stock behaviour.
"""
