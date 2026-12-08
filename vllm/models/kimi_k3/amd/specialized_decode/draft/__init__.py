# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The release DSpark draft's decoder layers as persistent FlyDSL launches
(``kernel.py``) and their host side (``runtime.py``), behind
``VLLM_K31_DRAFT_MONO`` (default off). Outside ``mono/``: the target kernels
key their builds on every source there."""
