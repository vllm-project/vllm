# Sources copied from FlashAttention 4's CuTe DSL kernels
# (https://github.com/Dao-AILab/flash-attention, flash_attn/cute at commit
# ab8db389, BSD-3-Clause, see LICENSE and AUTHORS): the helper modules the
# 2-CTA MLA forward imports, unchanged but for relative imports.
#
# kernel.py is flash_fwd_mla_sm100.py turned into the Gemma 4 FP8 head_dim=512
# GQA prefill kernel used by vllm/v1/attention/ops/gemma4_h512_prefill.py.
