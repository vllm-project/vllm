"""Blackwell generation-phase MegaMoE kernel (sm_100a).

The FC1 token gather uses four single-row tensor loads, the block-scaled MMA uses the 1x instruction K, and the
CTA budget is tunable.
"""

from .block_scaled_swap_ab_fc12_mainloop_gen_specialized import BlockScaledSwapAbFc12MainloopGenSpecialized
from .block_scaled_swap_ab_mega_moe_kernel_gen_specialized import BlockScaledSwapAbGenphaseMoeKernel
from .token_comm_gen_specialized import GenphaseTokenComm, GenphaseTokenCommArgs


__all__ = [
    "BlockScaledSwapAbFc12MainloopGenSpecialized",
    "BlockScaledSwapAbGenphaseMoeKernel",
    "GenphaseTokenComm",
    "GenphaseTokenCommArgs",
]
