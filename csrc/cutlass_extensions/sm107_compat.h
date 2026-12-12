#pragma once

// FlashMLA's CUTLASS pin gates its SM100 MMA paths on the SM100 family.
// Enable those paths on native SM107 family targets until FlashMLA upgrades.
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
    __CUDA_ARCH_FAMILY_SPECIFIC__ == 1070
  #define CUTLASS_ARCH_MMA_SM100_ENABLED 1
  #define CUTLASS_ARCH_MMA_SM100F_ENABLED 1
#endif
