#pragma once

// Force-included into every CUDA source. CUTLASS before 4.8 (vLLM's and
// FlashMLA's pins) gates its SM100 MMA paths on the SM100 family, so they
// compile out for SM107, which runs SM100-family code. Remove once both pins
// reach CUTLASS 4.8.
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
    __CUDA_ARCH_FAMILY_SPECIFIC__ == 1070
  #define CUTLASS_ARCH_MMA_SM100_ENABLED 1
  #define CUTLASS_ARCH_MMA_SM100F_ENABLED 1
#endif
