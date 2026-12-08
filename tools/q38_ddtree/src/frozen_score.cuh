// Frozen FINAL SM120a tree_dyn.py row normalization. The guard ensures a finite
// maximum and includes a unit exp term, so the log argument is always in [1,16].
__device__ __forceinline__ float frozen_exp_difference(float score, float maximum) {
    float result;
    asm("{ .reg .f32 d, a;\n"
        "sub.rn.f32 d, %1, %2;\n"
        "mul.rn.f32 a, d, 0f3fb8aa3b;\n"
        "ex2.approx.f32 %0, a; }"
        : "=f"(result) : "f"(score), "f"(maximum));
    return result;
}

__device__ __forceinline__ float frozen_log_normal(float x) {
    float result;
    asm("{ .reg .b32 bits, e, normalized; .reg .f32 k, u, poly, product;\n"
        "mov.b32 bits, %1;\n"
        "sub.s32 e, bits, 1059760811;\n"
        "and.b32 e, e, 0xff800000;\n"
        "sub.s32 normalized, bits, e;\n"
        "cvt.rn.f32.s32 k, e;\n"
        "fma.rn.ftz.f32 k, k, 0f34000000, 0f00000000;\n"
        "add.rn.f32 u, normalized, 0fbf800000;\n"
        "fma.rn.ftz.f32 poly, 0fbe055027, u, 0f3e1039f6;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0fbdf8cdcc;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0f3e0f2955;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0fbe2ad8b9;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0f3e4ced0b;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0fbe7fff22;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0f3eaaaa78;\n"
        "fma.rn.ftz.f32 poly, poly, u, 0fbf000000;\n"
        "mul.rn.f32 product, u, poly;\n"
        "fma.rn.ftz.f32 poly, product, u, u;\n"
        "fma.rn.ftz.f32 %0, k, 0f3f317218, poly; }"
        : "=f"(result) : "f"(x));
    return result;
}
