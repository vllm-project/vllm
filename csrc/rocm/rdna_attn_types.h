// The head dims, element types and GPU families the RDNA attention kernels
// are built for.
#pragma once

namespace rdna {

enum class HeadDim : int {
  k64 = 64,
  k96 = 96,
  k128 = 128,
  k256 = 256,
  k512 = 512
};

enum class Dtype : int { kFp16 = 0, kBf16 = 1 };

// The GPU families with their own config tables, each built for its archs
// only (cmake/rocm_rdna_attn.cmake): gfx1151, with 1536 VGPRs a SIMD lane;
// RDNA3's gfx1100, which has a decode table of its own and uses gfx1151's
// others; gfx1150, with 1024, whose tables gfx1152 and gfx1153 also use; and
// RDNA4's gfx1201, whose tables gfx1200 also uses.
enum class Arch : int {
  kGfx1151 = 0,
  kGfx1150 = 1,
  kGfx1201 = 2,
  kGfx1100 = 3
};
inline constexpr int kNumArches = 4;

// VGPRs a SIMD lane on the family's archs.
constexpr int lane_vgprs(Arch a) {
  switch (a) {
    case Arch::kGfx1151:
    case Arch::kGfx1100:
    case Arch::kGfx1201:
      return 1536;
    case Arch::kGfx1150:
      return 1024;
  }
  return 0;
}

}  // namespace rdna
