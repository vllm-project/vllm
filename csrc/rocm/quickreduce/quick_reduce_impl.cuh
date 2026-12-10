#pragma once

#include <hip/hip_runtime.h>
#include "base.h"
#include <hip/hip_fp16.h>

namespace quickreduce {

struct CodecBase {
  const int thread;
  const int rank;
  const int group_leader;
  __quickreduce_device_inline__ CodecBase(int thread, int rank)
      : thread(thread),
        rank(rank),
        group_leader((threadIdx.x / kThreadGroupSize) * kThreadGroupSize) {
    set_fp16_ovfl(true);
  }
};

// Default full precision codec.
template <typename T, int world_size>
struct CodecFP : public CodecBase {
  static constexpr int kWorldSize = world_size;
  static constexpr int kRankAtoms = kAtoms / kWorldSize;

  // Codec tile size process by this workgroup.
  // Each thread processes atoms of f16x8_t (16B).
  static constexpr int kRankTransmittedTileSize =
      kBlockSize * kRankAtoms * sizeof(int32x4_t);
  static_assert(kRankTransmittedTileSize % 16 == 0,
                "kRankTransmittedTileSize must be 16B aligned.");

  // Total tile size for the collective communication.
  static constexpr int kTransmittedTileSize =
      kRankTransmittedTileSize * kWorldSize;

  __quickreduce_device_inline__ CodecFP(int thread, int rank)
      : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          const int32x4_t* __restrict__ data) {
    for (int i = 0; i < kRankAtoms; i++) {
      __builtin_nontemporal_store(data[i], send_buffer + thread);
      send_buffer += kAtomStride;
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          int32x4_t* __restrict__ data) {
    for (int i = 0; i < kRankAtoms; i++) {
      data[i] = __builtin_nontemporal_load(*recv_buffer + thread);
      *recv_buffer += kAtomStride;
    }
  }
};

// Int4 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int4 in blocks of 4 *
// kThreadGroupSize.
template <typename T, int world_size>
struct CodecQ4 : public CodecBase {
  static constexpr int kWorldSize = world_size;

  // Codec tile size process by this workgroup.
  // Each threads processes a fragment of fp16x8_t (16B),
  // into a int4x8_t (4B) and a fp16 scale shared among 32 values.
  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 1152;
  static constexpr int kRankTileScaleOffset = 1024;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0,
                "kRankTransmittedTileSize must be 16B aligned.");

  static constexpr int kRankBufferTileStride =
      kRankTileStride / sizeof(int32x4_t);

  // Total tile size for the collective communication.
  static constexpr int kTransmittedTileSize =
      kRankTransmittedTileSize * kWorldSize;

  // Constants configuration

  // {-1/8.0h, -1/8.0h}, f16x2_t
  static constexpr int kScaleFactor =
      std::is_same<T, half>::value ? 0xB000B000 : 0xBE00BE00;

  // {1e-7, 1e-7}, f16x2_t
  static constexpr int kScaleEpsilon =
      std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

  // {-8, -8}, f16x2_t
  static constexpr int kRangeMin =
      std::is_same<T, half>::value ? 0xC800C800 : 0xC100C100;

  // {+7, +7}, f16x2_t
  static constexpr int kRangeMax =
      std::is_same<T, half>::value ? 0x47004700 : 0x40E040E0;

  // {+8, +8}, int16x2_t
  static constexpr int kRangeBias = 0x00080008;

  __quickreduce_device_inline__ CodecQ4(int thread, int rank)
      : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          const int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];

      // Compute the absolute maximum of the atom in the thread group
      // In 2 blocks of values, upper/lower halves of the f16x2_t
      int wblockmax = group_abs_max<T>(atom);

      // Derive scales
      int decoding_scale;
      int encoding_scale;
      decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
      encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<T>(encoding_scale);

      // Apply scales to get quantized values
      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(atom[i], encoding_scale);
        w[i] = packed_max<T>(w[i], kRangeMin);
        w[i] = packed_min<T>(w[i], kRangeMax);
      }

      // Convert from f16x2_t to uint16x2_t
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        T* wh = reinterpret_cast<T*>(&w);
        for (int i = 0; i < 8; i++) qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // Pack 8 x q4 into int32_t
      int qw = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12);

      // Write quantized atom to send_buffer
      // note: only the group leader stores the scale
      uint8_t* atom_ptr =
          reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      int32_t* qw_ptr = reinterpret_cast<int32_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      __builtin_nontemporal_store(qw, qw_ptr);
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      // Directly read quantized atom from recv_buffer
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      int32_t* qw_ptr = reinterpret_cast<int32_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      int32_t qw = __builtin_nontemporal_load(qw_ptr);
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack q4 into f16x8_t
      int32x4_t w;
      {
        static constexpr uint kMask000F = 0x000F000F;
        static constexpr uint kHalf2_1024 =
            0x64006400;  // {1024.0, 1024.0}, fp16x2_t
        static uint constexpr kHalf2_1032 =
            0xE408E408;  // {-1032.0, -1032.0}, fp16x2_t

        for (int i = 0; i < 4; i++) {
          if constexpr (std::is_same<T, half>::value) {
            int32_t q4 = ((qw >> (i * 4)) & kMask000F) | kHalf2_1024;
            w[i] = packed_add<half>(q4, kHalf2_1032);
          } else {
            int32_t int16_2 = (qw >> (i * 4)) & kMask000F;
            int16_t low = static_cast<int16_t>(int16_2 & 0xFFFF);
            int16_t high = static_cast<int16_t>((int16_2 >> 16) & 0xFFFF);
            nv_bfloat16 bf_low = __float2bfloat16(static_cast<float>(low));
            nv_bfloat16 bf_high = __float2bfloat16(static_cast<float>(high));
            nv_bfloat162 bf2 = __halves2bfloat162(bf_low, bf_high);
            int32_t packed_bf16 = *reinterpret_cast<int32_t*>(&bf2);
            w[i] = packed_add<nv_bfloat16>(packed_bf16, kRangeMin);
          }
        }
      }

      // Apply decoding scales
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Int3 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int3 in blocks of 4 *
// kThreadGroupSize. Uniform symmetric quantization (round-to-int + clip),
// matching the structure of CodecQ4. Signed range is [-4, +3].
template <typename T, int world_size>
struct CodecQ3 : public CodecBase {
  static constexpr int kWorldSize = world_size;

  // Layout per quantization block (32 values = 8 threads * 4 fp16x2 lanes):
  // - each thread owns 8 values and writes:
  //   * q2 payload  : 8 * 2 bits  -> uint16 (2 bytes)
  //   * q1 payload  : 8 * 1 bit   -> uint8  (1 byte)
  // - one scale is shared per 32 values and written by group leader.
  //
  // kRankTileStride is split as:
  // [0 .. 511]   : q2 payload region   (256 threads * 2 bytes)
  // [512 .. 767] : q1 payload region   (256 threads * 1 byte)
  // [768 .. 895] : scale region        (32 groups   * 4 bytes)
  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 896;
  static constexpr int kRankTileQ1Offset = 512;
  static constexpr int kRankTileScaleOffset = 768;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0,
                "kRankTransmittedTileSize must be 16B aligned.");

  static constexpr int kRankBufferTileStride =
      kRankTileStride / sizeof(int32x4_t);

  static constexpr int kTransmittedTileSize =
      kRankTransmittedTileSize * kWorldSize;

  // {-1/4.0h, -1/4.0h}, f16x2_t / bf16x2_t. Sign-flipped so absmax maps
  // to -4; the sign cancels with decoding_scale on the recv side.
  static constexpr int kScaleFactor =
      std::is_same<T, half>::value ? 0xB400B400 : 0xBE80BE80;

  // {1e-7, 1e-7}, f16x2_t
  static constexpr int kScaleEpsilon =
      std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

  // {-4, -4}, f16x2_t / bf16x2_t
  static constexpr int kRangeMin =
      std::is_same<T, half>::value ? 0xC400C400 : 0xC080C080;

  // {+3, +3}, f16x2_t / bf16x2_t
  static constexpr int kRangeMax =
      std::is_same<T, half>::value ? 0x42004200 : 0x40404040;

  // {+4, +4}, int16x2_t -- shifts signed [-4, +3] to unsigned [0, 7].
  static constexpr int kRangeBias = 0x00040004;

  __quickreduce_device_inline__ CodecQ3(int thread, int rank)
      : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          const int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];

      // 1) Per-group dynamic scale (shared across 32 values).
      int wblockmax = group_abs_max<T>(atom);
      int decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
      int encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<T>(encoding_scale);

      // 2) Scale + clip to signed int3 range [-4, +3].
      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(atom[i], encoding_scale);
        w[i] = packed_max<T>(w[i], kRangeMin);
        w[i] = packed_min<T>(w[i], kRangeMax);
      }

      // 3) Round to integer and bias to unsigned domain [0, 7].
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        T* wh = reinterpret_cast<T*>(&w);
        for (int i = 0; i < 8; i++) qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // 4) Split each 3-bit unsigned value into low-2-bit and high-1-bit
      //    halves, packed into one uint16 (low 2 bits per value) plus one
      //    uint8 (high 1 bit per value).
      uint16_t q2w = 0;
      uint8_t q1w = 0;
      {
        int16_t* tw = reinterpret_cast<int16_t*>(&q);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          uint32_t v = static_cast<uint32_t>(tw[i]) & 0x7u;
          q2w |= static_cast<uint16_t>((v & 0x3u) << (i * 2));
          q1w |= static_cast<uint8_t>(((v >> 2) & 0x1u) << i);
        }
      }

      uint8_t* atom_ptr =
          reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr) + thread;
      uint8_t* q1w_ptr =
          reinterpret_cast<uint8_t*>(atom_ptr + kRankTileQ1Offset) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      __builtin_nontemporal_store(q2w, q2w_ptr);
      *q1w_ptr = q1w;
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr) + thread;
      uint8_t* q1w_ptr =
          reinterpret_cast<uint8_t*>(atom_ptr + kRankTileQ1Offset) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      uint16_t q2w = __builtin_nontemporal_load(q2w_ptr);
      uint8_t q1w = *q1w_ptr;
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack unsigned values [0, 7] then shift back to signed domain
      // [-4, +3] by adding kRangeMin.
      int32x4_t w;
      {
        int16_t qv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          uint32_t low2 = (q2w >> (2 * i)) & 0x3u;
          uint32_t high1 = (q1w >> i) & 0x1u;
          qv[i] = static_cast<int16_t>(low2 | (high1 << 2));
        }

#pragma unroll
        for (int i = 0; i < 4; i++) {
          int qpack = packed_from_int16_pair<T>(qv[2 * i], qv[2 * i + 1]);
          w[i] = packed_add<T>(qpack, kRangeMin);
        }
      }

      // Apply decode scale to reconstruct fp16/bf16 lanes.
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Int6 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int6 in blocks of 4 *
// kThreadGroupSize.
template <typename T, int world_size>
struct CodecQ6 : public CodecBase {
  static constexpr int kWorldSize = world_size;

  // Codec tile size process by this workgroup.
  // Each threads processes a fragment of fp16x8_t (16B),
  // into a int6x8_t (4B + 2B) and a fp16 scale shared among 32 values.
  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 1664;
  static constexpr int kRankTileQ2Offset = 1024;
  static constexpr int kRankTileScaleOffset = 1536;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0,
                "kRankTransmittedTileSize must be 16B aligned.");

  static constexpr int kRankBufferTileStride =
      kRankTileStride / sizeof(int32x4_t);

  // Total tile size for the collective communication.
  static constexpr int kTransmittedTileSize =
      kRankTransmittedTileSize * kWorldSize;

  // Constants configuration

  // {-1/32.0h, -1/32.0h}, fp16x2_t
  static constexpr int kScaleFactor =
      std::is_same<T, half>::value ? 0xA800A800 : 0xBD00BD00;

  // {1e-7, 1e-7}, fp16x2_t
  static constexpr int kScaleEpsilon =
      std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

  // {-32, -32}, fp16x2_t
  static constexpr int kRangeMin =
      std::is_same<T, half>::value ? 0xD000D000 : 0xC200C200;

  // {+31, +31}, fp16x2_t
  static constexpr int kRangeMax =
      std::is_same<T, half>::value ? 0x4FC04FC0 : 0x41F841F8;

  // {+32, +32}, int16x2_t
  static constexpr int kRangeBias = 0x00200020;

  __quickreduce_device_inline__ CodecQ6(int thread, int rank)
      : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          const int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];

      // Compute the absolute maximum of the atom in the thread group
      // In 2 blocks of values, upper/lower halves of the f16x2_t
      int wblockmax = group_abs_max<T>(atom);

      // Derive scales
      int decoding_scale;
      int encoding_scale;
      decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
      encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<T>(encoding_scale);

      // Apply scales to get quantized values
      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(atom[i], encoding_scale);
        w[i] = packed_max<T>(w[i], kRangeMin);
        w[i] = packed_min<T>(w[i], kRangeMax);
      }

      // Convert from f16x2_t to uint16x2_t
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        T* wh = reinterpret_cast<T*>(&w);
        for (int i = 0; i < 8; i++) qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // Pack 8 x q6 into int32_t + int16_t
      uint32_t q4w;
      uint16_t q2w = 0;
      q4w = (q[0] & 0x000F000F) | ((q[1] & 0x000F000F) << 4) |
            ((q[2] & 0x000F000F) << 8) | ((q[3] & 0x000F000F) << 12);
      {
        int16_t* tw = reinterpret_cast<int16_t*>(&q);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          q2w |= (tw[i] >> 4) << (i * 2);
        }
      }
      // Write quantized atom to send_buffer
      // note: only the group leader stores the scale
      uint8_t* atom_ptr =
          reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      uint32_t* q4w_ptr = reinterpret_cast<uint32_t*>(atom_ptr) + thread;
      uint16_t* q2w_ptr =
          reinterpret_cast<uint16_t*>(atom_ptr + kRankTileQ2Offset) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      __builtin_nontemporal_store(q4w, q4w_ptr);
      __builtin_nontemporal_store(q2w, q2w_ptr);
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      // Directly read quantized atom from recv_buffer
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      uint32_t* q4w_ptr = reinterpret_cast<uint32_t*>(atom_ptr) + thread;
      uint16_t* q2w_ptr =
          reinterpret_cast<uint16_t*>(atom_ptr + kRankTileQ2Offset) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      uint32_t q4w = __builtin_nontemporal_load(q4w_ptr);
      uint16_t q2w = __builtin_nontemporal_load(q2w_ptr);
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack q6 into fp16x8_t
      int32x4_t w;
      {
        static uint constexpr kMask000F = 0x000F000F;
        static uint constexpr kHalf2_1024 =
            0x64006400;  // {1024.0, 1024.0}, fp16x2_t
        static uint constexpr kHalf2_1056 =
            0xE420E420;  // {-1056.0, -1056.0}, fp16x2_t

#pragma unroll
        for (int i = 0; i < 4; i++) {
          int32_t q4 = q4w & kMask000F;
          int32_t q2 = (q2w & 0x3) | ((q2w & 0xC) << 14);
          q4w >>= 4;
          q2w >>= 4;
          if constexpr (std::is_same<T, half>::value) {
            int32_t q6 = q4 | (q2 << 4) | kHalf2_1024;
            asm volatile("v_pk_add_f16 %0, %1, %2"
                         : "=v"(w[i])
                         : "v"(q6), "v"(kHalf2_1056));
          } else {
            int32_t int16_2 = q4 | (q2 << 4);
            int16_t low = static_cast<int16_t>(int16_2 & 0xFFFF);
            int16_t high = static_cast<int16_t>((int16_2 >> 16) & 0xFFFF);

            nv_bfloat16 bf_low = __float2bfloat16(static_cast<float>(low));
            nv_bfloat16 bf_high = __float2bfloat16(static_cast<float>(high));
            nv_bfloat162 bf2 = __halves2bfloat162(bf_low, bf_high);
            int32_t packed_bf16 = *reinterpret_cast<int32_t*>(&bf2);
            w[i] = packed_add<nv_bfloat16>(packed_bf16, kRangeMin);
          }
        }
      }

      // Apply decoding scales
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Int8 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int8 in blocks of 4 *
// kThreadGroupSize.
template <typename T, int world_size>
struct CodecQ8 : public CodecBase {
  static constexpr int kWorldSize = world_size;

  // Codec tile size process by this workgroup.
  // Each threads processes a fragment of f16x8_t (16B),
  // into a int8x8_t (8B) and a f16 scale shared among 32 values.
  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 2176;
  static constexpr int kRankTileScaleOffset = 2048;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0,
                "kRankTileSize must be 16B aligned.");

  static constexpr int kRankBufferTileStride =
      kRankTileStride / sizeof(int32x4_t);

  // Total tile size for the collective communication.
  static constexpr int kTransmittedTileSize =
      kRankTransmittedTileSize * kWorldSize;

  // Constants configuration

  // {-1/128.0h, -1/128.0h}, f16x2_t
  static constexpr int kScaleFactor =
      std::is_same<T, half>::value ? 0xA000A000 : 0xBC00BC00;

  // {1e-7, 1e-7}, f16x2_t
  static constexpr int kScaleEpsilon =
      std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

  // {-128, -128}, f16x2_t
  static constexpr int kRangeMin =
      std::is_same<T, half>::value ? 0xD800D800 : 0xC300C300;
  // {+127, +127}, f16x2_t
  static constexpr int kRangeMax =
      std::is_same<T, half>::value ? 0x57F057F0 : 0x42FE42FE;

  // {+128, +128}, int16x2_t
  static constexpr int kRangeBias = 0x00800080;

  __quickreduce_device_inline__ CodecQ8(int thread, int rank)
      : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          int32x4_t const* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];
      // Compute the absolute maximum of the atom in the thread group
      // In 2 blocks of values, upper/lower halves of the f16x2_t
      int wblockmax = group_abs_max<T>(atom);

      // Derive scales
      int decoding_scale;
      int encoding_scale;
      decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
      encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<T>(encoding_scale);

      // Apply scales to get quantized values
      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(atom[i], encoding_scale);
        w[i] = packed_max<T>(w[i], kRangeMin);
        w[i] = packed_min<T>(w[i], kRangeMax);
      }

      // Convert from f16x2_t to uint16x2_t
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        T* wh = reinterpret_cast<T*>(&w);
        for (int i = 0; i < 8; i++) qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // Pack 8 x q8 into int32x2_t
      int32x2_t qw;
      qw[0] = q[0] | (q[1] << 8);
      qw[1] = q[2] | (q[3] << 8);

      // Write quantized atom to send_buffer
      // note: only the group leader stores the scale
      uint8_t* atom_ptr =
          reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      int32x2_t* qw_ptr = reinterpret_cast<int32x2_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      __builtin_nontemporal_store(qw, qw_ptr);
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      // Directly read quantized atom from recv_buffer
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      int32x2_t* qw_ptr = reinterpret_cast<int32x2_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);

      int32x2_t qw = __builtin_nontemporal_load(qw_ptr);
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack q8 into fp16x8_t
      int32x4_t w;
      {
        static uint constexpr kMask00FF = 0x00FF00FF;

        // {1024.0, 1024.0}, fp16x2_t
        static uint constexpr kHalf2_1024 = 0x64006400;

        // {-1152.0, -1152.0}, fp16x2_t
        static uint constexpr kHalf2_1152 = 0xE480E480;

#pragma unroll
        for (int i = 0; i < 4; i++) {
          if constexpr (std::is_same<T, half>::value) {
            int32_t q8 =
                ((qw[i / 2] >> ((i % 2) * 8)) & kMask00FF) | kHalf2_1024;
            w[i] = packed_add<half>(q8, kHalf2_1152);
          } else {
            int32_t int16_2 = (qw[i / 2] >> ((i % 2) * 8)) & kMask00FF;
            int16_t low = static_cast<int16_t>(int16_2 & 0xFFFF);
            int16_t high = static_cast<int16_t>((int16_2 >> 16) & 0xFFFF);
            nv_bfloat16 bf_low = __float2bfloat16(static_cast<float>(low));
            nv_bfloat16 bf_high = __float2bfloat16(static_cast<float>(high));
            nv_bfloat162 bf2 = __halves2bfloat162(bf_low, bf_high);
            int32_t packed_bf16 = *reinterpret_cast<int32_t*>(&bf2);
            w[i] = packed_add<nv_bfloat16>(packed_bf16, kRangeMin);
          }
        }
      }

      // Apply decoding scales
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<T>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Twoshot All Reduce
template <typename T, class Codec>
struct AllReduceTwoshot {
  static_assert(sizeof(T) == 2);

  static constexpr int kWorldSize = Codec::kWorldSize;

  __device__ static void run(
      T const* __restrict__ input, T* __restrict__ output,
      uint32_t const N,                    // number of elements
      int const block,                     // block index
      int const rank,                      // rank index
      uint8_t** __restrict__ buffer_list,  // communication buffers
      uint32_t const data_offset,          // offset to start of the data buffer
      uint32_t flag_color, int64_t data_size_per_phase) {
    // Topology
    int thread = threadIdx.x + threadIdx.y * kWavefront;
    uint8_t* rank_buffer = buffer_list[rank];
    Codec codec(thread, rank);
    int block_id = blockIdx.x;
    // --------------------------------------------------------
    // Read input into registers
    int32x4_t tA[kAtoms];

    BufferResource src_buffer(const_cast<T*>(input), N * sizeof(T));
    uint32_t src_offset = block * kTileSize + thread * sizeof(int32x4_t);

    for (int i = 0; i < kAtoms; i++) {
      tA[i] = buffer_load_dwordx4(src_buffer.descriptor, src_offset, 0, 0);
      src_offset += kAtomStride * sizeof(int32x4_t);
    }

    // --------------------------------------------------------
    // Phase-1A: Write segment data into the communication buffer of the target
    // rank responsible for this segment.
    uint32_t comm_data0_offset =
        data_offset + block_id * Codec::kTransmittedTileSize;
    uint32_t comm_data1_offset = data_size_per_phase + comm_data0_offset;

    uint32_t comm_flags0_offset = block_id * (kWorldSize * sizeof(uint32_t));
    uint32_t comm_flags1_offset = (data_offset / 2) + comm_flags0_offset;

    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data0_offset +
                                       rank * Codec::kRankTransmittedTileSize);
      codec.send(send_buffer, &tA[r * Codec::kRankAtoms]);
    }

    __syncthreads();
    if (thread < kWorldSize) {
      int r = thread;
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(
          buffer_list[r] + comm_flags0_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }
    // --------------------------------------------------------
    // Phase-1B: Reduce the segment data from the communication buffers.
    int32x4_t tR[Codec::kRankAtoms] = {};
    {
      // Read the data from the communication buffer.
      int32x4_t* recv_buffer =
          reinterpret_cast<int32x4_t*>(rank_buffer + comm_data0_offset);
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(rank_buffer + comm_flags0_offset);

      for (int r = 0; r < kWorldSize; r++) {
        // Wait for the flags to be set.
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();

        // note: we reuse tA as temp buffer here
        codec.recv(&recv_buffer, tA);

        for (int i = 0; i < Codec::kRankAtoms; i++) {
          packed_assign_add<T>(&tR[i], &tA[i]);
        }
      }
    }

    // Phase-2: Write the reduced segment to every other rank
    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data1_offset +
                                       rank * Codec::kRankTransmittedTileSize);
      codec.send(send_buffer, tR);
    }

    __syncthreads();
    if (thread < kWorldSize) {
      int r = thread;
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(
          buffer_list[r] + comm_flags1_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }

    // Phase-2: Read the gather segments from the rank's communication buffer.
    {
      // Read the data from the communication buffer.
      int32x4_t* recv_buffer =
          reinterpret_cast<int32x4_t*>(rank_buffer + comm_data1_offset);
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(rank_buffer + comm_flags1_offset);

      for (int r = 0; r < kWorldSize; r++) {
        // Wait for the flags to be set.
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();

        // Gather all reduced and final rank segments into tA.
        codec.recv(&recv_buffer, &tA[r * Codec::kRankAtoms]);
      }
    }

    // --------------------------------------------------------
    // Write the result to output.
    BufferResource dst_buffer(output, N * sizeof(T));
    uint32_t dst_offset = block * kTileSize + thread * sizeof(int32x4_t);

    for (int i = 0; i < kAtoms; i++) {
      buffer_store_dwordx4(tA[i], dst_buffer.descriptor, dst_offset, 0, 0);
      dst_offset += kAtomStride * sizeof(int32x4_t);
    }
  }
};

// Range-safe BF16 codecs.
//
// The codecs above run on FP16 for speed, so BF16 values or partial sums
// beyond the FP16 range (65504) saturate, or become inf where FP16_OVFL is not
// set. These codecs take BF16 input and do all codec math in FP32: block
// scales come from the BF16 values, travel as BF16 in the slot of the FP16
// scale, and partial sums accumulate in FP32. Tile layouts and sizes are those
// of the matching codec above, so the communication buffers are unchanged.

__quickreduce_device_inline__ void bf16x8_to_f32(int32x4_t const& a, float* v) {
  for (int i = 0; i < 4; i++) {
    uint32_t const u = static_cast<uint32_t>(a[i]);
    v[2 * i] = __uint_as_float(u << 16);
    v[2 * i + 1] = __uint_as_float(u & 0xFFFF0000u);
  }
}

// Round to nearest even. NaN is returned as a quiet NaN, since the rounding
// add can carry a NaN's low mantissa bits into inf or wrap it to -0.
__quickreduce_device_inline__ uint32_t f32_to_bf16_bits(float f) {
  uint32_t const u = __float_as_uint(f);
  return __builtin_isnan(f) ? 0x7FC0u : (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__quickreduce_device_inline__ int32x4_t f32_to_bf16x8(float const* v) {
  int32x4_t a;
  for (int i = 0; i < 4; i++) {
    a[i] = static_cast<int>(f32_to_bf16_bits(v[2 * i]) |
                            (f32_to_bf16_bits(v[2 * i + 1]) << 16));
  }
  return a;
}

// Orders floats by magnitude as unsigned ints and keeps the sign in bit 0, so
// one integer max finds the signed value of largest magnitude.
__quickreduce_device_inline__ uint32_t magnitude_key(float f) {
  uint32_t const u = __float_as_uint(f);
  return (u << 1) | (u >> 31);
}

__quickreduce_device_inline__ float key_value(uint32_t k) {
  return __uint_as_float((k >> 1) | (k << 31));
}

// Full precision: BF16 on the wire.
template <typename T, int world_size>
struct CodecRangeSafeFP : public CodecFP<T, world_size> {
  static_assert(std::is_same<T, nv_bfloat16>::value);
  using Base = CodecFP<T, world_size>;
  using Base::kRankAtoms;
  using Base::thread;

  __quickreduce_device_inline__ CodecRangeSafeFP(int thread, int rank)
      : Base(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          float const (*v)[8]) {
    for (int i = 0; i < kRankAtoms; i++) {
      __builtin_nontemporal_store(f32_to_bf16x8(v[i]), send_buffer + thread);
      send_buffer += kAtomStride;
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          float (*v)[8]) {
    for (int i = 0; i < kRankAtoms; i++) {
      bf16x8_to_f32(__builtin_nontemporal_load(*recv_buffer + thread), v[i]);
      *recv_buffer += kAtomStride;
    }
  }
};

// Block-scaled integer codec in the tile layout of Layout (CodecQ8/Q6/Q4/Q3).
// As there, a block is 32 values held by 8 consecutive threads, and the value
// of largest magnitude maps to kQMin.
template <typename T, int world_size, int kBits, class Layout>
struct CodecRangeSafeQ : public CodecBase {
  static_assert(std::is_same<T, nv_bfloat16>::value);
  static_assert(kBits == 8 || kBits == 6 || kBits == 4 || kBits == 3);
  static constexpr int kWorldSize = world_size;
  static constexpr int kRankAtoms = Layout::kRankAtoms;
  static constexpr int kRankTransmittedTileSize =
      Layout::kRankTransmittedTileSize;
  static constexpr int kTransmittedTileSize = Layout::kTransmittedTileSize;
  static constexpr int kRankBufferTileStride = Layout::kRankBufferTileStride;
  static constexpr int kRankTileScaleOffset = Layout::kRankTileScaleOffset;

  static constexpr int kQMin = -(1 << (kBits - 1));
  static constexpr float kQMax = (1 << kBits) - 1;  // biased codes [0, kQMax]
  static constexpr float kInvQMin = 1.0f / kQMin;
  static constexpr float kBiasRound = -kQMin + 0.5f;

  __quickreduce_device_inline__ CodecRangeSafeQ(int thread, int rank)
      : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                          float const (*v)[8]) {
    for (int k = 0; k < kRankAtoms; k++) {
      float const* x = v[k];
      // Signed extremes of the two blocks (even and odd values).
      uint32_t klo = 0, khi = 0;
      for (int i = 0; i < 4; i++) {
        klo = max(klo, magnitude_key(x[2 * i]));
        khi = max(khi, magnitude_key(x[2 * i + 1]));
      }
      for (int s = 1; s < kThreadGroupSize; s <<= 1) {
        klo = max(klo, static_cast<uint32_t>(__shfl_xor(klo, s)));
        khi = max(khi, static_cast<uint32_t>(__shfl_xor(khi, s)));
      }
      // The decoding scale is rounded to BF16 first and the encoder uses the
      // rounded value, so encoder and decoder agree.
      uint32_t const slo = f32_to_bf16_bits(key_value(klo) * kInvQMin);
      uint32_t const shi = f32_to_bf16_bits(key_value(khi) * kInvQMin);
      float const dlo = __uint_as_float(slo << 16);
      float const dhi = __uint_as_float(shi << 16);
      float const elo = dlo != 0.f ? __builtin_amdgcn_rcpf(dlo) : 0.f;
      float const ehi = dhi != 0.f ? __builtin_amdgcn_rcpf(dhi) : 0.f;

      // Biased codes, two per 32-bit lane as in CodecQ*.
      int32x4_t q;
      for (int i = 0; i < 4; i++) {
        uint32_t const ql = static_cast<uint32_t>(__builtin_amdgcn_fmed3f(
            fmaf(x[2 * i], elo, kBiasRound), 0.f, kQMax));
        uint32_t const qh = static_cast<uint32_t>(__builtin_amdgcn_fmed3f(
            fmaf(x[2 * i + 1], ehi, kBiasRound), 0.f, kQMax));
        q[i] = static_cast<int>(ql | (qh << 16));
      }

      uint8_t* atom_ptr =
          reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);
      if constexpr (kBits == 8) {
        int32x2_t qw;
        qw[0] = q[0] | (q[1] << 8);
        qw[1] = q[2] | (q[3] << 8);
        __builtin_nontemporal_store(
            qw, reinterpret_cast<int32x2_t*>(atom_ptr) + thread);
      } else if constexpr (kBits == 6) {
        uint32_t const q4w = (q[0] & 0x000F000F) | ((q[1] & 0x000F000F) << 4) |
                             ((q[2] & 0x000F000F) << 8) |
                             ((q[3] & 0x000F000F) << 12);
        uint16_t q2w = 0;
        int16_t const* tw = reinterpret_cast<int16_t const*>(&q);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          q2w |= (tw[i] >> 4) << (i * 2);
        }
        __builtin_nontemporal_store(
            q4w, reinterpret_cast<uint32_t*>(atom_ptr) + thread);
        __builtin_nontemporal_store(
            q2w,
            reinterpret_cast<uint16_t*>(atom_ptr + Layout::kRankTileQ2Offset) +
                thread);
      } else if constexpr (kBits == 4) {
        int const qw = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12);
        __builtin_nontemporal_store(
            qw, reinterpret_cast<int32_t*>(atom_ptr) + thread);
      } else {
        // Low 2 bits of value j at bits 2j of q2w, bit 2 at bit j of q1w.
        uint16_t q2w = 0;
        uint8_t q1w = 0;
        int16_t const* tw = reinterpret_cast<int16_t const*>(&q);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          q2w |= (tw[i] & 0x3) << (i * 2);
          q1w |= (tw[i] >> 2) << i;
        }
        __builtin_nontemporal_store(
            q2w, reinterpret_cast<uint16_t*>(atom_ptr) + thread);
        *(reinterpret_cast<uint8_t*>(atom_ptr + Layout::kRankTileQ1Offset) +
          thread) = q1w;
      }
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(static_cast<int>(slo | (shi << 16)),
                                    qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                          float (*v)[8]) {
    for (int k = 0; k < kRankAtoms; k++) {
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) +
                    (thread / 8);
      // p[i] holds the biased codes of values 2i (low 16 bits) and 2i + 1.
      uint32_t p[4];
      if constexpr (kBits == 8) {
        int32x2_t const qw = __builtin_nontemporal_load(
            reinterpret_cast<int32x2_t*>(atom_ptr) + thread);
        for (int i = 0; i < 4; i++) {
          p[i] =
              (static_cast<uint32_t>(qw[i / 2]) >> ((i % 2) * 8)) & 0x00FF00FFu;
        }
      } else if constexpr (kBits == 6) {
        uint32_t q4w = __builtin_nontemporal_load(
            reinterpret_cast<uint32_t*>(atom_ptr) + thread);
        uint32_t q2w = __builtin_nontemporal_load(
            reinterpret_cast<uint16_t*>(atom_ptr + Layout::kRankTileQ2Offset) +
            thread);
        for (int i = 0; i < 4; i++) {
          uint32_t const q2 = (q2w & 0x3u) | ((q2w & 0xCu) << 14);
          p[i] = (q4w & 0x000F000Fu) | (q2 << 4);
          q4w >>= 4;
          q2w >>= 4;
        }
      } else if constexpr (kBits == 4) {
        uint32_t const qw = __builtin_nontemporal_load(
            reinterpret_cast<uint32_t*>(atom_ptr) + thread);
        for (int i = 0; i < 4; i++) {
          p[i] = (qw >> (i * 4)) & 0x000F000Fu;
        }
      } else {
        uint32_t const q2w = __builtin_nontemporal_load(
            reinterpret_cast<uint16_t*>(atom_ptr) + thread);
        uint32_t const q1w =
            *(reinterpret_cast<uint8_t*>(atom_ptr + Layout::kRankTileQ1Offset) +
              thread);
        for (int i = 0; i < 4; i++) {
          uint32_t const lo =
              ((q2w >> (4 * i)) & 0x3u) | (((q1w >> (2 * i)) & 0x1u) << 2);
          uint32_t const hi = ((q2w >> (4 * i + 2)) & 0x3u) |
                              (((q1w >> (2 * i + 1)) & 0x1u) << 2);
          p[i] = lo | (hi << 16);
        }
      }
      uint32_t const qs =
          static_cast<uint32_t>(__builtin_nontemporal_load(qs_ptr));
      *recv_buffer += kRankBufferTileStride;

      float const dlo = __uint_as_float(qs << 16);
      float const dhi = __uint_as_float(qs & 0xFFFF0000u);
      float const nlo = dlo * kQMin, nhi = dhi * kQMin;
      for (int i = 0; i < 4; i++) {
        v[k][2 * i] = fmaf(float(p[i] & 0xFFFFu), dlo, nlo);
        v[k][2 * i + 1] = fmaf(float(p[i] >> 16), dhi, nhi);
      }
    }
  }
};

template <typename T, int ws>
using CodecRangeSafeQ8 = CodecRangeSafeQ<T, ws, 8, CodecQ8<T, ws>>;
template <typename T, int ws>
using CodecRangeSafeQ6 = CodecRangeSafeQ<T, ws, 6, CodecQ6<T, ws>>;
template <typename T, int ws>
using CodecRangeSafeQ4 = CodecRangeSafeQ<T, ws, 4, CodecQ4<T, ws>>;
template <typename T, int ws>
using CodecRangeSafeQ3 = CodecRangeSafeQ<T, ws, 3, CodecQ3<T, ws>>;

// Twoshot All Reduce with a range-safe codec: the same protocol as
// AllReduceTwoshot, with codec values and partial sums in FP32.
template <typename T, class Codec>
struct AllReduceTwoshotRangeSafe {
  static_assert(std::is_same<T, nv_bfloat16>::value);

  static constexpr int kWorldSize = Codec::kWorldSize;
  static constexpr int kRankAtoms = Codec::kRankAtoms;

  __device__ static void run(
      T const* __restrict__ input, T* __restrict__ output,
      uint32_t const N,                    // number of elements
      int const block,                     // block index
      int const rank,                      // rank index
      uint8_t** __restrict__ buffer_list,  // communication buffers
      uint32_t const data_offset,          // offset to start of the data buffer
      uint32_t flag_color, int64_t data_size_per_phase) {
    // Topology
    int thread = threadIdx.x + threadIdx.y * kWavefront;
    uint8_t* rank_buffer = buffer_list[rank];
    Codec codec(thread, rank);
    int block_id = blockIdx.x;
    // --------------------------------------------------------
    // Read input into registers
    int32x4_t tA[kAtoms];

    BufferResource src_buffer(const_cast<T*>(input), N * sizeof(T));
    uint32_t src_offset = block * kTileSize + thread * sizeof(int32x4_t);

    for (int i = 0; i < kAtoms; i++) {
      tA[i] = buffer_load_dwordx4(src_buffer.descriptor, src_offset, 0, 0);
      src_offset += kAtomStride * sizeof(int32x4_t);
    }

    // --------------------------------------------------------
    // Phase-1A: Write segment data into the communication buffer of the target
    // rank responsible for this segment.
    uint32_t comm_data0_offset =
        data_offset + block_id * Codec::kTransmittedTileSize;
    uint32_t comm_data1_offset = data_size_per_phase + comm_data0_offset;

    uint32_t comm_flags0_offset = block_id * (kWorldSize * sizeof(uint32_t));
    uint32_t comm_flags1_offset = (data_offset / 2) + comm_flags0_offset;

    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data0_offset +
                                       rank * Codec::kRankTransmittedTileSize);
      float v[kRankAtoms][8];
      for (int k = 0; k < kRankAtoms; k++) {
        bf16x8_to_f32(tA[r * kRankAtoms + k], v[k]);
      }
      codec.send(send_buffer, v);
    }

    __syncthreads();
    if (thread < kWorldSize) {
      int r = thread;
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(
          buffer_list[r] + comm_flags0_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }
    // --------------------------------------------------------
    // Phase-1B: Reduce the segment data from the communication buffers.
    float tR[kRankAtoms][8] = {};
    {
      // Read the data from the communication buffer.
      int32x4_t* recv_buffer =
          reinterpret_cast<int32x4_t*>(rank_buffer + comm_data0_offset);
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(rank_buffer + comm_flags0_offset);

      for (int r = 0; r < kWorldSize; r++) {
        // Wait for the flags to be set.
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();

        float v[kRankAtoms][8];
        codec.recv(&recv_buffer, v);
        for (int k = 0; k < kRankAtoms; k++) {
          for (int j = 0; j < 8; j++) tR[k][j] += v[k][j];
        }
      }
    }

    // Phase-2: Write the reduced segment to every other rank
    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data1_offset +
                                       rank * Codec::kRankTransmittedTileSize);
      codec.send(send_buffer, tR);
    }

    __syncthreads();
    if (thread < kWorldSize) {
      int r = thread;
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(
          buffer_list[r] + comm_flags1_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }

    // Phase-2: Read the gather segments from the rank's communication buffer.
    {
      // Read the data from the communication buffer.
      int32x4_t* recv_buffer =
          reinterpret_cast<int32x4_t*>(rank_buffer + comm_data1_offset);
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(rank_buffer + comm_flags1_offset);

      for (int r = 0; r < kWorldSize; r++) {
        // Wait for the flags to be set.
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();

        // Gather all reduced and final rank segments into tA.
        float v[kRankAtoms][8];
        codec.recv(&recv_buffer, v);
        for (int k = 0; k < kRankAtoms; k++) {
          tA[r * kRankAtoms + k] = f32_to_bf16x8(v[k]);
        }
      }
    }

    // --------------------------------------------------------
    // Write the result to output.
    BufferResource dst_buffer(output, N * sizeof(T));
    uint32_t dst_offset = block * kTileSize + thread * sizeof(int32x4_t);

    for (int i = 0; i < kAtoms; i++) {
      buffer_store_dwordx4(tA[i], dst_buffer.descriptor, dst_offset, 0, 0);
      dst_offset += kAtomStride * sizeof(int32x4_t);
    }
  }
};

}  // namespace quickreduce