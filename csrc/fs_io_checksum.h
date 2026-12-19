// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <errno.h>
#include <sys/xattr.h>

#include <array>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
  #include <nmmintrin.h>
#endif

// Extended attribute holding a block's CRC32C as four big-endian bytes. Must
// match CHECKSUM_XATTR in vllm/v1/kv_offload/tiering/fs/checksum.py.
constexpr const char* kChecksumXattr = "user.vllm.kv_crc32c";
constexpr size_t kChecksumSize = 4;

// errno of fgetxattr when the attribute is absent.
#if defined(__APPLE__)
constexpr int kXattrAbsentErrno = ENOATTR;
#else
constexpr int kXattrAbsentErrno = ENODATA;
#endif

// Returned by verify_checksum for a mismatch; distinct from any errno.
constexpr int kChecksumMismatch = -1;

namespace {

// CRC32C (Castagnoli) polynomial, bit-reflected.
constexpr uint32_t kCrc32cPolyReflected = 0x82F63B78;

constexpr std::array<uint32_t, 256> kCrc32cTable = [] {
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t crc = i;
    for (int bit = 0; bit < 8; bit++) {
      crc = (crc & 1) ? (crc >> 1) ^ kCrc32cPolyReflected : crc >> 1;
    }
    table[i] = crc;
  }
  return table;
}();

inline uint32_t crc32c_update_sw(uint32_t crc, const uint8_t* data,
                                 size_t size) {
  for (size_t i = 0; i < size; i++) {
    crc = kCrc32cTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
  }
  return crc;
}

#if defined(__x86_64__)
__attribute__((target("sse4.2"))) inline uint32_t crc32c_update_hw(
    uint32_t crc, const uint8_t* data, size_t size) {
  uint64_t crc64 = crc;
  for (; size >= 8; data += 8, size -= 8) {
    uint64_t word;
    std::memcpy(&word, data, sizeof(word));
    crc64 = _mm_crc32_u64(crc64, word);
  }
  crc = static_cast<uint32_t>(crc64);
  for (; size > 0; data++, size--) {
    crc = _mm_crc32_u8(crc, *data);
  }
  return crc;
}

inline bool has_crc32c_hw() { return __builtin_cpu_supports("sse4.2"); }
#endif

// Must match crc32c in vllm/v1/kv_offload/tiering/fs/checksum.py.
inline uint32_t crc32c(const char* data, size_t size) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(data);
#if defined(__x86_64__)
  static const bool use_hw = has_crc32c_hw();
  if (use_hw) {
    return ~crc32c_update_hw(0xFFFFFFFF, bytes, size);
  }
#endif
  return ~crc32c_update_sw(0xFFFFFFFF, bytes, size);
}

inline int set_checksum_xattr(int fd, uint32_t crc) {
  const unsigned char value[kChecksumSize] = {
      static_cast<unsigned char>(crc >> 24),
      static_cast<unsigned char>(crc >> 16),
      static_cast<unsigned char>(crc >> 8), static_cast<unsigned char>(crc)};
#if defined(__APPLE__)
  return fsetxattr(fd, kChecksumXattr, value, kChecksumSize, 0, 0);
#else
  return fsetxattr(fd, kChecksumXattr, value, kChecksumSize, 0);
#endif
}

// Returns 0 if `data` matches the CRC32C recorded on `fd` or none is recorded,
// kChecksumMismatch on a mismatch, or the errno of a failed lookup.
inline int verify_checksum(int fd, const char* data, size_t size) {
  unsigned char value[kChecksumSize];
#if defined(__APPLE__)
  const ssize_t len = fgetxattr(fd, kChecksumXattr, value, kChecksumSize, 0, 0);
#else
  const ssize_t len = fgetxattr(fd, kChecksumXattr, value, kChecksumSize);
#endif
  if (len < 0) {
    if (errno == kXattrAbsentErrno) {
      return 0;
    }
    // ERANGE: the record is larger than a checksum.
    return errno == ERANGE ? kChecksumMismatch : errno;
  }
  if (len != static_cast<ssize_t>(kChecksumSize)) {
    return kChecksumMismatch;
  }
  const uint32_t expected = (static_cast<uint32_t>(value[0]) << 24) |
                            (static_cast<uint32_t>(value[1]) << 16) |
                            (static_cast<uint32_t>(value[2]) << 8) |
                            static_cast<uint32_t>(value[3]);
  return crc32c(data, size) == expected ? 0 : kChecksumMismatch;
}

}  // namespace
