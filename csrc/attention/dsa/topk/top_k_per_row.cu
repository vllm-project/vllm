#include "core/cuda_compat.h"
#include "dispatch_utils.h"
#include "torch_utils.h"

#include <torch/csrc/stable/macros.h>

#include <cstring>

#ifndef USE_ROCM
  #include <cub/cub.cuh>
#else
  #include <hipcub/hipcub.hpp>
#endif

namespace vllm {

// Order-preserving key of a logit: a smaller key is a larger logit, +0 ranks
// above -0. With canonicalNaN, every NaN (either sign, any payload) gets key 0,
// above +inf, so NaNs tie with each other and rank as the largest values, as
// in torch.sort and torch.topk.
template <bool canonicalNaN = false>
static inline __device__ uint32_t orderedKey(float x) {
  uint32_t bits = __float_as_uint(x);
  if constexpr (canonicalNaN) {
    if ((bits & 0x7fffffff) > 0x7f800000) return 0;
  }
  return (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
}

template <int step, bool canonicalNaN = false>
static inline __device__ uint32_t extractBinIdx(float x) {
  if constexpr (step == 0) {
    if constexpr (canonicalNaN) {
      // Bin 0 holds only FP16 NaNs. Send every NaN there explicitly, in step
      // with orderedKey, rather than relying on how the FP16 conversion
      // treats a NaN's sign.
      if ((__float_as_uint(x) & 0x7fffffff) > 0x7f800000) return 0;
    }
    __half hx = __float2half(x);
    uint16_t bits = __half_as_ushort(hx);
    bits = (bits & 0x8000) ? bits : ~bits & 0x7fff;
    return bits >> 5;
  } else {
    const uint32_t bits = orderedKey<canonicalNaN>(x);

    if constexpr (step == 1) {
      return bits >> 21;
    } else if constexpr (step == 2) {
      return (bits >> 10) & 0x7ff;
    } else if constexpr (step == 3) {
      return bits & 0x3ff;
    }
  }
}

template <int shift, bool canonicalNaN = false>
static inline __device__ bool isPartialMatch(float x, uint32_t pattern) {
  if constexpr (shift == 0) {
    return true;
  }
  const uint32_t bits = orderedKey<canonicalNaN>(x);
  return (bits ^ pattern) >> shift == 0;
}

/**
 * Map a Func over the input data, using vectorized load instructions if
 * possible.
 *
 * @tparam T element type
 * @tparam IdxT indexing type
 * @tparam Func void (T x, IdxT idx)
 *
 * @param thread_rank rank of the calling thread among all participating threads
 * @param num_threads number of the threads that participate in processing
 * @param in the input data
 * @param len the number of elements to read
 * @param f the lambda taking two arguments (T x, IdxT idx)
 */
template <typename T, typename idxT, typename Func>
__device__ void vectorized_process(size_t thread_rank, size_t num_threads,
                                   const T* in, idxT len, Func f) {
  // Use dynamic WARP_SIZE from cuda_compat.h to support both
  // Wave64 (MI300X/gfx942) and Wave32 (Strix Halo/gfx1151) architectures
  constexpr int kWarpSize = WARP_SIZE;
  using WideT = float4;
  if constexpr (sizeof(T) >= sizeof(WideT)) {
    for (idxT i = thread_rank; i < len; i += num_threads) {
      f(in[i], i);
    }
  } else {
    static_assert(sizeof(WideT) % sizeof(T) == 0);
    constexpr int items_per_scalar = sizeof(WideT) / sizeof(T);
    // TODO: it's UB
    union {
      WideT scalar;
      T array[items_per_scalar];
    } wide;

    int skip_cnt =
        (reinterpret_cast<size_t>(in) % sizeof(WideT))
            ? ((sizeof(WideT) - reinterpret_cast<size_t>(in) % sizeof(WideT)) /
               sizeof(T))
            : 0;
    if (skip_cnt > len) {
      skip_cnt = len;
    }
    const WideT* in_cast = reinterpret_cast<decltype(in_cast)>(in + skip_cnt);
    const idxT len_cast = (len - skip_cnt) / items_per_scalar;

    for (idxT i = thread_rank; i < len_cast; i += num_threads) {
      wide.scalar = in_cast[i];
      const idxT real_i = skip_cnt + i * items_per_scalar;
#pragma unroll
      for (int j = 0; j < items_per_scalar; ++j) {
        f(wide.array[j], real_i + j);
      }
    }

    static_assert(kWarpSize >= items_per_scalar);
    // and because items_per_scalar > skip_cnt, kWarpSize > skip_cnt
    // no need to use loop
    if (thread_rank < skip_cnt) {
      f(in[thread_rank], thread_rank);
    }
    // because len_cast = (len - skip_cnt) / items_per_scalar,
    // len_cast * items_per_scalar + items_per_scalar > len - skip_cnt;
    // and so
    // len - (skip_cnt + len_cast * items_per_scalar) < items_per_scalar <=
    // kWarpSize no need to use loop
    const idxT remain_i = skip_cnt + len_cast * items_per_scalar + thread_rank;
    if (remain_i < len) {
      f(in[remain_i], remain_i);
    }
  }
}

template <int step, int kNumThreadsPerBlock, int kNumBins, int kNumFinalItems,
          bool multipleBlocksPerRow, bool mergeBlocks,
          bool useTopK512Optimization, typename SmemFinalType,
          typename SmemOutputType, bool deterministic = false>
__device__ bool processHistogramStep(
    const int* indices, const float* logits, int rowEnd, uint32_t& logitPattern,
    int& thresholdBinIdx, SmemOutputType& smemOutput, int* smemThresholdBinIdx,
    int* smemFinalDstIdx, int* smemFinalBinSize, int* smemFoundTopKValues,
    SmemFinalType& smemFinal, int stride1, int rowStart, int topK,
    int* smemThresholdPrefix = nullptr, uint32_t* rowBitmap = nullptr) {
  // Clear the histogram.
#pragma unroll
  for (int idx = threadIdx.x; idx < kNumBins; idx += kNumThreadsPerBlock) {
    smemFinal.histo.data[idx] = 0;
  }

  // Make sure the histogram is ready.
  __syncthreads();

  // Update pattern
  constexpr auto patternShift = step < 2 ? 0 : step == 2 ? 21 : 10;
  if constexpr (step == 2) {
    logitPattern = static_cast<uint32_t>(thresholdBinIdx & 0x7ff)
                   << patternShift;
  } else if constexpr (step == 3) {
    logitPattern |= static_cast<uint32_t>(thresholdBinIdx & 0x7ff)
                    << patternShift;
  }

  int negativeInfinityCount = 0;
  auto distributeToBins = [&](float logit, int /* idx */ = 0) {
    if (isPartialMatch<patternShift, deterministic>(logit, logitPattern)) {
      uint32_t binIdx = extractBinIdx<step, deterministic>(logit);
      if (useTopK512Optimization && __float_as_uint(logit) == 0xff800000u) {
        ++negativeInfinityCount;
      } else {
        atomicAdd(&smemFinal.histo.data[binIdx], 1);
      }
    }
  };

  // Distribute the elements to the histogram bins.
  if (stride1 == 1) {
    vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart,
                       rowEnd - rowStart, distributeToBins);
  } else {
    for (int idx = rowStart + threadIdx.x; idx < rowEnd;
         idx += kNumThreadsPerBlock) {
      float logit = logits[idx * stride1];
      distributeToBins(logit, idx);
    }
  }
  if constexpr (useTopK512Optimization) {
    if (negativeInfinityCount > 0) {
      const auto bin = extractBinIdx<step>(-INFINITY);
      atomicAdd(&smemFinal.histo.data[bin], negativeInfinityCount);
    }
  }
  // Make sure the histogram is ready.
  __syncthreads();

  // Reads the value of the starting position in the smemOutput array
  const int lastValue = smemFoundTopKValues[0];

  // Find the threshold bin: each thread owns kBinsPerThread consecutive bins,
  // so a single block scan gives every bin's prefix sum. The prefix sums are
  // written back over the counts (step 3 hands out slots from them).
  {
    constexpr int kBinsPerThread = kNumBins / kNumThreadsPerBlock;
    static_assert(kNumBins % kNumThreadsPerBlock == 0);
    int binCounts[kBinsPerThread];
    int threadSum = 0;
#pragma unroll
    for (int e = 0; e < kBinsPerThread; ++e) {
      binCounts[e] = smemFinal.histo.data[threadIdx.x * kBinsPerThread + e];
      threadSum += binCounts[e];
    }
    int prefixSum;
    using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
    Scan(smemFinal.histo.scan).ExclusiveSum(threadSum, prefixSum);
    prefixSum += lastValue;
#pragma unroll
    for (int e = 0; e < kBinsPerThread; ++e) {
      const int idx = threadIdx.x * kBinsPerThread + e;
      const int nextPrefixSum = prefixSum + binCounts[e];
      smemFinal.histo.data[idx] = prefixSum;
      if (prefixSum < topK && nextPrefixSum >= topK) {
        smemThresholdBinIdx[0] = idx;
        smemFinalBinSize[0] = binCounts[e];
        if constexpr (deterministic) {
          // Elements in the bins above the threshold bin.
          smemThresholdPrefix[0] = prefixSum;
        }
      }
      prefixSum = nextPrefixSum;
    }
  }

  // Make sure the data is in shared memory.
  __syncthreads();

  // The threshold bin.
  thresholdBinIdx = smemThresholdBinIdx[0];
  // Resolve a -inf cutoff with exact tie emission, keeping sort padding out.
  const bool finalBinFits =
      smemFinalBinSize[0] <= kNumFinalItems &&
      !(useTopK512Optimization && step < 3 &&
        isPartialMatch<patternShift>(-INFINITY, logitPattern) &&
        thresholdBinIdx == extractBinIdx<step>(-INFINITY));

  if constexpr (deterministic) {
    // No output slots are handed out here: the selection is emitted later in
    // index order. Count the elements above the threshold bin instead of
    // writing them, and gather the threshold bin for the final pass.
    if ((step == 0 && finalBinFits) || step >= 1) {
      if (threadIdx.x == 0) smemFoundTopKValues[0] = smemThresholdPrefix[0];
    }
    if constexpr (step == 0) {
      if (finalBinFits && rowBitmap != nullptr) {
        // Mark the columns above the threshold bin in the row bitmap and
        // gather the threshold bin with its columns (row-local); emitBitmap
        // resolves the bin and writes the selection in column order.
        // markBin returns 1 for a column above the bin.
        auto markBin = [&](float logit, int col) -> uint32_t {
          const int binIdx = extractBinIdx<0, true>(logit);
          if (binIdx == thresholdBinIdx) {
            // Store the key: the final step only compares keys.
            const int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
            smemFinal.items.logits[dstIdx] =
                __uint_as_float(orderedKey<true>(logit));
            smemFinal.items.indices[dstIdx] = col;
          }
          return binIdx < thresholdBinIdx;
        };
        // ORs the mask of 32 columns starting at col into the bitmap.
        auto setBits = [&](int col, uint32_t mask) {
          const int shift = col & 31;
          atomicOr(&rowBitmap[col >> 5], mask << shift);
          if (shift != 0 && (mask >> (32 - shift)) != 0) {
            atomicOr(&rowBitmap[(col >> 5) + 1], mask >> (32 - shift));
          }
        };
        const int rowLen = rowEnd - rowStart;
        // The loops below step in groups of 32 threads, so every lane of a
        // group runs the same iterations and can exchange its marks.
        const int lane = threadIdx.x & 31;
        if (stride1 == 1) {
          // float4 loads as in vectorized_process; each group of 8 lanes
          // covers 32 consecutive columns and sets them with one atomicOr.
          const float* row = logits + rowStart;
          const int misalign = reinterpret_cast<uintptr_t>(row) % 16;
          const int head = min(rowLen, misalign ? (16 - misalign) / 4 : 0);
          const int numVecs = (rowLen - head) / 4;
          const float4* rowVecs = reinterpret_cast<const float4*>(row + head);
          for (int base = threadIdx.x - lane; base < numVecs;
               base += kNumThreadsPerBlock) {
            const int i = base + lane;
            const int col = head + 4 * i;
            uint32_t nibble = 0;
            if (i < numVecs) {
              const float4 v = rowVecs[i];
              nibble = markBin(v.x, col) | markBin(v.y, col + 1) << 1 |
                       markBin(v.z, col + 2) << 2 | markBin(v.w, col + 3) << 3;
            }
            uint32_t mask = nibble << (4 * (lane & 7));
            mask |= VLLM_SHFL_XOR_SYNC(mask, 1);
            mask |= VLLM_SHFL_XOR_SYNC(mask, 2);
            mask |= VLLM_SHFL_XOR_SYNC(mask, 4);
            if ((lane & 7) == 0 && mask != 0) setBits(col, mask);
          }
          // The unaligned head and the tail (fewer than 4 columns each).
          int col = threadIdx.x < head
                        ? threadIdx.x
                        : head + 4 * numVecs + threadIdx.x - head;
          if (threadIdx.x < head + 3 && col < rowLen &&
              markBin(row[col], col)) {
            atomicOr(&rowBitmap[col >> 5], 1u << (col & 31));
          }
        } else {
          for (int base = threadIdx.x - lane; base < rowLen;
               base += kNumThreadsPerBlock) {
            const int col = base + lane;
            const bool above =
                col < rowLen &&
                markBin(logits[static_cast<int64_t>(rowStart + col) * stride1],
                        col);
            const uint32_t mask = VLLM_BALLOT_SYNC_32(0xffffffffu, above);
            if (lane == 0 && mask != 0) setBits(base, mask);
          }
        }
        __syncthreads();
        return false;
      }
    }
    if constexpr (step < 3) {
      if (finalBinFits) {
        auto gatherBin = [&](float logit, int idx) {
          if (isPartialMatch<patternShift, true>(logit, logitPattern) &&
              extractBinIdx<step, true>(logit) == thresholdBinIdx) {
            int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
            smemFinal.items.logits[dstIdx] = logit;
          }
        };
        if (stride1 == 1) {
          vectorized_process(threadIdx.x, kNumThreadsPerBlock,
                             logits + rowStart, rowEnd - rowStart, gatherBin);
        } else {
          for (int idx = rowStart + threadIdx.x; idx < rowEnd;
               idx += kNumThreadsPerBlock) {
            gatherBin(logits[idx * stride1], idx);
          }
        }
      }
    }
    __syncthreads();
    return !finalBinFits;
  }

  // The strided loop below passes absolute columns, vectorized_process
  // row-local ones.
  const int colOffset = stride1 == 1 ? rowStart : 0;
  auto processBins = [&](float logit, int idx) {
    if (isPartialMatch<patternShift>(logit, logitPattern)) {
      uint32_t binIdx = extractBinIdx<step>(logit);
      // Only write elements with binIdx < thresholdBinIdx when:
      // 1. This is step 0 and the threshold bin is small enough (no step 1)
      // 2. This is step >= 1 (where pattern matching filters correctly)
      // This prevents duplicates when step 0 and step 1 both run.
      bool shouldWriteDirectly = (step == 0 && finalBinFits) || (step >= 1);
      if (binIdx < thresholdBinIdx && shouldWriteDirectly) {
        // The element is part of the top-k selection
        int dstIdx = atomicAdd(&smemFoundTopKValues[0], 1);

        if constexpr (mergeBlocks) {
          smemOutput[dstIdx] = indices[idx];
        } else if constexpr (multipleBlocksPerRow) {
          smemOutput[dstIdx] = idx + colOffset;
          reinterpret_cast<float*>(smemOutput + topK)[dstIdx] = logit;
        } else {
          smemOutput[dstIdx] = idx;
        }
      }
      if constexpr (step < 3) {
        // Only fill the final items for sorting if the threshold bin fits
        if (binIdx == thresholdBinIdx && finalBinFits) {
          int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
          smemFinal.items.logits[dstIdx] = logit;
          if constexpr (mergeBlocks) {
            smemFinal.items.indices[dstIdx] = indices[idx];
          } else if constexpr (multipleBlocksPerRow) {
            smemFinal.items.indices[dstIdx] = idx + colOffset;
          } else {
            smemFinal.items.indices[dstIdx] = idx;
          }
        }
      } else {
        if (binIdx == thresholdBinIdx) {
          // The elements in the threshold bin share the same 32 bits at step 3
          int dstIdx = atomicAdd(&smemFinal.histo.data[binIdx], 1);
          if (dstIdx < topK) {
            if constexpr (mergeBlocks) {
              smemOutput[dstIdx] = indices[idx];
            } else if constexpr (multipleBlocksPerRow) {
              smemOutput[dstIdx] = idx + colOffset;
              reinterpret_cast<float*>(smemOutput + topK)[dstIdx] = logit;
            } else {
              smemOutput[dstIdx] = idx;
            }
          }
        }
      }
    }
  };

  if (stride1 == 1) {
    vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart,
                       rowEnd - rowStart, processBins);
  } else {
    for (int idx = rowStart + threadIdx.x; idx < rowEnd;
         idx += kNumThreadsPerBlock) {
      float logit = logits[idx * stride1];
      processBins(logit, idx);
    }
  }

  // Make sure the elements are in shared memory.
  __syncthreads();

  // Check if we should continue to next step
  return !finalBinFits;
}

struct ColumnIndex {
  __device__ int operator()(int column) const { return column; }
};

// Key of a logit in the deterministic path, the same order the histogram
// steps use: a smaller key is a larger logit, every NaN ties above +inf.
static inline __device__ uint32_t rankKey(float x) {
  return orderedKey<true>(x);
}

// The k-th key is the need-th largest of the numItems gathered items (the
// threshold bin): writes it to smemKthKey and the number of items equal to it
// that are taken to smemTiesTaken. With kKeepItems the items are still in
// smemFinal afterwards.
template <int kNumThreadsPerBlock, int kNumFinalItems, bool useRadixSort,
          bool kKeepItems, bool kItemsAreKeys, typename SmemFinalType>
static __device__ void findKthKey(int numItems, int need,
                                  SmemFinalType& smemFinal,
                                  uint32_t* smemKthKey, int* smemTiesTaken) {
  auto itemKey = [&](int i) {
    return kItemsAreKeys ? __float_as_uint(smemFinal.items.logits[i])
                         : rankKey(smemFinal.items.logits[i]);
  };
  bool radixDone = false;
  if constexpr (useRadixSort) {
    if (numItems > 128) {
      radixDone = true;
      using KeySort = cub::BlockRadixSort<uint32_t, kNumThreadsPerBlock,
                                          kNumFinalItems / kNumThreadsPerBlock>;
      constexpr int kPer = kNumFinalItems / kNumThreadsPerBlock;
      uint32_t keys[kPer];
      float keptLogits[kKeepItems ? kPer : 1];
      int keptCols[kKeepItems ? kPer : 1];
#pragma unroll
      for (int ii = 0; ii < kPer; ++ii) {
        const int src = threadIdx.x * kPer + ii;
        keys[ii] = src < numItems ? itemKey(src) : 0xffffffffu;
        if constexpr (kKeepItems) {
          if (src < numItems) {
            keptLogits[ii] = smemFinal.items.logits[src];
            keptCols[ii] = smemFinal.items.indices[src];
          }
        }
      }
      __syncthreads();
      // Ascending key = descending logit; only the need-th one matters.
      static_assert(sizeof(typename KeySort::TempStorage) <=
                    sizeof(SmemFinalType));
      KeySort(*reinterpret_cast<typename KeySort::TempStorage*>(&smemFinal))
          .SortBlockedToStriped(keys);
#pragma unroll
      for (int ii = 0; ii < kPer; ++ii) {
        if (ii * kNumThreadsPerBlock + threadIdx.x == need - 1) {
          smemKthKey[0] = keys[ii];
        }
      }
      if (threadIdx.x == 0) smemTiesTaken[0] = 0;
      __syncthreads();
      if constexpr (kKeepItems) {
        // The sort used the items' storage: put them back.
#pragma unroll
        for (int ii = 0; ii < kPer; ++ii) {
          const int src = threadIdx.x * kPer + ii;
          if (src < numItems) {
            smemFinal.items.logits[src] = keptLogits[ii];
            smemFinal.items.indices[src] = keptCols[ii];
          }
        }
      }
      const uint32_t kth = smemKthKey[0];
      int above = 0;
#pragma unroll
      for (int ii = 0; ii < kPer; ++ii) above += keys[ii] < kth;
      // Integer counts: the sum does not depend on arrival order.
      if (above) atomicAdd(&smemTiesTaken[0], above);
      __syncthreads();
      if (threadIdx.x == 0) smemTiesTaken[0] = need - smemTiesTaken[0];
    }
  }
  if (!radixDone) {
    for (int i = threadIdx.x; i < numItems; i += kNumThreadsPerBlock) {
      const uint32_t key = itemKey(i);
      int greater = 0, notLess = 0;
      for (int j = 0; j < numItems; j++) {
        const uint32_t other = itemKey(j);
        greater += other < key;
        notLess += other <= key;
      }
      if (greater < need && notLess >= need) {
        // Every item with this key writes the same values.
        smemKthKey[0] = key;
        smemTiesTaken[0] = need - greater;
      }
    }
  }
}

// Deterministic final pass (CUDA kernels). The histogram steps only
// locate the k-th key; this finds it exactly, then emits every element above
// it plus the lowest-index elements tied with it, in ascending index order:
// output slots come from a block prefix sum in index order, not from atomics,
// so the result depends only on the logits. Columns are written through
// indexMap, as in the sorting path.
template <int kNumThreadsPerBlock, int kNumFinalItems, bool useRadixSort,
          bool multipleBlocksPerRow, bool mergeBlocks, typename SmemFinalType,
          typename IndexMap>
static __device__ void emitOrdered(const int* indices, const float* logits,
                                   int rowStart, int rowEnd, int* outIndices,
                                   float* outLogits, int stride1, int topK,
                                   uint32_t logitPattern, int thresholdBinIdx,
                                   bool reachedStep3, SmemFinalType& smemFinal,
                                   int* smemFoundTopKValues,
                                   int* smemFinalDstIdx, uint32_t* smemKthKey,
                                   int* smemTiesTaken, int* smemEmitted,
                                   IndexMap indexMap) {
  const int found = smemFoundTopKValues[0];
  if (reachedStep3) {
    // Step 3 resolved all 32 bits: the threshold bin is the k-th key.
    if (threadIdx.x == 0) {
      smemKthKey[0] = logitPattern | static_cast<uint32_t>(thresholdBinIdx);
      smemTiesTaken[0] = topK - found;
    }
  } else {
    // The k-th key is the need-th largest item of the threshold bin.
    findKthKey<kNumThreadsPerBlock, kNumFinalItems, useRadixSort, false, false>(
        smemFinalDstIdx[0], topK - found, smemFinal, smemKthKey, smemTiesTaken);
  }
  if (threadIdx.x == 0) {
    smemEmitted[0] = 0;  // elements above the k-th key emitted so far
    smemEmitted[1] = 0;  // elements tied with it seen so far
  }
  __syncthreads();
  const uint32_t kth = smemKthKey[0];
  const int ties = smemTiesTaken[0];
  const int rowLen = rowEnd - rowStart;

  // Eight contiguous columns per thread per step; one prefix sum per step
  // gives every selected column its output slot in index order.
  constexpr int kPer = 8;
  const float* rowLogits = logits + static_cast<int64_t>(rowStart) * stride1;
  auto load = [&](int j) {
    return stride1 == 1 ? rowLogits[j]
                        : rowLogits[static_cast<int64_t>(j) * stride1];
  };
  const bool vectorized =
      stride1 == 1 && (reinterpret_cast<uintptr_t>(rowLogits) & 15) == 0;
  // A split block emits absolute columns with their logits; the merge emits
  // the candidates' original columns. Split blocks cover contiguous chunks in
  // order, so candidate positions in the merge follow column order too. Final
  // outputs (a single-block row, the merge) go through indexMap, split-block
  // candidates do not, as in the sorting path.
  auto emit = [&](int slot, int j) {
    if constexpr (mergeBlocks) {
      outIndices[slot] = indexMap(indices[j]);
    } else if constexpr (multipleBlocksPerRow) {
      outIndices[slot] = rowStart + j;
      outLogits[slot] = load(j);  // cached: read just above
    } else {
      outIndices[slot] = indexMap(j);
    }
  };
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
  auto& scanStorage =
      *reinterpret_cast<typename Scan::TempStorage*>(&smemFinal);
  // Running totals: the scan's block aggregate is known to every thread.
  int aboveDone = 0;  // columns above the k-th key
  int tiesSeen = 0;   // columns equal to it
  for (int base = 0; base < rowLen; base += kNumThreadsPerBlock * kPer) {
    if (aboveDone + min(tiesSeen, ties) >= topK) break;
    const int j0 = base + threadIdx.x * kPer;
    float v[kPer];
    if (vectorized && j0 + kPer <= rowLen) {
      const float4 lo = *reinterpret_cast<const float4*>(rowLogits + j0);
      const float4 hi = *reinterpret_cast<const float4*>(rowLogits + j0 + 4);
      v[0] = lo.x, v[1] = lo.y, v[2] = lo.z, v[3] = lo.w;
      v[4] = hi.x, v[5] = hi.y, v[6] = hi.z, v[7] = hi.w;
    } else {
#pragma unroll
      for (int e = 0; e < kPer; ++e)
        v[e] = j0 + e < rowLen ? load(j0 + e) : 0.f;
    }
    // 2 bits per column: 1 above the k-th key, 2 equal to it.
    int cls = 0;
    int counts = 0;  // above in the low 16 bits, ties in the high 16 bits
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
      if (j0 + e < rowLen) {
        const uint32_t key = rankKey(v[e]);
        if (key < kth) {
          cls |= 1 << (2 * e);
          counts += 1;
        } else if (key == kth) {
          cls |= 2 << (2 * e);
          counts += 1 << 16;
        }
      }
    }
    int offset, total;
    Scan(scanStorage).ExclusiveSum(counts, offset, total);
    int above = aboveDone + (offset & 0xffff);
    int tie = tiesSeen + (offset >> 16);
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
      const int k = (cls >> (2 * e)) & 3;
      if (k == 1) {
        const int slot = above + min(tie, ties);
        if (slot < topK) emit(slot, j0 + e);
        ++above;
      } else if (k == 2) {
        if (tie < ties && above + tie < topK) emit(above + tie, j0 + e);
        ++tie;
      }
    }
    aboveDone += total & 0xffff;
    tiesSeen += total >> 16;
    __syncthreads();  // before the scan storage is reused
  }
  // The histogram steps and this pass rank by the same key, so a row longer
  // than topK fills every slot.
}

// Deterministic final step when step 0's threshold bin fits and the row fits
// in the shared-memory bitmap: the columns above the bin are already marked.
// Resolve the bin, mark the items above the k-th key plus the lowest-column
// items equal to it, then write the marked columns in order: one prefix sum
// over the bitmap's popcounts, no further read of the row.
template <int kNumThreadsPerBlock, int kNumFinalItems, bool useRadixSort,
          bool multipleBlocksPerRow, bool mergeBlocks, typename SmemFinalType,
          typename IndexMap>
static __device__ void emitBitmap(const int* indices, const float* logits,
                                  int rowStart, int rowEnd, int* outIndices,
                                  float* outLogits, int stride1, int topK,
                                  uint32_t* rowBitmap, SmemFinalType& smemFinal,
                                  int* smemFoundTopKValues,
                                  int* smemFinalDstIdx, uint32_t* smemKthKey,
                                  int* smemTiesTaken, IndexMap indexMap) {
  // The gathered items hold keys (see processHistogramStep) and arrive in
  // any order; ties are broken by column.
  const uint32_t* itemKeys =
      reinterpret_cast<const uint32_t*>(smemFinal.items.logits);
  const int* itemCols = smemFinal.items.indices;
  const int numItems = smemFinalDstIdx[0];
  const int need = topK - smemFoundTopKValues[0];
  if (!useRadixSort || numItems <= 128) {
    // Take each item whose rank by (key, column) is below need.
    for (int i = threadIdx.x; i < numItems; i += kNumThreadsPerBlock) {
      const uint32_t key = itemKeys[i];
      const int col = itemCols[i];
      int rank = 0;
      for (int j = 0; j < numItems; j++) {
        const uint32_t other = itemKeys[j];
        rank += other < key;
        if (other == key) rank += itemCols[j] < col;
      }
      if (rank < need) atomicOr(&rowBitmap[col >> 5], 1u << (col & 31));
    }
  } else {
    findKthKey<kNumThreadsPerBlock, kNumFinalItems, useRadixSort, true, true>(
        numItems, need, smemFinal, smemKthKey, smemTiesTaken);
    __syncthreads();
    const uint32_t kth = smemKthKey[0];
    const int ties = smemTiesTaken[0];
    for (int i = threadIdx.x; i < numItems; i += kNumThreadsPerBlock) {
      const uint32_t key = itemKeys[i];
      const int col = itemCols[i];
      bool take = key < kth;
      if (key == kth) {
        int before = 0;
        for (int j = 0; j < numItems; j++) {
          if (itemKeys[j] == kth) before += itemCols[j] < col;
        }
        take = before < ties;
      }
      if (take) atomicOr(&rowBitmap[col >> 5], 1u << (col & 31));
    }
  }
  __syncthreads();

  // Each thread takes a contiguous run of bitmap units, 32-column words or,
  // when there are fewer words than threads, 8-column bytes; the prefix sum
  // of their popcounts is the slot of each thread's first marked column.
  const uint8_t* bitmapBytes = reinterpret_cast<const uint8_t*>(rowBitmap);
  const int rowLen = rowEnd - rowStart;
  const bool byteUnits = ((rowLen + 31) >> 5) < kNumThreadsPerBlock;
  const int unitShift = byteUnits ? 3 : 5;
  const int numUnits = (rowLen + (1 << unitShift) - 1) >> unitShift;
  const int perThread =
      (numUnits + kNumThreadsPerBlock - 1) / kNumThreadsPerBlock;
  const int u0 = threadIdx.x * perThread;
  const int u1 = min(numUnits, u0 + perThread);
  auto unitBits = [&](int u) -> uint32_t {
    return byteUnits ? bitmapBytes[u] : rowBitmap[u];
  };
  int count = 0;
  for (int u = u0; u < u1; ++u) count += __popc(unitBits(u));
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
  int slot;
  Scan(*reinterpret_cast<typename Scan::TempStorage*>(&smemFinal))
      .ExclusiveSum(count, slot);
  // Final outputs go through indexMap, split-block candidates do not (see
  // emitOrdered).
  auto emit = [&](int slot, int j) {
    if constexpr (mergeBlocks) {
      outIndices[slot] = indexMap(indices[j]);
    } else if constexpr (multipleBlocksPerRow) {
      outIndices[slot] = rowStart + j;
      outLogits[slot] = logits[static_cast<int64_t>(rowStart + j) * stride1];
    } else {
      outIndices[slot] = indexMap(j);
    }
  };
  // Stage the columns in shared memory when they fit, then write them out
  // coalesced.
  int* staged = reinterpret_cast<int*>(&smemFinal);
  const bool stage = topK * sizeof(int) <= sizeof(SmemFinalType);
  if (stage) __syncthreads();  // the scan's storage is reused
  for (int u = u0; u < u1; ++u) {
    for (uint32_t bits = unitBits(u); bits != 0; bits &= bits - 1) {
      const int j = (u << unitShift) + __ffs(bits) - 1;
      if (slot < topK) {
        if (stage) {
          staged[slot] = j;
        } else {
          emit(slot, j);
        }
      }
      ++slot;
    }
  }
  if (stage) {
    __syncthreads();
    for (int i = threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
      emit(i, staged[i]);
    }
  }
}

// Follows half - 11 - 11 - 10 bit iterations
// Keep the adaptive kernel's device instantiation separate from legacy calls.
template <int kNumThreadsPerBlock, int kNumBins, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false,
          bool deviceLengthAware = false, bool useTopK512Optimization = false,
          typename IndexMap = ColumnIndex>
static __device__ void topKPerRowJob(const int* indices, const float* logits,
                                     int rowStart, int rowEnd, int* outIndices,
                                     float* outLogits, int stride1, int topK,
                                     IndexMap indexMap = IndexMap{},
                                     int bitmapCols = 0) {
  static_assert(!deviceLengthAware || multipleBlocksPerRow != mergeBlocks);
  static_assert(!useTopK512Optimization || kNumThreadsPerBlock == 1024);
  // The number of slots for the final pass.
  static constexpr int kNumFinalItems = useTopK512Optimization ? 1024 : 2048;
  // The number of elements per thread for the final sort.
  static constexpr int kNumFinalItemsPerThread =
      kNumFinalItems / kNumThreadsPerBlock;
  // The class to sort the elements during the final pass.
  using FinalSort = cub::BlockRadixSort<float, kNumThreadsPerBlock,
                                        kNumFinalItemsPerThread, int>;
  using FinalSortTempStorage =
      std::conditional_t<useRadixSort, typename FinalSort::TempStorage, int>;
  // The class to compute the inclusive prefix-sum over the histogram.
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;

  // The structure to store the final items (for the final pass).
  struct FinalItems {
    // Shared memory to store the indices for the final pass.
    int indices[kNumFinalItems];
    // Shared memory to store the logits for the final pass.
    float logits[kNumFinalItems];
  };

  struct Histogram {
    typename Scan::TempStorage scan;
    int data[kNumBins];
  };

  // Shared memory to compute the block sort.
  __shared__ union {
    FinalItems items;
    FinalSortTempStorage finalSort;
    Histogram histo;
  } smemFinal;

  // Shared memory to store the selected indices.
  // If we are processing using multiple blocks, we need to store the logits and
  // indices.
  extern __shared__ int32_t smemOutput[];

  // Shared memory to store the threshold bin.
  __shared__ int smemThresholdBinIdx[1];
  // Shared memory counter to register the candidates for the final phase.
  __shared__ int smemFinalDstIdx[1];
  // Shared memory to determine if the threshold bin fits in the final items.
  __shared__ int smemFinalBinSize[1];
  // Shared memory to keep track of the top-k values found so far by the
  // previous iterations
  __shared__ int smemFoundTopKValues[1];

  // Rows, split chunks and the merge emit their selection in index order
  // (see emitOrdered): no atomic output slots, no sort of the output. The
  // ROCm gfx950 decode kernels keep the sorting path (deviceLengthAware or
  // useTopK512Optimization): topKPerRowDecode512DeviceLengthAware for k = 512
  // and topKPerRowDecodeDeviceLengthAware for split decode with k = 1024 and
  // 64 < rows <= 256. They return a top-k, but not in index order, and which
  // columns tied with the k-th logit are taken can vary from call to call.
  constexpr bool deterministic = !deviceLengthAware && !useTopK512Optimization;
  // Deterministic mode: elements above the threshold bin, the k-th key and
  // the number of elements tied with it that are taken.
  __shared__ int smemThresholdPrefix[1];
  __shared__ uint32_t smemKthKey[1];
  __shared__ int smemTiesTaken[1];
  __shared__ int smemEmitted[2];

  // The length of the row.
  int rowLen = rowEnd - rowStart;

  // Shortcut if the length of the row is smaller than Top-K. Indices are not
  // sorted by their corresponding logit.
  if (rowLen <= topK) {
    for (int rowIt = threadIdx.x; rowIt < rowLen;
         rowIt += kNumThreadsPerBlock) {
      if constexpr (multipleBlocksPerRow) {
        outIndices[rowIt] = rowIt + rowStart;
        outLogits[rowIt] =
            logits[static_cast<int64_t>(rowIt + rowStart) * stride1];
      } else {
        outIndices[rowIt] = indexMap(rowIt);
      }
    }
    for (int rowIt = rowLen + threadIdx.x; rowIt < topK;
         rowIt += kNumThreadsPerBlock) {
      outIndices[rowIt] = -1;
      if constexpr (multipleBlocksPerRow) {
        outLogits[rowIt] = useTopK512Optimization ? -INFINITY : -FLT_MAX;
      }
    }

    return;
  }
  // Deterministic rows up to bitmapCols columns mark their selection in a
  // bitmap in the dynamic shared memory (smemOutput is not used then).
  uint32_t* rowBitmap = nullptr;
  if constexpr (deterministic) {
    if (rowLen <= bitmapCols) {
      rowBitmap = reinterpret_cast<uint32_t*>(smemOutput);
      for (int w = threadIdx.x; w < (rowLen + 31) >> 5;
           w += kNumThreadsPerBlock) {
        rowBitmap[w] = 0;
      }
    }
  }
  // Initialize values
  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
    smemFoundTopKValues[0] = 0;
  }
  __syncthreads();
  int thresholdBinIdx = -1;
  uint32_t logitPattern = 0;

  // Step 0: Process first 11 bits of half representation
  bool continueToNextStep =
      processHistogramStep<0, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                           multipleBlocksPerRow, mergeBlocks,
                           useTopK512Optimization, decltype(smemFinal),
                           int32_t[], deterministic>(
          indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
          smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
          smemFoundTopKValues, smemFinal, stride1, rowStart, topK,
          smemThresholdPrefix, rowBitmap);
  const bool fitAtStep0 = !continueToNextStep;

  if (continueToNextStep) {
    // Step 1: Process next 11 bits
    continueToNextStep =
        processHistogramStep<1, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                             multipleBlocksPerRow, mergeBlocks,
                             useTopK512Optimization, decltype(smemFinal),
                             int32_t[], deterministic>(
            indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
            smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
            smemFoundTopKValues, smemFinal, stride1, rowStart, topK,
            smemThresholdPrefix);
  }

  if (continueToNextStep) {
    // Step 2: Process next 11 bits
    continueToNextStep =
        processHistogramStep<2, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                             multipleBlocksPerRow, mergeBlocks,
                             useTopK512Optimization, decltype(smemFinal),
                             int32_t[], deterministic>(
            indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
            smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
            smemFoundTopKValues, smemFinal, stride1, rowStart, topK,
            smemThresholdPrefix);
  }

  if (continueToNextStep) {
    // Step 3: Process last 10 bits
    processHistogramStep<3, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                         multipleBlocksPerRow, mergeBlocks,
                         useTopK512Optimization, decltype(smemFinal), int32_t[],
                         deterministic>(
        indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
        smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
        smemFoundTopKValues, smemFinal, stride1, rowStart, topK,
        smemThresholdPrefix);
  }

  if constexpr (deterministic) {
    if (rowBitmap != nullptr && fitAtStep0) {
      emitBitmap<kNumThreadsPerBlock, kNumFinalItems, useRadixSort,
                 multipleBlocksPerRow, mergeBlocks>(
          indices, logits, rowStart, rowEnd, outIndices, outLogits, stride1,
          topK, rowBitmap, smemFinal, smemFoundTopKValues, smemFinalDstIdx,
          smemKthKey, smemTiesTaken, indexMap);
      return;
    }
    emitOrdered<kNumThreadsPerBlock, kNumFinalItems, useRadixSort,
                multipleBlocksPerRow, mergeBlocks>(
        indices, logits, rowStart, rowEnd, outIndices, outLogits, stride1, topK,
        logitPattern, thresholdBinIdx, continueToNextStep, smemFinal,
        smemFoundTopKValues, smemFinalDstIdx, smemKthKey, smemTiesTaken,
        smemEmitted, indexMap);
    return;
  }

  if (!continueToNextStep) {
    // The histogram did not proceed to the final 10 bits, therefore we need to
    // sort the final items The logits of the elements to be sorted in the final
    // pass.
    auto insertionSort = [&]() {
      // Sorting with insertion sort
      auto baseIdx = smemFoundTopKValues[0];
      for (int i = threadIdx.x; i < smemFinalDstIdx[0];
           i += kNumThreadsPerBlock) {
        int outIndex = 0;
        auto logit = smemFinal.items.logits[i];
        for (int j = 0; j < smemFinalDstIdx[0]; j++) {
          auto otherLogit = smemFinal.items.logits[j];
          if (logit < otherLogit || (logit == otherLogit && i < j)) {
            outIndex++;
          }
        }
        // Store if outIndex is in bounds
        if (outIndex + baseIdx < topK) {
          smemOutput[outIndex + baseIdx] = smemFinal.items.indices[i];
          if constexpr (multipleBlocksPerRow) {
            reinterpret_cast<float*>(smemOutput + topK)[outIndex + baseIdx] =
                smemFinal.items.logits[i];
          }
        }
      }
    };
    if constexpr (useRadixSort) {
      if (useTopK512Optimization && smemFinalDstIdx[0] <= 128) {
        insertionSort();
      } else {
        // Sorting with radix sort
        float finalLogits[kNumFinalItemsPerThread];
        // The indices of the elements to be sorted in the final pass.
        int finalIndices[kNumFinalItemsPerThread];

#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          finalLogits[ii] = useTopK512Optimization ? -INFINITY : -FLT_MAX;
          if constexpr (useTopK512Optimization) finalIndices[ii] = -1;
        }

        // Read the elements from SMEM.
#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
          if (srcIdx < smemFinalDstIdx[0]) {
            finalLogits[ii] = smemFinal.items.logits[srcIdx];
            finalIndices[ii] = smemFinal.items.indices[srcIdx];
          }
        }
        // Make sure the shared memory has been read.
        __syncthreads();

        // Sort the elements.
        FinalSort(smemFinal.finalSort)
            .SortDescendingBlockedToStriped(finalLogits, finalIndices);

        // Copy the data back to the shared memory storage.
        int baseIdx = smemFoundTopKValues[0];

#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
          int dstIdx = baseIdx + srcIdx;

          if (dstIdx < topK) {
            smemOutput[dstIdx] = finalIndices[ii];
            if constexpr (multipleBlocksPerRow) {
              reinterpret_cast<float*>(smemOutput + topK)[dstIdx] =
                  finalLogits[ii];
            }
          }
        }
      }
    } else {
      insertionSort();
    }
    __syncthreads();
  }

  // Store to global memory.
  for (int i = threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
    if constexpr (multipleBlocksPerRow) {
      outIndices[i] = smemOutput[i];
      outLogits[i] = reinterpret_cast<float*>(smemOutput + topK)[i];
    } else {
      if (stride1 == 1) {
        // stride1 == 1 will use vectorized_process, which indexes already skip
        // the rowStart.
        outIndices[i] = indexMap(smemOutput[i]);
      } else {
        outIndices[i] = indexMap(smemOutput[i] - rowStart);
      }
    }
  }
}

// On CUDA, keep three 512-thread blocks per SM (40 registers), as before the
// deterministic emission: short rows depend on it.
#ifndef USE_ROCM
  #define TOP_K_PER_ROW_LAUNCH_BOUNDS(threads) \
    __launch_bounds__(threads, (threads) <= 512 ? 3 : 1)
#else
  #define TOP_K_PER_ROW_LAUNCH_BOUNDS(threads) __launch_bounds__(threads)
#endif

template <int kNumThreadsPerBlock, bool useRadixSort>
static __global__ void TOP_K_PER_ROW_LAUNCH_BOUNDS(kNumThreadsPerBlock)
    topKPerRowPrefill(const float* logits, const int* rowStarts,
                      const int* rowEnds, int* outIndices, int stride0,
                      int stride1, const int topK, const int offsetIndex,
                      const int bitmapCols) {
  // The number of bins in the histogram.
  static constexpr int kNumBins = 2048;

  // The row computed by this block.
  int rowIdx = blockIdx.x + offsetIndex;

  // The range of logits within the row.
  int rowStart = rowStarts[rowIdx];
  int rowEnd = rowEnds[rowIdx];

  // Local pointers to this block
  outIndices += static_cast<int64_t>(rowIdx) * topK;
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, useRadixSort>(
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, stride1, topK,
      ColumnIndex{}, bitmapCols);
}

template <int kNumThreadsPerBlock, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false>
static __global__ void TOP_K_PER_ROW_LAUNCH_BOUNDS(kNumThreadsPerBlock)
    topKPerRowDecode(const float* logits, const int* seqLens, int* outIndices,
                     int stride0, int stride1, const int topK, int next_n,
                     int seqLensIs2D = 0, float* outLogits = nullptr,
                     const int numBlocksToMerge = 0,
                     const int* indices = nullptr, int* rowOutIndices = nullptr,
                     const int bitmapCols = 0) {
  // The number of bins in the histogram.
  static constexpr int kNumBins = 2048;

  // The row computed by this block.
  int rowIdx = blockIdx.x;

  // The range of logits within the row.
  int rowStart = 0;
  int batch_idx = rowIdx / next_n;
  int next_n_idx = rowIdx % next_n;
  // seqLensIs2D=0: 1D seqLens — all rows in a batch share the same seq_len;
  //               kernel computes per-row effective length via offset.
  // seqLensIs2D=1: 2D seqLens — each logit row has its own pre-computed
  //               effective length (flat index rowIdx = b*next_n + j maps
  //               directly to seqLens[b, j] in C-contiguous layout).
  int seq_len = seqLensIs2D ? seqLens[rowIdx] : seqLens[batch_idx];
  int rowEnd =
      seqLensIs2D ? max(0, seq_len) : max(0, seq_len - next_n + next_n_idx + 1);

  // Local pointers to this block
  if constexpr (!multipleBlocksPerRow && !mergeBlocks) {
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  } else if constexpr (multipleBlocksPerRow) {
    outLogits +=
        static_cast<int64_t>(rowIdx) * gridDim.y * topK + blockIdx.y * topK;
    if (rowEnd / static_cast<int>(gridDim.y) < topK) {
      // Split blocks of fewer than topK columns would pad their candidates
      // with index -1 and -FLT_MAX, which ranks above real -inf logits in the
      // merge and serializes it. Block 0 selects from the whole row and writes
      // the row's indices to the output instead; the merge skips the row.
      if (blockIdx.y > 0) return;
      outIndices = rowOutIndices + static_cast<int64_t>(rowIdx) * topK;
    } else {
      const auto blockSize = rowEnd / gridDim.y;  // 16384 / 2 = 8192
      rowStart = blockSize * blockIdx.y;          // 8192 * 1 = 8192
      rowEnd = gridDim.y == blockIdx.y + 1 ? rowEnd : rowStart + blockSize;
      outIndices +=
          static_cast<int64_t>(rowIdx) * gridDim.y * topK + blockIdx.y * topK;
    }
  } else if constexpr (mergeBlocks) {
    if (rowEnd / numBlocksToMerge < topK) return;  // see above
    rowEnd = numBlocksToMerge * topK;
    indices += static_cast<int64_t>(rowIdx) * numBlocksToMerge * topK;
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  }
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, useRadixSort,
                multipleBlocksPerRow, mergeBlocks>(
      indices, logits, rowStart, rowEnd, outIndices, outLogits, stride1, topK,
      ColumnIndex{}, bitmapCols);
}

#ifdef USE_ROCM
// Measured native-kernel policy for gfx950, FP32, and k=1024. This
// active-column split crossover is independent of the Python AITER/native
// backend crossover; the two policies can be retuned separately. At exactly
// 64K, an eager call may select AITER while a captured native replay uses two
// splits.
constexpr int kGfx950C4AShortRowNumBlocks = 3;
constexpr int kGfx950C4ALongRowNumBlocks = 2;
constexpr int kGfx950C4ATwoSplitMinRowLength = 64 * 1024;

template <int kNumThreadsPerBlock, bool mergeBlocks = false>
static __global__
__launch_bounds__(kNumThreadsPerBlock) void topKPerRowDecodeDeviceLengthAware(
    const float* logits, const int* seqLens, int* outIndices, int stride0,
    int stride1, const int topK, int next_n, int seqLensIs2D = 0,
    float* outLogits = nullptr, const int* indices = nullptr) {
  static constexpr int kNumBins = 2048;
  int rowIdx = blockIdx.x;
  int batch_idx = rowIdx / next_n;
  int next_n_idx = rowIdx % next_n;
  int seq_len = seqLensIs2D ? seqLens[rowIdx] : seqLens[batch_idx];
  int rowEnd =
      seqLensIs2D ? max(0, seq_len) : max(0, seq_len - next_n + next_n_idx + 1);
  const int activeBlocks = rowEnd >= kGfx950C4ATwoSplitMinRowLength
                               ? kGfx950C4ALongRowNumBlocks
                               : kGfx950C4AShortRowNumBlocks;
  int rowStart = 0;

  if constexpr (!mergeBlocks) {
    if (blockIdx.y >= activeBlocks) return;
    const auto blockSize = rowEnd / activeBlocks;
    rowStart = blockSize * blockIdx.y;
    rowEnd = activeBlocks == blockIdx.y + 1 ? rowEnd : rowStart + blockSize;
    outIndices +=
        static_cast<int64_t>(rowIdx) * kGfx950C4AShortRowNumBlocks * topK +
        blockIdx.y * topK;
    outLogits +=
        static_cast<int64_t>(rowIdx) * kGfx950C4AShortRowNumBlocks * topK +
        blockIdx.y * topK;
  } else {
    rowEnd = activeBlocks * topK;
    indices +=
        static_cast<int64_t>(rowIdx) * kGfx950C4AShortRowNumBlocks * topK;
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  }
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, !mergeBlocks, mergeBlocks,
                true>(indices, logits, rowStart, rowEnd, outIndices, outLogits,
                      stride1, topK);
}

// The grid and workspace stay fixed while graph replays change device lengths.
__device__ int gfx950TopK512ActiveBlocks(int rowLength, int numRows,
                                         int maxBlocks) {
  int activeBlocks = 1;
  if (numRows <= 32 && rowLength > 16 * 1024) {
    activeBlocks = rowLength <= 128 * 1024   ? 8
                   : rowLength <= 256 * 1024 ? 10
                                             : 16;
  } else if (numRows <= 128 && rowLength > 64 * 1024) {
    activeBlocks = rowLength <= 512 * 1024 ? 4 : 10;
  } else if (numRows > 128 && numRows <= 256 && rowLength > 256 * 1024) {
    activeBlocks = numRows <= 160 ? 3 : 2;
  }
  // Every block in a merged row must contain at least k real indices.
  return min(min(activeBlocks, maxBlocks), max(1, rowLength / 512));
}

constexpr int kGfx950TopK512FewRowsOneBlockMaxRowLength = 36 * 1024;
static_assert(kGfx950TopK512FewRowsOneBlockMaxRowLength <= 64 * 1024);

__device__ bool gfx950TopK512FewRowsFitOneBlock(const int* seqLens, int numRows,
                                                int next_n, int seqLensIs2D) {
  const int row = threadIdx.x % 32;
  int rowEnd = 0;
  if (row < numRows) {
    rowEnd = seqLensIs2D ? seqLens[row]
                         : seqLens[row / next_n] - next_n + row % next_n + 1;
  }
  return __ballot(rowEnd > kGfx950TopK512FewRowsOneBlockMaxRowLength) == 0;
}

struct CandidatePositions {
  const int* positions;
  int64_t stride;
  int block;
};

struct SlotPosition {
  const int* rowPositions;
  int block;
  __device__ int operator()(int slot) const {
    return slot < 0 ? -1 : rowPositions[slot / block] + slot % block;
  }
};

static __device__ ColumnIndex rowIndexMap(int) { return {}; }
static __device__ SlotPosition rowIndexMap(int row, CandidatePositions pool) {
  return {pool.positions + row * pool.stride, pool.block};
}

template <int kNumThreadsPerBlock, bool mergeBlocks = false, typename... Pool>
static __global__
__launch_bounds__(kNumThreadsPerBlock) void topKPerRowDecode512DeviceLengthAware(
    const float* logits, const int* seqLens, int* outIndices,
    int* outIndicesAux, float* outLogitsAux, int stride0, int next_n,
    int seqLensIs2D, int maxBlocks, Pool... pool) {
  #if defined(__gfx950__)
  constexpr int topK = 512;
  constexpr int kNumBins = 2048;
  const int rowIdx = blockIdx.x;
  const int rowEnd =
      seqLensIs2D
          ? max(0, seqLens[rowIdx])
          : max(0, seqLens[rowIdx / next_n] - next_n + rowIdx % next_n + 1);
  int activeBlocks = gfx950TopK512ActiveBlocks(rowEnd, gridDim.x, maxBlocks);
  if (gridDim.x <= 32 && activeBlocks > 1 &&
      rowEnd <= kGfx950TopK512FewRowsOneBlockMaxRowLength &&
      gfx950TopK512FewRowsFitOneBlock(seqLens, gridDim.x, next_n,
                                      seqLensIs2D)) {
    activeBlocks = 1;
  }
  const auto indexMap = rowIndexMap(rowIdx, pool...);
  outIndices += static_cast<int64_t>(rowIdx) * topK;
  if constexpr (mergeBlocks) {
    if (activeBlocks == 1) return;
    const int64_t offset = static_cast<int64_t>(rowIdx) * maxBlocks * topK;
    topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, false, true, false,
                  true>(outIndicesAux + offset, outLogitsAux + offset, 0,
                        activeBlocks * topK, outIndices, nullptr, 1, topK,
                        indexMap);
  } else {
    if (blockIdx.y >= activeBlocks) return;
    logits += static_cast<int64_t>(rowIdx) * stride0;
    if (activeBlocks == 1) {
      topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, false, false, false,
                    true>(nullptr, logits, 0, rowEnd, outIndices, nullptr, 1,
                          topK, indexMap);
      return;
    }
    const int blockSize = rowEnd / activeBlocks;
    const int rowStart = blockSize * blockIdx.y;
    const int blockRowEnd =
        blockIdx.y + 1 == activeBlocks ? rowEnd : rowStart + blockSize;
    const int64_t offset =
        (static_cast<int64_t>(rowIdx) * maxBlocks + blockIdx.y) * topK;
    topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, true, false, false,
                  true>(nullptr, logits, rowStart, blockRowEnd,
                        outIndicesAux + offset, outLogitsAux + offset, 1, topK,
                        indexMap);
  }
  #endif
}
#endif  // USE_ROCM

// Row bitmap of the deterministic kernels (see emitBitmap): the widest row, in
// columns rounded up to 32, that gets one. Rows wider than that take the extra
// read of emitOrdered. The default caps keep static plus dynamic shared memory
// under 48 KiB.
static inline int bitmapColsFor(int64_t numCols, int numThreads,
                                int64_t maxBytes = 0) {
  if (maxBytes == 0) maxBytes = numThreads > 512 ? 8 * 1024 : 24 * 1024;
  const int64_t words = std::min((numCols + 31) / 32, maxBytes / 4);
  return static_cast<int>(words * 32);
}

// Dynamic shared memory of topKPerRowPrefill and topKPerRowDecode: the row
// bitmap only. They are deterministic, so the topK-sized output buffer of the
// sorting path (smemOutput) is never written; it is not reserved either.
static inline int dynamicSmemBytes(int bitmapCols) { return bitmapCols / 8; }

}  // namespace vllm

#ifdef USE_ROCM
static bool useGfx950TopK512(int64_t topK, int64_t stride1, int64_t numRows,
                             int64_t numColumns) {
  return topK == 512 && stride1 == 1 && numRows > 0 && numRows <= 384 &&
         numColumns <= 1024 * 1024 &&
         std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
}

template <typename... Pool>
static void launchGfx950TopK512(const torch::stable::Tensor& logits,
                                const torch::stable::Tensor& seqLens,
                                torch::stable::Tensor& indices, int64_t numRows,
                                int64_t stride0, int64_t next_n,
                                int seqLensIs2D, cudaStream_t stream,
                                Pool... pool) {
  constexpr int topK = 512;
  const auto numColumns = logits.size(1);
  int multipleBlocksPerRowConfig = 1;
  if (numRows <= 32 &&
      numColumns > vllm::kGfx950TopK512FewRowsOneBlockMaxRowLength) {
    multipleBlocksPerRowConfig = 16;
  } else if (numRows <= 128 && numColumns > 64 * 1024) {
    multipleBlocksPerRowConfig = 10;
  } else if (numRows <= 160 && numColumns > 256 * 1024) {
    multipleBlocksPerRowConfig = 3;
  } else if (numRows <= 256 && numColumns > 256 * 1024) {
    multipleBlocksPerRowConfig = 2;
  }

  constexpr int kNumThreadsPerSplitBlock = 1024;
  if (multipleBlocksPerRowConfig == 1) {
    vllm::topKPerRowDecode512DeviceLengthAware<kNumThreadsPerSplitBlock>
        <<<numRows, kNumThreadsPerSplitBlock, 2 * topK * sizeof(int32_t),
           stream>>>(logits.const_data_ptr<float>(),
                     seqLens.const_data_ptr<int>(),
                     indices.mutable_data_ptr<int>(), nullptr, nullptr,
                     static_cast<int>(stride0), static_cast<int>(next_n),
                     seqLensIs2D, multipleBlocksPerRowConfig, pool...);
    return;
  }
  const auto outIndicesAux = torch::stable::empty(
      {numRows, multipleBlocksPerRowConfig, topK},
      torch::headeronly::ScalarType::Int, std::nullopt, logits.device());
  const auto outLogitsAux = torch::stable::empty(
      {numRows, multipleBlocksPerRowConfig, topK},
      torch::headeronly::ScalarType::Float, std::nullopt, logits.device());
  vllm::topKPerRowDecode512DeviceLengthAware<kNumThreadsPerSplitBlock>
      <<<dim3(numRows, multipleBlocksPerRowConfig), kNumThreadsPerSplitBlock,
         2 * topK * sizeof(int32_t), stream>>>(
          logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
          indices.mutable_data_ptr<int>(),
          outIndicesAux.mutable_data_ptr<int>(),
          outLogitsAux.mutable_data_ptr<float>(), static_cast<int>(stride0),
          static_cast<int>(next_n), seqLensIs2D, multipleBlocksPerRowConfig,
          pool...);
  constexpr int kNumThreadsPerBlockMerge = 1024;
  vllm::topKPerRowDecode512DeviceLengthAware<kNumThreadsPerBlockMerge, true>
      <<<numRows, kNumThreadsPerBlockMerge, topK * sizeof(int32_t), stream>>>(
          nullptr, seqLens.const_data_ptr<int>(),
          indices.mutable_data_ptr<int>(),
          outIndicesAux.mutable_data_ptr<int>(),
          outLogitsAux.mutable_data_ptr<float>(), 0, static_cast<int>(next_n),
          seqLensIs2D, multipleBlocksPerRowConfig, pool...);
}
#endif

void top_k_per_row_decode(const torch::stable::Tensor& logits, int64_t next_n,
                          const torch::stable::Tensor& seqLens,
                          torch::stable::Tensor& indices, int64_t numRows,
                          int64_t stride0, int64_t stride1, int64_t topK) {
  STD_TORCH_CHECK(topK > 0 && topK <= 8192,
                  "top_k_per_row_decode: topK must be in [1, 8192], got ",
                  topK);
  constexpr int kSortingAlgorithmThreshold = 12288;
  constexpr int kSplitWorkThreshold = 200 * 1000;
  constexpr int kNumThreadsPerBlock = 512;
  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  const auto numColumns = logits.size(1);

  // True if seqLens holds one effective length per logit row, false if it
  // holds one per request and the kernel derives the per-row offsets. A
  // (B, 1) tensor is per-request despite its rank, so count the elements.
  int seqLensIs2D = seqLens.numel() == numRows ? 1 : 0;

#ifdef USE_ROCM
  // Not index-ordered (see deterministic in topKPerRowJob).
  if (useGfx950TopK512(topK, stride1, numRows, numColumns)) {
    launchGfx950TopK512(logits, seqLens, indices, numRows, stride0, next_n,
                        seqLensIs2D, stream);
    return;
  }
#endif

  if (numColumns < kSplitWorkThreshold) {
    const int bitmapCols = vllm::bitmapColsFor(numColumns, kNumThreadsPerBlock);
    const int smemBytes = vllm::dynamicSmemBytes(bitmapCols);
    if (numColumns < kSortingAlgorithmThreshold) {
      STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
          (vllm::topKPerRowDecode<kNumThreadsPerBlock, false>), smemBytes));
      // Use insertion sort
      vllm::topKPerRowDecode<kNumThreadsPerBlock, false>
          <<<numRows, kNumThreadsPerBlock, smemBytes, stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D, nullptr, 0, nullptr,
              nullptr, bitmapCols);
    } else {
      STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
          (vllm::topKPerRowDecode<kNumThreadsPerBlock, true>), smemBytes));
      // From this threshold, use radix sort instead
      vllm::topKPerRowDecode<kNumThreadsPerBlock, true>
          <<<numRows, kNumThreadsPerBlock, smemBytes, stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D, nullptr, 0, nullptr,
              nullptr, bitmapCols);
    }
  } else {
    // Long sequences are run in two steps
#ifdef USE_ROCM
    const bool useGfx950DeviceLengthAwareTopK1024 =
        topK == 1024 && numRows > 64 && numRows <= 256 &&
        std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
    if (useGfx950DeviceLengthAwareTopK1024) {
      // Not index-ordered (see deterministic in topKPerRowJob).
      // Keep three blocks for short FULL-graph replays, but let each row use
      // two blocks once its live device length reaches the long-context
      // crossover. The grid and workspace shapes remain capture-stable.
      constexpr int multipleBlocksPerRowConfig =
          vllm::kGfx950C4AShortRowNumBlocks;
      const auto outIndicesAux = torch::stable::empty(
          {numRows, multipleBlocksPerRowConfig, topK},
          torch::headeronly::ScalarType::Int, std::nullopt, logits.device());
      const auto outLogitsAux = torch::stable::empty(
          {numRows, multipleBlocksPerRowConfig, topK},
          torch::headeronly::ScalarType::Float, std::nullopt, logits.device());

      constexpr int kNumThreadsPerSplitBlock = 1024;
      vllm::topKPerRowDecodeDeviceLengthAware<kNumThreadsPerSplitBlock>
          <<<dim3(numRows, multipleBlocksPerRowConfig),
             kNumThreadsPerSplitBlock, 2 * topK * sizeof(int32_t), stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>());
      constexpr int kNumThreadsPerBlockMerge = 1024;
      vllm::topKPerRowDecodeDeviceLengthAware<kNumThreadsPerBlockMerge, true>
          <<<numRows, kNumThreadsPerBlockMerge, topK * sizeof(int32_t),
             stream>>>(
              outLogitsAux.const_data_ptr<float>(),
              seqLens.const_data_ptr<int>(), indices.mutable_data_ptr<int>(),
              multipleBlocksPerRowConfig * topK, 1, static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D, nullptr,
              outIndicesAux.const_data_ptr<int>());
      return;
    }
#endif

#ifdef USE_ROCM
    const bool useGfx950TopK1024 =
        topK == 1024 && numRows <= 64 &&
        std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
#else
    constexpr bool useGfx950TopK1024 = false;
#endif
    int multipleBlocksPerRowConfig = 10;
    if (useGfx950TopK1024) {
      if (numRows <= 32) {
        multipleBlocksPerRowConfig = 8;
      } else {
        multipleBlocksPerRowConfig = 4;
      }
    }

    const auto outIndicesAux = torch::stable::empty(
        {numRows, multipleBlocksPerRowConfig, topK},
        torch::headeronly::ScalarType::Int, std::nullopt, logits.device());
    const auto outLogitsAux = torch::stable::empty(
        {numRows, multipleBlocksPerRowConfig, topK},
        torch::headeronly::ScalarType::Float, std::nullopt, logits.device());

    // A split block covers at most numColumns / blocks + blocks - 1 columns.
    const int64_t splitCols =
        numColumns / multipleBlocksPerRowConfig + multipleBlocksPerRowConfig;
    if (useGfx950TopK1024) {
      constexpr int kNumThreadsPerSplitBlock = 1024;
      const int bitmapCols =
          vllm::bitmapColsFor(splitCols, kNumThreadsPerSplitBlock);
      vllm::topKPerRowDecode<kNumThreadsPerSplitBlock, true, true>
          <<<dim3(numRows, multipleBlocksPerRowConfig),
             kNumThreadsPerSplitBlock, vllm::dynamicSmemBytes(bitmapCols),
             stream>>>(logits.const_data_ptr<float>(),
                       seqLens.const_data_ptr<int>(),
                       outIndicesAux.mutable_data_ptr<int>(),
                       static_cast<int>(stride0), static_cast<int>(stride1),
                       static_cast<int>(topK), static_cast<int>(next_n),
                       seqLensIs2D, outLogitsAux.mutable_data_ptr<float>(), 0,
                       nullptr, indices.mutable_data_ptr<int>(), bitmapCols);
    } else {
      const int bitmapCols =
          vllm::bitmapColsFor(splitCols, kNumThreadsPerBlock);
      // Split blocks read long chunks and run faster at two blocks per SM
      // than at three. On CUDA, 16 KiB of dynamic shared memory per block
      // keeps them at two on GB10 (128 x 262144, k = 2048: 0.93 -> 0.83 ms);
      // the blocks use only the row bitmap of it.
#ifndef USE_ROCM
      constexpr int kSplitMinSmemBytes = 16 * 1024;
#else
      constexpr int kSplitMinSmemBytes = 0;
#endif
      const int splitSmemBytes =
          std::max(vllm::dynamicSmemBytes(bitmapCols), kSplitMinSmemBytes);
      STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
          (vllm::topKPerRowDecode<kNumThreadsPerBlock, true, true>),
          splitSmemBytes));
      vllm::topKPerRowDecode<kNumThreadsPerBlock, true, true>
          <<<dim3(numRows, multipleBlocksPerRowConfig), kNumThreadsPerBlock,
             splitSmemBytes, stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>(), 0, nullptr,
              indices.mutable_data_ptr<int>(), bitmapCols);
    }

    constexpr int kNumThreadsPerBlockMerge = 1024;
    const int mergeBitmapCols = vllm::bitmapColsFor(
        multipleBlocksPerRowConfig * topK, kNumThreadsPerBlockMerge);
    const int mergeSmemBytes = vllm::dynamicSmemBytes(mergeBitmapCols);
    STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        (vllm::topKPerRowDecode<kNumThreadsPerBlockMerge, true, false, true>),
        mergeSmemBytes));
    vllm::topKPerRowDecode<kNumThreadsPerBlockMerge, true, false, true>
        <<<numRows, kNumThreadsPerBlockMerge, mergeSmemBytes, stream>>>(
            outLogitsAux.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), multipleBlocksPerRowConfig * topK,
            1, static_cast<int>(topK), static_cast<int>(next_n), seqLensIs2D,
            nullptr, multipleBlocksPerRowConfig,
            outIndicesAux.const_data_ptr<int>(), nullptr, mergeBitmapCols);
  }
}

#ifdef USE_ROCM
void top_k_per_row_decode_remap(const torch::stable::Tensor& logits,
                                const torch::stable::Tensor& seqLens,
                                torch::stable::Tensor& indices,
                                const torch::stable::Tensor& positions,
                                int64_t block) {
  const auto numRows = logits.size(0);
  if (numRows == 0) return;
  STD_TORCH_CHECK(logits.is_cuda() && seqLens.is_cuda() && indices.is_cuda() &&
                      positions.is_cuda() &&
                      seqLens.get_device_index() == logits.get_device_index() &&
                      indices.get_device_index() == logits.get_device_index() &&
                      positions.get_device_index() == logits.get_device_index(),
                  "logits, seq_lens, indices and positions must be on one GPU");
  STD_TORCH_CHECK(seqLens.is_contiguous() && seqLens.numel() >= numRows,
                  "seq_lens must be contiguous with a length for every row");
  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  const auto numColumns = logits.size(1);
  STD_TORCH_CHECK(
      useGfx950TopK512(indices.size(1), logits.stride(1), numRows, numColumns),
      "top_k_per_row_decode_remap needs gfx950, 512 indices per row, "
      "unit-stride logits, at most 384 rows and 1M columns");
  STD_TORCH_CHECK(logits.scalar_type() == torch::headeronly::ScalarType::Float,
                  "logits must be float32");
  STD_TORCH_CHECK(seqLens.scalar_type() == torch::headeronly::ScalarType::Int,
                  "seq_lens must be int32");
  STD_TORCH_CHECK(indices.scalar_type() == torch::headeronly::ScalarType::Int &&
                      indices.dim() == 2 && indices.size(0) >= numRows &&
                      indices.stride(0) == 512 && indices.stride(1) == 1,
                  "indices must be int32 rows of 512 contiguous entries");
  STD_TORCH_CHECK(
      positions.scalar_type() == torch::headeronly::ScalarType::Int &&
          positions.dim() == 2 && positions.size(0) >= numRows &&
          positions.stride(1) == 1,
      "positions must be int32 [rows, blocks] with unit column stride");
  STD_TORCH_CHECK(block >= 1 && block <= 1024 * 1024 &&
                      positions.size(1) * block >= numColumns,
                  "block must be in [1, 1048576] and positions must hold a "
                  "block start for every logits column");
  launchGfx950TopK512(
      logits, seqLens, indices, numRows, logits.stride(0), 1, 1, stream,
      vllm::CandidatePositions{positions.const_data_ptr<int>(),
                               positions.stride(0), static_cast<int>(block)});
}
#endif

void top_k_per_row_prefill(const torch::stable::Tensor& logits,
                           const torch::stable::Tensor& rowStarts,
                           const torch::stable::Tensor& rowEnds,
                           torch::stable::Tensor& indices, int64_t numRows,
                           int64_t stride0, int64_t stride1, int64_t topK) {
  constexpr int kSortingAlgorithmThreshold = 12288;
  constexpr int kNumThreadsPerBlock = 512;
  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  int64_t bitmapBytes = 0;
#ifndef USE_ROCM
  // Rows past the default bitmap: opt in to the rest of the shared memory of
  // a block rather than read the row a third time.
  if (logits.size(1) >
      vllm::bitmapColsFor(logits.size(1), kNumThreadsPerBlock)) {
    int device, optIn;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&optIn, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                           device);
    cudaFuncAttributes attr[2];
    cudaFuncGetAttributes(&attr[0],
                          vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>);
    cudaFuncGetAttributes(&attr[1],
                          vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>);
    const int64_t room =
        optIn - static_cast<int64_t>(
                    std::max(attr[0].sharedSizeBytes, attr[1].sharedSizeBytes));
    bitmapBytes = std::min<int64_t>((logits.size(1) + 31) / 32 * 4, room);
  }
#endif
  const int bitmapCols =
      vllm::bitmapColsFor(logits.size(1), kNumThreadsPerBlock, bitmapBytes);
  const int smemBytes = vllm::dynamicSmemBytes(bitmapCols);
  int numInsertionBlocks =
      std::min(static_cast<int>(numRows), kSortingAlgorithmThreshold);
  STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
      (vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>), smemBytes));
  vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>
      <<<numInsertionBlocks, kNumThreadsPerBlock, smemBytes, stream>>>(
          logits.const_data_ptr<float>(), rowStarts.const_data_ptr<int>(),
          rowEnds.const_data_ptr<int>(), indices.mutable_data_ptr<int>(),
          static_cast<int>(stride0), static_cast<int>(stride1),
          static_cast<int>(topK), 0, bitmapCols);

  if (numRows > kSortingAlgorithmThreshold) {
    int numRadixBlocks = numRows - kSortingAlgorithmThreshold;
    STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        (vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>), smemBytes));
    vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>
        <<<numRadixBlocks, kNumThreadsPerBlock, smemBytes, stream>>>(
            logits.const_data_ptr<float>(), rowStarts.const_data_ptr<int>(),
            rowEnds.const_data_ptr<int>(), indices.mutable_data_ptr<int>(),
            static_cast<int>(stride0), static_cast<int>(stride1),
            static_cast<int>(topK), kSortingAlgorithmThreshold, bitmapCols);
  }
}
