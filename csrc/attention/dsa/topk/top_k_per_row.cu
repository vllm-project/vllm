#include "core/cuda_compat.h"
#include "dispatch_utils.h"
#include "torch_utils.h"

#include <torch/csrc/stable/macros.h>

#include <cstring>
#include <climits>

#ifndef USE_ROCM
  #include <cub/cub.cuh>
#else
  #include <hipcub/hipcub.hpp>
#endif

namespace vllm {

static inline __device__ uint32_t floatToSortable(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline __device__ float sortableToFloat(uint32_t s) {
  uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : ~s;
  return __uint_as_float(u);
}

template <int step>
static inline __device__ uint32_t extractBinIdx(float x) {
  if constexpr (step == 0) {
    __half hx = __float2half(x);
    uint16_t bits = __half_as_ushort(hx);
    bits = (bits & 0x8000) ? bits : ~bits & 0x7fff;
    return bits >> 5;
  } else {
    uint32_t bits = __float_as_uint(x);
    bits = (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;

    if constexpr (step == 1) {
      return bits >> 21;
    } else if constexpr (step == 2) {
      return (bits >> 10) & 0x7ff;
    } else if constexpr (step == 3) {
      return bits & 0x3ff;
    }
  }
}

template <int shift>
static inline __device__ bool isPartialMatch(float x, uint32_t pattern) {
  if constexpr (shift == 0) {
    return true;
  }
  uint32_t bits = __float_as_uint(x);
  bits = (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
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
          typename SmemOutputType>
__device__ bool processHistogramStep(
    const int* indices, const float* logits, int rowEnd, uint32_t& logitPattern,
    int& thresholdBinIdx, SmemOutputType& smemOutput, int* smemThresholdBinIdx,
    int* smemFinalDstIdx, int* smemFinalBinSize, int* smemFoundTopKValues,
    SmemFinalType& smemFinal, int stride1, int rowStart, int topK) {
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
    if (isPartialMatch<patternShift>(logit, logitPattern)) {
      uint32_t binIdx = extractBinIdx<step>(logit);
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
  int lastValue = smemFoundTopKValues[0];

  for (int round = 0; round < kNumBins / kNumThreadsPerBlock; round++) {
    // Read the values from SMEM.
    int idx = threadIdx.x + kNumThreadsPerBlock * round;
    int binCount{0};
    binCount = smemFinal.histo.data[idx];

    // Make sure each thread has read its value.
    __syncthreads();

    // Compute the prefix sum.
    int prefixSum{0}, totalSum{0};
    using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
    Scan(smemFinal.histo.scan).ExclusiveSum(binCount, prefixSum, totalSum);

    // Update the histogram with the prefix sums.
    prefixSum += lastValue;
    totalSum += lastValue;
    smemFinal.histo.data[idx] = prefixSum;

    // Make sure the data is in shared memory.
    __syncthreads();

    // Find the last valid bin.
    bool foundThreshold = false;
    if (prefixSum < topK) {
      int nextPrefixSum = threadIdx.x == kNumThreadsPerBlock - 1
                              ? totalSum
                              : smemFinal.histo.data[idx + 1];

      if (nextPrefixSum >= topK) {
        smemThresholdBinIdx[0] = idx;
        smemFinalBinSize[0] = nextPrefixSum - prefixSum;
        foundThreshold = true;
      }
    }

    // Early exit: if any thread found the threshold, we can skip remaining
    // rounds
    if (__syncthreads_or(foundThreshold)) {
      break;
    }

    lastValue = totalSum;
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
          smemOutput[dstIdx] = idx + rowStart;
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
            smemFinal.items.indices[dstIdx] = idx + rowStart;
          } else {
            smemFinal.items.indices[dstIdx] = idx;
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

  // In step 3, collect threshold bin elements in deterministic row order
  // to avoid warp scheduling non-determinism on boundary ties.
  if constexpr (step == 3) {
    int base = smemFoundTopKValues[0];
    int needed = topK - base;
    if (needed > 0) {
      if (threadIdx.x == 0) {
        smemFinalDstIdx[0] = 0;
      }
      __syncthreads();

      const int rowLen = rowEnd - rowStart;
      using BlockScan = cub::BlockScan<int, kNumThreadsPerBlock>;

      for (int chunkStart = 0; chunkStart < rowLen;
           chunkStart += kNumThreadsPerBlock) {
        int localIdx = chunkStart + threadIdx.x;
        bool isMatch = false;
        float logit = 0.0f;
        int tokenIdx = (stride1 == 1) ? localIdx : (rowStart + localIdx);
        if (localIdx < rowLen) {
          logit = (stride1 == 1) ? logits[rowStart + localIdx]
                                 : logits[(rowStart + localIdx) * stride1];
          if (isPartialMatch<patternShift>(logit, logitPattern) &&
              extractBinIdx<step>(logit) == thresholdBinIdx) {
            isMatch = true;
          }
        }

        int rank = 0;
        int chunkMatches = 0;
        BlockScan(smemFinal.histo.scan)
            .ExclusiveSum(isMatch ? 1 : 0, rank, chunkMatches);

        if (isMatch) {
          int dstIdx = base + smemFinalDstIdx[0] + rank;
          if (dstIdx < topK) {
            if constexpr (mergeBlocks) {
              smemOutput[dstIdx] = indices[tokenIdx];
            } else if constexpr (multipleBlocksPerRow) {
              smemOutput[dstIdx] =
                  (stride1 == 1) ? (localIdx + rowStart) : tokenIdx;
              reinterpret_cast<float*>(smemOutput + topK)[dstIdx] = logit;
            } else {
              smemOutput[dstIdx] = tokenIdx;
            }
          }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
          smemFinalDstIdx[0] += chunkMatches;
        }
        __syncthreads();
        if (smemFinalDstIdx[0] >= needed) {
          break;
        }
      }
    }
  }

  // Check if we should continue to next step
  return !finalBinFits;
}

struct ColumnIndex {
  __device__ int operator()(int column) const { return column; }
};

// Follows half - 11 - 11 - 10 bit iterations
// Keep the adaptive kernel's device instantiation separate from legacy calls.
template <int kNumThreadsPerBlock, int kNumBins, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false,
          bool deviceLengthAware = false, bool useTopK512Optimization = false,
          typename IndexMap = ColumnIndex>
static __device__ void topKPerRowJob(const int* indices, const float* logits,
                                     int rowStart, int rowEnd, int* outIndices,
                                     float* outLogits, int stride1, int topK,
                                     IndexMap indexMap = IndexMap{}) {
  static_assert(!deviceLengthAware || multipleBlocksPerRow != mergeBlocks);
  static_assert(!useTopK512Optimization || kNumThreadsPerBlock == 1024);
  // The number of slots for the final pass.
  static constexpr int kNumFinalItems = useTopK512Optimization ? 1024 : 2048;
  // The number of elements per thread for the final sort.
  static constexpr int kNumFinalItemsPerThread =
      kNumFinalItems / kNumThreadsPerBlock;
  // The class to sort the elements during the final pass.
  using FinalSort = cub::BlockRadixSort<uint64_t, kNumThreadsPerBlock,
                                        kNumFinalItemsPerThread>;
  using FinalSortTempStorage =
      std::conditional_t<useRadixSort, typename FinalSort::TempStorage, int>;
  using IndexSort =
      cub::BlockRadixSort<int, kNumThreadsPerBlock, kNumFinalItemsPerThread>;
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
    typename IndexSort::TempStorage indexSort;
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

  // The length of the row.
  int rowLen = rowEnd - rowStart;

  // Shortcut if the length of the row is smaller than Top-K. Indices are not
  // sorted by their corresponding logit.
  if (rowLen <= topK) {
    for (int rowIt = threadIdx.x; rowIt < rowLen;
         rowIt += kNumThreadsPerBlock) {
      if constexpr (multipleBlocksPerRow) {
        outIndices[rowIt] = rowIt + rowStart;
        outLogits[rowIt] = logits[rowIt + rowStart];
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
                           useTopK512Optimization>(
          indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
          smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
          smemFoundTopKValues, smemFinal, stride1, rowStart, topK);

  if (continueToNextStep) {
    // Step 1: Process next 11 bits
    continueToNextStep =
        processHistogramStep<1, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                             multipleBlocksPerRow, mergeBlocks,
                             useTopK512Optimization>(
            indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
            smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
            smemFoundTopKValues, smemFinal, stride1, rowStart, topK);
  }

  if (continueToNextStep) {
    // Step 2: Process next 11 bits
    continueToNextStep =
        processHistogramStep<2, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                             multipleBlocksPerRow, mergeBlocks,
                             useTopK512Optimization>(
            indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
            smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
            smemFoundTopKValues, smemFinal, stride1, rowStart, topK);
  }

  if (continueToNextStep) {
    // Step 3: Process last 10 bits
    processHistogramStep<3, kNumThreadsPerBlock, kNumBins, kNumFinalItems,
                         multipleBlocksPerRow, mergeBlocks,
                         useTopK512Optimization>(
        indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
        smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
        smemFoundTopKValues, smemFinal, stride1, rowStart, topK);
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
        auto myIdx = smemFinal.items.indices[i];
        for (int j = 0; j < smemFinalDstIdx[0]; j++) {
          auto otherLogit = smemFinal.items.logits[j];
          auto otherIdx = smemFinal.items.indices[j];
          if (logit < otherLogit || (logit == otherLogit && otherIdx < myIdx)) {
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
        // Sorting with radix sort using a composite 64-bit key (logit, ~tokenIdx)
        // to guarantee deterministic tie-breaking on token index.
        uint64_t myKeys[kNumFinalItemsPerThread];

#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
          if (srcIdx < smemFinalDstIdx[0]) {
            float logit = smemFinal.items.logits[srcIdx];
            uint32_t tokenIdx = smemFinal.items.indices[srcIdx];
            uint32_t sortableLogit = floatToSortable(logit);
            myKeys[ii] = (static_cast<uint64_t>(sortableLogit) << 32) |
                         static_cast<uint64_t>(~tokenIdx);
          } else {
            myKeys[ii] = 0ULL;
          }
        }
        // Make sure the shared memory has been read.
        __syncthreads();

        // Sort the elements.
        FinalSort(smemFinal.finalSort).SortDescendingBlockedToStriped(myKeys);

        // Copy the data back to the shared memory storage.
        int baseIdx = smemFoundTopKValues[0];

#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
          int dstIdx = baseIdx + srcIdx;

          if (dstIdx < topK && myKeys[ii] != 0ULL) {
            uint32_t tokenIdx =
                ~static_cast<uint32_t>(myKeys[ii] & 0xffffffffu);
            smemOutput[dstIdx] = tokenIdx;
            if constexpr (multipleBlocksPerRow) {
              uint32_t sortableLogit = static_cast<uint32_t>(myKeys[ii] >> 32);
              reinterpret_cast<float*>(smemOutput + topK)[dstIdx] =
                  sortableToFloat(sortableLogit);
            }
          }
        }
      }
    } else {
      insertionSort();
    }
    __syncthreads();
  }

  // Ensure deterministic index ordering in smemOutput before global store
  if constexpr (!multipleBlocksPerRow) {
    if (topK <= kNumFinalItems) {
      int myKeys[kNumFinalItemsPerThread];
#pragma unroll
      for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
        int idx = threadIdx.x * kNumFinalItemsPerThread + ii;
        myKeys[ii] = (idx < topK) ? smemOutput[idx] : INT_MAX;
      }
      __syncthreads();

      IndexSort(smemFinal.indexSort).SortBlockedToStriped(myKeys);

#pragma unroll
      for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
        int idx = ii * kNumThreadsPerBlock + threadIdx.x;
        if (idx < topK) {
          smemOutput[idx] = myKeys[ii];
        }
      }
      __syncthreads();
    } else {
      const int numTiles = (topK + kNumFinalItems - 1) / kNumFinalItems;
      for (int tile = 0; tile < numTiles; ++tile) {
        const int tileOffset = tile * kNumFinalItems;
        int myKeys[kNumFinalItemsPerThread];
#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          int idx = tileOffset + threadIdx.x * kNumFinalItemsPerThread + ii;
          myKeys[ii] = (idx < topK) ? smemOutput[idx] : INT_MAX;
        }
        __syncthreads();

        IndexSort(smemFinal.indexSort).SortBlockedToStriped(myKeys);

#pragma unroll
        for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
          int idx = tileOffset + ii * kNumThreadsPerBlock + threadIdx.x;
          if (idx < topK) {
            smemOutput[idx] = myKeys[ii];
          }
        }
        __syncthreads();
      }

      // Merge sorted tiles and write directly to global memory
      for (int i = threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
        int val = smemOutput[i];
        int myTile = i / kNumFinalItems;
        int rank = i - myTile * kNumFinalItems;

        for (int u = 0; u < numTiles; ++u) {
          if (u != myTile) {
            int uStart = u * kNumFinalItems;
            int uEnd = min(topK, (u + 1) * kNumFinalItems);
            int left = uStart;
            int right = uEnd;
            if (u < myTile) {
              while (left < right) {
                int mid = left + (right - left) / 2;
                if (smemOutput[mid] <= val) {
                  left = mid + 1;
                } else {
                  right = mid;
                }
              }
            } else {
              while (left < right) {
                int mid = left + (right - left) / 2;
                if (smemOutput[mid] < val) {
                  left = mid + 1;
                } else {
                  right = mid;
                }
              }
            }
            rank += (left - uStart);
          }
        }

        int outVal = (stride1 == 1) ? val : (val - rowStart);
        outIndices[rank] = outVal;
      }
    }
  }

  // Store to global memory.
  if constexpr (multipleBlocksPerRow) {
    for (int i = threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
      outIndices[i] = smemOutput[i];
      outLogits[i] = reinterpret_cast<float*>(smemOutput + topK)[i];
    }
  } else {
    if (topK <= kNumFinalItems) {
      for (int i = threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
        if (stride1 == 1) {
          // stride1 == 1 will use vectorized_process, which indexes already skip
          // the rowStart.
          outIndices[i] = smemOutput[i];
        } else {
          outIndices[i] = smemOutput[i] - rowStart;
        }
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

template <int kNumThreadsPerBlock, bool useRadixSort>
static __global__ __launch_bounds__(kNumThreadsPerBlock) void topKPerRowPrefill(
    const float* logits, const int* rowStarts, const int* rowEnds,
    int* outIndices, int stride0, int stride1, const int topK,
    const int offsetIndex) {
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
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, stride1, topK);
}

template <int kNumThreadsPerBlock, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false>
static __global__ __launch_bounds__(kNumThreadsPerBlock) void topKPerRowDecode(
    const float* logits, const int* seqLens, int* outIndices, int stride0,
    int stride1, const int topK, int next_n, int seqLensIs2D = 0,
    float* outLogits = nullptr, const int numBlocksToMerge = 0,
    const int* indices = nullptr, int* rowOutIndices = nullptr) {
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
    if (rowEnd <= topK) {
      // Split blocks would pad to k with -FLT_MAX, which serializes the merge.
      // Block 0 writes the row's indices to the output instead.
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
    if (rowEnd <= topK) return;
    rowEnd = numBlocksToMerge * topK;
    indices += static_cast<int64_t>(rowIdx) * numBlocksToMerge * topK;
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  }
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, useRadixSort,
                multipleBlocksPerRow, mergeBlocks>(
      indices, logits, rowStart, rowEnd, outIndices, outLogits, stride1, topK);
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
  if (useGfx950TopK512(topK, stride1, numRows, numColumns)) {
    launchGfx950TopK512(logits, seqLens, indices, numRows, stride0, next_n,
                        seqLensIs2D, stream);
    return;
  }
#endif

  if (numColumns < kSortingAlgorithmThreshold) {
    STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        (vllm::topKPerRowDecode<kNumThreadsPerBlock, false>),
        topK * sizeof(int32_t)));
    // Use insertion sort
    vllm::topKPerRowDecode<kNumThreadsPerBlock, false>
        <<<numRows, kNumThreadsPerBlock, topK * sizeof(int32_t), stream>>>(
            logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
            static_cast<int>(stride1), static_cast<int>(topK),
            static_cast<int>(next_n), seqLensIs2D);
  } else if (numColumns < kSplitWorkThreshold) {
    STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        (vllm::topKPerRowDecode<kNumThreadsPerBlock, true>),
        topK * sizeof(int32_t)));
    // From this threshold, use radix sort instead
    vllm::topKPerRowDecode<kNumThreadsPerBlock, true>
        <<<numRows, kNumThreadsPerBlock, topK * sizeof(int32_t), stream>>>(
            logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
            static_cast<int>(stride1), static_cast<int>(topK),
            static_cast<int>(next_n), seqLensIs2D);
  } else {
    // Long sequences are run in two steps
#ifdef USE_ROCM
    const bool useGfx950DeviceLengthAwareTopK1024 =
        topK == 1024 && numRows > 64 && numRows <= 256 &&
        std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
    if (useGfx950DeviceLengthAwareTopK1024) {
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

    if (useGfx950TopK1024) {
      constexpr int kNumThreadsPerSplitBlock = 1024;
      vllm::topKPerRowDecode<kNumThreadsPerSplitBlock, true, true>
          <<<dim3(numRows, multipleBlocksPerRowConfig),
             kNumThreadsPerSplitBlock, 2 * topK * sizeof(int32_t), stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>(), 0, nullptr,
              indices.mutable_data_ptr<int>());
    } else {
      STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
          (vllm::topKPerRowDecode<kNumThreadsPerBlock, true, true>),
          2 * topK * sizeof(int32_t)));
      vllm::topKPerRowDecode<kNumThreadsPerBlock, true, true>
          <<<dim3(numRows, multipleBlocksPerRowConfig), kNumThreadsPerBlock,
             2 * topK * sizeof(int32_t), stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>(), 0, nullptr,
              indices.mutable_data_ptr<int>());
    }

    constexpr int kNumThreadsPerBlockMerge = 1024;
    STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        (vllm::topKPerRowDecode<kNumThreadsPerBlockMerge, true, false, true>),
        topK * sizeof(int32_t)));
    vllm::topKPerRowDecode<kNumThreadsPerBlockMerge, true, false, true>
        <<<numRows, kNumThreadsPerBlockMerge, topK * sizeof(int32_t), stream>>>(
            outLogitsAux.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), multipleBlocksPerRowConfig * topK,
            1, static_cast<int>(topK), static_cast<int>(next_n), seqLensIs2D,
            nullptr, multipleBlocksPerRowConfig,
            outIndicesAux.const_data_ptr<int>());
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

  int numInsertionBlocks =
      std::min(static_cast<int>(numRows), kSortingAlgorithmThreshold);
  STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
      (vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>),
      topK * sizeof(int32_t)));
  vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>
      <<<numInsertionBlocks, kNumThreadsPerBlock, topK * sizeof(int32_t),
         stream>>>(logits.const_data_ptr<float>(),
                   rowStarts.const_data_ptr<int>(),
                   rowEnds.const_data_ptr<int>(),
                   indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
                   static_cast<int>(stride1), static_cast<int>(topK), 0);

  if (numRows > kSortingAlgorithmThreshold) {
    int numRadixBlocks = numRows - kSortingAlgorithmThreshold;
    STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        (vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>),
        topK * sizeof(int32_t)));
    vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>
        <<<numRadixBlocks, kNumThreadsPerBlock, topK * sizeof(int32_t),
           stream>>>(
            logits.const_data_ptr<float>(), rowStarts.const_data_ptr<int>(),
            rowEnds.const_data_ptr<int>(), indices.mutable_data_ptr<int>(),
            static_cast<int>(stride0), static_cast<int>(stride1),
            static_cast<int>(topK), kSortingAlgorithmThreshold);
  }
}
