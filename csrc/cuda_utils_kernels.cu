#include "cuda_utils.h"
#include <map>
#include <mutex>

#ifdef USE_ROCM
  #include <hip/hip_runtime.h>
  #include <hip/hip_runtime_api.h>
#endif

int64_t get_device_attribute(int64_t attribute, int64_t device_id) {
  int device = static_cast<int>(device_id);
  if (device < 0) {
    CUDA_CHECK(cudaGetDevice(&device));
  }

  using CacheKey = std::pair<int, int>;
  static std::map<CacheKey, int> cache;
  static std::mutex cache_mutex;
  const CacheKey key{device, static_cast<int>(attribute)};
  {
    const std::lock_guard<std::mutex> lock(cache_mutex);
    const auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second;
    }
  }

  int value;
  CUDA_CHECK(cudaDeviceGetAttribute(
      &value, static_cast<cudaDeviceAttr>(attribute), device));

  const std::lock_guard<std::mutex> lock(cache_mutex);
  return cache.emplace(key, value).first->second;
}

int64_t get_max_shared_memory_per_block_device_attribute(int64_t device_id) {
  int64_t attribute;
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html
  // cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 if not is_hip() else 74

#ifdef USE_ROCM
  attribute = hipDeviceAttributeMaxSharedMemoryPerBlock;
#else
  attribute = cudaDevAttrMaxSharedMemoryPerBlockOptin;
#endif

  return get_device_attribute(attribute, device_id);
}
