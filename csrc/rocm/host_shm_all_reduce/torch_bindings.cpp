// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <string>

#ifdef USE_ROCM
int64_t host_shm_ar_init(const std::string& shm_name, int64_t rank,
                         int64_t world_size, bool create);
void host_shm_ar_unlink(const std::string& shm_name);
void host_shm_ar_destroy(int64_t handle);
void host_shm_ar_all_reduce(int64_t handle, torch::stable::Tensor& inp,
                            torch::stable::Tensor& out);
int64_t host_shm_ar_max_size();

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, custom_ar) {
  // ROCm host-mapped shared-memory small-message all-reduce fallback.
  custom_ar.def(
      "host_shm_ar_init(str shm_name, int rank, int world_size, bool create) "
      "-> int");
  custom_ar.def("host_shm_ar_unlink(str shm_name) -> ()");
  custom_ar.def("host_shm_ar_destroy(int handle) -> ()");
  custom_ar.def(
      "host_shm_ar_all_reduce(int handle, Tensor inp, Tensor(a!) out) -> ()");
  custom_ar.def("host_shm_ar_max_size() -> int");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, custom_ar) {
  custom_ar.impl("host_shm_ar_all_reduce", TORCH_BOX(&host_shm_ar_all_reduce));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, custom_ar) {
  custom_ar.impl("host_shm_ar_init", TORCH_BOX(&host_shm_ar_init));
  custom_ar.impl("host_shm_ar_unlink", TORCH_BOX(&host_shm_ar_unlink));
  custom_ar.impl("host_shm_ar_destroy", TORCH_BOX(&host_shm_ar_destroy));
  custom_ar.impl("host_shm_ar_max_size", TORCH_BOX(&host_shm_ar_max_size));
}
#endif
