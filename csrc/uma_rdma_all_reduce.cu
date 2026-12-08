// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "uma_rdma_all_reduce.cuh"

namespace {

using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

bool uma_rdma_ibverbs_available() {
  return vllm::uma_rdma::ibv::Api::get().ok();
}

fptr_t init_uma_rdma(int64_t rank, const std::string& hca_csv,
                     int64_t gid_index, int64_t max_bytes,
                     int64_t multi_channel_threshold, int64_t cpu_core,
                     int64_t qps_per_rail) {
  STD_TORCH_CHECK(gid_index >= 0 && gid_index <= 255);
  STD_TORCH_CHECK(max_bytes > 0 && max_bytes <= (int64_t{1} << 30));
  STD_TORCH_CHECK(multi_channel_threshold >= 0 &&
                  multi_channel_threshold <= static_cast<int64_t>(UINT32_MAX));
  std::vector<std::string> hcas;
  size_t pos = 0;
  while (pos < hca_csv.size()) {
    size_t comma = hca_csv.find(',', pos);
    std::string tok = (comma == std::string::npos)
                          ? hca_csv.substr(pos)
                          : hca_csv.substr(pos, comma - pos);
    if (!tok.empty()) hcas.push_back(tok);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  auto* comm = new vllm::uma_rdma::UmaRdmaComm(
      static_cast<int>(rank), hcas, static_cast<int>(gid_index),
      static_cast<size_t>(max_bytes),
      static_cast<uint32_t>(multi_channel_threshold),
      static_cast<int>(cpu_core), static_cast<int>(qps_per_rail));
  return reinterpret_cast<fptr_t>(comm);
}

torch::stable::Tensor uma_rdma_local_handshake(fptr_t fa) {
  auto* comm = reinterpret_cast<vllm::uma_rdma::UmaRdmaComm*>(fa);
  STD_TORCH_CHECK(comm != nullptr);
  std::string hs = comm->local_handshake();
  auto out = torch::stable::empty(
      {static_cast<int64_t>(hs.size())}, torch::headeronly::ScalarType::Byte,
      std::nullopt, torch::stable::Device(torch::stable::DeviceType::CPU));
  std::memcpy(out.mutable_data_ptr(), hs.data(), hs.size());
  return out;
}

void uma_rdma_connect(fptr_t fa, const torch::stable::Tensor& peer_handshake) {
  auto* comm = reinterpret_cast<vllm::uma_rdma::UmaRdmaComm*>(fa);
  STD_TORCH_CHECK(comm != nullptr);
  STD_TORCH_CHECK(peer_handshake.is_cpu());
  STD_TORCH_CHECK(peer_handshake.is_contiguous());
  STD_TORCH_CHECK(peer_handshake.scalar_type() ==
                  torch::headeronly::ScalarType::Byte);
  std::string peer(
      reinterpret_cast<const char*>(peer_handshake.const_data_ptr()),
      static_cast<size_t>(peer_handshake.numel()));
  comm->connect(peer);
}

void uma_rdma_dispose(fptr_t fa) {
  auto* comm = reinterpret_cast<vllm::uma_rdma::UmaRdmaComm*>(fa);
  if (comm != nullptr) {
    comm->close();
    delete comm;
  }
}

void uma_rdma_all_reduce(fptr_t fa, const torch::stable::Tensor& inp,
                         torch::stable::Tensor& out) {
  auto* comm = reinterpret_cast<vllm::uma_rdma::UmaRdmaComm*>(fa);
  STD_TORCH_CHECK(comm != nullptr);
  STD_TORCH_CHECK(inp.get_device_index() == out.get_device_index());
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());

  STD_TORCH_CHECK(inp.is_contiguous() && out.is_contiguous());
  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type());
  STD_TORCH_CHECK(inp.numel() == out.numel());

  const int64_t nbytes_i64 = inp.numel() * inp.element_size();
  STD_TORCH_CHECK(nbytes_i64 > 0 &&
                  static_cast<size_t>(nbytes_i64) <= comm->max_bytes() &&
                  (nbytes_i64 % 16 == 0));
  STD_TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(inp.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) & 15u) == 0);
  const uint32_t nbytes = static_cast<uint32_t>(nbytes_i64);

  switch (out.scalar_type()) {
    case torch::headeronly::ScalarType::BFloat16:
      comm->all_reduce<__nv_bfloat16>(inp.const_data_ptr(),
                                      out.mutable_data_ptr(), nbytes, stream);
      break;
    case torch::headeronly::ScalarType::Half:
      comm->all_reduce<__half>(inp.const_data_ptr(), out.mutable_data_ptr(),
                               nbytes, stream);
      break;
    case torch::headeronly::ScalarType::Float:
      comm->all_reduce<float>(inp.const_data_ptr(), out.mutable_data_ptr(),
                              nbytes, stream);
      break;
    default:
      throw std::runtime_error(
          "uma_rdma_all_reduce only supports bfloat16, float16, and float32");
  }
}

void uma_rdma_all_gather(fptr_t fa, const torch::stable::Tensor& inp,
                         torch::stable::Tensor& out) {
  auto* comm = reinterpret_cast<vllm::uma_rdma::UmaRdmaComm*>(fa);
  STD_TORCH_CHECK(comm != nullptr);
  STD_TORCH_CHECK(inp.get_device_index() == out.get_device_index());
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());

  STD_TORCH_CHECK(inp.is_contiguous() && out.is_contiguous());
  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type());
  STD_TORCH_CHECK(out.numel() == inp.numel() * 2);

  const int64_t nbytes_i64 = inp.numel() * inp.element_size();
  STD_TORCH_CHECK(nbytes_i64 > 0 &&
                  static_cast<size_t>(nbytes_i64) <= comm->max_bytes());
  const uint32_t nbytes = static_cast<uint32_t>(nbytes_i64);

  comm->all_gather(inp.const_data_ptr(), out.mutable_data_ptr(), nbytes,
                   stream);
}

void uma_rdma_reduce_scatter(fptr_t fa, const torch::stable::Tensor& inp,
                             torch::stable::Tensor& out) {
  auto* comm = reinterpret_cast<vllm::uma_rdma::UmaRdmaComm*>(fa);
  STD_TORCH_CHECK(comm != nullptr);
  STD_TORCH_CHECK(inp.get_device_index() == out.get_device_index());
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());

  STD_TORCH_CHECK(inp.is_contiguous() && out.is_contiguous());
  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type());
  STD_TORCH_CHECK(inp.numel() == out.numel() * 2);

  const int64_t half_bytes_i64 = out.numel() * out.element_size();
  STD_TORCH_CHECK(half_bytes_i64 > 0 &&
                  static_cast<size_t>(half_bytes_i64) <= comm->max_bytes() &&
                  (half_bytes_i64 % 16 == 0));
  STD_TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(inp.const_data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) & 15u) == 0);
  const uint32_t half_bytes = static_cast<uint32_t>(half_bytes_i64);

  switch (out.scalar_type()) {
    case torch::headeronly::ScalarType::BFloat16:
      comm->reduce_scatter<__nv_bfloat16>(
          inp.const_data_ptr(), out.mutable_data_ptr(), half_bytes, stream);
      break;
    case torch::headeronly::ScalarType::Half:
      comm->reduce_scatter<__half>(inp.const_data_ptr(), out.mutable_data_ptr(),
                                   half_bytes, stream);
      break;
    case torch::headeronly::ScalarType::Float:
      comm->reduce_scatter<float>(inp.const_data_ptr(), out.mutable_data_ptr(),
                                  half_bytes, stream);
      break;
    default:
      throw std::runtime_error(
          "uma_rdma_reduce_scatter only supports bfloat16, float16, float32");
  }
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, uma_rdma) {
  uma_rdma.def("uma_rdma_ibverbs_available() -> bool");
  uma_rdma.def(
      "init_uma_rdma(int rank, str hca_csv, int gid_index, int max_bytes, "
      "int multi_channel_threshold, int cpu_core, int qps_per_rail) -> int");
  uma_rdma.def("uma_rdma_local_handshake(int fa) -> Tensor");
  uma_rdma.def("uma_rdma_connect(int fa, Tensor peer_handshake) -> ()");
  uma_rdma.def("uma_rdma_dispose(int fa) -> ()");
  uma_rdma.def("uma_rdma_all_reduce(int fa, Tensor inp, Tensor! out) -> ()");
  uma_rdma.def("uma_rdma_all_gather(int fa, Tensor inp, Tensor! out) -> ()");
  uma_rdma.def(
      "uma_rdma_reduce_scatter(int fa, Tensor inp, Tensor! out) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, uma_rdma) {
  uma_rdma.impl("uma_rdma_ibverbs_available",
                TORCH_BOX(&uma_rdma_ibverbs_available));
  uma_rdma.impl("init_uma_rdma", TORCH_BOX(&init_uma_rdma));
  uma_rdma.impl("uma_rdma_local_handshake",
                TORCH_BOX(&uma_rdma_local_handshake));
  uma_rdma.impl("uma_rdma_connect", TORCH_BOX(&uma_rdma_connect));
  uma_rdma.impl("uma_rdma_dispose", TORCH_BOX(&uma_rdma_dispose));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, uma_rdma) {
  uma_rdma.impl("uma_rdma_all_reduce", TORCH_BOX(&uma_rdma_all_reduce));
  uma_rdma.impl("uma_rdma_all_gather", TORCH_BOX(&uma_rdma_all_gather));
  uma_rdma.impl("uma_rdma_reduce_scatter", TORCH_BOX(&uma_rdma_reduce_scatter));
}
