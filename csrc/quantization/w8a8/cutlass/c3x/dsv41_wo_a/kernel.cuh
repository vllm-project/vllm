// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "dispatch.h"
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

namespace vllm::dsv41_wo_a {

// X[T,8,4096] and Z[T,8,1024] interleave the groups in memory. With
// swapped operands, column-major D writes the same physical output layout.
template <int TileN, bool Swap>
const char* project(const void* x, const float* sx, const void* w,
                    const float* sw, void* z, int tokens, int device, int sms,
                    const Workspace& workspace, cudaStream_t stream) {
  using namespace cute;
  using Arch = cutlass::arch::Sm90;
  using Op = cutlass::arch::OpClassTensorOp;
  using Row = cutlass::layout::RowMajor;
  using Col = cutlass::layout::ColumnMajor;
  using In = cutlass::float_e4m3_t;
  using Out = cutlass::bfloat16_t;
  using Tile = Shape<_128, Int<TileN>, _128>;
  using Cluster = Shape<_1, _1, _1>;
  using D = std::conditional_t<Swap, Col, Row>;
  using Scale =
      std::conditional_t<Swap,
                         cutlass::detail::Sm90BlockwiseScaleConfig<
                             128, 1, 128, GMMA::Major::K, GMMA::Major::MN>,
                         cutlass::detail::Sm90BlockwiseScaleConfig<
                             1, 128, 128, GMMA::Major::MN, GMMA::Major::K>>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
      float, float, void, D, 8, Out, D, 8,
      cutlass::epilogue::TmaWarpSpecializedCooperative,
      cutlass::epilogue::fusion::Sm90EVT<
          cutlass::epilogue::fusion::Sm90AccFetch>>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch, Op, In, cute::tuple<Row, decltype(Scale::deduce_layoutSFA())>, 16,
      In, cute::tuple<Col, decltype(Scale::deduce_layoutSFB())>, 16, float,
      Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(
          typename Epilogue::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8Blockwise>::
      CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                                      Mainloop, Epilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  constexpr int g = kGroups, n = kOutput, k = kInput;
  auto shape = make_shape(Swap ? n : tokens, Swap ? tokens : n, k, g);
  // FP32 scales have a 16-byte-aligned token pitch. X and Z have only the
  // logical rows, including when the final CTA processes a partial tile.
  int scale_rows = (tokens + 3) / 4 * 4;
  auto scale_shape =
      make_shape(Swap ? n : scale_rows, Swap ? scale_rows : n, k, g);
  typename Kernel::StrideA sa{Swap ? k : g * k, _1{}, Swap ? n * k : k};
  typename Kernel::StrideB sb{Swap ? g * k : k, _1{}, Swap ? k : n * k};
  typename Kernel::StrideD sd;
  if constexpr (Swap) {
    sd = {_1{}, g * n, n};
  } else {
    sd = {g * n, _1{}, n};
  }
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      shape,
      {static_cast<const In*>(Swap ? w : x), sa,
       static_cast<const In*>(Swap ? x : w), sb, Swap ? sw : sx,
       Scale::tile_atom_to_shape_SFA(scale_shape), Swap ? sx : sw,
       Scale::tile_atom_to_shape_SFB(scale_shape)},
      {{}, nullptr, sd, static_cast<Out*>(z), sd}};
  args.hw_info.device_id = device;
  args.hw_info.sm_count = sms;
  if constexpr (Swap) {
    using Raster = decltype(args.scheduler.raster_order);
    args.scheduler.raster_order = Raster::AlongN;
  }
  Gemm op;
  auto status = op.can_implement(args);
  if (status == cutlass::Status::kSuccess) {
    size_t bytes = op.get_workspace_size(args);
    status = op.initialize(args, bytes ? workspace(bytes) : nullptr, stream);
  }
  if (status == cutlass::Status::kSuccess) status = op.run(stream);
  return status == cutlass::Status::kSuccess ? nullptr
                                             : cutlassGetStatusString(status);
}

}  // namespace vllm::dsv41_wo_a
