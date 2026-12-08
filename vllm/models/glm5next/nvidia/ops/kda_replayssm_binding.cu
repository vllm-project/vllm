#include <tvm/ffi/tvm_ffi.h>
#include <tvm/ffi/extra/c_env_api.h>
#include "kda_replayssm.cuh"

#include <initializer_list>

using tvm::ffi::TensorView;

namespace {

void check_ndim(const TensorView& t, const char* name, int ndim) {
  TVM_FFI_CHECK(t.ndim() == ndim, ValueError)
      << name << ": expected " << ndim << " dims, got " << t.ndim();
}

void check_tensor(const TensorView& t, const char* name,
                  std::initializer_list<int64_t> shape, int code, int bits,
                  int device_id, bool view = false) {
  check_ndim(t, name, static_cast<int>(shape.size()));
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    int64_t want = shape.begin()[i];
    TVM_FFI_CHECK(t.size(i) == want, ValueError)
        << name << ": size(" << i << ") is " << t.size(i) << ", expected "
        << want;
    TVM_FFI_CHECK(
        want == 1 || t.stride(i) == stride || (view && i + 1 < t.ndim()),
        ValueError)
        << name << ": not contiguous";
    stride *= want;
  }
  TVM_FFI_CHECK(
      t.dtype().code == code && t.dtype().bits == bits && t.dtype().lanes == 1,
      ValueError)
      << name << ": wrong dtype";
  TVM_FFI_CHECK(
      t.device().device_type == kDLCUDA && t.device().device_id == device_id,
      ValueError)
      << name << ": must be on the same CUDA device as the first tensor";
}

template <typename T>
T* ptr_at(const TensorView& t) {
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(t.data_ptr()) +
                              t.byte_offset());
}

template <size_t K>
void copy_strides(const TensorView& t, int64_t (&strides)[K]) {
  for (size_t i = 0; i < K; ++i) strides[i] = t.stride(i);
}

void check_ring(const TensorView& t, const char* name, int64_t S, int64_t H,
                int64_t R, int64_t D, int device) {
  check_tensor(t, name, {S, H, R, D}, kDLFloat, 32, device, true);
  TVM_FFI_CHECK(t.stride(1) == R * D && t.stride(2) == D, ValueError)
      << name << ": inner dims not contiguous";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(ptr_at<float>(t)) % 16 == 0 &&
                    t.stride(0) % 4 == 0,
                ValueError)
      << name << ": base and slot stride must be 16-byte aligned";
}

void step_impl(TensorView x, TensorView beta, TensorView f_a, TensorView g_a,
               TensorView conv_weight, TensorView A_log, TensorView dt_bias,
               TensorView f_b_weight, TensorView g_b_weight,
               TensorView norm_weight, TensorView query_start_loc,
               TensorView slot, TensorView ring_slot, TensorView num_accepted,
               TensorView ring_start, TensorView num_committed,
               TensorView conv_state, TensorView checkpoint, TensorView u_ring,
               TensorView k_ring, TensorView g_ring, TensorView out,
               double lower_bound, double scale, double norm_eps,
               TensorView scratch, int64_t num_sms) {
  check_ndim(x, "x", 4);
  check_ndim(conv_weight, "conv_weight", 4);
  check_ndim(slot, "slot", 1);
  check_ndim(conv_state, "conv_state", 5);
  check_ndim(u_ring, "u_ring", 4);
  check_ndim(out, "out", 3);
  const int64_t M = x.size(0);
  const int64_t P = x.size(1);
  const int64_t H = x.size(2);
  const int64_t D = x.size(3);
  const int64_t N = slot.size(0);
  const int64_t T = conv_state.size(1) - 2;
  const int64_t W = conv_weight.size(1);
  const int64_t S = conv_state.size(0);
  const int64_t R = u_ring.size(2);
  TVM_FFI_CHECK(R == 32, ValueError) << "rings: " << R << " rows, expected 32";
  const int64_t MO = out.size(0);
  const int device = x.device().device_id;
  check_tensor(x, "x", {M, P, H, D}, kDLBfloat, 16, device, true);
  check_tensor(beta, "beta", {M, H}, kDLBfloat, 16, device, true);
  check_tensor(f_a, "f_a", {M, D}, kDLBfloat, 16, device, true);
  check_tensor(g_a, "g_a", {M, D}, kDLBfloat, 16, device, true);
  check_tensor(conv_weight, "conv_weight", {P, W, H, D}, kDLFloat, 32, device);
  check_tensor(A_log, "A_log", {H}, kDLFloat, 32, device);
  check_tensor(dt_bias, "dt_bias", {H, D}, kDLFloat, 32, device);
  check_tensor(f_b_weight, "f_b_weight", {H, D, D}, kDLBfloat, 16, device);
  check_tensor(g_b_weight, "g_b_weight", {H, D, D}, kDLBfloat, 16, device);
  check_tensor(norm_weight, "norm_weight", {D}, kDLFloat, 32, device);
  check_tensor(query_start_loc, "query_start_loc", {N + 1}, kDLInt, 32, device);
  check_tensor(slot, "slot", {N}, kDLInt, 32, device);
  check_tensor(ring_slot, "ring_slot", {N}, kDLInt, 32, device);
  check_tensor(num_accepted, "num_accepted", {N}, kDLInt, 32, device);
  check_tensor(ring_start, "ring_start", {N}, kDLInt, 32, device);
  check_tensor(num_committed, "num_committed", {N}, kDLInt, 32, device);
  check_tensor(conv_state, "conv_state", {S, T + 2, P, H, D}, kDLBfloat, 16,
               device, true);
  check_tensor(checkpoint, "checkpoint", {S, H, D, D}, kDLFloat, 32, device,
               true);
  check_ring(u_ring, "u_ring", S, H, R, D, device);
  check_ring(k_ring, "k_ring", S, H, R, D, device);
  check_ring(g_ring, "g_ring", S, H, R, D, device);
  check_tensor(out, "out", {MO, H, D}, kDLBfloat, 16, device);
  const kda_replayssm::Dims dims{N, T, H, D, P, W, S, R, M, MO};
  size_t scratch_need = 0;
  kda_replayssm::kernel_workspace(dims, &scratch_need);
  check_tensor(scratch, "scratch", {scratch.ndim() == 1 ? scratch.size(0) : -1},
               kDLUInt, 8, device);
  TVM_FFI_CHECK(static_cast<size_t>(scratch.size(0)) >= scratch_need,
                ValueError)
      << "scratch too small";
  kda_replayssm::Args args;
  args.dims = dims;
  args.x = ptr_at<const __nv_bfloat16>(x);
  copy_strides(x, args.x_stride);
  args.beta = ptr_at<const __nv_bfloat16>(beta);
  copy_strides(beta, args.beta_stride);
  args.f_a = ptr_at<const __nv_bfloat16>(f_a);
  copy_strides(f_a, args.f_a_stride);
  args.g_a = ptr_at<const __nv_bfloat16>(g_a);
  copy_strides(g_a, args.g_a_stride);
  args.conv_weight = ptr_at<const float>(conv_weight);
  args.A_log = ptr_at<const float>(A_log);
  args.dt_bias = ptr_at<const float>(dt_bias);
  args.f_b_weight = ptr_at<const __nv_bfloat16>(f_b_weight);
  args.g_b_weight = ptr_at<const __nv_bfloat16>(g_b_weight);
  args.norm_weight = ptr_at<const float>(norm_weight);
  args.query_start_loc = ptr_at<const int32_t>(query_start_loc);
  args.slot = ptr_at<const int32_t>(slot);
  args.ring_slot = ptr_at<const int32_t>(ring_slot);
  args.num_accepted = ptr_at<const int32_t>(num_accepted);
  args.ring_start = ptr_at<const int32_t>(ring_start);
  args.num_committed = ptr_at<const int32_t>(num_committed);
  args.conv_state = ptr_at<__nv_bfloat16>(conv_state);
  copy_strides(conv_state, args.conv_state_stride);
  args.checkpoint = ptr_at<float>(checkpoint);
  copy_strides(checkpoint, args.checkpoint_stride);
  args.u_ring = ptr_at<float>(u_ring);
  args.u_ring_stride0 = u_ring.stride(0);
  args.k_ring = ptr_at<float>(k_ring);
  args.k_ring_stride0 = k_ring.stride(0);
  args.g_ring = ptr_at<float>(g_ring);
  args.g_ring_stride0 = g_ring.stride(0);
  args.out = ptr_at<__nv_bfloat16>(out);
  args.lower_bound = static_cast<float>(lower_bound);
  args.scale = static_cast<float>(scale);
  args.norm_eps = static_cast<float>(norm_eps);
  kda_replayssm::Ctx ctx;
  ctx.stream = static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(x.device().device_type, device));
  ctx.scratch = ptr_at<void>(scratch);
  ctx.num_sms = num_sms;
  kda_replayssm::kernel_run(args, ctx);
  cudaError_t err = cudaGetLastError();
  TVM_FFI_CHECK(err == cudaSuccess, RuntimeError)
      << "kernel_run: " << cudaGetErrorString(err);
}

int64_t scratch_bytes_impl(int64_t M, int64_t H, int64_t D) {
  kda_replayssm::Dims dims{};
  dims.M = M, dims.H = H, dims.D = D;
  size_t bytes = 0;
  kda_replayssm::kernel_workspace(dims, &bytes);
  return static_cast<int64_t>(bytes);
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(step, step_impl);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scratch_bytes, scratch_bytes_impl);
