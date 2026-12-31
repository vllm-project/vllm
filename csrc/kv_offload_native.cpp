// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// GIL-free fill of direct-layout KV offload copy descriptors.
//
// The CPU offload worker fills one src/dst/size entry per page copy before
// submitting the batch. Doing that from Python holds the GIL for the whole
// reload. This module writes the same descriptors in C++ with the GIL
// released. Stream wait, event, poll, and fence stay in the existing handler.

#include <Python.h>

#include <cstdint>
#include <cstring>

namespace {

struct Buffer {
  Py_buffer view{};
  bool held = false;

  ~Buffer() { release(); }

  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  bool acquire(PyObject* obj, int flags) {
    release();
    if (PyObject_GetBuffer(obj, &view, flags) != 0) {
      return false;
    }
    held = true;
    return true;
  }

  void release() {
    if (held) {
      PyBuffer_Release(&view);
      held = false;
    }
  }

  bool contiguous_1d() const {
    return held && view.ndim == 1 && PyBuffer_IsContiguous(&view, 'C');
  }
};

bool as_u64(const Buffer& buf, const uint64_t** data, Py_ssize_t* n) {
  if (!buf.contiguous_1d() || buf.view.itemsize != 8) {
    PyErr_SetString(PyExc_TypeError, "expected a contiguous 1-D 8-byte buffer");
    return false;
  }
  *data = static_cast<const uint64_t*>(buf.view.buf);
  *n = buf.view.len / 8;
  return true;
}

bool as_i32(const Buffer& buf, const int32_t** data, Py_ssize_t* n) {
  if (!buf.contiguous_1d() || buf.view.itemsize != 4) {
    PyErr_SetString(PyExc_TypeError, "expected a contiguous 1-D int32 buffer");
    return false;
  }
  *data = static_cast<const int32_t*>(buf.view.buf);
  *n = buf.view.len / 4;
  return true;
}

int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

void fill_cpu_ptrs(uint64_t* out, int64_t n, const int32_t* block_ids,
                   int64_t n_ids, uint64_t base, uint64_t stride,
                   uint64_t row_size, int blocks_per_chunk, int skip) {
  if (blocks_per_chunk == 1) {
    for (int64_t i = 0; i < n; ++i) {
      out[i] = base + static_cast<uint64_t>(block_ids[i]) * stride;
    }
    return;
  }
  const uint64_t page = row_size / static_cast<uint64_t>(blocks_per_chunk);
  int64_t written = 0;
  int64_t flat = 0;
  for (int64_t b = 0; b < n_ids && written < n; ++b) {
    const uint64_t row = base + static_cast<uint64_t>(block_ids[b]) * stride;
    for (int s = 0; s < blocks_per_chunk && written < n; ++s, ++flat) {
      if (flat < skip) {
        continue;
      }
      out[written++] = row + static_cast<uint64_t>(s) * page;
    }
  }
}

PyObject* fill_direct_ops(PyObject* /*self*/, PyObject* args) {
  PyObject *src_obj, *dst_obj, *sizes_obj, *dev_obj, *cpu_ids_obj;
  PyObject *bases_obj, *strides_obj, *row_sizes_obj;
  PyObject *group_sizes_obj, *group_refs_obj, *block_indices_obj;
  PyObject *ref_tensors_obj, *ref_pages_obj;
  int blocks_per_chunk = 0;
  int device_to_cpu = 0;
  if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOii", &src_obj, &dst_obj, &sizes_obj,
                        &dev_obj, &cpu_ids_obj, &bases_obj, &strides_obj,
                        &row_sizes_obj, &group_sizes_obj, &group_refs_obj,
                        &block_indices_obj, &ref_tensors_obj, &ref_pages_obj,
                        &blocks_per_chunk, &device_to_cpu)) {
    return nullptr;
  }
  if (blocks_per_chunk <= 0) {
    PyErr_SetString(PyExc_ValueError, "blocks_per_chunk must be positive");
    return nullptr;
  }

  Buffer src_b, dst_b, sizes_b, dev_b, cpu_b, bases_b, strides_b, rows_b;
  Buffer gs_b, gr_b, bi_b, rt_b, rp_b;
  const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
  const int wflags = flags | PyBUF_WRITABLE;
  if (!src_b.acquire(src_obj, wflags) || !dst_b.acquire(dst_obj, wflags) ||
      !sizes_b.acquire(sizes_obj, wflags) || !dev_b.acquire(dev_obj, flags) ||
      !cpu_b.acquire(cpu_ids_obj, flags) ||
      !bases_b.acquire(bases_obj, flags) ||
      !strides_b.acquire(strides_obj, flags) ||
      !rows_b.acquire(row_sizes_obj, flags) ||
      !gs_b.acquire(group_sizes_obj, flags) ||
      !gr_b.acquire(group_refs_obj, flags) ||
      !bi_b.acquire(block_indices_obj, flags) ||
      !rt_b.acquire(ref_tensors_obj, flags) ||
      !rp_b.acquire(ref_pages_obj, flags)) {
    return nullptr;
  }

  uint64_t* src = nullptr;
  uint64_t* dst = nullptr;
  const uint64_t* dev = nullptr;
  const uint64_t* bases = nullptr;
  const uint64_t* strides = nullptr;
  const uint64_t* row_sizes = nullptr;
  const uint64_t* ref_pages = nullptr;
  int64_t* sizes = nullptr;
  const int32_t* cpu_ids = nullptr;
  const int32_t* group_sizes = nullptr;
  const int32_t* group_refs = nullptr;
  const int32_t* block_indices = nullptr;
  const int32_t* ref_tensors = nullptr;
  Py_ssize_t n_src = 0, n_dst = 0, n_sizes = 0, n_dev = 0, n_cpu = 0;
  Py_ssize_t n_bases = 0, n_strides = 0, n_rows = 0, n_groups = 0, n_grefs = 0;
  Py_ssize_t n_bi = 0, n_rt = 0, n_rp = 0;

  if (!src_b.contiguous_1d() || src_b.view.itemsize != 8 ||
      !dst_b.contiguous_1d() || dst_b.view.itemsize != 8 ||
      !sizes_b.contiguous_1d() || sizes_b.view.itemsize != 8) {
    PyErr_SetString(PyExc_TypeError,
                    "src/dst/sizes must be contiguous 1-D 8-byte buffers");
    return nullptr;
  }
  src = static_cast<uint64_t*>(src_b.view.buf);
  dst = static_cast<uint64_t*>(dst_b.view.buf);
  sizes = static_cast<int64_t*>(sizes_b.view.buf);
  n_src = src_b.view.len / 8;
  n_dst = dst_b.view.len / 8;
  n_sizes = sizes_b.view.len / 8;
  if (n_src != n_dst || n_src != n_sizes) {
    PyErr_SetString(PyExc_ValueError, "src/dst/sizes lengths must match");
    return nullptr;
  }
  if (!as_u64(dev_b, &dev, &n_dev) || !as_i32(cpu_b, &cpu_ids, &n_cpu) ||
      !as_u64(bases_b, &bases, &n_bases) ||
      !as_u64(strides_b, &strides, &n_strides) ||
      !as_u64(rows_b, &row_sizes, &n_rows) ||
      !as_i32(gs_b, &group_sizes, &n_groups) ||
      !as_i32(gr_b, &group_refs, &n_grefs) ||
      !as_i32(bi_b, &block_indices, &n_bi) ||
      !as_i32(rt_b, &ref_tensors, &n_rt) || !as_u64(rp_b, &ref_pages, &n_rp)) {
    return nullptr;
  }
  if (n_bases != n_strides || n_bases != n_rows || n_groups != n_grefs ||
      n_groups != n_bi || n_rt != n_rp) {
    PyErr_SetString(PyExc_ValueError, "layout buffer lengths must match");
    return nullptr;
  }

  int64_t cpu_offset = 0;
  int64_t op_idx = 0;
  int64_t dev_offset = 0;
  int64_t ref_offset = 0;
  int64_t nbytes = 0;
  for (Py_ssize_t g = 0; g < n_groups; ++g) {
    const int32_t group_size = group_sizes[g];
    const int32_t n_refs = group_refs[g];
    if (group_size < 0 || n_refs < 0) {
      PyErr_SetString(PyExc_ValueError, "group sizes must be non-negative");
      return nullptr;
    }
    if (group_size == 0) {
      ref_offset += n_refs;
      continue;
    }
    if (block_indices[g] < 0) {
      PyErr_SetString(PyExc_ValueError, "block index must be non-negative");
      return nullptr;
    }
    const int skip = block_indices[g] % blocks_per_chunk;
    const int64_t n_chunks =
        cdiv(static_cast<int64_t>(group_size) + skip, blocks_per_chunk);
    if (cpu_offset + n_chunks > n_cpu ||
        dev_offset + static_cast<int64_t>(group_size) * n_refs > n_dev ||
        ref_offset + n_refs > n_rt ||
        op_idx + static_cast<int64_t>(group_size) * n_refs > n_src) {
      PyErr_SetString(PyExc_ValueError,
                      "copy descriptor buffers are too small");
      return nullptr;
    }
    if (n_chunks * blocks_per_chunk - skip < group_size) {
      PyErr_SetString(PyExc_ValueError,
                      "CPU block ids do not cover this group");
      return nullptr;
    }
    for (int32_t d = 0; d < n_refs; ++d) {
      const int32_t t_idx = ref_tensors[ref_offset + d];
      if (t_idx < 0 || t_idx >= n_bases) {
        PyErr_SetString(PyExc_ValueError, "tensor index out of range");
        return nullptr;
      }
      if (blocks_per_chunk > 1 &&
          row_sizes[t_idx] % static_cast<uint64_t>(blocks_per_chunk) != 0) {
        PyErr_SetString(PyExc_ValueError,
                        "CPU row size must be divisible by blocks_per_chunk");
        return nullptr;
      }
    }
    cpu_offset += n_chunks;
    dev_offset += static_cast<int64_t>(group_size) * n_refs;
    ref_offset += n_refs;
    op_idx += static_cast<int64_t>(group_size) * n_refs;
  }
  if (cpu_offset != n_cpu) {
    PyErr_SetString(PyExc_ValueError,
                    "CPU block id count does not match groups");
    return nullptr;
  }

  cpu_offset = 0;
  op_idx = 0;
  dev_offset = 0;
  ref_offset = 0;

  PyThreadState* saved_thread = PyEval_SaveThread();
  for (Py_ssize_t g = 0; g < n_groups; ++g) {
    const int32_t group_size = group_sizes[g];
    const int32_t n_refs = group_refs[g];
    if (group_size == 0) {
      ref_offset += n_refs;
      continue;
    }
    const int skip = block_indices[g] % blocks_per_chunk;
    const int64_t n_chunks =
        cdiv(static_cast<int64_t>(group_size) + skip, blocks_per_chunk);
    const int32_t* group_cpu = cpu_ids + cpu_offset;
    for (int32_t d = 0; d < n_refs; ++d) {
      const int32_t t_idx = ref_tensors[ref_offset + d];
      const uint64_t page = ref_pages[ref_offset + d];
      uint64_t* dev_out = device_to_cpu ? src + op_idx : dst + op_idx;
      uint64_t* cpu_out = device_to_cpu ? dst + op_idx : src + op_idx;
      std::memcpy(dev_out, dev + dev_offset + d * group_size,
                  static_cast<size_t>(group_size) * sizeof(uint64_t));
      fill_cpu_ptrs(cpu_out, group_size, group_cpu, n_chunks, bases[t_idx],
                    strides[t_idx], row_sizes[t_idx], blocks_per_chunk, skip);
      for (int32_t i = 0; i < group_size; ++i) {
        sizes[op_idx + i] = static_cast<int64_t>(page);
      }
      nbytes += static_cast<int64_t>(group_size) * static_cast<int64_t>(page);
      op_idx += group_size;
    }
    cpu_offset += n_chunks;
    dev_offset += static_cast<int64_t>(group_size) * n_refs;
    ref_offset += n_refs;
  }
  PyEval_RestoreThread(saved_thread);

  return Py_BuildValue("(LL)", static_cast<long long>(op_idx),
                       static_cast<long long>(nbytes));
}

PyMethodDef methods[] = {
    {"fill_direct_ops", fill_direct_ops, METH_VARARGS,
     "fill_direct_ops(src, dst, sizes, device_ptrs, cpu_block_ids,\n"
     "                cpu_bases, cpu_strides, cpu_row_sizes,\n"
     "                group_sizes, group_ref_counts, block_indices,\n"
     "                ref_tensor_idxs, ref_page_sizes,\n"
     "                blocks_per_chunk, device_to_cpu) -> (op_idx, nbytes)\n"
     "\n"
     "Fill direct-layout copy descriptors with the GIL released."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "kv_offload_native",
    "GIL-free descriptor fill for CPU KV offload",
    -1,
    methods,
};

}  // namespace

PyMODINIT_FUNC PyInit_kv_offload_native(void) {
  return PyModule_Create(&module);
}
