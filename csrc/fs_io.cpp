// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <Python.h>

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstring>
#include <exception>
#include <filesystem>
#include <new>
#include <string>
#include <vector>

#if defined(O_DIRECT)
constexpr int kODirectFlag = O_DIRECT;
#else
constexpr int kODirectFlag = 0;
#endif

extern "C" {

namespace {

// Returns 0 on success, or the std::error_code's POSIX-compatible value on
// failure, mirroring the errno convention used by the syscalls below.
inline int ensure_parent_dirs(const std::string& path) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (parent.empty()) {
    return 0;
  }
  std::error_code ec;
  std::filesystem::create_directories(parent, ec);
  return ec ? ec.value() : 0;
}

// Returned by _store_block when dest_path already exists and nothing is
// written.
constexpr int kAlreadyPresent = -1;

// Returned by _store_block when write(2) stored only part of a block. It is
// not an errno: a short write sets none, so there is no real one to report.
constexpr int kShortWrite = -2;

// Core single-block store: src/size are raw pointer + byte count. Returns 0
// on success, kAlreadyPresent if dest_path exists, kShortWrite on a short
// write, or the errno of the failing step on failure -- captured before any
// subsequent cleanup call can overwrite it. On failure, the temp file is
// removed.
inline int _store_block(const char* tmp_path, const char* dest_path,
                        const char* src, size_t size, bool use_o_direct) {
  if (access(dest_path, F_OK) == 0) {
    return kAlreadyPresent;
  }

  if (const int err = ensure_parent_dirs(dest_path); err != 0) {
    return err;
  }

  const int o_direct_flag = use_o_direct ? kODirectFlag : 0;
  const int fd = open(
      tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_TRUNC | o_direct_flag, 0644);
  if (fd < 0) {
    return errno;
  }

  const ssize_t written = write(fd, src, size);
  if (written < 0 || static_cast<size_t>(written) != size) {
    const int err = written < 0 ? errno : kShortWrite;
    close(fd);  // Best-effort cleanup; the real error is already captured.
    unlink(tmp_path);
    return err;
  }

  if (close(fd) != 0) {
    const int err = errno;
    unlink(tmp_path);
    return err;
  }

  if (rename(tmp_path, dest_path) != 0) {
    const int err = errno;
    unlink(tmp_path);
    // Another writer published this block after the access() above; some
    // shared filesystems fail rename(2) with EEXIST instead of replacing.
    // File names are content hashes, so the file already in place holds this
    // block and the store is done. The bytes were written, so for bandwidth
    // accounting the block still counts as transferred.
    return err == EEXIST ? 0 : err;
  }

  return 0;
}

// Core single-block load: dst/size are raw pointer + byte count. Returns 0
// on success, or the errno of the failing step on failure. Removes the source
// file ONLY on a provable short read (the read completed but returned fewer
// bytes than requested): stores are atomic, so a too-short file is genuine
// corruption. Open failures and read errors (bytes_read < 0) are
// transient/ambiguous and leave the file untouched; a close failure after a
// full read is harmless and does not fail the load.
inline int _load_block(const char* source_path, char* dst, size_t size,
                       bool use_o_direct) {
  const int o_direct_flag = use_o_direct ? kODirectFlag : 0;
  const int fd = open(source_path, O_RDONLY | o_direct_flag, 0);
  if (fd < 0) {
    return errno;
  }

  const ssize_t bytes_read = read(fd, dst, size);
  if (bytes_read < 0) {
    // Transient read error: leave the file untouched.
    const int err = errno;
    close(fd);
    return err;
  }
  if (static_cast<size_t>(bytes_read) < size) {
    // Provable short read: the block is genuinely corrupt, so remove it.
    close(fd);
    unlink(source_path);
    return EIO;
  }

  // A close error after a successful full read is harmless: the data is
  // already in the destination buffer, so the load succeeds.
  close(fd);
  return 0;
}

inline void _batch_lookup(const std::vector<const char*>& paths,
                          std::vector<int>& exists_flags) {
  for (size_t i = 0; i < paths.size(); i++) {
    exists_flags[i] = (access(paths[i], F_OK) == 0) ? 1 : 0;
  }
}

// Releases the GIL for the scope and restores it on every exit path.
class ScopedAllowThreads {
 public:
  ScopedAllowThreads() : save_(PyEval_SaveThread()) {}
  ScopedAllowThreads(const ScopedAllowThreads&) = delete;
  ScopedAllowThreads& operator=(const ScopedAllowThreads&) = delete;

  ~ScopedAllowThreads() { PyEval_RestoreThread(save_); }

 private:
  PyThreadState* save_;
};

// Pins strong references to extracted PyUnicodeObject items for the call's
// lifetime (across buffer callbacks, GIL release, and error formatting) and
// rejects embedded NUL bytes.
class PinnedStrList {
 public:
  PinnedStrList() = default;
  PinnedStrList(const PinnedStrList&) = delete;
  PinnedStrList& operator=(const PinnedStrList&) = delete;

  ~PinnedStrList() {
    for (PyObject* obj : refs_) {
      Py_DECREF(obj);
    }
  }

  bool extract(PyObject* list, Py_ssize_t n) {
    ptrs_.reserve(static_cast<size_t>(n));
    refs_.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; i++) {
      PyObject* item = PyList_GetItem(list, i);
      if (item == nullptr) {
        return false;
      }
      if (!PyUnicode_Check(item)) {
        PyErr_SetString(PyExc_TypeError, "expected str");
        return false;
      }
      Py_ssize_t len = 0;
      const char* s = PyUnicode_AsUTF8AndSize(item, &len);
      if (s == nullptr) {
        return false;
      }
      if (std::memchr(s, '\0', static_cast<size_t>(len)) != nullptr) {
        PyErr_SetString(PyExc_ValueError, "embedded null character in path");
        return false;
      }
      Py_INCREF(item);
      refs_.push_back(item);
      ptrs_.push_back(s);
    }
    return true;
  }

  const std::vector<const char*>& ptrs() const { return ptrs_; }
  const char* operator[](Py_ssize_t i) const {
    return ptrs_[static_cast<size_t>(i)];
  }

 private:
  std::vector<PyObject*> refs_;
  std::vector<const char*> ptrs_;
};

// Acquires a Py_buffer per element of a list[bytes-like] of length n and
// releases all acquired buffers on error, explicit release(), or destruction.
class ScopedBufferList {
 public:
  ScopedBufferList() = default;
  ScopedBufferList(const ScopedBufferList&) = delete;
  ScopedBufferList& operator=(const ScopedBufferList&) = delete;

  ~ScopedBufferList() { release(); }

  bool extract(PyObject* list, Py_ssize_t n, int flags) {
    buffers_.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; i++) {
      PyObject* item = PyList_GetItem(list, i);
      if (item == nullptr) {
        release();
        return false;
      }
      Py_INCREF(item);
      Py_buffer buf{};
      const int rc = PyObject_GetBuffer(item, &buf, flags);
      Py_DECREF(item);
      if (rc != 0) {
        release();
        return false;
      }
      buffers_.push_back(buf);
    }
    return true;
  }

  void release() {
    std::vector<Py_buffer> to_release;
    to_release.swap(buffers_);
    for (auto& buf : to_release) {
      PyBuffer_Release(&buf);
    }
  }

  const Py_buffer& operator[](Py_ssize_t i) const {
    return buffers_[static_cast<size_t>(i)];
  }

 private:
  std::vector<Py_buffer> buffers_;
};

}  // namespace

/// @brief Check file existence for a batch of paths.
/// @param paths list[str] – absolute paths to check.
/// @return list[bool] – True if the corresponding path exists, False otherwise.
/// @note Releases the GIL for the entire batch. File existence via access(2).
static PyObject* batch_lookup(PyObject* /*self*/, PyObject* args) {
  try {
    PyObject* path_list;
    if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &path_list)) {
      return nullptr;
    }

    const Py_ssize_t n = PyList_Size(path_list);
    PinnedStrList paths;
    if (!paths.extract(path_list, n)) return nullptr;

    std::vector<int> exists_flags(n);
    {
      ScopedAllowThreads allow_threads;
      _batch_lookup(paths.ptrs(), exists_flags);
    }

    PyObject* result = PyList_New(n);
    if (result == nullptr) {
      return nullptr;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
      PyList_SetItem(result, i, PyBool_FromLong(exists_flags[i]));
    }
    return result;
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
    return nullptr;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

/// @brief Store a batch of blocks, each from its own buffer, to disk.
/// @param tmp_paths    list[str] – one temp path per block.
/// @param dest_paths   list[str] – one destination path per block.
/// @param buffers      list[bytes-like] – one source buffer per block.
/// @param use_o_direct bool – whether to open files with O_DIRECT
///                     (default True). Ignored where O_DIRECT is unsupported
///                     by the platform.
/// @return int – number of blocks transferred; blocks already on disk at the
///                pre-check are skipped.
/// @note Releases the GIL for the entire batch. Raises on first error.
static PyObject* batch_store_block(PyObject* /*self*/, PyObject* args) {
  try {
    PyObject* tmp_paths_obj = nullptr;
    PyObject* dest_paths_obj = nullptr;
    PyObject* buffers_obj = nullptr;
    int use_o_direct = 1;

    if (!PyArg_ParseTuple(args, "O!O!O!|p", &PyList_Type, &tmp_paths_obj,
                          &PyList_Type, &dest_paths_obj, &PyList_Type,
                          &buffers_obj, &use_o_direct)) {
      return nullptr;
    }

    const Py_ssize_t n = PyList_Size(tmp_paths_obj);
    if (PyList_Size(dest_paths_obj) != n || PyList_Size(buffers_obj) != n) {
      PyErr_SetString(
          PyExc_ValueError,
          "tmp_paths, dest_paths and buffers must have the same length");
      return nullptr;
    }

    PinnedStrList tmp_paths;
    PinnedStrList dest_paths;

    if (!tmp_paths.extract(tmp_paths_obj, n)) return nullptr;
    if (!dest_paths.extract(dest_paths_obj, n)) return nullptr;

    ScopedBufferList buffers;
    if (!buffers.extract(buffers_obj, n, PyBUF_SIMPLE)) {
      return nullptr;
    }

    Py_ssize_t failed_index = -1;
    int failure_errno = 0;
    Py_ssize_t num_written = 0;

    {
      ScopedAllowThreads allow_threads;
      for (Py_ssize_t i = 0; i < n; i++) {
        const char* buf = static_cast<const char*>(buffers[i].buf);
        const int err =
            _store_block(tmp_paths[i], dest_paths[i], buf,
                         static_cast<size_t>(buffers[i].len), use_o_direct);
        if (err == kAlreadyPresent) {
          continue;
        }
        if (err != 0) {
          failed_index = i;
          failure_errno = err;
          break;
        }
        num_written++;
      }
    }

    buffers.release();

    if (failure_errno == kShortWrite) {
      // Keep in sync with the message in fs/io.py.
      return PyErr_Format(PyExc_OSError,
                          "Encountered short-write error when writing %s. This "
                          "could be a hardware error or the filesystem may be "
                          "full (ENOSPC)",
                          dest_paths[failed_index]);
    }
    if (failed_index >= 0) {
      // PyErr_SetFromErrnoWithFilename() reads the errno to format exception.
      errno = failure_errno;
      return PyErr_SetFromErrnoWithFilename(PyExc_OSError,
                                            dest_paths[failed_index]);
    }

    return PyLong_FromSsize_t(num_written);
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
    return nullptr;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

/// @brief Load a batch of blocks from disk, each into its own buffer.
/// @param source_paths list[str] – one source path per block.
/// @param buffers      list[writable bytes-like] – one destination buffer
///                     per block.
/// @param use_o_direct bool – whether to open files with O_DIRECT
///                     (default True). Ignored where O_DIRECT is unsupported
///                     by the platform.
/// @note Releases the GIL for the entire batch. Raises on first error.
static PyObject* batch_load_block(PyObject* /*self*/, PyObject* args) {
  try {
    PyObject* source_paths_obj = nullptr;
    PyObject* buffers_obj = nullptr;
    int use_o_direct = 1;

    if (!PyArg_ParseTuple(args, "O!O!|p", &PyList_Type, &source_paths_obj,
                          &PyList_Type, &buffers_obj, &use_o_direct)) {
      return nullptr;
    }

    const Py_ssize_t n = PyList_Size(source_paths_obj);
    if (PyList_Size(buffers_obj) != n) {
      PyErr_SetString(PyExc_ValueError,
                      "source_paths and buffers must have the same length");
      return nullptr;
    }

    PinnedStrList source_paths;
    if (!source_paths.extract(source_paths_obj, n)) return nullptr;

    ScopedBufferList buffers;
    if (!buffers.extract(buffers_obj, n, PyBUF_WRITABLE)) {
      return nullptr;
    }

    Py_ssize_t failed_index = -1;
    int failure_errno = 0;

    {
      ScopedAllowThreads allow_threads;
      for (Py_ssize_t i = 0; i < n; i++) {
        char* buf = static_cast<char*>(buffers[i].buf);
        const int err =
            _load_block(source_paths[i], buf,
                        static_cast<size_t>(buffers[i].len), use_o_direct);
        if (err != 0) {
          failed_index = i;
          failure_errno = err;
          break;
        }
      }
    }

    buffers.release();

    if (failed_index >= 0) {
      // PyErr_SetFromErrnoWithFilename() reads the errno to format exception.
      errno = failure_errno;
      PyErr_SetFromErrnoWithFilename(PyExc_OSError, source_paths[failed_index]);
      // Attach the number of blocks that loaded before the failure so the tier
      // can keep them (partial success). failed_index == count of blocks read
      // OK.
      PyObject *etype, *evalue, *etb;
      PyErr_Fetch(&etype, &evalue, &etb);
      PyErr_NormalizeException(&etype, &evalue, &etb);
      if (evalue != nullptr) {
        PyObject* num = PyLong_FromSsize_t(failed_index);
        if (num != nullptr) {
          PyObject_SetAttrString(evalue, "num_succeeded", num);
          Py_DECREF(num);
        }
      }
      PyErr_Restore(etype, evalue, etb);
      return nullptr;
    }

    Py_RETURN_NONE;
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
    return nullptr;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyMethodDef fs_io_C_methods[] = {
    {"batch_lookup", batch_lookup, METH_VARARGS,
     "batch_lookup(paths: list[str]) -> list[bool]\n"
     "\n"
     "Check file existence for a batch of paths."},
    {"batch_store_block", batch_store_block, METH_VARARGS,
     "batch_store_block(tmp_paths: list[str], dest_paths: list[str],\n"
     "                  buffers: list[bytes-like],\n"
     "                  use_o_direct: bool = True) -> int\n"
     "\n"
     "Store a batch of blocks, each from its own buffer, to disk. Returns the "
     "number transferred; blocks already on disk are skipped. Raises on first "
     "error."},
    {"batch_load_block", batch_load_block, METH_VARARGS,
     "batch_load_block(source_paths: list[str],\n"
     "                 buffers: list[writable bytes-like],\n"
     "                 use_o_direct: bool = True) -> None\n"
     "\n"
     "Load a batch of blocks from disk into corresponding buffers. "
     "Raises on first error."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef fs_io_C_module = {
    PyModuleDef_HEAD_INIT, "fs_io_C", "Filesystem helpers for KV offload", -1,
    fs_io_C_methods,
};

PyMODINIT_FUNC PyInit_fs_io_C(void) { return PyModule_Create(&fs_io_C_module); }

}  // extern "C"
