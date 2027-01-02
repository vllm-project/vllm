// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Read-only Linux AIO backend for sorted PLE rows. No liburing dependency.
#ifdef __linux__
  #include <Python.h>
  #include <linux/aio_abi.h>
  #include <sys/syscall.h>
  #include <unistd.h>
  #include <algorithm>
  #include <array>

  #include <cerrno>
  #include <condition_variable>
  #include <cstdint>
  #include <cstring>
  #include <climits>

  #include <mutex>
  #include <thread>
  #include <vector>

namespace {
constexpr size_t page = 4096, depth = 16, cap = 16;
struct Request {
  const int64_t *fd, *base, *shard, *id;
  size_t count, width, shards;
  unsigned char* out;
};
struct Slot {
  iocb cb;
  size_t first, end;
  alignas(page) unsigned char buf[2 * page];
};
struct Channel {
  aio_context_t ctx = 0;
  Slot slots[depth];
  ~Channel() {
    if (ctx) syscall(SYS_io_destroy, ctx);
  }

  int run(const Request& r, size_t cur, size_t end) {
    if (!ctx && syscall(SYS_io_setup, depth, &ctx)) return errno;
    iocb* list[depth];
    io_event done[depth];
    size_t free[depth], avail = depth;
    for (size_t k = 0; k < depth; ++k) free[k] = k;
    // Each contiguous worker partition owns disjoint destination rows.
    while (cur < end || avail != depth) {
      size_t n = 0;
      while (avail && cur < end) {
        size_t k = free[--avail];
        auto& s = slots[k];
        auto shard = r.shard[cur];
        auto off = r.base[shard] + r.id[cur] * r.width;
        auto start = off & ~(page - 1);
        auto len = ((off - start + r.width + page - 1) / page) * page;
        s.first = cur++;
        while (cur < end && r.shard[cur] == shard &&
               r.base[shard] + r.id[cur] * r.width + r.width <= start + len)
          ++cur;
        s.end = cur;
        s.cb = {};
        s.cb.aio_data = k;
        s.cb.aio_lio_opcode = IOCB_CMD_PREAD;
        s.cb.aio_fildes = r.fd[shard];
        s.cb.aio_offset = start;
        s.cb.aio_nbytes = len;
        s.cb.aio_buf = reinterpret_cast<uintptr_t>(s.buf);
        list[n++] = &s.cb;
      }
      for (size_t i = 0; i < n;) {
        auto m = syscall(SYS_io_submit, ctx, n - i, list + i);
        if (m < 0 && errno == EINTR) continue;
        if (m <= 0) return m < 0 ? errno : EIO;
        i += m;
      }
      long got;
      do {
        got = syscall(SYS_io_getevents, ctx, 1, depth - avail, done, nullptr);
      } while (got < 0 && errno == EINTR);
      if (got <= 0) return got < 0 ? errno : EIO;
      for (long j = 0; j < got; ++j) {
        auto& ev = done[j];
        if (ev.res < 0) return -ev.res;
        auto& s = slots[ev.data];
        for (size_t t = s.first; t < s.end; ++t) {
          auto rel = r.base[r.shard[t]] + r.id[t] * r.width - s.cb.aio_offset;
          if (rel + r.width > static_cast<size_t>(ev.res)) return ENODATA;
          memcpy(r.out + t * r.width, s.buf + rel, r.width);
        }
        free[avail++] = ev.data;
      }
    }
    return 0;
  }
  void reset() {
    if (ctx) {
      syscall(SYS_io_destroy, ctx);
      ctx = 0;
    }
  }
};

class Pool {
  std::mutex serialize, mu;
  std::condition_variable work, finish;
  bool exiting = false;
  unsigned generation = 0;
  size_t active = 0, pending = 0;
  int rc = 0;
  Request req{};
  std::vector<std::thread> threads;
  std::array<Channel, cap> channels;
  void worker(size_t i, unsigned seen) {
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      work.wait(lk, [&] { return exiting || generation != seen; });
      if (exiting) return;
      seen = generation;
      if (i >= active) continue;
      auto lo = req.count * i / active, hi = req.count * (i + 1) / active;
      lk.unlock();
      int e = channels[i].run(req, lo, hi);
      if (e) channels[i].reset();  // drain outstanding DMA before reusing slots
      lk.lock();
      if (e) rc = e;
      if (!--pending) finish.notify_one();
    }
  }

 public:
  ~Pool() {
    {
      std::lock_guard<std::mutex> g(mu);
      exiting = true;
    }
    work.notify_all();
    for (auto& t : threads) t.join();
  }
  int read(const Request& r) {
    if (!r.count) return 0;
    if (!r.width || r.width > page || r.count > SIZE_MAX / r.width)
      return EINVAL;
    for (size_t i = 0; i < r.count; ++i) {
      size_t s = r.shard[i];
      if (s >= r.shards || r.base[s] < 0 || r.fd[s] < 0 || r.fd[s] > INT_MAX ||
          r.id[i] < 0 ||
          uint64_t(r.id[i]) >= uint64_t(INT64_MAX - r.base[s]) / r.width ||
          (i && (r.shard[i - 1] > r.shard[i] ||
                 (r.shard[i - 1] == r.shard[i] && r.id[i - 1] > r.id[i]))))
        return EINVAL;
    }
    std::lock_guard<std::mutex> g(serialize);
    std::unique_lock<std::mutex> lk(mu);
    if (threads.empty()) threads.reserve(cap);
    const auto workers = std::min(cap, 1 + (r.count - 1) / depth);
    while (threads.size() < workers)
      threads.emplace_back(&Pool::worker, this, threads.size(), generation);
    req = r;
    rc = 0;
    active = pending = workers;
    ++generation;
    work.notify_all();
    finish.wait(lk, [&] { return !pending; });
    return rc;
  }
};
}  // namespace

// Own the Python views until all completions have been drained. Copy the
// metadata before releasing the GIL so concurrent mutation cannot affect
// bounds checks or change the destination of a completed read.
extern "C" PyObject* read_ple_rows(PyObject*, PyObject* args) {
  struct Buffers {
    Py_buffer b[5]{};
    ~Buffers() {
      for (auto& v : b)
        if (v.obj) PyBuffer_Release(&v);
    }
  } views;
  PyObject* src[5];
  if (!PyArg_ParseTuple(args, "OOOOO", &src[0], &src[1], &src[2], &src[3],
                        &src[4]))
    return nullptr;
  std::vector<int64_t> index[4];
  for (int i = 0; i < 5; ++i) {
    auto& b = views.b[i];
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (i == 4) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(src[i], &b, flags) < 0) return nullptr;
    if (i == 4) break;
    if (b.ndim != 1 || b.itemsize != 8 ||
        (strcmp(b.format, "l") && strcmp(b.format, "q"))) {
      PyErr_SetString(PyExc_ValueError, "expected native int64 vectors");
      return nullptr;
    }
    try {
      index[i].resize(b.len / 8);
      if (b.len) memcpy(index[i].data(), b.buf, b.len);
    } catch (...) {
      return PyErr_NoMemory();
    }
  }
  const auto& dst = views.b[4];
  if (dst.ndim != 2 || dst.itemsize != 1 || strcmp(dst.format, "B") ||
      index[0].size() != index[1].size() ||
      index[2].size() != index[3].size() ||
      index[2].size() != static_cast<size_t>(dst.shape[0]) ||
      dst.shape[1] < 1) {
    PyErr_SetString(PyExc_ValueError, "invalid PLE destination or row counts");
    return nullptr;
  }
  int rc;
  Py_BEGIN_ALLOW_THREADS try {
    static Pool pool;
    rc = pool.read({index[0].data(), index[1].data(), index[2].data(),
                    index[3].data(), index[2].size(),
                    static_cast<size_t>(dst.shape[1]), index[0].size(),
                    static_cast<unsigned char*>(dst.buf)});
  } catch (...) {
    rc = ENOMEM;
  }
  Py_END_ALLOW_THREADS if (rc == ENODATA) {
    PyErr_SetString(PyExc_ValueError,
                    "PLE checkpoint truncated during direct read");
    return nullptr;
  }
  if (rc) {
    errno = rc;
    return PyErr_SetFromErrno(PyExc_OSError);
  }
  Py_RETURN_NONE;
}
#endif  // __linux__
