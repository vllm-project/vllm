/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * vllm._shm_wait: the Python binding of NIQL's ring (csrc/niql, vendored from a
 * pinned NIQL snapshot; see csrc/niql/NIQL_VERSION). NIQL owns the shared
 * control block, its publication order and its waits; this module keeps vLLM's
 * API, its errors and its wait counters. Linux x86_64/aarch64 only. Payloads
 * live in vLLM's existing ring.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "niql.h"

typedef struct {
  PyObject ob_base; /* PyObject_HEAD */
  Py_buffer view;
  niql_ring_ep* ep;
  niql_waitset* ws; /* wait_readable()'s {ring, doorbell}, made on first use */
  int rank, acquired, busy;
  /* This module's counters, added to NIQL's (niql_ring_stats,
   * niql_waitset_stats): acquire() and wait_readable() calls; returns at the
   * first check with the GIL held; wait_readable() deadlines already passed at
   * the first check; and its returns because the doorbell moved. */
  uint64_t waits, fast, timeouts, doorbell_returns;
} Endpoint;

/* A process-local wake-up for one waiting owner thread, rung by any thread
 * after it posts work (NIQL's private doorbell, with its eventfd mirror for
 * pollers). */
typedef struct {
  PyObject ob_base; /* PyObject_HEAD */
  niql_doorbell* d;
  int busy, fd_armed;                /* owner-thread state */
  uint64_t fd_arms, fd_arms_skipped; /* arm_fd(): armed, or already rung */
} Doorbell;
static PyTypeObject* doorbell_type;

static PyObject* failure(int error) {
  if (error == ETIMEDOUT)
    PyErr_SetString(PyExc_TimeoutError, "queue deadline expired");
  else if (error == ECANCELED)
    PyErr_SetString(PyExc_RuntimeError, "cancelled");
  else if (error == EPIPE)
    PyErr_SetString(PyExc_BrokenPipeError, "queue peer closed");
  else if (error == EOVERFLOW)
    PyErr_SetString(PyExc_OverflowError, "queue sequence exhausted");
  else {
    errno = error;
    PyErr_SetFromErrno(PyExc_OSError);
  }
  return NULL;
}

/* A timeout in seconds (None: no deadline) as NIQL's absolute monotonic
 * deadline. */
static int parse_timeout(PyObject* timeout, uint64_t now, uint64_t* deadline) {
  *deadline = NIQL_FOREVER;
  if (timeout == Py_None) return 0;
  double seconds = PyFloat_AsDouble(timeout);
  if (PyErr_Occurred()) return -1;
  if (!isfinite(seconds) || seconds < 0 || seconds > 1000000000.0) {
    PyErr_SetString(PyExc_ValueError, "timeout must be finite and nonnegative");
    return -1;
  }
  *deadline = now + (uint64_t)(seconds * 1e9);
  return 0;
}

static int endpoint_init(Endpoint* e, PyObject* args, PyObject* kwargs) {
  PyObject* buffer;
  int rank, create = 0;
  unsigned readers, capacity, stride = 128;
  static char* names[] = {"buffer", "readers", "capacity", "rank",
                          "create", "stride",  NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OIIi|pI", names, &buffer,
                                   &readers, &capacity, &rank, &create,
                                   &stride))
    return -1;
  if (e->ep) {
    PyErr_SetString(PyExc_RuntimeError, "endpoint already initialized");
    return -1;
  }
  uint32_t flags = create ? NIQL_RING_CREATE : 0;
  if (niql_ring_geometry_valid(readers, capacity, stride, rank, flags)) {
    PyErr_SetString(PyExc_ValueError, "invalid endpoint geometry/ownership");
    return -1;
  }
  if (PyObject_GetBuffer(buffer, &e->view,
                         PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0)
    return -1;
  niql_ring_ep* ep = NULL;
  int32_t rc = niql_ring_open(e->view.buf, (size_t)e->view.len, readers,
                              capacity, stride, rank, flags, &ep);
  if (rc) {
    if (rc == -EFAULT)
      PyErr_SetString(PyExc_ValueError,
                      "control buffer alignment/size mismatch");
    else if (rc == -EPROTO)
      PyErr_SetString(PyExc_ValueError, "control protocol/geometry mismatch");
    else if (rc == -ENOTSUP)
      PyErr_SetString(PyExc_RuntimeError,
                      "native process-shared atomics unavailable");
    else if (rc == -ENOMEM)
      PyErr_NoMemory();
    else
      PyErr_SetString(PyExc_ValueError, "invalid endpoint geometry/ownership");
    PyBuffer_Release(&e->view);
    memset(&e->view, 0, sizeof(e->view));
    return -1;
  }
  e->ep = ep;
  e->rank = rank;
  return 0;
}

static void endpoint_dealloc(Endpoint* e) {
  PyTypeObject* type = Py_TYPE((PyObject*)e);
  freefunc free_object = (freefunc)PyType_GetSlot(type, Py_tp_free);
  niql_ring_free(e->ep);
  e->ep = NULL;
  niql_waitset_free(e->ws);
  e->ws = NULL;
  if (e->view.obj) PyBuffer_Release(&e->view);
  free_object(e);
  Py_DECREF(type);
}

static PyObject* endpoint_acquire(Endpoint* e, PyObject* args,
                                  PyObject* kwargs) {
  PyObject* timeout = Py_None;
  unsigned int linger = 0;
  double every = 0.0;
  static char* names[] = {"timeout", "linger", "every", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OId", names, &timeout,
                                   &linger, &every))
    return NULL;
  if (!e->ep || e->busy || e->acquired) {
    PyErr_SetString(PyExc_RuntimeError,
                    "uninitialized or concurrent/reentrant endpoint");
    return NULL;
  }
  if (linger && e->rank < 0) {
    PyErr_SetString(PyExc_RuntimeError, "only a reader lingers");
    return NULL;
  }
  if (linger > 8 || (linger && !(every > 0 && every <= 1.0))) {
    PyErr_SetString(PyExc_ValueError,
                    "linger needs at most 8 slices of 0 < every <= 1 s");
    return NULL;
  }
  /* Under 1 ns a slice would truncate to 0 ns, which NIQL refuses: say why
   * here. */
  uint64_t every_ns = linger ? (uint64_t)(every * 1e9) : 0;
  if (linger && !every_ns) {
    PyErr_SetString(PyExc_ValueError,
                    "linger needs at most 8 slices of 0 < every <= 1 s");
    return NULL;
  }
  uint64_t deadline;
  if (parse_timeout(timeout, niql_now_ns(), &deadline) < 0) return NULL;
  /* Fast path with the GIL held: an available slot (or a pending error)
   * never drops the GIL, so the caller cannot hand it to another thread and
   * then wait up to sys.getswitchinterval() to get it back. */
  e->waits++;
  uint64_t slot = 0;
  int32_t rc = niql_ring_try_acquire(e->ep, &slot);
  if (rc == 0) {
    e->fast++;
    e->acquired = 1;
    return PyLong_FromUnsignedLongLong(slot);
  }
  if (rc != -EAGAIN) return failure(-rc);
  e->busy = 1;
  uint32_t left = linger;
  do {
    PyThreadState* save = PyEval_SaveThread();
    /* A reader's linger caps its first `linger` parks at every_ns each; linger
     * 0 is a plain acquire. Never spins. */
    rc = niql_ring_acquire_linger(e->ep, deadline, left, every_ns, &slot);
    PyEval_RestoreThread(save);
    if (rc == -EINTR && PyErr_CheckSignals() < 0) {
      e->busy = 0;
      return NULL;
    }
    /* After a handled signal the wait goes on with the slices it had left, not
     * a new linger. */
    if (rc == -EINTR) left = niql_ring_linger_left(e->ep);
  } while (rc == -EINTR);
  e->busy = 0;
  if (rc) return failure(-rc);
  e->acquired = 1;
  return PyLong_FromUnsignedLongLong(slot);
}

static PyObject* endpoint_release(Endpoint* e, PyObject* args) {
  int commit = 1;
  if (!PyArg_ParseTuple(args, "|p", &commit)) return NULL;
  if (!e->ep || !e->acquired || e->busy) {
    PyErr_SetString(PyExc_RuntimeError, "release without acquired slot");
    return NULL;
  }
  e->acquired = 0;
  int32_t rc = niql_ring_release(e->ep, commit);
  if (rc) return failure(-rc);
  Py_RETURN_NONE;
}

static PyObject* endpoint_linger_left(Endpoint* e, PyObject* unused) {
  return PyLong_FromUnsignedLong(e->ep ? niql_ring_linger_left(e->ep) : 0);
}

static PyObject* endpoint_cancel(Endpoint* e, PyObject* unused) {
  if (!e->ep) {
    PyErr_SetString(PyExc_RuntimeError, "uninitialized endpoint");
    return NULL;
  }
  int32_t rc = niql_ring_cancel(e->ep);
  if (rc) return failure(-rc);
  Py_RETURN_NONE;
}

static PyObject* endpoint_readable(Endpoint* e, PyObject* unused) {
  if (!e->ep || e->rank < 0 || e->busy || e->acquired) {
    PyErr_SetString(PyExc_RuntimeError,
                    "readability requires an idle reader endpoint");
    return NULL;
  }
  int32_t ready = niql_ring_readable(e->ep);
  if (ready < 0) return failure(-ready);
  return PyBool_FromLong(ready);
}

static int parse_seen(PyObject* arg, uint32_t* seen) {
  unsigned long long value = PyLong_AsUnsignedLongLong(arg);
  if (PyErr_Occurred()) return -1;
  if (value > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "seen must fit 32 bits");
    return -1;
  }
  *seen = (uint32_t)value;
  return 0;
}
static int door_moved(niql_doorbell* d, uint32_t seen) {
  return niql_doorbell_closed(d) || niql_doorbell_value(d) != seen;
}
static PyObject* endpoint_wait_readable(Endpoint* e, PyObject* args,
                                        PyObject* kwargs) {
  PyObject *door, *seen_arg, *timeout = Py_None;
  static char* names[] = {"doorbell", "seen", "timeout", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!O|O", names, doorbell_type,
                                   &door, &seen_arg, &timeout))
    return NULL;
  Doorbell* d = (Doorbell*)door;
  if (!e->ep || e->rank < 0 || e->busy || e->acquired) {
    PyErr_SetString(PyExc_RuntimeError,
                    "wait_readable requires an idle reader endpoint");
    return NULL;
  }
  if (!d->d || d->busy || d->fd_armed) {
    PyErr_SetString(PyExc_RuntimeError,
                    "uninitialized or concurrently waited doorbell");
    return NULL;
  }
  uint32_t seen;
  if (parse_seen(seen_arg, &seen) < 0) return NULL;
  uint64_t now = niql_now_ns(), deadline;
  if (parse_timeout(timeout, now, &deadline) < 0) return NULL;
  if (!e->ws) {
    int32_t wrc = niql_waitset_create(0, &e->ws);
    if (wrc) {
      e->ws = NULL;
      return failure(-wrc);
    }
  }
  /* Fast path with the GIL held, as in acquire(). */
  e->waits++;
  int32_t ready = niql_ring_readable(e->ep);
  if (ready < 0) return failure(-ready);
  if (ready > 0) {
    e->fast++;
    Py_RETURN_TRUE;
  }
  if (door_moved(d->d, seen)) {
    e->fast++;
    e->doorbell_returns++;
    Py_RETURN_FALSE;
  }
  if (deadline != NIQL_FOREVER && now >= deadline) {
    e->timeouts++;
    Py_RETURN_FALSE;
  }
  /* One wait on the queue's publication word and the doorbell's: NIQL announces
   * to both, re-checks both, then parks in one futex_waitv. Without futex_waitv
   * it returns -ENOSYS after those checks, and the caller falls back. */
  int32_t arc = niql_waitset_clear(e->ws);
  if (!arc) arc = niql_waitset_add_ring(e->ws, e->ep, 0);
  if (!arc) arc = niql_waitset_add_doorbell(e->ws, d->d, seen, 1);
  if (arc) return failure(-arc);
  uint32_t tokens[2], n = 0;
  int32_t rc;
  Py_INCREF(door); /* keeps the doorbell's futex word alive while parked */
  e->busy = 1;
  d->busy = 1;
  PyThreadState* save = PyEval_SaveThread();
  rc = niql_waitset_wait(e->ws, deadline, tokens, 2, &n);
  PyEval_RestoreThread(save);
  e->busy = 0;
  d->busy = 0;
  if (rc == -EINTR) {
    Py_DECREF(door);
    if (PyErr_CheckSignals() < 0) return NULL;
    Py_RETURN_FALSE; /* the caller rechecks its own predicates and loops */
  }
  if (rc && rc != -ETIMEDOUT) {
    Py_DECREF(door);
    return failure(-rc);
  }
  /* An answer that is already there wins over the deadline. */
  ready = niql_ring_readable(e->ep);
  int moved = ready == 0 && door_moved(d->d, seen);
  Py_DECREF(door);
  if (ready < 0) return failure(-ready);
  if (ready > 0) Py_RETURN_TRUE;
  if (moved) e->doorbell_returns++;
  Py_RETURN_FALSE;
}
static PyObject* endpoint_stats(Endpoint* e, PyObject* unused) {
  niql_stats r = {.size = sizeof r}, w = {.size = sizeof w};
  if (e->ep) niql_ring_stats(e->ep, &r);
  if (e->ws) niql_waitset_stats(e->ws, &w);
  /* acquire()'s waits (the ring) and wait_readable()'s (the wait set) add up.
   * "woken" is every park that returned without a timeout: NIQL counts the
   * parks that found a word already moved apart (parks_changed). */
  return Py_BuildValue(
      "{sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK}", "waits",
      (unsigned long long)e->waits, "fast", (unsigned long long)e->fast,
      "recheck_ready", (unsigned long long)(r.recheck_ready + w.recheck_ready),
      "parks", (unsigned long long)(r.parks + w.parks), "woken",
      (unsigned long long)(r.woken + r.parks_changed + w.woken +
                           w.parks_changed),
      "spurious", (unsigned long long)(r.spurious + w.spurious), "timeouts",
      (unsigned long long)(r.timeouts + w.timeouts + e->timeouts),
      "timeouts_with_work",
      (unsigned long long)(r.timeouts_with_work + w.timeouts_with_work),
      "wakes", (unsigned long long)r.wakes, "wakes_skipped",
      (unsigned long long)r.wakes_skipped, "doorbell_returns",
      (unsigned long long)e->doorbell_returns, "linger_slices",
      (unsigned long long)r.linger_slices);
}

static PyObject* endpoint_snapshot(Endpoint* e, PyObject* unused) {
  if (!e->ep) {
    PyErr_SetString(PyExc_RuntimeError, "uninitialized endpoint");
    return NULL;
  }
  niql_ring_snapshot s = {.size = sizeof s};
  int32_t rc = niql_ring_snapshot_get(e->ep, &s);
  if (rc) return failure(-rc);
  return Py_BuildValue("{sK,sI,sI,sI,sI}", "published",
                       (unsigned long long)s.published, "reader_waiters",
                       s.reader_waiters, "writer_waiting", s.writer_waiting,
                       "writer_closed", s.writer_closed, "abi", s.layout_abi);
}

static PyMethodDef methods[] = {
    {"acquire", (PyCFunction)(void (*)(void))endpoint_acquire,
     METH_VARARGS | METH_KEYWORDS,
     "Reserve next slot; wait without polling. A reader's `linger` caps its "
     "first `linger` "
     "parks at `every` seconds each (a short kernel timer per slice); a "
     "publication ends it."},
    {"linger_left", (PyCFunction)endpoint_linger_left, METH_NOARGS,
     "Reader: the linger slices the last acquire() left unused (after a "
     "timeout)."},
    {"release", (PyCFunction)endpoint_release, METH_VARARGS,
     "Publish/acknowledge; false aborts writer publication."},
    {"cancel", (PyCFunction)endpoint_cancel, METH_NOARGS,
     "Close local participant and wake affected peers."},
    {"readable", (PyCFunction)endpoint_readable, METH_NOARGS,
     "Check reader readiness without reserving or consuming a slot."},
    {"wait_readable", (PyCFunction)(void (*)(void))endpoint_wait_readable,
     METH_VARARGS | METH_KEYWORDS,
     "Park until readable, the doorbell moves from `seen`, or timeout. True "
     "only if readable; consumes nothing."},
    {"snapshot", (PyCFunction)endpoint_snapshot, METH_NOARGS,
     "Diagnostic only; no hot-path sampling."},
    {"stats", (PyCFunction)endpoint_stats, METH_NOARGS,
     "Diagnostic only: wait counters of this endpoint's owning thread."},
    {NULL, NULL, 0, NULL}};
static PyType_Slot endpoint_slots[] = {{Py_tp_new, (void*)PyType_GenericNew},
                                       {Py_tp_init, (void*)endpoint_init},
                                       {Py_tp_dealloc, (void*)endpoint_dealloc},
                                       {Py_tp_methods, methods},
                                       {0, NULL}};
static PyType_Spec endpoint_spec = {.name = "vllm._shm_wait.Endpoint",
                                    .basicsize = sizeof(Endpoint),
                                    .flags = Py_TPFLAGS_DEFAULT,
                                    .slots = endpoint_slots};
static int doorbell_init(Doorbell* d, PyObject* args, PyObject* kwargs) {
  int with_fd = 0;
  static char* names[] = {"fd", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", names, &with_fd))
    return -1;
  if (d->d) {
    PyErr_SetString(PyExc_RuntimeError, "doorbell already initialized");
    return -1;
  }
  niql_doorbell* b = NULL;
  int32_t rc = niql_doorbell_open(
      NULL, 0, 0, NIQL_DB_PRIVATE | (with_fd ? NIQL_DB_FD_MIRROR : 0), &b);
  if (rc) {
    if (rc == -ENOMEM)
      PyErr_NoMemory();
    else {
      errno = -rc;
      PyErr_SetFromErrno(PyExc_OSError);
    }
    return -1;
  }
  d->d = b; /* published before any other thread can reach this object */
  return 0;
}
static void doorbell_dealloc(Doorbell* d) {
  PyTypeObject* type = Py_TYPE((PyObject*)d);
  freefunc free_object = (freefunc)PyType_GetSlot(type, Py_tp_free);
  niql_doorbell_free(d->d);
  d->d = NULL;
  free_object(d);
  Py_DECREF(type);
}
static int doorbell_ready(Doorbell* d) {
  if (d->d) return 1;
  PyErr_SetString(PyExc_RuntimeError, "uninitialized doorbell");
  return 0;
}
static PyObject* doorbell_ring(Doorbell* d, PyObject* unused) {
  if (!doorbell_ready(d)) return NULL;
  int32_t rc = niql_doorbell_ring(d->d);
  if (rc < 0) return failure(-rc);
  Py_RETURN_NONE;
}
static PyObject* doorbell_value(Doorbell* d, PyObject* unused) {
  if (!doorbell_ready(d)) return NULL;
  return PyLong_FromUnsignedLong(niql_doorbell_value(d->d));
}
static PyObject* doorbell_fileno(Doorbell* d, PyObject* unused) {
  if (!doorbell_ready(d)) return NULL;
  int fd = niql_doorbell_fd(d->d);
  if (fd < 0) {
    PyErr_SetString(PyExc_ValueError, "doorbell was created without fd=True");
    return NULL;
  }
  return PyLong_FromLong(fd);
}
static PyObject* doorbell_arm_fd(Doorbell* d, PyObject* arg) {
  if (!doorbell_ready(d)) return NULL;
  if (niql_doorbell_fd(d->d) < 0) {
    PyErr_SetString(PyExc_ValueError, "doorbell was created without fd=True");
    return NULL;
  }
  if (d->busy || d->fd_armed) {
    PyErr_SetString(PyExc_RuntimeError, "doorbell is already being waited on");
    return NULL;
  }
  uint32_t seen;
  if (parse_seen(arg, &seen) < 0) return NULL;
  niql_doorbell_fd_drain(
      d->d); /* a late write for an earlier arm would wake the poller */
  int32_t rc = niql_doorbell_fd_arm(d->d, seen);
  if (rc < 0) return failure(-rc);
  if (rc == 0) {
    d->fd_arms_skipped++;
    Py_RETURN_FALSE; /* rang (or closed) since `seen`: do not poll */
  }
  d->fd_armed = 1;
  d->fd_arms++;
  Py_RETURN_TRUE;
}
static PyObject* doorbell_disarm_fd(Doorbell* d, PyObject* unused) {
  if (!doorbell_ready(d)) return NULL;
  if (d->fd_armed) {
    niql_doorbell_fd_disarm(d->d);
    d->fd_armed = 0;
    niql_doorbell_fd_drain(d->d);
  }
  Py_RETURN_NONE;
}
static PyObject* doorbell_close(Doorbell* d, PyObject* unused) {
  if (!doorbell_ready(d)) return NULL;
  int32_t rc = niql_doorbell_close(d->d);
  if (rc < 0) return failure(-rc);
  Py_RETURN_NONE;
}
static PyObject* doorbell_stats(Doorbell* d, PyObject* unused) {
  if (!doorbell_ready(d)) return NULL;
  niql_stats s = {.size = sizeof s};
  niql_doorbell_stats(d->d, &s);
  return Py_BuildValue("{sK,sK,sK,sK}", "fd_arms",
                       (unsigned long long)d->fd_arms, "fd_arms_skipped",
                       (unsigned long long)d->fd_arms_skipped, "wakes",
                       (unsigned long long)s.wakes, "fd_writes",
                       (unsigned long long)s.fd_writes);
}
static PyMethodDef doorbell_methods[] = {
    {"ring", (PyCFunction)doorbell_ring, METH_NOARGS,
     "Advance the doorbell after posting work; wakes the owner only if it is "
     "waiting."},
    {"value", (PyCFunction)doorbell_value, METH_NOARGS,
     "Current value. Read it BEFORE checking for work, then wait on it."},
    {"fileno", (PyCFunction)doorbell_fileno, METH_NOARGS,
     "The eventfd for pollers (fd=True)."},
    {"arm_fd", (PyCFunction)doorbell_arm_fd, METH_O,
     "Owner only: request one eventfd write on the next ring; False if it "
     "already rang."},
    {"disarm_fd", (PyCFunction)doorbell_disarm_fd, METH_NOARGS,
     "Owner only: withdraw arm_fd() and drain the eventfd. Call after "
     "polling."},
    {"close", (PyCFunction)doorbell_close, METH_NOARGS,
     "Wake the owner; its later waits return at once."},
    {"stats", (PyCFunction)doorbell_stats, METH_NOARGS,
     "Diagnostic only: wake and eventfd counters."},
    {NULL, NULL, 0, NULL}};
static PyType_Slot doorbell_slots[] = {{Py_tp_new, (void*)PyType_GenericNew},
                                       {Py_tp_init, (void*)doorbell_init},
                                       {Py_tp_dealloc, (void*)doorbell_dealloc},
                                       {Py_tp_methods, doorbell_methods},
                                       {0, NULL}};
static PyType_Spec doorbell_spec = {.name = "vllm._shm_wait.Doorbell",
                                    .basicsize = sizeof(Doorbell),
                                    .flags = Py_TPFLAGS_DEFAULT,
                                    .slots = doorbell_slots};

/* NIQL's wait-slice policy, for vllm.utils.wait_slice: the deepest idle state
 * of a CPU set and the slice bounds it gives. Both are NIQL's
 * (niql_idle_deepest, niql_slice_policy_from), so every engine uses one policy.
 */
static PyObject* module_idle_deepest(PyObject* module, PyObject* args,
                                     PyObject* kwargs) {
  PyObject* cpus;
  const char* sys_root = NULL;
  static char* names[] = {"cpus", "sys_root", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|z", names, &cpus,
                                   &sys_root))
    return NULL;
  PyObject* list = PySequence_List(cpus);
  if (!list) return NULL;
  Py_ssize_t n = PyList_Size(list);
  /* One pass over the whole 0..65535 mask: each number is converted once and
   * set as checked (an int-like converted twice could give a second value past
   * the mask). */
  uint64_t* bits = PyMem_Calloc(65536 / 64, sizeof *bits);
  if (!bits) {
    Py_DECREF(list);
    return PyErr_NoMemory();
  }
  long top = -1;
  for (Py_ssize_t i = 0; i < n; i++) {
    long cpu = PyLong_AsLong(PyList_GetItem(list, i));
    if (cpu == -1 && PyErr_Occurred()) {
      PyMem_Free(bits);
      Py_DECREF(list);
      return NULL;
    }
    if (cpu < 0 || cpu >= 65536) {
      PyMem_Free(bits);
      Py_DECREF(list);
      PyErr_SetString(PyExc_ValueError, "CPU numbers must be 0..65535");
      return NULL;
    }
    bits[cpu / 64] |= 1ull << (cpu % 64);
    if (cpu > top) top = cpu;
  }
  Py_DECREF(list);
  if (top < 0) {
    PyMem_Free(bits);
    Py_RETURN_NONE;
  } /* an empty set has no idle state */
  uint32_t words = (uint32_t)(top / 64 + 1);
  uint32_t residency = 0, exit_latency = 0;
  int32_t rc;
  PyThreadState* save = PyEval_SaveThread();
  rc = niql_idle_deepest(sys_root, bits, words, &residency, &exit_latency);
  PyEval_RestoreThread(save);
  PyMem_Free(bits);
  if (rc == -ENOENT) Py_RETURN_NONE; /* no state enabled on every CPU */
  if (rc) return failure(-rc);
  return Py_BuildValue("(II)", residency, exit_latency);
}
static PyObject* module_slice_policy(PyObject* module, PyObject* args) {
  unsigned int residency, exit_latency;
  if (!PyArg_ParseTuple(args, "II", &residency, &exit_latency)) return NULL;
  niql_slice_policy p = {.size = sizeof p};
  int32_t rc = niql_slice_policy_from(residency, exit_latency, &p);
  if (rc) return failure(-rc);
  return Py_BuildValue("{s:N,s:I,s:I,s:I}", "derived",
                       PyBool_FromLong(p.derived), "step_slice_ms",
                       p.step_slice_ms, "linger_cap_ms", p.linger_cap_ms,
                       "linger_count", p.linger_count);
}
static PyMethodDef module_methods[] = {
    {"idle_deepest", (PyCFunction)(void (*)(void))module_idle_deepest,
     METH_VARARGS | METH_KEYWORDS,
     "(residency_us, exit_us) of the deepest idle state enabled on every CPU "
     "in `cpus`: its smallest residency and largest exit over them, from "
     "cpuidle under `sys_root` (default: the root). None when no state is "
     "enabled on all of them."},
    {"slice_policy", (PyCFunction)module_slice_policy, METH_VARARGS,
     "NIQL's wait-slice bounds for a deepest idle state (residency_us, "
     "exit_us): a dict of derived, step_slice_ms, "
     "linger_cap_ms and linger_count."},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "vllm._shm_wait",
                                    NULL, -1, module_methods};
PyMODINIT_FUNC PyInit__shm_wait(void) {
  PyObject* m = PyModule_Create(&module);
  if (!m) return NULL;
  /* PyModule_AddType takes its own reference: drop the endpoint type's, and
   * keep the doorbell type's in the static that serves the O! checks. */
  PyObject* endpoint_type = PyType_FromSpec(&endpoint_spec);
  int error =
      !endpoint_type || PyModule_AddType(m, (PyTypeObject*)endpoint_type) < 0;
  Py_XDECREF(endpoint_type);
  PyObject* door_type = error ? NULL : PyType_FromSpec(&doorbell_spec);
  if (!door_type || PyModule_AddType(m, (PyTypeObject*)door_type) < 0) {
    Py_XDECREF(door_type);
    Py_DECREF(m);
    return NULL;
  }
  doorbell_type = (PyTypeObject*)door_type;
  return m;
}
