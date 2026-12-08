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
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "niql.h"

typedef struct {
  PyObject ob_base; /* PyObject_HEAD */
  Py_buffer view;
  niql_ring_ep* ep;
  int rank, acquired, busy;
  /* This module's counters: acquire() calls, and slots taken at the first check
   * with the GIL held. The other counters are NIQL's (niql_ring_stats). */
  uint64_t waits, fast;
} Endpoint;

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
  if (e->view.obj) PyBuffer_Release(&e->view);
  free_object(e);
  Py_DECREF(type);
}

static PyObject* endpoint_acquire(Endpoint* e, PyObject* args,
                                  PyObject* kwargs) {
  PyObject* timeout = Py_None;
  static char* names[] = {"timeout", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|O", names, &timeout))
    return NULL;
  if (!e->ep || e->busy || e->acquired) {
    PyErr_SetString(PyExc_RuntimeError,
                    "uninitialized or concurrent/reentrant endpoint");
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
  do {
    PyThreadState* save = PyEval_SaveThread();
    rc = niql_ring_acquire(e->ep, deadline, &slot);
    PyEval_RestoreThread(save);
    if (rc == -EINTR && PyErr_CheckSignals() < 0) {
      e->busy = 0;
      return NULL;
    }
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

static PyObject* endpoint_stats(Endpoint* e, PyObject* unused) {
  niql_stats s = {.size = sizeof s};
  if (e->ep) niql_ring_stats(e->ep, &s);
  /* "woken" is every park that returned without a timeout: NIQL counts the
   * parks that found the word already moved apart (parks_changed). */
  return Py_BuildValue(
      "{sK,sK,sK,sK,sK,sK,sK,sK,sK,sK}", "waits", (unsigned long long)e->waits,
      "fast", (unsigned long long)e->fast, "recheck_ready",
      (unsigned long long)s.recheck_ready, "parks", (unsigned long long)s.parks,
      "woken", (unsigned long long)(s.woken + s.parks_changed), "spurious",
      (unsigned long long)s.spurious, "timeouts",
      (unsigned long long)s.timeouts, "timeouts_with_work",
      (unsigned long long)s.timeouts_with_work, "wakes",
      (unsigned long long)s.wakes, "wakes_skipped",
      (unsigned long long)s.wakes_skipped);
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
     METH_VARARGS | METH_KEYWORDS, "Reserve next slot; wait without polling."},
    {"release", (PyCFunction)endpoint_release, METH_VARARGS,
     "Publish/acknowledge; false aborts writer publication."},
    {"cancel", (PyCFunction)endpoint_cancel, METH_NOARGS,
     "Close local participant and wake affected peers."},
    {"readable", (PyCFunction)endpoint_readable, METH_NOARGS,
     "Check reader readiness without reserving or consuming a slot."},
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
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "vllm._shm_wait",
                                    NULL, -1, NULL};
PyMODINIT_FUNC PyInit__shm_wait(void) {
  PyObject* endpoint_type = PyType_FromSpec(&endpoint_spec);
  if (!endpoint_type) return NULL;
  PyObject* m = PyModule_Create(&module);
  if (!m) {
    Py_DECREF(endpoint_type);
    return NULL;
  }
  if (PyModule_AddObject(m, "Endpoint", endpoint_type) < 0) {
    Py_DECREF(endpoint_type);
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
