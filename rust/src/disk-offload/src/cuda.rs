// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Direct CUDA driver API loader for batch DMA and event synchronization,
//! plus a host-memory mock backend for CPU-only tests.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

/// `CU_MEMCPY_SRC_ACCESS_ORDER_STREAM`: source read in stream order (required
/// for GPU->staging stores reading live KV cache after a compute-done wait).
pub const SRC_ACCESS_ORDER_STREAM: u32 = 1;
/// `CU_MEMCPY_SRC_ACCESS_ORDER_ANY`: source may be read early (safe for stable
/// pinned staging memory on staging->GPU loads).
pub const SRC_ACCESS_ORDER_ANY: u32 = 3;

const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CUDA_BATCH_MEMCPY_VERSION: c_int = 12080;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemLocation {
    ty: u32,
    id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemcpyAttributes {
    src_access_order: u32,
    src_loc_hint: CuMemLocation,
    dst_loc_hint: CuMemLocation,
    flags: u32,
}

type CuCtxGetCurrentFn = unsafe extern "C" fn(*mut *mut c_void) -> u32;
type CuCtxSetCurrentFn = unsafe extern "C" fn(*mut c_void) -> u32;
type CuEventCreateFn = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> u32;
type CuEventDestroyFn = unsafe extern "C" fn(*mut c_void) -> u32;
type CuEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
type CuEventSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> u32;
type CuStreamWaitEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> u32;
type CuGetProcAddressV2Fn =
    unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, u64, *mut c_int) -> u32;
type CuGetProcAddressFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, u64) -> u32;
type CuMemcpyBatchAsyncFn = unsafe extern "C" fn(
    dsts: *const u64,
    srcs: *const u64,
    sizes: *const usize,
    count: usize,
    attrs: *const CuMemcpyAttributes,
    attrs_idxs: *const usize,
    num_attrs: usize,
    fail_idx: *mut usize,
    stream: *mut c_void,
) -> u32;

/// Abstraction over CUDA driver DMA so the full pipelined disk engine can be
/// unit-tested on CPU-only machines without a GPU.
pub trait DmaBackend: Send + Sync {
    fn bind_thread(&self) -> Result<(), String>;
    fn create_event(&self) -> Result<u64, String>;
    fn destroy_event(&self, ev: u64);
    fn record_event(&self, ev: u64, stream: u64) -> Result<(), String>;
    fn stream_wait_event(&self, stream: u64, ev: u64) -> Result<(), String>;
    fn sync_event(&self, ev: u64) -> Result<(), String>;
    fn memcpy_batch(
        &self,
        dsts: &[u64],
        srcs: &[u64],
        sizes: &[usize],
        stream: u64,
        src_access_order: u32,
    ) -> Result<(), String>;
}

/// Direct `libcuda.so.1` driver backend. Captures the caller's current CUDA
/// context at construction so background OS threads can bind to it without
/// ever touching Python or PyTorch.
pub struct CudaDma {
    ctx: usize,
    cu_ctx_set_current: CuCtxSetCurrentFn,
    cu_event_create: CuEventCreateFn,
    cu_event_destroy: CuEventDestroyFn,
    cu_event_record: CuEventRecordFn,
    cu_event_synchronize: CuEventSynchronizeFn,
    cu_stream_wait_event: CuStreamWaitEventFn,
    cu_memcpy_batch_async: CuMemcpyBatchAsyncFn,
}

// Raw function pointers and CUcontext are thread-safe to share once bound via
// cuCtxSetCurrent on each thread.
unsafe impl Send for CudaDma {}
unsafe impl Sync for CudaDma {}

unsafe fn load_sym(lib: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() {
        Err(format!("dlsym({}) returned null", name.to_string_lossy()))
    } else {
        Ok(ptr)
    }
}

impl CudaDma {
    pub fn from_current_context() -> Result<Self, String> {
        let lib =
            unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return Err("dlopen(libcuda.so.1) failed".to_string());
        }

        let cu_ctx_get_current: CuCtxGetCurrentFn =
            unsafe { std::mem::transmute(load_sym(lib, c"cuCtxGetCurrent")?) };
        let cu_ctx_set_current: CuCtxSetCurrentFn =
            unsafe { std::mem::transmute(load_sym(lib, c"cuCtxSetCurrent")?) };
        let cu_event_create: CuEventCreateFn =
            unsafe { std::mem::transmute(load_sym(lib, c"cuEventCreate")?) };
        let cu_event_destroy: CuEventDestroyFn = unsafe {
            let sym = load_sym(lib, c"cuEventDestroy_v2")
                .or_else(|_| load_sym(lib, c"cuEventDestroy"))?;
            std::mem::transmute(sym)
        };
        let cu_event_record: CuEventRecordFn =
            unsafe { std::mem::transmute(load_sym(lib, c"cuEventRecord")?) };
        let cu_event_synchronize: CuEventSynchronizeFn =
            unsafe { std::mem::transmute(load_sym(lib, c"cuEventSynchronize")?) };
        let cu_stream_wait_event: CuStreamWaitEventFn =
            unsafe { std::mem::transmute(load_sym(lib, c"cuStreamWaitEvent")?) };

        let mut ctx: *mut c_void = ptr::null_mut();
        let err = unsafe { cu_ctx_get_current(&mut ctx) };
        if err != 0 || ctx.is_null() {
            return Err(format!(
                "cuCtxGetCurrent failed: err={err}, ctx={ctx:?} (CUDA context must be active on calling thread)"
            ));
        }

        let mut batch_ptr: *mut c_void = ptr::null_mut();
        let batch_err = if let Ok(sym) = unsafe { load_sym(lib, c"cuGetProcAddress_v2") } {
            let get_proc: CuGetProcAddressV2Fn = unsafe { std::mem::transmute(sym) };
            let mut status: c_int = 0;
            unsafe {
                get_proc(
                    c"cuMemcpyBatchAsync".as_ptr(),
                    &mut batch_ptr,
                    CUDA_BATCH_MEMCPY_VERSION,
                    0,
                    &mut status,
                )
            }
        } else {
            let sym = unsafe { load_sym(lib, c"cuGetProcAddress")? };
            let get_proc: CuGetProcAddressFn = unsafe { std::mem::transmute(sym) };
            unsafe {
                get_proc(
                    c"cuMemcpyBatchAsync".as_ptr(),
                    &mut batch_ptr,
                    CUDA_BATCH_MEMCPY_VERSION,
                    0,
                )
            }
        };
        if batch_err != 0 || batch_ptr.is_null() {
            return Err(format!(
                "cuGetProcAddress(cuMemcpyBatchAsync, {CUDA_BATCH_MEMCPY_VERSION}) failed: err={batch_err}"
            ));
        }
        let cu_memcpy_batch_async: CuMemcpyBatchAsyncFn = unsafe { std::mem::transmute(batch_ptr) };

        Ok(Self {
            ctx: ctx as usize,
            cu_ctx_set_current,
            cu_event_create,
            cu_event_destroy,
            cu_event_record,
            cu_event_synchronize,
            cu_stream_wait_event,
            cu_memcpy_batch_async,
        })
    }
}

impl DmaBackend for CudaDma {
    fn bind_thread(&self) -> Result<(), String> {
        let err = unsafe { (self.cu_ctx_set_current)(self.ctx as *mut c_void) };
        if err != 0 {
            return Err(format!("cuCtxSetCurrent failed: err={err}"));
        }
        Ok(())
    }

    fn create_event(&self) -> Result<u64, String> {
        let mut ev: *mut c_void = ptr::null_mut();
        let err = unsafe { (self.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) };
        if err != 0 || ev.is_null() {
            return Err(format!("cuEventCreate failed: err={err}"));
        }
        Ok(ev as usize as u64)
    }

    fn destroy_event(&self, ev: u64) {
        if ev != 0 {
            let _ = unsafe { (self.cu_event_destroy)(ev as usize as *mut c_void) };
        }
    }

    fn record_event(&self, ev: u64, stream: u64) -> Result<(), String> {
        let err = unsafe {
            (self.cu_event_record)(ev as usize as *mut c_void, stream as usize as *mut c_void)
        };
        if err != 0 {
            return Err(format!("cuEventRecord failed: err={err}"));
        }
        Ok(())
    }

    fn stream_wait_event(&self, stream: u64, ev: u64) -> Result<(), String> {
        let err = unsafe {
            (self.cu_stream_wait_event)(
                stream as usize as *mut c_void,
                ev as usize as *mut c_void,
                0,
            )
        };
        if err != 0 {
            return Err(format!("cuStreamWaitEvent failed: err={err}"));
        }
        Ok(())
    }

    fn sync_event(&self, ev: u64) -> Result<(), String> {
        let err = unsafe { (self.cu_event_synchronize)(ev as usize as *mut c_void) };
        if err != 0 {
            return Err(format!("cuEventSynchronize failed: err={err}"));
        }
        Ok(())
    }

    fn memcpy_batch(
        &self,
        dsts: &[u64],
        srcs: &[u64],
        sizes: &[usize],
        stream: u64,
        src_access_order: u32,
    ) -> Result<(), String> {
        debug_assert_eq!(dsts.len(), srcs.len());
        debug_assert_eq!(dsts.len(), sizes.len());
        if dsts.is_empty() {
            return Ok(());
        }
        let attrs = CuMemcpyAttributes {
            src_access_order,
            src_loc_hint: CuMemLocation { ty: 0, id: 0 },
            dst_loc_hint: CuMemLocation { ty: 0, id: 0 },
            flags: 0,
        };
        let attrs_idx: usize = 0;
        let mut fail_idx: usize = 0;
        let err = unsafe {
            (self.cu_memcpy_batch_async)(
                dsts.as_ptr(),
                srcs.as_ptr(),
                sizes.as_ptr(),
                dsts.len(),
                &attrs,
                &attrs_idx,
                1,
                &mut fail_idx,
                stream as usize as *mut c_void,
            )
        };
        if err != 0 {
            return Err(format!(
                "cuMemcpyBatchAsync failed: err={err}, count={}, fail_idx={fail_idx}",
                dsts.len()
            ));
        }
        Ok(())
    }
}

/// Host-memory DMA implementation for CPU-only unit tests (treats "GPU"
/// pointers as host memory and executes memcpy synchronously).
pub struct HostMemcpyDma {
    next_event: AtomicU64,
}

impl Default for HostMemcpyDma {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMemcpyDma {
    pub fn new() -> Self {
        Self {
            next_event: AtomicU64::new(1),
        }
    }
}

impl DmaBackend for HostMemcpyDma {
    fn bind_thread(&self) -> Result<(), String> {
        Ok(())
    }

    fn create_event(&self) -> Result<u64, String> {
        Ok(self.next_event.fetch_add(1, Ordering::Relaxed))
    }

    fn destroy_event(&self, _ev: u64) {}

    fn record_event(&self, _ev: u64, _stream: u64) -> Result<(), String> {
        Ok(())
    }

    fn stream_wait_event(&self, _stream: u64, _ev: u64) -> Result<(), String> {
        Ok(())
    }

    fn sync_event(&self, _ev: u64) -> Result<(), String> {
        Ok(())
    }

    fn memcpy_batch(
        &self,
        dsts: &[u64],
        srcs: &[u64],
        sizes: &[usize],
        _stream: u64,
        _src_access_order: u32,
    ) -> Result<(), String> {
        debug_assert_eq!(dsts.len(), srcs.len());
        debug_assert_eq!(dsts.len(), sizes.len());
        for i in 0..dsts.len() {
            unsafe {
                ptr::copy_nonoverlapping(
                    srcs[i] as usize as *const u8,
                    dsts[i] as usize as *mut u8,
                    sizes[i],
                );
            }
        }
        Ok(())
    }
}
