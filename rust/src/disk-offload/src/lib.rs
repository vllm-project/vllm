// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! C FFI entry points for the zero-GIL Rust disk offload backend.

pub mod cuda;
pub mod engine;
pub mod io;

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use cuda::{CudaDma, DmaBackend, HostMemcpyDma};
use engine::{CopyStat, DiskOffloadEngine, EngineConfig};

fn write_err(err: &str, buf: *mut u8, buf_len: usize) {
    if buf.is_null() || buf_len == 0 {
        return;
    }
    let bytes = err.as_bytes();
    let copy_len = bytes.len().min(buf_len - 1);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
        *buf.add(copy_len) = 0;
    }
}

/// Create and start a `DiskOffloadEngine`. Returns null on error and writes a
/// NUL-terminated error message to `err_buf`.
///
/// # Safety
/// Pointer arguments must be valid for their given counts. Staging buffers and
/// GPU buffers must outlive the engine until `vllm_disk_offload_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_create(
    gpu_bases: *const u64,
    per_tensor_bpb: *const usize,
    num_tensors: usize,
    num_gpu_blocks: usize,
    load_stream: u64,
    store_stream: u64,
    store_staging_base: usize,
    load_staging_base: usize,
    pipeline_slots: usize,
    chunk_blocks: usize,
    disk_path: *const c_char,
    num_disk_slots: usize,
    use_page_cache: u8,
    io_workers_load: usize,
    io_workers_store: usize,
    use_mock_dma: u8,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> *mut DiskOffloadEngine {
    if gpu_bases.is_null() || per_tensor_bpb.is_null() || disk_path.is_null() || num_tensors == 0 {
        write_err(
            "null pointer or zero tensors passed to create",
            err_buf,
            err_buf_len,
        );
        return ptr::null_mut();
    }

    let path_str = match unsafe { CStr::from_ptr(disk_path) }.to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err("disk_path is not valid UTF-8", err_buf, err_buf_len);
            return ptr::null_mut();
        }
    };

    let bases = unsafe { std::slice::from_raw_parts(gpu_bases, num_tensors) }.to_vec();
    let bpbs = unsafe { std::slice::from_raw_parts(per_tensor_bpb, num_tensors) }.to_vec();

    let dma: Arc<dyn DmaBackend> = if use_mock_dma != 0 {
        Arc::new(HostMemcpyDma::new())
    } else {
        match CudaDma::from_current_context() {
            Ok(d) => Arc::new(d),
            Err(e) => {
                write_err(&e, err_buf, err_buf_len);
                return ptr::null_mut();
            }
        }
    };

    let cfg = EngineConfig {
        gpu_bases: bases,
        per_tensor_bpb: bpbs,
        num_gpu_blocks,
        load_stream,
        store_stream,
        store_staging_base,
        load_staging_base,
        pipeline_slots,
        chunk_blocks,
        num_disk_slots,
        use_page_cache: use_page_cache != 0,
        io_workers_load,
        io_workers_store,
    };

    match DiskOffloadEngine::new(dma, Path::new(path_str), cfg) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(e) => {
            write_err(&e, err_buf, err_buf_len);
            ptr::null_mut()
        }
    }
}

/// Enqueue an async GPU->disk store. Records a fresh pooled compute-done event
/// on `compute_stream` before returning.
///
/// # Safety
/// `handle` must be a live pointer returned by `vllm_disk_offload_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_launch_store(
    handle: *mut DiskOffloadEngine,
    gpu_blocks: *const u64,
    disk_slots: *const u64,
    num_blocks: usize,
    event_idx: i64,
    compute_stream: u64,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() {
        write_err("null engine handle", err_buf, err_buf_len);
        return -1;
    }
    let eng = unsafe { &*handle };
    let gpu = if num_blocks == 0 {
        &[]
    } else {
        if gpu_blocks.is_null() || disk_slots.is_null() {
            write_err("null block array", err_buf, err_buf_len);
            return -1;
        }
        unsafe { std::slice::from_raw_parts(gpu_blocks, num_blocks) }
    };
    let disk = if num_blocks == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(disk_slots, num_blocks) }
    };

    match eng.launch_store(gpu, disk, event_idx, compute_stream) {
        Ok(()) => 0,
        Err(e) => {
            write_err(&e, err_buf, err_buf_len);
            -1
        }
    }
}

/// Enqueue an async disk->GPU load.
///
/// # Safety
/// `handle` must be a live pointer returned by `vllm_disk_offload_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_launch_load(
    handle: *mut DiskOffloadEngine,
    disk_slots: *const u64,
    gpu_blocks: *const u64,
    num_blocks: usize,
    event_idx: i64,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() {
        write_err("null engine handle", err_buf, err_buf_len);
        return -1;
    }
    let eng = unsafe { &*handle };
    let disk = if num_blocks == 0 {
        &[]
    } else {
        if disk_slots.is_null() || gpu_blocks.is_null() {
            write_err("null block array", err_buf, err_buf_len);
            return -1;
        }
        unsafe { std::slice::from_raw_parts(disk_slots, num_blocks) }
    };
    let gpu = if num_blocks == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(gpu_blocks, num_blocks) }
    };

    match eng.launch_load(disk, gpu, event_idx) {
        Ok(()) => 0,
        Err(e) => {
            write_err(&e, err_buf, err_buf_len);
            -1
        }
    }
}

/// Non-blocking high-water mark poll for completed loads or stores.
///
/// # Safety
/// `handle` and `out_hwm` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_poll_hwm(
    handle: *mut DiskOffloadEngine,
    is_store: u8,
    out_hwm: *mut i64,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() || out_hwm.is_null() {
        write_err("null handle or out_hwm", err_buf, err_buf_len);
        return -1;
    }
    let eng = unsafe { &*handle };
    match eng.poll_hwm(is_store != 0) {
        Ok(hwm) => {
            unsafe { *out_hwm = hwm };
            0
        }
        Err(e) => {
            write_err(&e, err_buf, err_buf_len);
            -1
        }
    }
}

/// Block until all previously enqueued loads and stores have completed.
///
/// # Safety
/// `handle` must be a live pointer returned by `vllm_disk_offload_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_flush(
    handle: *mut DiskOffloadEngine,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    if handle.is_null() {
        write_err("null engine handle", err_buf, err_buf_len);
        return -1;
    }
    let eng = unsafe { &*handle };
    match eng.flush() {
        Ok(()) => 0,
        Err(e) => {
            write_err(&e, err_buf, err_buf_len);
            -1
        }
    }
}

/// Drain up to `max_stats` completed transfer timing records.
///
/// # Safety
/// `handle` must be valid; `out_stats` must point to at least `max_stats` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_drain_stats(
    handle: *mut DiskOffloadEngine,
    out_stats: *mut CopyStat,
    max_stats: usize,
) -> usize {
    if handle.is_null() || out_stats.is_null() || max_stats == 0 {
        return 0;
    }
    let eng = unsafe { &*handle };
    let slice = unsafe { std::slice::from_raw_parts_mut(out_stats, max_stats) };
    eng.drain_stats(slice)
}

/// Shut down background threads, unlink and close the backing file, and free
/// the engine.
///
/// # Safety
/// `handle` must be a live pointer returned by `vllm_disk_offload_create` and
/// must not be used again after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vllm_disk_offload_destroy(handle: *mut DiskOffloadEngine) {
    if handle.is_null() {
        return;
    }
    let mut eng = unsafe { Box::from_raw(handle) };
    eng.shutdown();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct AlignedBuf {
        ptr: *mut u8,
        layout: Layout,
    }

    impl AlignedBuf {
        fn new(bytes: usize) -> Self {
            let layout = Layout::from_size_align(bytes.max(4096), 4096).unwrap();
            let ptr = unsafe { alloc_zeroed(layout) };
            assert!(!ptr.is_null());
            Self { ptr, layout }
        }
        fn addr(&self) -> usize {
            self.ptr as usize
        }
        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
        }
        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
        }
    }

    impl Drop for AlignedBuf {
        fn drop(&mut self) {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        let pid = std::process::id();
        std::env::temp_dir().join(format!("vllm_disk_offload_test_{pid}_{name}.bin"))
    }

    #[test]
    fn round_trip_chunked_contiguous_and_scattered_direct_io() {
        let path = temp_path("round_trip");
        let bpb = 8192usize; // 2 pages
        let num_gpu_blocks = 200usize;
        let num_disk_slots = 300usize;
        let pipeline_slots = 2usize;
        let chunk_blocks = 32usize;

        let mut gpu = AlignedBuf::new(num_gpu_blocks * bpb);
        let store_staging = AlignedBuf::new(pipeline_slots * chunk_blocks * bpb);
        let load_staging = AlignedBuf::new(pipeline_slots * chunk_blocks * bpb);

        // Fill first 150 GPU blocks with deterministic unique patterns.
        let gpu_bytes = gpu.as_mut_slice();
        for blk in 0..150usize {
            let start = blk * bpb;
            for i in 0..bpb {
                gpu_bytes[start + i] = ((blk * 31 + i * 7) & 0xff) as u8;
            }
        }
        let expected: Vec<u8> = gpu.as_slice()[..150 * bpb].to_vec();

        let cfg = EngineConfig {
            gpu_bases: vec![gpu.addr() as u64],
            per_tensor_bpb: vec![bpb],
            num_gpu_blocks,
            load_stream: 1,
            store_stream: 2,
            store_staging_base: store_staging.addr(),
            load_staging_base: load_staging.addr(),
            pipeline_slots,
            chunk_blocks,
            num_disk_slots,
            use_page_cache: false,
            io_workers_load: 4,
            io_workers_store: 4,
        };

        let mut eng = DiskOffloadEngine::new(Arc::new(HostMemcpyDma::new()), &path, cfg).unwrap();

        // Mix contiguous runs and scattered disk slots across 150 blocks (>4 chunks).
        let src_gpu: Vec<u64> = (0..150u64).collect();
        let disk_slots: Vec<u64> =
            (0..150u64).map(|i| if i < 80 { 10 + i } else { 299 - (i - 80) * 2 }).collect();

        eng.launch_store(&src_gpu, &disk_slots, 42, 99).unwrap();
        eng.flush().unwrap();
        assert_eq!(eng.poll_hwm(true).unwrap(), 42);

        // Zero source blocks and load them back into reversed destination positions (50..200).
        gpu.as_mut_slice().fill(0);
        let dst_gpu: Vec<u64> = (50..200u64).collect();
        eng.launch_load(&disk_slots, &dst_gpu, 77).unwrap();
        eng.flush().unwrap();
        assert_eq!(eng.poll_hwm(false).unwrap(), 77);

        assert_eq!(&gpu.as_slice()[50 * bpb..200 * bpb], expected.as_slice());

        let mut stats = [CopyStat {
            is_store: 0,
            _pad: [0; 3],
            blocks: 0,
            wall_us: 0,
        }; 8];
        let count = eng.drain_stats(&mut stats);
        assert_eq!(count, 2);
        assert_eq!(stats[0].is_store, 1);
        assert_eq!(stats[0].blocks, 150);
        assert_eq!(stats[1].is_store, 0);
        assert_eq!(stats[1].blocks, 150);

        eng.shutdown();
        drop(eng);
        assert!(!path.exists(), "backing file must be unlinked on shutdown");
    }

    #[test]
    fn multi_tensor_heterogeneous_page_sizes_round_trip() {
        let path = temp_path("multi_tensor");
        // 3 tensors summing to 4096 bytes even though individual tensors are unaligned.
        let bpbs = vec![1536usize, 1024usize, 1536usize];
        let total_bpb: usize = bpbs.iter().sum();
        assert_eq!(total_bpb, 4096);

        let num_gpu_blocks = 40usize;
        let num_disk_slots = 40usize;
        let mut t0 = AlignedBuf::new(num_gpu_blocks * bpbs[0]);
        let mut t1 = AlignedBuf::new(num_gpu_blocks * bpbs[1]);
        let mut t2 = AlignedBuf::new(num_gpu_blocks * bpbs[2]);
        for (idx, b) in t0.as_mut_slice().iter_mut().enumerate() {
            *b = (idx.wrapping_mul(3) & 0xff) as u8;
        }
        for (idx, b) in t1.as_mut_slice().iter_mut().enumerate() {
            *b = (idx.wrapping_mul(5).wrapping_add(11) & 0xff) as u8;
        }
        for (idx, b) in t2.as_mut_slice().iter_mut().enumerate() {
            *b = (idx.wrapping_mul(13).wrapping_add(7) & 0xff) as u8;
        }
        let exp0 = t0.as_slice()[..20 * bpbs[0]].to_vec();
        let exp1 = t1.as_slice()[..20 * bpbs[1]].to_vec();
        let exp2 = t2.as_slice()[..20 * bpbs[2]].to_vec();

        let store_staging = AlignedBuf::new(2 * 8 * total_bpb);
        let load_staging = AlignedBuf::new(2 * 8 * total_bpb);

        let cfg = EngineConfig {
            gpu_bases: vec![t0.addr() as u64, t1.addr() as u64, t2.addr() as u64],
            per_tensor_bpb: bpbs.clone(),
            num_gpu_blocks,
            load_stream: 1,
            store_stream: 2,
            store_staging_base: store_staging.addr(),
            load_staging_base: load_staging.addr(),
            pipeline_slots: 2,
            chunk_blocks: 8,
            num_disk_slots,
            use_page_cache: false,
            io_workers_load: 4,
            io_workers_store: 4,
        };
        let mut eng = DiskOffloadEngine::new(Arc::new(HostMemcpyDma::new()), &path, cfg).unwrap();

        let src: Vec<u64> = (0..20).collect();
        let disk: Vec<u64> = (10..30).collect();
        eng.launch_store(&src, &disk, 1, 1).unwrap();
        eng.flush().unwrap();

        let dst: Vec<u64> = (20..40).collect();
        eng.launch_load(&disk, &dst, 1).unwrap();
        eng.flush().unwrap();

        assert_eq!(&t0.as_slice()[20 * bpbs[0]..40 * bpbs[0]], exp0.as_slice());
        assert_eq!(&t1.as_slice()[20 * bpbs[1]..40 * bpbs[1]], exp1.as_slice());
        assert_eq!(&t2.as_slice()[20 * bpbs[2]..40 * bpbs[2]], exp2.as_slice());

        eng.shutdown();
    }

    #[test]
    fn alignment_gate_for_direct_vs_page_cache() {
        let bpb = 1536usize; // 512-aligned, NOT 4096-aligned
        let gpu = AlignedBuf::new(8 * bpb);
        let store_staging = AlignedBuf::new(2 * 4 * bpb);
        let load_staging = AlignedBuf::new(2 * 4 * bpb);

        let mk_cfg = |use_page_cache: bool| EngineConfig {
            gpu_bases: vec![gpu.addr() as u64],
            per_tensor_bpb: vec![bpb],
            num_gpu_blocks: 8,
            load_stream: 1,
            store_stream: 2,
            store_staging_base: store_staging.addr(),
            load_staging_base: load_staging.addr(),
            pipeline_slots: 2,
            chunk_blocks: 4,
            num_disk_slots: 8,
            use_page_cache,
            io_workers_load: 2,
            io_workers_store: 2,
        };

        let p_direct = temp_path("align_direct");
        let err = DiskOffloadEngine::new(Arc::new(HostMemcpyDma::new()), &p_direct, mk_cfg(false))
            .err()
            .expect("unaligned O_DIRECT must fail");
        assert!(err.contains("not aligned"), "unexpected err: {err}");

        let p_cached = temp_path("align_cached");
        let mut eng =
            DiskOffloadEngine::new(Arc::new(HostMemcpyDma::new()), &p_cached, mk_cfg(true))
                .expect("page_cache=true should accept 512-aligned blocks");
        eng.shutdown();
    }

    #[test]
    fn concurrent_stores_and_loads_never_corrupt() {
        let path = temp_path("concurrent");
        let bpb = 4096usize;
        let num_gpu_blocks = 256usize;
        let num_disk_slots = 256usize;

        let mut gpu = AlignedBuf::new(num_gpu_blocks * bpb);
        for blk in 0..128usize {
            let slice = &mut gpu.as_mut_slice()[blk * bpb..(blk + 1) * bpb];
            for (i, byte) in slice.iter_mut().enumerate() {
                *byte = ((blk * 17 + i) & 0xff) as u8;
            }
        }
        let store_staging = AlignedBuf::new(2 * 16 * bpb);
        let load_staging = AlignedBuf::new(2 * 16 * bpb);

        let cfg = EngineConfig {
            gpu_bases: vec![gpu.addr() as u64],
            per_tensor_bpb: vec![bpb],
            num_gpu_blocks,
            load_stream: 1,
            store_stream: 2,
            store_staging_base: store_staging.addr(),
            load_staging_base: load_staging.addr(),
            pipeline_slots: 2,
            chunk_blocks: 16,
            num_disk_slots,
            use_page_cache: false,
            io_workers_load: 4,
            io_workers_store: 4,
        };
        let mut eng = DiskOffloadEngine::new(Arc::new(HostMemcpyDma::new()), &path, cfg).unwrap();

        // Pre-seed disk slots 0..64 from GPU 0..64.
        let seed_gpu: Vec<u64> = (0..64).collect();
        eng.launch_store(&seed_gpu, &seed_gpu, 0, 1).unwrap();
        eng.flush().unwrap();

        // Now hammer concurrent stores (GPU 64..128 -> disk 64..128) while
        // simultaneously loading (disk 0..64 -> GPU 128..192) across 20 rounds.
        let s_gpu: Vec<u64> = (64..128).collect();
        let l_disk: Vec<u64> = (0..64).collect();
        let l_gpu: Vec<u64> = (128..192).collect();
        for round in 1..=20i64 {
            eng.launch_store(&s_gpu, &s_gpu, round, 1).unwrap();
            eng.launch_load(&l_disk, &l_gpu, round).unwrap();
        }
        eng.flush().unwrap();
        assert_eq!(eng.poll_hwm(true).unwrap(), 20);
        assert_eq!(eng.poll_hwm(false).unwrap(), 20);

        // Verify loaded GPU 128..192 equals GPU 0..64 byte-for-byte.
        assert_eq!(
            &gpu.as_slice()[128 * bpb..192 * bpb],
            &gpu.as_slice()[0..64 * bpb]
        );
        // Verify stored disk 64..128 loads back into GPU 192..256 cleanly.
        let verify_gpu: Vec<u64> = (192..256).collect();
        eng.launch_load(&s_gpu, &verify_gpu, 21).unwrap();
        eng.flush().unwrap();
        assert_eq!(
            &gpu.as_slice()[192 * bpb..256 * bpb],
            &gpu.as_slice()[64 * bpb..128 * bpb]
        );
        eng.shutdown();
    }

    #[test]
    fn worker_error_propagates_without_deadlock() {
        struct FailingDma(AtomicBool);
        impl DmaBackend for FailingDma {
            fn bind_thread(&self) -> Result<(), String> {
                Ok(())
            }
            fn create_event(&self) -> Result<u64, String> {
                Ok(1)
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
                _dsts: &[u64],
                _srcs: &[u64],
                _sizes: &[usize],
                _stream: u64,
                _order: u32,
            ) -> Result<(), String> {
                if self.0.load(Ordering::Relaxed) {
                    return Err("injected DMA fault".into());
                }
                Ok(())
            }
        }

        let path = temp_path("error_prop");
        let bpb = 4096usize;
        let gpu = AlignedBuf::new(8 * bpb);
        let store_staging = AlignedBuf::new(2 * 4 * bpb);
        let load_staging = AlignedBuf::new(2 * 4 * bpb);
        let cfg = EngineConfig {
            gpu_bases: vec![gpu.addr() as u64],
            per_tensor_bpb: vec![bpb],
            num_gpu_blocks: 8,
            load_stream: 1,
            store_stream: 2,
            store_staging_base: store_staging.addr(),
            load_staging_base: load_staging.addr(),
            pipeline_slots: 2,
            chunk_blocks: 4,
            num_disk_slots: 8,
            use_page_cache: false,
            io_workers_load: 2,
            io_workers_store: 2,
        };
        let mut eng =
            DiskOffloadEngine::new(Arc::new(FailingDma(AtomicBool::new(true))), &path, cfg)
                .unwrap();
        eng.launch_store(&[0, 1], &[0, 1], 1, 1).unwrap();
        let err = eng.flush().expect_err("flush must propagate DMA fault");
        assert!(err.contains("injected DMA fault"), "unexpected err: {err}");
        let err2 = eng.poll_hwm(true).expect_err("poll must surface fault");
        assert!(err2.contains("injected DMA fault"));
        eng.shutdown();
    }

    #[test]
    fn c_ffi_end_to_end_and_bounds_check() {
        let path = temp_path("c_ffi");
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let bpb = 4096usize;
        let num_gpu_blocks = 32usize;
        let num_disk_slots = 32usize;
        let mut gpu = AlignedBuf::new(num_gpu_blocks * bpb);
        let store_staging = AlignedBuf::new(4 * bpb);
        let load_staging = AlignedBuf::new(4 * bpb);

        for blk in 0..10usize {
            let s = &mut gpu.as_mut_slice()[blk * bpb..(blk + 1) * bpb];
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((blk * 29 + i) & 0xff) as u8;
            }
        }
        let expected = gpu.as_slice()[..10 * bpb].to_vec();

        let gpu_bases = [gpu.addr() as u64];
        let bpbs = [bpb];
        let mut err = [0u8; 256];

        let handle = unsafe {
            vllm_disk_offload_create(
                gpu_bases.as_ptr(),
                bpbs.as_ptr(),
                1,
                num_gpu_blocks,
                1,
                2,
                store_staging.addr(),
                load_staging.addr(),
                1, // test pipeline_slots=1 as well
                4,
                c_path.as_ptr(),
                num_disk_slots,
                0,
                2,
                2,
                1, // mock DMA
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert!(!handle.is_null());

        let src: Vec<u64> = (0..10).collect();
        let disk: Vec<u64> = (5..15).collect();
        let dst: Vec<u64> = (20..30).collect();

        // Out-of-bounds must be rejected loudly before enqueueing.
        let bad = [999u64];
        let rc_bad = unsafe {
            vllm_disk_offload_launch_store(
                handle,
                bad.as_ptr(),
                disk.as_ptr(),
                1,
                0,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc_bad, -1);

        let rc = unsafe {
            vllm_disk_offload_launch_store(
                handle,
                src.as_ptr(),
                disk.as_ptr(),
                src.len(),
                5,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(
            unsafe { vllm_disk_offload_flush(handle, err.as_mut_ptr(), err.len()) },
            0
        );

        let mut hwm = -1i64;
        assert_eq!(
            unsafe { vllm_disk_offload_poll_hwm(handle, 1, &mut hwm, err.as_mut_ptr(), err.len()) },
            0
        );
        assert_eq!(hwm, 5);

        gpu.as_mut_slice()[20 * bpb..30 * bpb].fill(0);
        let rc = unsafe {
            vllm_disk_offload_launch_load(
                handle,
                disk.as_ptr(),
                dst.as_ptr(),
                dst.len(),
                9,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(
            unsafe { vllm_disk_offload_flush(handle, err.as_mut_ptr(), err.len()) },
            0
        );
        assert_eq!(
            unsafe { vllm_disk_offload_poll_hwm(handle, 0, &mut hwm, err.as_mut_ptr(), err.len()) },
            0
        );
        assert_eq!(hwm, 9);
        assert_eq!(&gpu.as_slice()[20 * bpb..30 * bpb], expected.as_slice());

        let mut stats = [CopyStat {
            is_store: 0,
            _pad: [0; 3],
            blocks: 0,
            wall_us: 0,
        }; 4];
        let drained = unsafe { vllm_disk_offload_drain_stats(handle, stats.as_mut_ptr(), 4) };
        assert_eq!(drained, 2);

        unsafe { vllm_disk_offload_destroy(handle) };
        assert!(!path.exists());
    }
}
