// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Zero-GIL pipelined GPU<->NVMe disk offload engine.
//!
//! Separate store and load coordinator threads own independent ping-pong
//! staging chunks, CUDA streams, and parallel `IoPool` workers so loads never
//! queue behind stores and neither touches the Python GIL.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::cuda::{DmaBackend, SRC_ACCESS_ORDER_ANY, SRC_ACCESS_ORDER_STREAM};
use crate::io::{DIRECT_IO_ALIGNMENT, DiskFile, IoOp, IoPool, build_io_runs};

const MAX_STATS_BUFFERED: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CopyStat {
    pub is_store: u8,
    pub _pad: [u8; 3],
    pub blocks: u32,
    pub wall_us: u64,
}

pub struct EngineConfig {
    pub gpu_bases: Vec<u64>,
    pub per_tensor_bpb: Vec<usize>,
    pub num_gpu_blocks: usize,
    pub load_stream: u64,
    pub store_stream: u64,
    pub store_staging_base: usize,
    pub load_staging_base: usize,
    pub pipeline_slots: usize,
    pub chunk_blocks: usize,
    pub num_disk_slots: usize,
    pub use_page_cache: bool,
    pub io_workers_load: usize,
    pub io_workers_store: usize,
}

struct CopyJob {
    src_blocks: Vec<u64>,
    dst_blocks: Vec<u64>,
    event_idx: i64,
    seq: u64,
    wait_event: Option<u64>,
}

struct SyncState {
    completed_load_seq: u64,
    completed_store_seq: u64,
    error: Option<String>,
}

struct SharedState {
    dma: Arc<dyn DmaBackend>,
    file: DiskFile,
    gpu_bases: Vec<u64>,
    per_tensor_bpb: Vec<usize>,
    tensor_offsets: Vec<usize>,
    total_block_bytes: usize,
    num_gpu_blocks: usize,
    store_staging_base: usize,
    load_staging_base: usize,
    pipeline_slots: usize,
    chunk_blocks: usize,
    load_stream: u64,
    store_stream: u64,
    load_hwm: AtomicI64,
    store_hwm: AtomicI64,
    event_pool: Mutex<Vec<u64>>,
    sync_lock: Mutex<SyncState>,
    sync_cv: Condvar,
    stats: Mutex<Vec<CopyStat>>,
}

impl SharedState {
    fn record_error(&self, err: String) {
        let mut st = self.sync_lock.lock().expect("sync_lock poisoned");
        if st.error.is_none() {
            st.error = Some(err);
        }
        self.sync_cv.notify_all();
    }

    fn check_error(&self) -> Result<(), String> {
        let st = self.sync_lock.lock().expect("sync_lock poisoned");
        if let Some(ref e) = st.error {
            return Err(e.clone());
        }
        Ok(())
    }

    fn push_stat(&self, is_store: bool, blocks: usize, wall_us: u64) {
        let mut stats = self.stats.lock().expect("stats mutex poisoned");
        if stats.len() >= MAX_STATS_BUFFERED {
            let drop_n = stats.len() / 2;
            stats.drain(0..drop_n);
        }
        stats.push(CopyStat {
            is_store: u8::from(is_store),
            _pad: [0; 3],
            blocks: blocks.min(u32::MAX as usize) as u32,
            wall_us,
        });
    }

    fn acquire_event(&self) -> Result<u64, String> {
        if let Some(ev) = self.event_pool.lock().expect("event_pool poisoned").pop() {
            return Ok(ev);
        }
        self.dma.create_event()
    }

    fn release_event(&self, ev: u64) {
        self.event_pool.lock().expect("event_pool poisoned").push(ev);
    }

    fn slot_stride_bytes(&self) -> usize {
        self.chunk_blocks * self.total_block_bytes
    }
}

pub struct DiskOffloadEngine {
    shared: Arc<SharedState>,
    store_tx: Option<Sender<Option<CopyJob>>>,
    load_tx: Option<Sender<Option<CopyJob>>>,
    store_thread: Option<JoinHandle<()>>,
    load_thread: Option<JoinHandle<()>>,
    submitted_load_seq: AtomicU64,
    submitted_store_seq: AtomicU64,
    shutdown_done: AtomicBool,
}

impl DiskOffloadEngine {
    pub fn new(
        dma: Arc<dyn DmaBackend>,
        disk_path: &Path,
        cfg: EngineConfig,
    ) -> Result<Self, String> {
        if cfg.gpu_bases.is_empty() || cfg.gpu_bases.len() != cfg.per_tensor_bpb.len() {
            return Err("gpu_bases and per_tensor_bpb must be non-empty and equal length".into());
        }
        if cfg.pipeline_slots == 0 || cfg.chunk_blocks == 0 {
            return Err("pipeline_slots and chunk_blocks must be > 0".into());
        }
        if cfg.store_staging_base == 0 || cfg.load_staging_base == 0 {
            return Err("staging buffer pointers must be non-null".into());
        }

        let mut tensor_offsets = Vec::with_capacity(cfg.per_tensor_bpb.len());
        let mut total_block_bytes = 0usize;
        for &bpb in &cfg.per_tensor_bpb {
            if bpb == 0 {
                return Err("per_tensor_bpb entries must be > 0".into());
            }
            tensor_offsets.push(total_block_bytes);
            total_block_bytes = total_block_bytes
                .checked_add(bpb)
                .ok_or_else(|| "total_block_bytes overflow".to_string())?;
        }

        if !cfg.use_page_cache {
            if !cfg.store_staging_base.is_multiple_of(DIRECT_IO_ALIGNMENT)
                || !cfg.load_staging_base.is_multiple_of(DIRECT_IO_ALIGNMENT)
            {
                return Err(format!(
                    "staging buffers must be {DIRECT_IO_ALIGNMENT}-byte aligned for O_DIRECT"
                ));
            }
            if !total_block_bytes.is_multiple_of(DIRECT_IO_ALIGNMENT) {
                return Err(format!(
                    "total_block_bytes={total_block_bytes} not aligned to {DIRECT_IO_ALIGNMENT}"
                ));
            }
        }

        let file = DiskFile::open(
            disk_path,
            cfg.num_disk_slots,
            total_block_bytes,
            cfg.use_page_cache,
        )?;

        let shared = Arc::new(SharedState {
            dma,
            file,
            gpu_bases: cfg.gpu_bases,
            per_tensor_bpb: cfg.per_tensor_bpb,
            tensor_offsets,
            total_block_bytes,
            num_gpu_blocks: cfg.num_gpu_blocks,
            store_staging_base: cfg.store_staging_base,
            load_staging_base: cfg.load_staging_base,
            pipeline_slots: cfg.pipeline_slots,
            chunk_blocks: cfg.chunk_blocks,
            load_stream: cfg.load_stream,
            store_stream: cfg.store_stream,
            load_hwm: AtomicI64::new(-1),
            store_hwm: AtomicI64::new(-1),
            event_pool: Mutex::new(Vec::with_capacity(16)),
            sync_lock: Mutex::new(SyncState {
                completed_load_seq: 0,
                completed_store_seq: 0,
                error: None,
            }),
            sync_cv: Condvar::new(),
            stats: Mutex::new(Vec::with_capacity(256)),
        });

        let (store_tx, store_rx) = mpsc::channel();
        let (load_tx, load_rx) = mpsc::channel();

        let write_pool = IoPool::new(cfg.io_workers_store.max(1), "vllm-disk-w")?;
        let read_pool = IoPool::new(cfg.io_workers_load.max(1), "vllm-disk-r")?;

        let s_store = Arc::clone(&shared);
        let store_thread = thread::Builder::new()
            .name("vllm-disk-store".to_string())
            .spawn(move || store_loop(s_store, store_rx, write_pool))
            .map_err(|e| format!("spawn vllm-disk-store: {e}"))?;

        let s_load = Arc::clone(&shared);
        let load_thread = thread::Builder::new()
            .name("vllm-disk-load".to_string())
            .spawn(move || load_loop(s_load, load_rx, read_pool))
            .map_err(|e| format!("spawn vllm-disk-load: {e}"))?;

        Ok(Self {
            shared,
            store_tx: Some(store_tx),
            load_tx: Some(load_tx),
            store_thread: Some(store_thread),
            load_thread: Some(load_thread),
            submitted_load_seq: AtomicU64::new(0),
            submitted_store_seq: AtomicU64::new(0),
            shutdown_done: AtomicBool::new(false),
        })
    }

    pub fn launch_store(
        &self,
        gpu_blocks: &[u64],
        disk_slots: &[u64],
        event_idx: i64,
        compute_stream: u64,
    ) -> Result<(), String> {
        self.shared.check_error()?;
        if gpu_blocks.len() != disk_slots.len() {
            return Err(format!(
                "store block length mismatch: gpu={} disk={}",
                gpu_blocks.len(),
                disk_slots.len()
            ));
        }
        let max_gpu = self.shared.num_gpu_blocks as u64;
        let max_disk = self.shared.file.num_disk_slots() as u64;
        for (&g, &d) in gpu_blocks.iter().zip(disk_slots.iter()) {
            if g >= max_gpu {
                return Err(format!("store gpu_block {g} >= num_gpu_blocks {max_gpu}"));
            }
            if d >= max_disk {
                return Err(format!("store disk_slot {d} >= num_disk_slots {max_disk}"));
            }
        }

        // Record a fresh pooled compute-done event synchronously on the calling
        // worker thread before returning, so queued stores never alias a later
        // step's compute event.
        let wait_event = if !gpu_blocks.is_empty() && compute_stream != 0 {
            let ev = self.shared.acquire_event()?;
            if let Err(e) = self.shared.dma.record_event(ev, compute_stream) {
                self.shared.dma.destroy_event(ev);
                return Err(e);
            }
            Some(ev)
        } else {
            None
        };

        let seq = self.submitted_store_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let job = CopyJob {
            src_blocks: gpu_blocks.to_vec(),
            dst_blocks: disk_slots.to_vec(),
            event_idx,
            seq,
            wait_event,
        };
        let tx = self
            .store_tx
            .as_ref()
            .ok_or_else(|| "DiskOffloadEngine already shut down".to_string())?;
        if tx.send(Some(job)).is_err() {
            if let Some(ev) = wait_event {
                self.shared.dma.destroy_event(ev);
            }
            self.shared.check_error()?;
            return Err("store worker thread exited unexpectedly".to_string());
        }
        Ok(())
    }

    pub fn launch_load(
        &self,
        disk_slots: &[u64],
        gpu_blocks: &[u64],
        event_idx: i64,
    ) -> Result<(), String> {
        self.shared.check_error()?;
        if disk_slots.len() != gpu_blocks.len() {
            return Err(format!(
                "load block length mismatch: disk={} gpu={}",
                disk_slots.len(),
                gpu_blocks.len()
            ));
        }
        let max_gpu = self.shared.num_gpu_blocks as u64;
        let max_disk = self.shared.file.num_disk_slots() as u64;
        for (&d, &g) in disk_slots.iter().zip(gpu_blocks.iter()) {
            if d >= max_disk {
                return Err(format!("load disk_slot {d} >= num_disk_slots {max_disk}"));
            }
            if g >= max_gpu {
                return Err(format!("load gpu_block {g} >= num_gpu_blocks {max_gpu}"));
            }
        }

        let seq = self.submitted_load_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let job = CopyJob {
            src_blocks: disk_slots.to_vec(),
            dst_blocks: gpu_blocks.to_vec(),
            event_idx,
            seq,
            wait_event: None,
        };
        let tx = self
            .load_tx
            .as_ref()
            .ok_or_else(|| "DiskOffloadEngine already shut down".to_string())?;
        if tx.send(Some(job)).is_err() {
            self.shared.check_error()?;
            return Err("load worker thread exited unexpectedly".to_string());
        }
        Ok(())
    }

    pub fn poll_hwm(&self, is_store: bool) -> Result<i64, String> {
        self.shared.check_error()?;
        let hwm = if is_store {
            self.shared.store_hwm.load(Ordering::Acquire)
        } else {
            self.shared.load_hwm.load(Ordering::Acquire)
        };
        Ok(hwm)
    }

    pub fn flush(&self) -> Result<(), String> {
        let target_load = self.submitted_load_seq.load(Ordering::Acquire);
        let target_store = self.submitted_store_seq.load(Ordering::Acquire);
        let mut st = self.shared.sync_lock.lock().expect("sync_lock poisoned");
        loop {
            if let Some(ref e) = st.error {
                return Err(e.clone());
            }
            if st.completed_load_seq >= target_load && st.completed_store_seq >= target_store {
                return Ok(());
            }
            st = self.shared.sync_cv.wait(st).expect("sync_cv poisoned");
        }
    }

    pub fn drain_stats(&self, out: &mut [CopyStat]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let mut stats = self.shared.stats.lock().expect("stats mutex poisoned");
        let n = stats.len().min(out.len());
        out[..n].copy_from_slice(&stats[..n]);
        stats.drain(0..n);
        n
    }

    pub fn shutdown(&mut self) {
        if self.shutdown_done.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(tx) = self.store_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(tx) = self.load_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(h) = self.store_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.load_thread.take() {
            let _ = h.join();
        }
        let events: Vec<u64> = {
            let mut pool = self.shared.event_pool.lock().expect("event_pool poisoned");
            std::mem::take(&mut *pool)
        };
        for ev in events {
            self.shared.dma.destroy_event(ev);
        }
    }
}

impl Drop for DiskOffloadEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn fill_store_batch(
    shared: &SharedState,
    gpu_blocks: &[u64],
    slot: usize,
    dsts: &mut Vec<u64>,
    srcs: &mut Vec<u64>,
    sizes: &mut Vec<usize>,
) {
    dsts.clear();
    srcs.clear();
    sizes.clear();
    let slot_base = shared.store_staging_base + slot * shared.slot_stride_bytes();
    let total_bpb = shared.total_block_bytes;
    let num_tensors = shared.gpu_bases.len();
    for (k, &gpu_blk) in gpu_blocks.iter().enumerate() {
        let block_dst_base = (slot_base + k * total_bpb) as u64;
        for l in 0..num_tensors {
            let bpb = shared.per_tensor_bpb[l];
            srcs.push(shared.gpu_bases[l] + gpu_blk * bpb as u64);
            dsts.push(block_dst_base + shared.tensor_offsets[l] as u64);
            sizes.push(bpb);
        }
    }
}

fn fill_load_batch(
    shared: &SharedState,
    gpu_blocks: &[u64],
    slot: usize,
    dsts: &mut Vec<u64>,
    srcs: &mut Vec<u64>,
    sizes: &mut Vec<usize>,
) {
    dsts.clear();
    srcs.clear();
    sizes.clear();
    let slot_base = shared.load_staging_base + slot * shared.slot_stride_bytes();
    let total_bpb = shared.total_block_bytes;
    let num_tensors = shared.gpu_bases.len();
    for (k, &gpu_blk) in gpu_blocks.iter().enumerate() {
        let block_src_base = (slot_base + k * total_bpb) as u64;
        for l in 0..num_tensors {
            let bpb = shared.per_tensor_bpb[l];
            srcs.push(block_src_base + shared.tensor_offsets[l] as u64);
            dsts.push(shared.gpu_bases[l] + gpu_blk * bpb as u64);
            sizes.push(bpb);
        }
    }
}

fn store_loop(shared: Arc<SharedState>, rx: mpsc::Receiver<Option<CopyJob>>, write_pool: IoPool) {
    if let Err(e) = shared.dma.bind_thread() {
        shared.record_error(format!("store_thread bind_thread: {e}"));
        return;
    }

    let mut slot_events = Vec::with_capacity(shared.pipeline_slots);
    for _ in 0..shared.pipeline_slots {
        match shared.dma.create_event() {
            Ok(ev) => slot_events.push(ev),
            Err(e) => {
                for ev in slot_events {
                    shared.dma.destroy_event(ev);
                }
                shared.record_error(format!("store_thread create_event: {e}"));
                return;
            }
        }
    }

    let max_desc = shared.chunk_blocks * shared.gpu_bases.len();
    let mut dsts = Vec::with_capacity(max_desc);
    let mut srcs = Vec::with_capacity(max_desc);
    let mut sizes = Vec::with_capacity(max_desc);
    let mut io_ops: Vec<IoOp> = Vec::with_capacity(shared.chunk_blocks);
    let mut pending: Vec<Option<(usize, usize)>> = vec![None; shared.pipeline_slots];

    while let Ok(Some(job)) = rx.recv() {
        let t0 = Instant::now();
        let n = job.src_blocks.len();
        let res = do_store_job(
            &shared,
            &job,
            &write_pool,
            &slot_events,
            &mut dsts,
            &mut srcs,
            &mut sizes,
            &mut io_ops,
            &mut pending,
        );

        match res {
            Ok(()) => {
                if let Some(ev) = job.wait_event {
                    // Safe to return to pool: store_stream waited on `ev` and
                    // all slot DMA events recorded after it have synchronized.
                    shared.release_event(ev);
                }
                if n > 0 {
                    shared.push_stat(true, n, t0.elapsed().as_micros() as u64);
                }
                if job.event_idx >= 0 {
                    shared.store_hwm.fetch_max(job.event_idx, Ordering::Release);
                }
                let mut st = shared.sync_lock.lock().expect("sync_lock poisoned");
                st.completed_store_seq = job.seq;
                shared.sync_cv.notify_all();
            }
            Err(e) => {
                if let Some(ev) = job.wait_event {
                    shared.dma.destroy_event(ev);
                }
                shared.record_error(format!("store job failed: {e}"));
                break;
            }
        }
    }

    for ev in slot_events {
        shared.dma.destroy_event(ev);
    }
}

#[allow(clippy::too_many_arguments)]
fn do_store_job(
    shared: &SharedState,
    job: &CopyJob,
    write_pool: &IoPool,
    slot_events: &[u64],
    dsts: &mut Vec<u64>,
    srcs: &mut Vec<u64>,
    sizes: &mut Vec<usize>,
    io_ops: &mut Vec<IoOp>,
    pending: &mut [Option<(usize, usize)>],
) -> Result<(), String> {
    let n = job.src_blocks.len();
    if n == 0 {
        return Ok(());
    }
    if let Some(ev) = job.wait_event {
        shared.dma.stream_wait_event(shared.store_stream, ev)?;
    }

    let slots = shared.pipeline_slots;
    let chunk = shared.chunk_blocks;
    let stride = shared.slot_stride_bytes();
    let num_disk_slots = shared.file.num_disk_slots();
    let total_bpb = shared.total_block_bytes;
    let write_fd = shared.file.write_fd();
    let workers = write_pool.num_workers();

    for p in pending.iter_mut() {
        *p = None;
    }

    let mut num_chunks = 0usize;
    for (chunk_idx, start) in (0..n).step_by(chunk).enumerate() {
        num_chunks = chunk_idx + 1;
        let len = (n - start).min(chunk);
        let slot = chunk_idx % slots;

        if let Some((prev_start, prev_len)) = pending[slot].take() {
            shared.dma.sync_event(slot_events[slot])?;
            let max_run = prev_len.div_ceil(workers);
            build_io_runs(
                shared.store_staging_base + slot * stride,
                &job.dst_blocks[prev_start..prev_start + prev_len],
                num_disk_slots,
                total_bpb,
                max_run,
                io_ops,
            )?;
            write_pool.run(write_fd, true, io_ops)?;
        }

        fill_store_batch(
            shared,
            &job.src_blocks[start..start + len],
            slot,
            dsts,
            srcs,
            sizes,
        );
        shared.dma.memcpy_batch(
            dsts,
            srcs,
            sizes,
            shared.store_stream,
            SRC_ACCESS_ORDER_STREAM,
        )?;
        shared.dma.record_event(slot_events[slot], shared.store_stream)?;
        pending[slot] = Some((start, len));
    }

    // Drain staged slots in submission order so earliest DMA finishes first.
    for offset in 0..slots {
        let slot = (num_chunks + offset) % slots;
        if let Some((prev_start, prev_len)) = pending[slot].take() {
            shared.dma.sync_event(slot_events[slot])?;
            let max_run = prev_len.div_ceil(workers);
            build_io_runs(
                shared.store_staging_base + slot * stride,
                &job.dst_blocks[prev_start..prev_start + prev_len],
                num_disk_slots,
                total_bpb,
                max_run,
                io_ops,
            )?;
            write_pool.run(write_fd, true, io_ops)?;
        }
    }

    Ok(())
}

fn load_loop(shared: Arc<SharedState>, rx: mpsc::Receiver<Option<CopyJob>>, read_pool: IoPool) {
    if let Err(e) = shared.dma.bind_thread() {
        shared.record_error(format!("load_thread bind_thread: {e}"));
        return;
    }

    let mut slot_events = Vec::with_capacity(shared.pipeline_slots);
    for _ in 0..shared.pipeline_slots {
        match shared.dma.create_event() {
            Ok(ev) => slot_events.push(ev),
            Err(e) => {
                for ev in slot_events {
                    shared.dma.destroy_event(ev);
                }
                shared.record_error(format!("load_thread create_event: {e}"));
                return;
            }
        }
    }

    let max_desc = shared.chunk_blocks * shared.gpu_bases.len();
    let mut dsts = Vec::with_capacity(max_desc);
    let mut srcs = Vec::with_capacity(max_desc);
    let mut sizes = Vec::with_capacity(max_desc);
    let mut io_ops: Vec<IoOp> = Vec::with_capacity(shared.chunk_blocks);
    let mut slot_busy: Vec<bool> = vec![false; shared.pipeline_slots];

    while let Ok(Some(job)) = rx.recv() {
        let t0 = Instant::now();
        let n = job.src_blocks.len();
        let res = do_load_job(
            &shared,
            &job,
            &read_pool,
            &slot_events,
            &mut dsts,
            &mut srcs,
            &mut sizes,
            &mut io_ops,
            &mut slot_busy,
        );

        match res {
            Ok(()) => {
                if n > 0 {
                    shared.push_stat(false, n, t0.elapsed().as_micros() as u64);
                }
                if job.event_idx >= 0 {
                    shared.load_hwm.fetch_max(job.event_idx, Ordering::Release);
                }
                let mut st = shared.sync_lock.lock().expect("sync_lock poisoned");
                st.completed_load_seq = job.seq;
                shared.sync_cv.notify_all();
            }
            Err(e) => {
                shared.record_error(format!("load job failed: {e}"));
                break;
            }
        }
    }

    for ev in slot_events {
        shared.dma.destroy_event(ev);
    }
}

#[allow(clippy::too_many_arguments)]
fn do_load_job(
    shared: &SharedState,
    job: &CopyJob,
    read_pool: &IoPool,
    slot_events: &[u64],
    dsts: &mut Vec<u64>,
    srcs: &mut Vec<u64>,
    sizes: &mut Vec<usize>,
    io_ops: &mut Vec<IoOp>,
    slot_busy: &mut [bool],
) -> Result<(), String> {
    let n = job.src_blocks.len();
    if n == 0 {
        return Ok(());
    }

    let slots = shared.pipeline_slots;
    let chunk = shared.chunk_blocks;
    let stride = shared.slot_stride_bytes();
    let num_disk_slots = shared.file.num_disk_slots();
    let total_bpb = shared.total_block_bytes;
    let read_fd = shared.file.read_fd();
    let workers = read_pool.num_workers();

    for b in slot_busy.iter_mut() {
        *b = false;
    }

    for (chunk_idx, start) in (0..n).step_by(chunk).enumerate() {
        let len = (n - start).min(chunk);
        let slot = chunk_idx % slots;

        if slot_busy[slot] {
            shared.dma.sync_event(slot_events[slot])?;
            slot_busy[slot] = false;
        }

        let max_run = len.div_ceil(workers);
        build_io_runs(
            shared.load_staging_base + slot * stride,
            &job.src_blocks[start..start + len],
            num_disk_slots,
            total_bpb,
            max_run,
            io_ops,
        )?;
        read_pool.run(read_fd, false, io_ops)?;

        fill_load_batch(
            shared,
            &job.dst_blocks[start..start + len],
            slot,
            dsts,
            srcs,
            sizes,
        );
        shared
            .dma
            .memcpy_batch(dsts, srcs, sizes, shared.load_stream, SRC_ACCESS_ORDER_ANY)?;
        shared.dma.record_event(slot_events[slot], shared.load_stream)?;
        slot_busy[slot] = true;
    }

    // Ensure all loaded blocks have landed in GPU HBM before advancing load_hwm.
    for slot in 0..slots {
        if slot_busy[slot] {
            shared.dma.sync_event(slot_events[slot])?;
            slot_busy[slot] = false;
        }
    }

    Ok(())
}
