// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Direct-IO disk backing file with separate read/write FDs and a persistent
//! parallel pread/pwrite worker pool.

use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::RawFd;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const DIRECT_IO_ALIGNMENT: usize = 4096;

#[derive(Clone, Copy, Debug)]
pub struct IoOp {
    pub buf_ptr: usize,
    pub len: usize,
    pub file_offset: u64,
}

/// Backing file opened with separate write and read descriptors so reads never
/// contend on a single fd table entry with writes.
pub struct DiskFile {
    path: CString,
    write_fd: RawFd,
    read_fd: RawFd,
    num_disk_slots: usize,
    total_block_bytes: usize,
}

impl DiskFile {
    pub fn open(
        path: &Path,
        num_disk_slots: usize,
        total_block_bytes: usize,
        use_page_cache: bool,
    ) -> Result<Self, String> {
        if num_disk_slots == 0 || total_block_bytes == 0 {
            return Err("num_disk_slots and total_block_bytes must be > 0".to_string());
        }
        if !use_page_cache && !total_block_bytes.is_multiple_of(DIRECT_IO_ALIGNMENT) {
            return Err(format!(
                "total_block_bytes={total_block_bytes} not aligned to {DIRECT_IO_ALIGNMENT}"
            ));
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all({}): {e}", parent.display()))?;
        }

        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "disk_path contains interior NUL byte".to_string())?;

        // Slot contents never outlive the process, so unlink then O_EXCL rather
        // than reopening: a pre-existing file would otherwise keep its own
        // (possibly world-readable) mode, and blocks may encode user prompts.
        unsafe {
            let _ = libc::unlink(c_path.as_ptr());
        }

        #[cfg(target_os = "linux")]
        let direct_flag = if use_page_cache { 0 } else { libc::O_DIRECT };
        #[cfg(not(target_os = "linux"))]
        let direct_flag = 0;

        let write_flags =
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | direct_flag;
        let read_flags = libc::O_RDONLY | libc::O_NOFOLLOW | direct_flag;

        let write_fd = unsafe { libc::open(c_path.as_ptr(), write_flags, 0o600) };
        if write_fd < 0 {
            return Err(format!(
                "open(write, {}): {}",
                path.display(),
                io::Error::last_os_error()
            ));
        }

        let total_bytes = num_disk_slots
            .checked_mul(total_block_bytes)
            .ok_or_else(|| "disk_capacity overflow".to_string())?;
        let total_off = libc::off_t::try_from(total_bytes)
            .map_err(|_| "disk_capacity exceeds off_t".to_string())?;
        if unsafe { libc::ftruncate(write_fd, total_off) } < 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(write_fd);
                let _ = libc::unlink(c_path.as_ptr());
            }
            return Err(format!(
                "ftruncate({}, {total_bytes}): {err}",
                path.display()
            ));
        }

        let read_fd = unsafe { libc::open(c_path.as_ptr(), read_flags, 0) };
        if read_fd < 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(write_fd);
                let _ = libc::unlink(c_path.as_ptr());
            }
            return Err(format!("open(read, {}): {err}", path.display()));
        }

        // Verify read_fd refers to the exact inode created by write_fd (no TOCTOU swap).
        let mut st_w: libc::stat = unsafe { std::mem::zeroed() };
        let mut st_r: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(write_fd, &mut st_w) } < 0
            || unsafe { libc::fstat(read_fd, &mut st_r) } < 0
            || st_w.st_dev != st_r.st_dev
            || st_w.st_ino != st_r.st_ino
        {
            unsafe {
                libc::close(read_fd);
                libc::close(write_fd);
                let _ = libc::unlink(c_path.as_ptr());
            }
            return Err("read_fd inode mismatch after open".to_string());
        }

        #[cfg(target_os = "macos")]
        if !use_page_cache {
            unsafe {
                let _ = libc::fcntl(write_fd, libc::F_NOCACHE, 1);
                let _ = libc::fcntl(read_fd, libc::F_NOCACHE, 1);
            }
        }

        Ok(Self {
            path: c_path,
            write_fd,
            read_fd,
            num_disk_slots,
            total_block_bytes,
        })
    }

    pub fn num_disk_slots(&self) -> usize {
        self.num_disk_slots
    }

    pub fn total_block_bytes(&self) -> usize {
        self.total_block_bytes
    }

    pub fn write_fd(&self) -> RawFd {
        self.write_fd
    }

    pub fn read_fd(&self) -> RawFd {
        self.read_fd
    }
}

impl Drop for DiskFile {
    fn drop(&mut self) {
        // Unlink before closing so slot contents (which may encode user
        // prompts) are not left on disk after shutdown.
        unsafe {
            let _ = libc::unlink(self.path.as_ptr());
            if self.read_fd >= 0 {
                libc::close(self.read_fd);
            }
            if self.write_fd >= 0 {
                libc::close(self.write_fd);
            }
        }
    }
}

pub fn pread_exact(fd: RawFd, buf_ptr: usize, len: usize, file_offset: u64) -> Result<(), String> {
    let mut done = 0usize;
    while done < len {
        let off = libc::off_t::try_from(file_offset + done as u64)
            .map_err(|_| "pread offset overflow".to_string())?;
        let n = unsafe { libc::pread(fd, (buf_ptr + done) as *mut libc::c_void, len - done, off) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!(
                "pread(fd={fd}, len={}, off={}): {err}",
                len - done,
                file_offset + done as u64
            ));
        }
        if n == 0 {
            return Err(format!(
                "Short read: expected {len} bytes at offset {file_offset}, read {done}"
            ));
        }
        done += n as usize;
    }
    Ok(())
}

pub fn pwrite_exact(fd: RawFd, buf_ptr: usize, len: usize, file_offset: u64) -> Result<(), String> {
    let mut done = 0usize;
    while done < len {
        let off = libc::off_t::try_from(file_offset + done as u64)
            .map_err(|_| "pwrite offset overflow".to_string())?;
        let n =
            unsafe { libc::pwrite(fd, (buf_ptr + done) as *const libc::c_void, len - done, off) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!(
                "pwrite(fd={fd}, len={}, off={}): {err}",
                len - done,
                file_offset + done as u64
            ));
        }
        if n == 0 {
            return Err(format!(
                "Short write: expected {len} bytes at offset {file_offset}, wrote {done}"
            ));
        }
        done += n as usize;
    }
    Ok(())
}

/// Coalesce adjacent disk slots within a chunk into contiguous I/O runs,
/// capping run length at `max_run_blocks` so parallel I/O workers still get
/// enough independent ops to saturate NVMe queue depth.
pub fn build_io_runs(
    staging_slot_base: usize,
    disk_slots: &[u64],
    num_disk_slots: usize,
    total_block_bytes: usize,
    max_run_blocks: usize,
    out: &mut Vec<IoOp>,
) -> Result<(), String> {
    out.clear();
    if disk_slots.is_empty() {
        return Ok(());
    }
    let cap = max_run_blocks.max(1);
    let mut i = 0;
    while i < disk_slots.len() {
        let start_slot = disk_slots[i];
        if start_slot as usize >= num_disk_slots {
            return Err(format!(
                "disk_slot {start_slot} out of bounds (num_disk_slots={num_disk_slots})"
            ));
        }
        let mut run = 1usize;
        while run < cap && i + run < disk_slots.len() {
            let next_slot = disk_slots[i + run];
            if next_slot as usize >= num_disk_slots {
                return Err(format!(
                    "disk_slot {next_slot} out of bounds (num_disk_slots={num_disk_slots})"
                ));
            }
            if next_slot != start_slot + run as u64 {
                break;
            }
            run += 1;
        }
        out.push(IoOp {
            buf_ptr: staging_slot_base + i * total_block_bytes,
            len: run * total_block_bytes,
            file_offset: start_slot * total_block_bytes as u64,
        });
        i += run;
    }
    Ok(())
}

struct BatchState {
    generation: u64,
    shutdown: bool,
    fd: RawFd,
    is_write: bool,
    ops_ptr: usize,
    ops_len: usize,
    remaining_workers: usize,
    error: Option<String>,
}

/// Persistent worker pool executing pread/pwrite batches across `num_workers`
/// OS threads (including the calling coordinator thread as 1 worker) with zero
/// per-chunk heap allocation.
pub struct IoPool {
    num_workers: usize,
    shared: Arc<(Mutex<BatchState>, Condvar, Condvar, AtomicUsize)>,
    handles: Vec<JoinHandle<()>>,
}

impl IoPool {
    pub fn new(num_workers: usize, thread_prefix: &str) -> Result<Self, String> {
        let num_workers = num_workers.max(1);
        let shared = Arc::new((
            Mutex::new(BatchState {
                generation: 0,
                shutdown: false,
                fd: -1,
                is_write: false,
                ops_ptr: 0,
                ops_len: 0,
                remaining_workers: 0,
                error: None,
            }),
            Condvar::new(),
            Condvar::new(),
            AtomicUsize::new(0),
        ));

        let mut handles = Vec::with_capacity(num_workers.saturating_sub(1));
        for idx in 1..num_workers {
            let s = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("{thread_prefix}-{idx}"))
                .spawn(move || Self::worker_loop(&s))
                .map_err(|e| format!("spawn {thread_prefix}-{idx}: {e}"))?;
            handles.push(h);
        }

        Ok(Self {
            num_workers,
            shared,
            handles,
        })
    }

    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    fn execute_ops(
        fd: RawFd,
        is_write: bool,
        ops: &[IoOp],
        cursor: &AtomicUsize,
    ) -> Result<(), String> {
        loop {
            let idx = cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= ops.len() {
                return Ok(());
            }
            let op = ops[idx];
            if is_write {
                pwrite_exact(fd, op.buf_ptr, op.len, op.file_offset)?;
            } else {
                pread_exact(fd, op.buf_ptr, op.len, op.file_offset)?;
            }
        }
    }

    fn worker_loop(shared: &(Mutex<BatchState>, Condvar, Condvar, AtomicUsize)) {
        let (lock, work_cv, done_cv, cursor) = shared;
        let mut seen_gen = 0u64;
        loop {
            let (fd, is_write, ops_ptr, ops_len) = {
                let mut st = lock.lock().expect("IoPool mutex poisoned");
                while !st.shutdown && st.generation == seen_gen {
                    st = work_cv.wait(st).expect("IoPool condvar poisoned");
                }
                if st.shutdown {
                    return;
                }
                seen_gen = st.generation;
                (st.fd, st.is_write, st.ops_ptr, st.ops_len)
            };

            // SAFETY: `ops` lives on the coordinator's stack and stays valid
            // until `remaining_workers` reaches 0 and `done_cv` wakes it.
            let ops = unsafe { std::slice::from_raw_parts(ops_ptr as *const IoOp, ops_len) };
            let res = Self::execute_ops(fd, is_write, ops, cursor);

            let mut st = lock.lock().expect("IoPool mutex poisoned");
            if let Err(e) = res
                && st.error.is_none()
            {
                st.error = Some(e);
            }
            st.remaining_workers -= 1;
            if st.remaining_workers == 0 {
                done_cv.notify_one();
            }
        }
    }

    /// Execute `ops` in parallel across the pool + calling thread, blocking
    /// until all ops finish.
    pub fn run(&self, fd: RawFd, is_write: bool, ops: &[IoOp]) -> Result<(), String> {
        if ops.is_empty() {
            return Ok(());
        }
        // Single op or single-worker pool: run inline with zero wakeup cost.
        if ops.len() == 1 || self.handles.is_empty() {
            for &op in ops {
                if is_write {
                    pwrite_exact(fd, op.buf_ptr, op.len, op.file_offset)?;
                } else {
                    pread_exact(fd, op.buf_ptr, op.len, op.file_offset)?;
                }
            }
            return Ok(());
        }

        let (lock, work_cv, done_cv, cursor) = &*self.shared;
        cursor.store(0, Ordering::Relaxed);
        {
            let mut st = lock.lock().expect("IoPool mutex poisoned");
            st.fd = fd;
            st.is_write = is_write;
            st.ops_ptr = ops.as_ptr() as usize;
            st.ops_len = ops.len();
            st.remaining_workers = self.handles.len();
            st.error = None;
            st.generation += 1;
            work_cv.notify_all();
        }

        // Calling thread participates in work-stealing.
        let local_res = Self::execute_ops(fd, is_write, ops, cursor);

        let mut st = lock.lock().expect("IoPool mutex poisoned");
        while st.remaining_workers > 0 {
            st = done_cv.wait(st).expect("IoPool condvar poisoned");
        }
        st.ops_ptr = 0;
        st.ops_len = 0;
        let worker_err = st.error.take();
        drop(st);

        local_res?;
        if let Some(e) = worker_err {
            return Err(e);
        }
        Ok(())
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        let (lock, work_cv, _, _) = &*self.shared;
        {
            let mut st = lock.lock().expect("IoPool mutex poisoned");
            st.shutdown = true;
            work_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
