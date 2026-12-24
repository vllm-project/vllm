// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Top-level `KVCacheManagerCore` exposed to Python via PyO3 (mirroring
//! `KVCacheManager` in `vllm/v1/core/kv_cache_manager.py`): delegates all
//! block-pool and per-policy coordination to the internal `KVCacheCoordinator`
//! while keeping `SingleTypeManager` and `KVCacheCoordinator` as Rust-internal
//! implementation details.

use std::cell::OnceCell;

use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyAny, PyBytes, PyList, PyString, PyTuple};
use vllm_kv_cache::allocation::{AllocOutcome, AllocRequest, AllocSlots};
use vllm_kv_cache::block_pool::{BlockPool, RawKVCacheEvent};
use vllm_kv_cache::block_table::{BlockHashSource, BlockTable};
use vllm_kv_cache::coordinator::{CoordAllocCheck, KVCacheCoordinator};
use vllm_kv_cache::error::{KVCacheError, Result as CoreResult};
use vllm_kv_cache::managers::{ManagerConfig, PendingCheckpointGroup, StepOutputs};

use crate::error::Result;

type CacheKeyPy = (usize, Py<PyBytes>);
type BlockMetadata = (u32, Option<CacheKeyPy>, usize);
type BlockHashInfoPy = (Option<CacheKeyPy>, Vec<CacheKeyPy>, usize);
type FreeBlockHashInfoPy = (u32, Option<CacheKeyPy>, Vec<CacheKeyPy>, usize);

fn block_hash_info_to_py(
    py: Python<'_>,
    pool: &BlockPool,
    block_id: u32,
) -> Result<BlockHashInfoPy> {
    let (primary, secondaries, num_tokens) = pool.block_hash_info(block_id)?;
    let primary_py = primary.map(|k| (k.group_id, PyBytes::new(py, &k.block_hash).unbind()));
    let secondaries_py = secondaries
        .iter()
        .map(|k| (k.group_id, PyBytes::new(py, &k.block_hash).unbind()))
        .collect();
    Ok((primary_py, secondaries_py, num_tokens))
}

/// Zero-copy adapter implementing `BlockHashSource` over a Python sequence of
/// `bytes`. Casts to `PyList` once at entry instead of per-block inside loops.
enum PyBlockHashes<'py> {
    List(Bound<'py, PyList>),
    Sequence(Bound<'py, PyAny>),
}

impl<'py> PyBlockHashes<'py> {
    fn new(obj: &Bound<'py, PyAny>) -> Self {
        match obj.cast::<PyList>() {
            Ok(list) => Self::List(list.clone()),
            Err(_) => Self::Sequence(obj.clone()),
        }
    }

    fn get_item(&self, hash_idx: usize) -> CoreResult<Bound<'py, PyAny>> {
        match self {
            Self::List(list) => list.get_item(hash_idx).map_err(KVCacheError::request_source),
            Self::Sequence(seq) => seq.get_item(hash_idx).map_err(KVCacheError::request_source),
        }
    }
}

impl BlockHashSource for PyBlockHashes<'_> {
    fn len(&self) -> CoreResult<usize> {
        match self {
            Self::List(list) => Ok(list.len()),
            Self::Sequence(seq) => seq.len().map_err(KVCacheError::request_source),
        }
    }

    fn lookup_groups(
        &self,
        pool: &BlockPool,
        hash_idx: usize,
        group_ids: &[usize],
        out: &mut Vec<u32>,
    ) -> CoreResult<bool> {
        out.clear();
        let item = self.get_item(hash_idx)?;
        let mut lookup = |hash: &[u8]| {
            for &gid in group_ids {
                let Some(bid) = pool.find_cached(hash, gid) else {
                    return false;
                };
                out.push(bid);
            }
            true
        };
        if let Ok(py_bytes) = item.cast::<PyBytes>() {
            Ok(lookup(py_bytes.as_bytes()))
        } else {
            let owned: Vec<u8> = item.extract().map_err(KVCacheError::request_source)?;
            Ok(lookup(&owned))
        }
    }

    fn extract_boxed(&self, hash_idx: usize) -> CoreResult<Box<[u8]>> {
        let item = self.get_item(hash_idx)?;
        if let Ok(py_bytes) = item.cast::<PyBytes>() {
            Ok(py_bytes.as_bytes().to_vec().into_boxed_slice())
        } else {
            let owned: Vec<u8> = item.extract().map_err(KVCacheError::request_source)?;
            Ok(owned.into_boxed_slice())
        }
    }
}

fn pack_slices_to_pybytes<'py>(
    py: Python<'py>,
    slices: &[&[u32]],
) -> Result<(Bound<'py, PyBytes>, Vec<usize>)> {
    let lens: Vec<usize> = slices.iter().map(|s| s.len()).collect();
    let total_elems: usize = lens.iter().sum();
    let total_bytes = total_elems * std::mem::size_of::<u32>();
    let raw = PyBytes::new_with(py, total_bytes, |buf| {
        let mut byte_offset = 0;
        for slice in slices {
            let group_bytes = std::mem::size_of_val(*slice);
            for (dst, &block_id) in
                buf[byte_offset..byte_offset + group_bytes].chunks_exact_mut(4).zip(*slice)
            {
                dst.copy_from_slice(&block_id.to_ne_bytes());
            }
            byte_offset += group_bytes;
        }
        Ok(())
    })?;
    Ok((raw, lens))
}

/// Immutable native handle carrying per-group block IDs across the
/// Python boundary without eagerly materializing `list[int]` or `PyInt`s.
#[pyclass(module = "vllm._rust_kv_cache", frozen)]
pub(crate) struct NativeBlockView {
    pub(crate) groups: Vec<BlockTable>,
}

impl NativeBlockView {
    pub(crate) fn new(groups: Vec<BlockTable>) -> Self {
        Self { groups }
    }
}

#[pymethods]
impl NativeBlockView {
    fn is_empty(&self) -> bool {
        self.groups.iter().all(BlockTable::is_empty)
    }

    fn num_groups(&self) -> usize {
        self.groups.len()
    }

    fn to_packed_bytes<'py>(&self, py: Python<'py>) -> Result<(Bound<'py, PyBytes>, Vec<usize>)> {
        let slices: Vec<&[u32]> = self.groups.iter().map(|g| g.as_slice()).collect();
        pack_slices_to_pybytes(py, &slices)
    }

    fn to_lists(&self) -> Vec<Vec<u32>> {
        self.groups.iter().map(|g| g.as_slice().to_vec()).collect()
    }
}

/// Typed `new_computed_blocks` input across the Python boundary: either a
/// zero-copy `NativeBlockView` or explicit per-group block ID sequences.
#[derive(FromPyObject)]
enum ComputedBlocks<'py> {
    View(PyRef<'py, NativeBlockView>),
    Ids(Vec<Vec<u32>>),
}

enum ResolvedComputed<'py> {
    View(PyRef<'py, NativeBlockView>),
    Owned(Vec<BlockTable>),
}

impl<'py> ComputedBlocks<'py> {
    fn resolve(self) -> ResolvedComputed<'py> {
        match self {
            Self::View(view) => ResolvedComputed::View(view),
            Self::Ids(lists) => {
                ResolvedComputed::Owned(lists.into_iter().map(BlockTable::from_dense).collect())
            }
        }
    }
}

impl ResolvedComputed<'_> {
    fn as_groups(&self) -> &[BlockTable] {
        match self {
            Self::View(v) => v.groups.as_slice(),
            Self::Owned(groups) => groups.as_slice(),
        }
    }
}

/// Sole boundary reader for `KVCacheRequest` (`vllm/_rust_kv_cache.pyi`).
/// Centralizes every Python `Request` attribute read in one place while keeping
/// expensive or conditional reads (`num_tokens`, `block_hashes`,
/// `shared_prefix_boundary`) lazy on steady-state decode steps.
struct PyRequestReader<'a, 'py> {
    request: &'a Bound<'py, PyAny>,
    request_id: OnceCell<PyBackedStr>,
    num_tokens: OnceCell<usize>,
    block_hashes: OnceCell<PyBlockHashes<'py>>,
}

impl<'a, 'py> PyRequestReader<'a, 'py> {
    fn new(request: &'a Bound<'py, PyAny>) -> Self {
        Self {
            request,
            request_id: OnceCell::new(),
            num_tokens: OnceCell::new(),
            block_hashes: OnceCell::new(),
        }
    }

    /// Reads `request.<name>`, keeping a Python exception as the error source.
    fn read<T>(&self, name: &Bound<'py, PyString>) -> CoreResult<T>
    where
        T: for<'b> FromPyObject<'b, 'py>,
    {
        let value = self.request.getattr(name).map_err(KVCacheError::request_source)?;
        value
            .extract()
            .map_err(|err| KVCacheError::request_source(Into::<PyErr>::into(err)))
    }
}

/// `OnceCell::get_or_try_init`, which is not stable yet.
fn get_or_try_init<T>(cell: &OnceCell<T>, init: impl FnOnce() -> CoreResult<T>) -> CoreResult<&T> {
    if let Some(value) = cell.get() {
        return Ok(value);
    }
    let value = init()?;
    Ok(cell.get_or_init(|| value))
}

impl AllocRequest for PyRequestReader<'_, '_> {
    fn request_id(&self) -> CoreResult<&str> {
        let py = self.request.py();
        let id: &str = get_or_try_init(&self.request_id, || self.read(intern!(py, "request_id")))?;
        Ok(id)
    }

    fn num_computed_tokens(&self) -> CoreResult<usize> {
        self.read(intern!(self.request.py(), "num_computed_tokens"))
    }

    fn num_prompt_tokens(&self) -> CoreResult<usize> {
        self.read(intern!(self.request.py(), "num_prompt_tokens"))
    }

    fn num_in_flight_tokens(&self) -> CoreResult<usize> {
        self.read(intern!(self.request.py(), "num_in_flight_tokens"))
    }

    fn num_tokens(&self) -> CoreResult<usize> {
        let py = self.request.py();
        get_or_try_init(&self.num_tokens, || self.read(intern!(py, "num_tokens"))).copied()
    }

    fn block_hashes(&self) -> CoreResult<&dyn BlockHashSource> {
        let hashes: &dyn BlockHashSource = get_or_try_init(&self.block_hashes, || {
            let py = self.request.py();
            let hashes = self
                .request
                .getattr(intern!(py, "block_hashes"))
                .map_err(KVCacheError::request_source)?;
            Ok(PyBlockHashes::new(&hashes))
        })?;
        Ok(hashes)
    }

    fn shared_prefix_boundary(&self) -> CoreResult<usize> {
        self.read(intern!(self.request.py(), "shared_prefix_boundary"))
    }
}

/// PyO3 wrapper around pure-Rust `ManagerConfig` exposing typed static
/// constructors as `vllm._rust_kv_cache.ManagerConfig`.
#[pyclass(name = "ManagerConfig", module = "vllm._rust_kv_cache", from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct PyManagerConfig(pub(crate) ManagerConfig);

#[pymethods]
impl PyManagerConfig {
    #[staticmethod]
    #[pyo3(signature = (block_size, *, max_admission_blocks=0))]
    fn full_attention(block_size: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfig::FullAttention {
            block_size,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (block_size, rswa_window, *, max_admission_blocks=0))]
    fn rswa(block_size: usize, rswa_window: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfig::Rswa {
            block_size,
            rswa_window,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        window_size,
        *,
        extra_retained_tokens=0,
        prefix_cacheable=true,
        same_step_hits=true,
        max_admission_blocks=0,
    ))]
    fn sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfig::SlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        window_size,
        *,
        extra_retained_tokens=0,
        tail_tokens=0,
        prefix_cacheable=true,
        same_step_hits=true,
        max_admission_blocks=0,
    ))]
    fn dflash_sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfig::DFlashSlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        window_size,
        *,
        extra_retained_tokens=0,
        tail_tokens=0,
        prefix_cacheable=true,
        same_step_hits=true,
        max_admission_blocks=0,
    ))]
    fn sparse_sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfig::SparseSlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (block_size, chunk_size, *, max_admission_blocks=0))]
    fn chunked_local(block_size: usize, chunk_size: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfig::ChunkedLocal {
            block_size,
            chunk_size,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    fn circular_buffer(block_size: usize) -> Self {
        Self(ManagerConfig::CircularBuffer { block_size })
    }

    #[staticmethod]
    #[pyo3(signature = (block_size, *, max_admission_blocks=0))]
    fn cross_attention(block_size: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfig::CrossAttention {
            block_size,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        *,
        enable_prefix_caching=false,
        num_speculative_blocks=0,
        num_prefill_checkpoint_blocks=0,
        prefill_checkpoint_alignment=None,
        shared_prefix_checkpoint=false,
        max_admission_blocks=0,
    ))]
    fn mamba(
        block_size: usize,
        enable_prefix_caching: bool,
        num_speculative_blocks: usize,
        num_prefill_checkpoint_blocks: usize,
        prefill_checkpoint_alignment: Option<usize>,
        shared_prefix_checkpoint: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfig::Mamba {
            block_size,
            enable_prefix_caching,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
            max_admission_blocks,
        })
    }
}

#[pyclass(module = "vllm._rust_kv_cache")]
pub(crate) struct KVCacheManagerCore {
    coordinator: KVCacheCoordinator,
    outputs: StepOutputs,
}

impl KVCacheManagerCore {
    fn wrap_alloc_result(py: Python<'_>, outcome: AllocOutcome) -> Result<Py<PyAny>> {
        const SMALL_ALLOC_LIST_LIMIT: usize = 32;
        let groups = match outcome {
            AllocOutcome::DoesNotFit => return Ok(py.None()),
            AllocOutcome::NoNewBlocks => return Ok(PyTuple::empty(py).into_any().unbind()),
            AllocOutcome::NewBlocks(groups) => groups,
        };
        let total_blocks: usize = groups.iter().map(BlockTable::total_len).sum();
        if total_blocks <= SMALL_ALLOC_LIST_LIMIT {
            let lists = groups
                .iter()
                .map(|g| PyList::new(py, g.as_slice()))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyTuple::new(py, lists)?.into_any().unbind());
        }
        Ok(NativeBlockView::new(groups).into_pyobject(py)?.into_any().unbind())
    }
}

#[pymethods]
impl KVCacheManagerCore {
    #[new]
    fn new(
        num_blocks: usize,
        max_model_len: usize,
        scheduler_block_size: usize,
        hash_block_size: usize,
        num_hash_lookahead_tokens: usize,
        enable_caching: bool,
        enable_partial_hash_hits: bool,
        needs_kv_cache_zeroing: bool,
        track_metrics: bool,
        track_events: bool,
        retention_interval: Option<usize>,
        manager_configs: Vec<PyManagerConfig>,
    ) -> Result<Self> {
        let coordinator = KVCacheCoordinator::new(
            num_blocks,
            max_model_len,
            scheduler_block_size,
            hash_block_size,
            num_hash_lookahead_tokens,
            enable_caching,
            enable_partial_hash_hits,
            needs_kv_cache_zeroing,
            track_metrics,
            track_events,
            retention_interval,
            manager_configs.into_iter().map(|c| c.0).collect(),
        )?;
        let num_groups = coordinator.num_groups();
        Ok(Self {
            coordinator,
            outputs: StepOutputs::with_groups(num_groups),
        })
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn match_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<(NativeBlockView, usize, usize)> {
        let hashes = PyBlockHashes::new(block_hashes);
        let (groups, hit_len, num_uncached) = self.coordinator.find_longest_cache_hit(
            &hashes,
            max_cache_hit_length,
            num_request_tokens,
        )?;
        Ok((NativeBlockView::new(groups), hit_len, num_uncached))
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn match_prefix_per_group(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<(NativeBlockView, Vec<usize>)> {
        let hashes = PyBlockHashes::new(block_hashes);
        let (groups, hit_lengths) = self.coordinator.find_longest_cache_hit_per_group(
            &hashes,
            max_cache_hit_length,
            num_request_tokens,
        )?;
        Ok((NativeBlockView::new(groups), hit_lengths))
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn probe_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<usize> {
        let hashes = PyBlockHashes::new(block_hashes);
        let (_, hit_tokens, _) = self.coordinator.find_longest_cache_hit(
            &hashes,
            max_cache_hit_length,
            num_request_tokens,
        )?;
        Ok(hit_tokens)
    }

    fn extend_cached_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        max_tokens: usize,
    ) -> Result<usize> {
        let hashes = PyBlockHashes::new(block_hashes);
        Ok(self.coordinator.extend_cached_prefix(&hashes, num_tokens, max_tokens)?)
    }

    fn truncate_view(
        &self,
        view: &NativeBlockView,
        num_computed_tokens: usize,
    ) -> Result<NativeBlockView> {
        Ok(NativeBlockView::new(
            self.coordinator.truncate_groups(&view.groups, num_computed_tokens)?,
        ))
    }

    /// Returns `None` when the request does not fit and an empty tuple when it
    /// needs no new blocks.
    #[pyo3(signature = (
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        delay_cache_blocks=false,
        num_encoder_tokens=0,
        full_sequence_must_fit=false,
        reserved_blocks=0,
        watermark_blocks=0,
        skip_zeroing_group_ids=None,
        num_decode_step_tokens=0,
    ))]
    fn allocate_slots(
        &mut self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        num_new_tokens: usize,
        num_new_computed_tokens: usize,
        new_computed_blocks: Option<ComputedBlocks<'_>>,
        num_lookahead_tokens: usize,
        num_external_computed_tokens: usize,
        delay_cache_blocks: bool,
        num_encoder_tokens: usize,
        full_sequence_must_fit: bool,
        reserved_blocks: usize,
        watermark_blocks: usize,
        skip_zeroing_group_ids: Option<Vec<usize>>,
        num_decode_step_tokens: usize,
    ) -> Result<Py<PyAny>> {
        let computed = new_computed_blocks.map(ComputedBlocks::resolve);
        let outcome = self.coordinator.allocate_slots(
            &mut self.outputs,
            &PyRequestReader::new(request),
            AllocSlots {
                num_new_tokens,
                num_new_computed_tokens,
                new_computed_blocks: computed.as_ref().map(ResolvedComputed::as_groups),
                num_lookahead_tokens,
                num_external_computed_tokens,
                delay_cache_blocks,
                num_encoder_tokens,
                full_sequence_must_fit,
                reserved_blocks,
                watermark_blocks,
                skip_zeroing_group_ids: skip_zeroing_group_ids.as_deref().unwrap_or_default(),
                num_decode_step_tokens,
            },
        )?;
        Self::wrap_alloc_result(py, outcome)
    }

    #[pyo3(signature = (
        request_id,
        block_hashes,
        num_tokens,
        num_prompt_tokens=None,
        shared_prefix_boundary=0,
        req_num_computed_tokens=0,
    ))]
    fn cache_blocks(
        &mut self,
        request_id: &str,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> Result<()> {
        let hashes = PyBlockHashes::new(block_hashes);
        Ok(self.coordinator.cache_blocks(
            &mut self.outputs,
            request_id,
            &hashes,
            num_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            req_num_computed_tokens,
        )?)
    }

    #[pyo3(signature = (request_id, processed_computed_tokens, num_prompt_tokens=None))]
    fn remove_skipped_blocks(
        &mut self,
        request_id: &str,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        Ok(self.coordinator.remove_skipped_blocks(
            request_id,
            processed_computed_tokens,
            num_prompt_tokens,
        )?)
    }

    #[pyo3(signature = (
        request_id,
        block_hashes=None,
        processed_computed_tokens=0,
        num_prompt_tokens=None,
    ))]
    fn cache_retained_blocks(
        &mut self,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        let py_hashes = block_hashes.map(PyBlockHashes::new);
        Ok(self.coordinator.cache_retained_blocks(
            request_id,
            py_hashes.as_ref().map(|h| h as &dyn BlockHashSource),
            processed_computed_tokens,
            num_prompt_tokens,
        )?)
    }

    #[pyo3(signature = (
        request_id,
        block_hashes=None,
        processed_computed_tokens=0,
        num_prompt_tokens=None,
        shared_prefix_boundary=0,
        is_finished_normally=false,
    ))]
    fn free(
        &mut self,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<()> {
        let py_hashes = block_hashes.map(PyBlockHashes::new);
        Ok(self.coordinator.free(
            &mut self.outputs,
            request_id,
            py_hashes.as_ref().map(|h| h as &dyn BlockHashSource),
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?)
    }

    #[pyo3(signature = (
        request_id,
        block_hashes=None,
        processed_computed_tokens=0,
        num_prompt_tokens=None,
        shared_prefix_boundary=0,
        is_finished_normally=false,
    ))]
    fn pop_blocks_for_free(
        &mut self,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<Vec<u32>> {
        let py_hashes = block_hashes.map(PyBlockHashes::new);
        Ok(self.coordinator.pop_blocks_for_free(
            &mut self.outputs,
            request_id,
            py_hashes.as_ref().map(|h| h as &dyn BlockHashSource),
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?)
    }

    fn free_block_ids(&mut self, block_ids: Vec<u32>) -> Result<()> {
        Ok(self.coordinator.pool.release(block_ids.into_iter())?)
    }

    fn touch_block_ids(&mut self, block_ids: Vec<u32>) -> Result<()> {
        Ok(self.coordinator.pool.touch(&block_ids)?)
    }

    fn unpin_block_ids(&mut self, block_ids: Vec<u32>) -> Result<()> {
        Ok(self.coordinator.pool.unpin(&block_ids)?)
    }

    #[pyo3(signature = (block_ids, cached_only=false))]
    fn deprioritize_block_ids(&mut self, block_ids: Vec<u32>, cached_only: bool) -> Result<()> {
        if cached_only {
            Ok(self.coordinator.pool.deprioritize_cached(&block_ids)?)
        } else {
            Ok(self.coordinator.pool.deprioritize(&block_ids)?)
        }
    }

    fn get_cached_block_id(&self, block_hash: &[u8], group_id: usize) -> Option<u32> {
        self.coordinator.pool.find_cached(block_hash, group_id)
    }

    fn get_cached_block(&self, block_hash: &[u8], group_ids: Vec<usize>) -> Option<Vec<u32>> {
        group_ids
            .into_iter()
            .map(|gid| self.coordinator.pool.find_cached(block_hash, gid))
            .collect()
    }

    fn is_block_unmaterialized(&self, block_id: u32) -> bool {
        self.coordinator.pool.is_block_unmaterialized(block_id)
    }

    fn num_uncached_free_blocks(&self, limit: usize) -> usize {
        self.coordinator.pool.num_uncached_free_blocks(limit)
    }

    fn free_queue_block_ids(&self) -> Vec<u32> {
        self.coordinator.pool.free_queue_block_ids()
    }

    fn export_request_blocks<'py>(
        &self,
        py: Python<'py>,
        request_id: &str,
    ) -> Result<(Bound<'py, PyBytes>, Vec<usize>)> {
        let Some(slices) = self.coordinator.request_block_slices(request_id) else {
            return Ok((
                PyBytes::new(py, &[]),
                vec![0; self.coordinator.num_groups()],
            ));
        };
        pack_slices_to_pybytes(py, &slices)
    }

    fn filter_unhashed_packed(
        &self,
        raw: &[u8],
        lens: Vec<usize>,
        include_nulls: bool,
    ) -> Result<Vec<Vec<u32>>> {
        let total_elems: usize = lens.iter().sum();
        if total_elems.checked_mul(4) != Some(raw.len()) {
            return Err(PyValueError::new_err("packed block buffer size mismatch").into());
        }
        let mut out = Vec::with_capacity(lens.len());
        let mut offset = 0usize;
        for len in lens {
            let end = offset + len * 4;
            let mut group = Vec::new();
            for chunk in raw[offset..end].chunks_exact(4) {
                let bid = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if (include_nulls || bid != 0) && self.coordinator.pool.cache_key(bid).is_none() {
                    group.push(bid);
                }
            }
            out.push(group);
            offset = end;
        }
        Ok(out)
    }

    fn count_hashed_packed(&self, raw: &[u8], lens: Vec<usize>) -> Result<Vec<usize>> {
        let total_elems: usize = lens.iter().sum();
        if total_elems.checked_mul(4) != Some(raw.len()) {
            return Err(PyValueError::new_err("packed block buffer size mismatch").into());
        }
        let mut out = Vec::with_capacity(lens.len());
        let mut offset = 0usize;
        for len in lens {
            let end = offset + len * 4;
            let count = raw[offset..end]
                .chunks_exact(4)
                .filter(|chunk| {
                    let bid = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    bid != 0 && self.coordinator.pool.cache_key(bid).is_some()
                })
                .count();
            out.push(count);
            offset = end;
        }
        Ok(out)
    }

    fn filter_unhashed_view(&self, view: &NativeBlockView, include_nulls: bool) -> Vec<Vec<u32>> {
        view.groups
            .iter()
            .map(|tbl| {
                let slice = if include_nulls {
                    tbl.as_slice()
                } else {
                    tbl.live_slice()
                };
                slice
                    .iter()
                    .copied()
                    .filter(|&bid| {
                        (include_nulls || bid != 0)
                            && self.coordinator.pool.cache_key(bid).is_none()
                    })
                    .collect()
            })
            .collect()
    }

    fn count_hashed_view(&self, view: &NativeBlockView) -> Vec<usize> {
        view.groups
            .iter()
            .map(|tbl| {
                tbl.live_slice()
                    .iter()
                    .filter(|&&bid| bid != 0 && self.coordinator.pool.cache_key(bid).is_some())
                    .count()
            })
            .collect()
    }

    fn get_block_ids(&self, request_id: &str) -> Vec<Vec<u32>> {
        self.coordinator.get_block_ids(request_id)
    }

    fn get_block_ids_from_token(&self, request_id: &str, start_token: usize) -> Vec<Vec<u32>> {
        self.coordinator.get_block_ids_from_token(request_id, start_token)
    }

    fn get_block_ids_from_first_of(
        &self,
        request_id: &str,
        block_ids: Vec<Vec<u32>>,
    ) -> Option<Vec<Vec<u32>>> {
        self.coordinator.get_block_ids_from_first_of(request_id, &block_ids)
    }

    fn get_group_block_ids(&self, request_id: &str, group_id: usize) -> Option<Vec<u32>> {
        self.coordinator.get_group_block_ids(request_id, group_id)
    }

    fn has_request(&self, request_id: &str) -> bool {
        self.coordinator.req_ids().contains(request_id)
    }

    fn num_requests(&self) -> usize {
        self.coordinator.req_ids().len()
    }

    fn request_ids(&self) -> Vec<String> {
        self.coordinator.req_ids().request_ids()
    }

    fn get_num_cached_blocks(&self, request_id: &str, group_id: usize) -> Option<usize> {
        self.coordinator.get_num_cached_blocks(request_id, group_id)
    }

    fn num_cached_entries(&self, group_id: usize) -> usize {
        self.coordinator.num_cached_entries(group_id)
    }

    fn allocate_raw_blocks(&mut self, count: usize) -> Result<Vec<u32>> {
        if count > self.coordinator.pool.num_free_blocks() {
            return Err(PyValueError::new_err(format!(
                "Cannot get {count} free blocks from the pool"
            ))
            .into());
        }
        Ok(self.coordinator.pool.allocate_n(count)?)
    }

    fn add_pending_cow_copy(&mut self, src_block_id: u32, dst_block_id: u32) {
        self.outputs.push_cow_copy(0, src_block_id, dst_block_id);
    }

    fn get_block_metadata(&self, py: Python<'_>, block_id: u32) -> BlockMetadata {
        let ref_cnt = self.coordinator.pool.ref_count(block_id);
        let cache_key = self
            .coordinator
            .pool
            .cache_key(block_id)
            .map(|k| (k.group_id, PyBytes::new(py, &k.block_hash).unbind()));
        let num_tokens = self.coordinator.pool.hash_num_tokens(block_id);
        (ref_cnt, cache_key, num_tokens)
    }

    fn get_secondary_block_hashes<'py>(
        &self,
        py: Python<'py>,
        block_id: u32,
    ) -> Vec<(usize, Bound<'py, PyBytes>)> {
        self.coordinator
            .pool
            .secondary_cache_keys(block_id)
            .iter()
            .map(|k| (k.group_id, PyBytes::new(py, &k.block_hash)))
            .collect()
    }

    #[pyo3(signature = (cursor=None))]
    fn next_free_block_id(&self, cursor: Option<u32>) -> Option<u32> {
        self.coordinator.pool.next_free_block_id(cursor)
    }

    fn get_block_hash_info(&self, py: Python<'_>, block_id: u32) -> Result<BlockHashInfoPy> {
        block_hash_info_to_py(py, &self.coordinator.pool, block_id)
    }

    #[pyo3(signature = (cursor=None))]
    fn next_free_block_hash_info(
        &self,
        py: Python<'_>,
        cursor: Option<u32>,
    ) -> Result<Option<FreeBlockHashInfoPy>> {
        let Some(block_id) = self.coordinator.pool.next_free_block_id(cursor) else {
            return Ok(None);
        };
        let (primary, secondaries, num_tokens) =
            block_hash_info_to_py(py, &self.coordinator.pool, block_id)?;
        Ok(Some((block_id, primary, secondaries, num_tokens)))
    }

    #[getter]
    fn block_table_version(&self) -> u64 {
        self.coordinator.block_table_version()
    }

    #[pyo3(signature = (
        request_id,
        num_tokens,
        num_tokens_main_model,
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        computed_blocks=None,
        prefill_end=0,
        num_prompt_tokens=None,
        apply_admission_cap=false,
        reachable_boundaries=None,
    ))]
    fn get_num_blocks_to_allocate(
        &self,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
        total_computed_tokens: usize,
        num_local_computed_tokens: usize,
        computed_blocks: Option<ComputedBlocks<'_>>,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
        apply_admission_cap: bool,
        reachable_boundaries: Option<Vec<usize>>,
    ) -> Result<usize> {
        let resolved = computed_blocks.map(ComputedBlocks::resolve);
        let computed_groups = resolved
            .as_ref()
            .map_or(self.coordinator.empty_groups(), ResolvedComputed::as_groups);
        Ok(
            self.coordinator.get_num_blocks_to_allocate(&CoordAllocCheck {
                req_id: self.coordinator.req_ids().get(request_id),
                num_tokens,
                num_tokens_main_model,
                num_encoder_tokens,
                total_computed_tokens,
                num_local_computed_tokens,
                computed_groups,
                prefill_end,
                num_prompt_tokens,
                apply_admission_cap,
                reachable_boundaries: reachable_boundaries.as_deref().unwrap_or(&[]),
            })?,
        )
    }

    fn defers_hit(&self, computed_blocks: ComputedBlocks<'_>) -> Result<bool> {
        let resolved = computed_blocks.resolve();
        Ok(self.coordinator.defers_hit(resolved.as_groups())?)
    }

    fn num_recyclable_hit_blocks(&self, computed_blocks: ComputedBlocks<'_>) -> Result<usize> {
        let resolved = computed_blocks.resolve();
        Ok(self.coordinator.num_recyclable_hit_blocks(resolved.as_groups())?)
    }

    fn estimate_cached_tokens(&self, request_id: &str) -> usize {
        self.coordinator.estimate_cached_tokens(request_id)
    }

    fn evict_blocks(&mut self, block_ids: Vec<u32>) -> Result<()> {
        Ok(self.coordinator.pool.evict(block_ids)?)
    }

    fn evict_uncomputed_blocks(&mut self, request_id: &str, num_computed_tokens: usize) {
        self.coordinator.evict_uncomputed_blocks(request_id, num_computed_tokens);
    }

    fn reset_prefix_cache(&mut self) -> bool {
        self.coordinator.reset_prefix_cache()
    }

    fn new_step_starts(&mut self) -> Result<()> {
        Ok(self.coordinator.new_step_starts()?)
    }

    fn take_new_block_ids(&mut self) -> Vec<u32> {
        self.outputs.take_new_block_ids()
    }

    fn take_pending_cow_copies(&mut self) -> Vec<(u32, u32)> {
        self.outputs.take_pending_cow_copies()
    }

    fn take_pending_prefill_checkpoints(&mut self) -> Vec<PendingCheckpointGroup> {
        self.coordinator.take_pending_prefill_checkpoints()
    }

    fn take_pending_boundary_state_offloads(&mut self) -> Vec<(String, usize, u32, usize)> {
        self.outputs.take_pending_boundary_state_offloads()
    }

    fn finalize_partial_tail_offloads(
        &mut self,
        request_id: &str,
        num_computed_tokens: usize,
        num_in_flight_tokens: usize,
    ) -> Vec<(usize, u32, usize)> {
        self.coordinator.finalize_partial_tail_offloads(
            request_id,
            num_computed_tokens,
            num_in_flight_tokens,
        )
    }

    fn take_metrics_ops(&mut self) -> Vec<(u8, u32)> {
        self.coordinator.pool.take_metrics_ops()
    }

    fn take_raw_events<'py>(&mut self, py: Python<'py>) -> Result<Vec<Bound<'py, PyTuple>>> {
        let events = self.coordinator.pool.take_raw_events();
        let mut out = Vec::with_capacity(events.len());
        for ev in events {
            let tup = match ev {
                RawKVCacheEvent::FullStored {
                    group_id,
                    block_size,
                    num_cached_blocks,
                    num_full_blocks,
                    stored_indices,
                } => (
                    0u8,
                    group_id,
                    block_size,
                    num_cached_blocks,
                    num_full_blocks,
                    stored_indices,
                )
                    .into_pyobject(py)?,
                RawKVCacheEvent::PartialStored {
                    group_id,
                    num_tokens,
                } => (1u8, group_id, num_tokens).into_pyobject(py)?,
                RawKVCacheEvent::Removed {
                    group_id,
                    block_hash,
                } => (2u8, group_id, PyBytes::new(py, &block_hash)).into_pyobject(py)?,
                RawKVCacheEvent::AllCleared => (3u8,).into_pyobject(py)?,
            };
            out.push(tup);
        }
        Ok(out)
    }

    fn take_triggered_reuse_ids(&mut self) -> Vec<u32> {
        self.coordinator.pool.take_triggered_reuse_ids()
    }

    fn record_blocks_for_zeroing(&mut self, request_id: &str, start_token: usize) -> Result<()> {
        Ok(self.coordinator.record_blocks_for_zeroing(
            &mut self.outputs,
            request_id,
            start_token,
        )?)
    }

    #[getter]
    fn full_attention_group_id(&self) -> Option<usize> {
        self.coordinator.full_attention_group_id()
    }

    #[getter]
    fn num_free_blocks(&self) -> usize {
        self.coordinator.pool.num_free_blocks()
    }

    #[getter]
    fn usage(&self) -> f64 {
        self.coordinator.pool.usage()
    }
}
