// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Top-level `KVCacheManagerCore` exposed to Python via PyO3 (mirroring
//! `KVCacheManager` in `vllm/v1/core/kv_cache_manager.py`): delegates all
//! block-pool and per-policy coordination to the internal `KVCacheCoordinator`
//! while keeping `SingleTypeManager` and `KVCacheCoordinator` as Rust-internal
//! implementation details.

use pyo3::exceptions::{PyAssertionError, PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyAny, PyBytes, PyList, PyTuple};

use crate::block_pool::BlockPool;
use crate::block_table::{BlockHashSource, BlockTable};
use crate::coordinator::{CoordAllocCheck, KVCacheCoordinator};
use crate::error::{KVCacheError, Result as CoreResult};
use crate::managers::mamba::PendingCheckpointGroup;
use crate::managers::{ManagerConfig, StepOutputs};

type BlockMetadata = (u32, Option<(usize, Py<PyBytes>)>, usize);

fn py_err_to_kv_error(py: Python<'_>, err: PyErr) -> KVCacheError {
    let msg = err.to_string();
    if err.is_instance_of::<PyTypeError>(py) {
        KVCacheError::type_err(msg)
    } else if err.is_instance_of::<PyIndexError>(py) {
        KVCacheError::index(msg)
    } else if err.is_instance_of::<PyValueError>(py) {
        KVCacheError::value(msg)
    } else if err.is_instance_of::<PyKeyError>(py) {
        KVCacheError::key(msg)
    } else if err.is_instance_of::<PyAssertionError>(py) {
        KVCacheError::assertion(msg)
    } else {
        KVCacheError::runtime(msg)
    }
}

/// Zero-copy adapter implementing `BlockHashSource` over a Python sequence of
/// `bytes`. Casts to `PyList` once at entry instead of per-block inside loops.
enum PyBlockHashes<'a, 'py> {
    List(&'a Bound<'py, PyList>),
    Sequence(&'a Bound<'py, PyAny>),
}

impl<'a, 'py> PyBlockHashes<'a, 'py> {
    fn new(obj: &'a Bound<'py, PyAny>) -> Self {
        match obj.cast::<PyList>() {
            Ok(list) => Self::List(list),
            Err(_) => Self::Sequence(obj),
        }
    }

    fn get_item(&self, hash_idx: usize) -> CoreResult<Bound<'py, PyAny>> {
        match self {
            Self::List(list) => {
                list.get_item(hash_idx).map_err(|e| py_err_to_kv_error(list.py(), e))
            }
            Self::Sequence(seq) => {
                seq.get_item(hash_idx).map_err(|e| py_err_to_kv_error(seq.py(), e))
            }
        }
    }
}

impl BlockHashSource for PyBlockHashes<'_, '_> {
    fn len(&self) -> CoreResult<usize> {
        match self {
            Self::List(list) => Ok(list.len()),
            Self::Sequence(seq) => seq.len().map_err(|e| py_err_to_kv_error(seq.py(), e)),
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
            let owned: Vec<u8> = item.extract().map_err(|e| py_err_to_kv_error(item.py(), e))?;
            Ok(lookup(&owned))
        }
    }

    fn extract_boxed(&self, hash_idx: usize) -> CoreResult<Box<[u8]>> {
        let item = self.get_item(hash_idx)?;
        if let Ok(py_bytes) = item.cast::<PyBytes>() {
            Ok(py_bytes.as_bytes().to_vec().into_boxed_slice())
        } else {
            let owned: Vec<u8> = item.extract().map_err(|e| py_err_to_kv_error(item.py(), e))?;
            Ok(owned.into_boxed_slice())
        }
    }
}

fn pack_slices_to_pybytes<'py>(
    py: Python<'py>,
    slices: &[&[u32]],
) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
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

    fn to_packed_bytes<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
        let slices: Vec<&[u32]> = self.groups.iter().map(|g| g.blocks.as_slice()).collect();
        pack_slices_to_pybytes(py, &slices)
    }

    fn to_lists(&self) -> Vec<Vec<u32>> {
        self.groups.iter().map(|g| g.blocks.clone()).collect()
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

/// Request metadata extracted upfront at the Python boundary before allocation.
/// Mirrors the `KVCacheRequest` protocol in `vllm/_rust_kv_cache.pyi`.
struct AllocRequest {
    request_id: PyBackedStr,
    num_computed_tokens: usize,
    num_prompt_tokens: Option<usize>,
    num_in_flight_tokens: usize,
}

/// Caching metadata extracted on demand when `allocate_slots` caches blocks.
struct CacheRequest<'a, 'py> {
    num_tokens_to_cache: usize,
    block_hashes: PyBlockHashes<'a, 'py>,
    shared_prefix_boundary: usize,
}

/// Sole boundary reader for `KVCacheRequest` (`vllm/_rust_kv_cache.pyi`).
/// Centralizes every Python `Request` attribute read in one place while keeping
/// expensive or conditional reads (`num_tokens`, `block_hashes`,
/// `shared_prefix_boundary`) lazy on steady-state decode steps.
struct PyRequestReader<'a, 'py> {
    request: &'a Bound<'py, PyAny>,
    num_tokens_cache: Option<usize>,
    block_hashes_cache: Option<Bound<'py, PyAny>>,
}

impl<'a, 'py> PyRequestReader<'a, 'py> {
    fn new(request: &'a Bound<'py, PyAny>) -> Self {
        Self {
            request,
            num_tokens_cache: None,
            block_hashes_cache: None,
        }
    }

    fn read_alloc(
        &self,
        needs_prompt_metadata: bool,
        has_remove_skipped: bool,
    ) -> PyResult<AllocRequest> {
        let py = self.request.py();
        let request_id: PyBackedStr = self.request.getattr(intern!(py, "request_id"))?.extract()?;
        let num_computed_tokens: usize =
            self.request.getattr(intern!(py, "num_computed_tokens"))?.extract()?;
        let num_prompt_tokens = if needs_prompt_metadata {
            Some(self.request.getattr(intern!(py, "num_prompt_tokens"))?.extract()?)
        } else {
            None
        };
        let num_in_flight_tokens = if has_remove_skipped {
            self.request.getattr(intern!(py, "num_in_flight_tokens"))?.extract()?
        } else {
            0
        };
        Ok(AllocRequest {
            request_id,
            num_computed_tokens,
            num_prompt_tokens,
            num_in_flight_tokens,
        })
    }

    fn num_tokens(&mut self) -> PyResult<usize> {
        if let Some(n) = self.num_tokens_cache {
            return Ok(n);
        }
        let py = self.request.py();
        let n: usize = self.request.getattr(intern!(py, "num_tokens"))?.extract()?;
        self.num_tokens_cache = Some(n);
        Ok(n)
    }

    fn block_hashes(&mut self) -> PyResult<PyBlockHashes<'_, 'py>> {
        if self.block_hashes_cache.is_none() {
            let py = self.request.py();
            self.block_hashes_cache = Some(self.request.getattr(intern!(py, "block_hashes"))?);
        }
        Ok(PyBlockHashes::new(
            self.block_hashes_cache.as_ref().unwrap(),
        ))
    }

    fn read_cache(
        &mut self,
        num_tokens_main_model: usize,
        needs_shared_prefix_boundary: bool,
    ) -> PyResult<Option<CacheRequest<'_, 'py>>> {
        let num_tokens_to_cache = num_tokens_main_model.min(self.num_tokens()?);
        if num_tokens_to_cache == 0 {
            return Ok(None);
        }
        let py = self.request.py();
        let shared_prefix_boundary = if needs_shared_prefix_boundary {
            self.request.getattr(intern!(py, "shared_prefix_boundary"))?.extract()?
        } else {
            0
        };
        let block_hashes = self.block_hashes()?;
        Ok(Some(CacheRequest {
            num_tokens_to_cache,
            block_hashes,
            shared_prefix_boundary,
        }))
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
        max_admission_blocks=0,
    ))]
    fn sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        prefix_cacheable: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfig::SlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            prefix_cacheable,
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
        max_admission_blocks=0,
    ))]
    fn dflash_sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfig::DFlashSlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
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
    #[allow(clippy::too_many_arguments)]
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
    max_model_len: usize,
    empty_kv_cache_blocks: Py<PyAny>,
    reclaim_callback: Option<Py<PyAny>>,
    coordinator: KVCacheCoordinator,
    outputs: StepOutputs,
}

impl KVCacheManagerCore {
    fn wrap_alloc_result(
        &self,
        py: Python<'_>,
        new_groups: Option<Vec<BlockTable>>,
    ) -> PyResult<Py<PyAny>> {
        const SMALL_ALLOC_LIST_LIMIT: usize = 32;
        let Some(groups) = new_groups else {
            return Ok(self.empty_kv_cache_blocks.clone_ref(py));
        };
        let total_blocks: usize = groups.iter().map(BlockTable::total_len).sum();
        if total_blocks <= SMALL_ALLOC_LIST_LIMIT {
            let lists = groups
                .iter()
                .map(|g| PyList::new(py, &g.blocks))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyTuple::new(py, lists)?.into_any().unbind());
        }
        Ok(NativeBlockView::new(groups).into_pyobject(py)?.into_any().unbind())
    }
}

#[pymethods]
impl KVCacheManagerCore {
    #[new]
    #[allow(clippy::too_many_arguments)]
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
        retention_interval: Option<usize>,
        empty_kv_cache_blocks: Py<PyAny>,
        manager_configs: Vec<PyManagerConfig>,
    ) -> PyResult<Self> {
        let coordinator = KVCacheCoordinator::new(
            num_blocks,
            scheduler_block_size,
            hash_block_size,
            num_hash_lookahead_tokens,
            enable_caching,
            enable_partial_hash_hits,
            needs_kv_cache_zeroing,
            track_metrics,
            retention_interval,
            manager_configs.into_iter().map(|c| c.0).collect(),
        )?;
        Ok(Self {
            max_model_len,
            empty_kv_cache_blocks,
            reclaim_callback: None,
            coordinator,
            outputs: StepOutputs::default(),
        })
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn match_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, usize, usize)> {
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
    ) -> PyResult<(NativeBlockView, Vec<usize>)> {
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
    ) -> PyResult<usize> {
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
    ) -> PyResult<usize> {
        let hashes = PyBlockHashes::new(block_hashes);
        Ok(self.coordinator.extend_cached_prefix(&hashes, num_tokens, max_tokens)?)
    }

    fn truncate_view(
        &self,
        view: &NativeBlockView,
        num_computed_tokens: usize,
    ) -> PyResult<NativeBlockView> {
        Ok(NativeBlockView::new(
            self.coordinator.truncate_groups(&view.groups, num_computed_tokens)?,
        ))
    }

    fn set_reclaim_callback(&mut self, callback: Option<Py<PyAny>>) {
        self.reclaim_callback = callback;
    }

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
    ))]
    #[allow(clippy::too_many_arguments)]
    fn allocate_slots(
        slf: &Bound<'_, Self>,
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
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if num_new_tokens == 0 && num_external_computed_tokens == 0 && num_new_computed_tokens == 0
        {
            return Err(PyValueError::new_err(
                "num_new_tokens must be greater than 0 when there are no computed tokens to adopt",
            ));
        }

        let mut core = slf.borrow_mut();

        let mut req_reader = PyRequestReader::new(request);
        let req = req_reader.read_alloc(
            core.coordinator.needs_prompt_metadata,
            core.coordinator.has_remove_skipped,
        )?;
        let request_id: &str = &req.request_id;
        let mut req_id_opt = core.coordinator.req_ids.get(request_id);

        let num_local_computed_tokens = req.num_computed_tokens + num_new_computed_tokens;
        let unclamped_total = num_local_computed_tokens + num_external_computed_tokens;
        let clamped_total = unclamped_total.min(core.max_model_len);
        let num_tokens_main_model = clamped_total + num_new_tokens;
        let num_tokens = (num_tokens_main_model + num_lookahead_tokens).min(core.max_model_len);

        let prefill_end = if core.coordinator.has_mamba_prefix_cached
            && (full_sequence_must_fit || num_tokens_main_model > unclamped_total + 1)
        {
            let req_num_tokens = req_reader.num_tokens()?;
            req.num_prompt_tokens.unwrap_or(0).max(req_num_tokens.saturating_sub(1))
        } else {
            0
        };

        let resolved_computed = new_computed_blocks.map(ComputedBlocks::resolve);
        let explicit_computed = resolved_computed.as_ref().map(ResolvedComputed::as_groups);

        let mut full_shortfall: isize = 0;
        if full_sequence_must_fit {
            let full_num_tokens = req_reader.num_tokens()?.min(core.max_model_len);
            let full_required = core.coordinator.get_num_blocks_to_allocate(&CoordAllocCheck {
                req_id: req_id_opt,
                num_tokens: full_num_tokens,
                num_tokens_main_model: full_num_tokens,
                num_encoder_tokens,
                total_computed_tokens: clamped_total,
                num_local_computed_tokens,
                computed_groups: explicit_computed.unwrap_or(&core.coordinator.empty_groups),
                prefill_end,
                num_prompt_tokens: req.num_prompt_tokens,
                apply_admission_cap: true,
            })?;
            full_shortfall = (full_required + watermark_blocks) as isize
                - core.coordinator.pool.num_free_blocks() as isize;
            if full_shortfall > 0 && core.reclaim_callback.is_none() {
                return Ok(py.None());
            }
        }

        let processed_computed_tokens = if core.coordinator.has_remove_skipped {
            let processed = clamped_total.saturating_sub(req.num_in_flight_tokens);
            if let Some(req_id) = req_id_opt {
                core.coordinator.remove_skipped_blocks_by_id(
                    req_id,
                    processed,
                    req.num_prompt_tokens,
                )?;
            }
            processed
        } else {
            0
        };

        let needed = core.coordinator.get_num_blocks_to_allocate(&CoordAllocCheck {
            req_id: req_id_opt,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            total_computed_tokens: unclamped_total,
            num_local_computed_tokens,
            computed_groups: explicit_computed.unwrap_or(&core.coordinator.empty_groups),
            prefill_end,
            num_prompt_tokens: req.num_prompt_tokens,
            apply_admission_cap: false,
        })?;
        let available = core.coordinator.pool.num_free_blocks() as isize - reserved_blocks as isize;
        let deficit = ((needed + watermark_blocks) as isize - available).max(full_shortfall);
        if deficit > 0 {
            let any_computed =
                explicit_computed.is_some_and(|groups| groups.iter().any(|g| !g.is_empty()));
            let Some(cb) = (!any_computed)
                .then(|| core.reclaim_callback.as_ref().map(|c| c.clone_ref(py)))
                .flatten()
            else {
                return Ok(py.None());
            };
            let avail_after_watermark = available - watermark_blocks as isize;
            // Release the mutable borrow before invoking Python so the reclaim
            // callback can safely re-enter KVCacheManagerCore (e.g. free / evict).
            drop(core);
            let reclaimed =
                cb.bind(py).call1((request_id, deficit, avail_after_watermark))?.is_truthy()?;
            if !reclaimed {
                return Ok(py.None());
            }
            core = slf.borrow_mut();
            req_id_opt = core.coordinator.req_ids.get(request_id);
        }

        let KVCacheManagerCore {
            coordinator,
            outputs,
            ..
        } = &mut *core;

        if explicit_computed.is_some() || num_external_computed_tokens > 0 {
            let skip_zeroing = skip_zeroing_group_ids.as_deref().unwrap_or(&[]);
            req_id_opt = Some(coordinator.allocate_new_computed_blocks(
                outputs,
                req_id_opt,
                request_id,
                explicit_computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
                num_tokens_main_model,
                skip_zeroing,
            )?);
        }

        let (req_id, new_groups) = coordinator.allocate_new_blocks(
            outputs,
            req_id_opt,
            request_id,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
        )?;

        if delay_cache_blocks {
            return core.wrap_alloc_result(py, new_groups);
        }

        if coordinator.has_mamba_prefix_cached && num_tokens_main_model > unclamped_total + 1 {
            let py_hashes = if coordinator.config.enable_caching {
                Some(req_reader.block_hashes()?)
            } else {
                None
            };
            coordinator.prepare_prefill_checkpoints(
                outputs,
                req_id,
                request_id,
                py_hashes.as_ref().map(|h| h as &dyn BlockHashSource),
                unclamped_total,
                num_tokens_main_model,
                prefill_end,
                req.num_prompt_tokens,
            )?;
        }

        if coordinator.config.enable_caching
            && coordinator.needs_caching(
                req_id,
                num_tokens_main_model,
                processed_computed_tokens,
                req.num_prompt_tokens,
            )
            && let Some(cache_req) = req_reader.read_cache(
                num_tokens_main_model,
                coordinator.has_mamba_prefix_cached
                    || coordinator.config.retention_interval.is_some(),
            )?
        {
            coordinator.cache_blocks_by_id(
                outputs,
                req_id,
                request_id,
                &cache_req.block_hashes,
                cache_req.num_tokens_to_cache,
                req.num_prompt_tokens,
                cache_req.shared_prefix_boundary,
                req.num_computed_tokens,
            )?;
        }
        core.wrap_alloc_result(py, new_groups)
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
    ) -> PyResult<()> {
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
    ) -> PyResult<()> {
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
    ) -> PyResult<()> {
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
    ) -> PyResult<Vec<u32>> {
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

    #[pyo3(signature = (block_ids, evict_first=false))]
    fn free_block_ids(&mut self, block_ids: Vec<u32>, evict_first: bool) -> PyResult<()> {
        Ok(self.coordinator.pool.release_with_policy(block_ids.into_iter(), evict_first)?)
    }

    fn touch_block_ids(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        Ok(self.coordinator.pool.touch(&block_ids)?)
    }

    fn unpin_block_ids(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        Ok(self.coordinator.pool.unpin(&block_ids)?)
    }

    fn deprioritize_block_ids(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        Ok(self.coordinator.pool.deprioritize(&block_ids)?)
    }

    fn get_cached_block(&self, block_hash: &[u8], group_ids: Vec<usize>) -> Option<Vec<u32>> {
        group_ids
            .into_iter()
            .map(|gid| self.coordinator.pool.find_cached(block_hash, gid))
            .collect()
    }

    fn num_uncached_free_blocks(&self, limit: usize) -> usize {
        self.coordinator.pool.num_uncached_free_blocks(limit)
    }

    fn export_request_blocks<'py>(
        &self,
        py: Python<'py>,
        request_id: &str,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
        let Some(slices) = self.coordinator.request_block_slices(request_id) else {
            return Ok((
                PyBytes::new(py, &[]),
                vec![0; self.coordinator.managers.len()],
            ));
        };
        pack_slices_to_pybytes(py, &slices)
    }

    fn filter_unhashed_packed(
        &self,
        raw: &[u8],
        lens: Vec<usize>,
        include_nulls: bool,
    ) -> PyResult<Vec<Vec<u32>>> {
        let total_elems: usize = lens.iter().sum();
        if total_elems.checked_mul(4) != Some(raw.len()) {
            return Err(PyValueError::new_err("packed block buffer size mismatch"));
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

    fn count_hashed_packed(&self, raw: &[u8], lens: Vec<usize>) -> PyResult<Vec<usize>> {
        let total_elems: usize = lens.iter().sum();
        if total_elems.checked_mul(4) != Some(raw.len()) {
            return Err(PyValueError::new_err("packed block buffer size mismatch"));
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
                    tbl.blocks.as_slice()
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

    fn get_group_block_ids(&self, request_id: &str, group_id: usize) -> Option<Vec<u32>> {
        self.coordinator.get_group_block_ids(request_id, group_id)
    }

    fn has_request(&self, request_id: &str) -> bool {
        self.coordinator.req_ids.contains(request_id)
    }

    fn num_requests(&self) -> usize {
        self.coordinator.req_ids.len()
    }

    fn get_num_cached_blocks(&self, request_id: &str, group_id: usize) -> Option<usize> {
        self.coordinator.get_num_cached_blocks(request_id, group_id)
    }

    fn num_cached_entries(&self, group_id: usize) -> usize {
        self.coordinator.num_cached_entries(group_id)
    }

    fn allocate_raw_blocks(&mut self, count: usize) -> PyResult<Vec<u32>> {
        if count > self.coordinator.pool.num_free_blocks() {
            return Err(PyValueError::new_err(format!(
                "Cannot get {count} free blocks from the pool"
            )));
        }
        Ok(self.coordinator.pool.allocate_n(count)?)
    }

    fn add_pending_cow_copy(&mut self, src_block_id: u32, dst_block_id: u32) {
        self.outputs.pending_cow_copies.push((src_block_id, dst_block_id));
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
    ))]
    #[allow(clippy::too_many_arguments)]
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
    ) -> PyResult<usize> {
        let resolved = computed_blocks.map(ComputedBlocks::resolve);
        let computed_groups = resolved.as_ref().map_or(
            self.coordinator.empty_groups.as_slice(),
            ResolvedComputed::as_groups,
        );
        Ok(
            self.coordinator.get_num_blocks_to_allocate(&CoordAllocCheck {
                req_id: self.coordinator.req_ids.get(request_id),
                num_tokens,
                num_tokens_main_model,
                num_encoder_tokens,
                total_computed_tokens,
                num_local_computed_tokens,
                computed_groups,
                prefill_end,
                num_prompt_tokens,
                apply_admission_cap,
            })?,
        )
    }

    fn estimate_cached_tokens(&self, request_id: &str) -> usize {
        self.coordinator.estimate_cached_tokens(request_id)
    }

    fn evict_blocks(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        Ok(self.coordinator.pool.evict(block_ids)?)
    }

    fn reset_prefix_cache(&mut self) -> bool {
        self.coordinator.reset_prefix_cache()
    }

    fn new_step_starts(&mut self) -> PyResult<()> {
        Ok(self.coordinator.new_step_starts()?)
    }

    fn take_new_block_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.outputs.new_attention_block_ids)
    }

    fn take_pending_cow_copies(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.outputs.pending_cow_copies)
    }

    fn take_pending_prefill_checkpoints(&mut self) -> Vec<PendingCheckpointGroup> {
        self.coordinator.take_pending_prefill_checkpoints()
    }

    fn take_pending_boundary_state_offloads(&mut self) -> Vec<(String, usize, u32, usize)> {
        std::mem::take(&mut self.outputs.pending_boundary_state_offloads)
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

    fn take_triggered_reuse_ids(&mut self) -> Vec<u32> {
        self.coordinator.pool.take_triggered_reuse_ids()
    }

    fn record_blocks_for_zeroing(&mut self, request_id: &str, start_token: usize) -> PyResult<()> {
        Ok(self.coordinator.record_blocks_for_zeroing(
            &mut self.outputs,
            request_id,
            start_token,
        )?)
    }

    #[getter]
    fn full_attention_group_id(&self) -> Option<usize> {
        self.coordinator.full_attention_group_id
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
