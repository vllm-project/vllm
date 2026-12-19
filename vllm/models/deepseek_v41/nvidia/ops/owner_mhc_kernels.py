# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from b12x.norm.mhc import _kernels as _base


class GeneralOwnerMappedMHCPostPrePrefillGramKernel:
    """Full-hidden post + compact Gram kernel for tensor-core prefill paths."""

    num_threads = _base._PREFILL_GRAM_THREADS
    gram_pairs = _base._GRAM_PAIRS

    def __init__(
        self,
        *,
        hidden_size: int = _base._HIDDEN,
        split_k: int | None = None,
        owner_parts: int = 1,
        owner_piece: int = 0,
        owner_rows: int = 2048,
    ):
        if (
            type(owner_parts) is not int
            or owner_parts not in (1, 2, 4, 8)
            or type(owner_piece) is not int
            or (not 0 <= owner_piece < owner_parts)
        ):
            raise ValueError("Invalid owner partition")
        if hidden_size != 5120:
            raise ValueError("Owner mapping validated only for hidden5120")
        if type(owner_rows) is not int or owner_rows <= 0 or owner_rows % owner_parts:
            raise ValueError("Invalid owner row capacity")
        self.owner_rows = owner_rows
        self.owner_parts = owner_parts
        self.owner_piece = owner_piece
        self.owner_piece_rows = owner_rows // owner_parts
        self.hidden_size = int(hidden_size)
        self.split_k = (
            _base._split_k_for_hidden(self.hidden_size)
            if split_k is None
            else int(split_k)
        )
        _base._validate_split_k(self.hidden_size, self.split_k)
        if self.hidden_size % self.num_threads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} "
                f"must be divisible by prefill threads={self.num_threads}"
            )
        self.hidden_pair_iters = (
            self.hidden_size // 2 + self.num_threads - 1
        ) // self.num_threads

    @_base.cute.jit
    def __call__(
        self,
        x: _base.cute.Tensor,
        residual: _base.cute.Tensor,
        prev_post: _base.cute.Tensor,
        prev_comb: _base.cute.Tensor,
        partials: _base.cute.Tensor,
        out: _base.cute.Tensor,
        num_tokens: _base.Int32,
        stream: _base.cuda.CUstream,
    ):
        if _base.const_expr(x.element_type != _base.cutlass.BFloat16):
            raise TypeError("x must be BFloat16")
        if _base.const_expr(residual.element_type != _base.cutlass.BFloat16):
            raise TypeError("residual must be BFloat16")
        if _base.const_expr(prev_post.element_type != _base.cutlass.Float32):
            raise TypeError("prev_post must be Float32")
        if _base.const_expr(prev_comb.element_type != _base.cutlass.Float32):
            raise TypeError("prev_comb must be Float32")
        if _base.const_expr(partials.element_type != _base.cutlass.Float32):
            raise TypeError("partials must be Float32")
        if _base.const_expr(out.element_type != _base.cutlass.BFloat16):
            raise TypeError("out must be BFloat16")
        self.kernel(x, residual, prev_post, prev_comb, partials, out).launch(
            grid=(num_tokens, 1, 1), block=[self.num_threads, 1, 1], stream=stream
        )

    @_base.cute.kernel
    def kernel(
        self,
        x: _base.cute.Tensor,
        residual: _base.cute.Tensor,
        prev_post: _base.cute.Tensor,
        prev_comb: _base.cute.Tensor,
        partials: _base.cute.Tensor,
        out: _base.cute.Tensor,
    ):
        token, _, _ = _base.cute.arch.block_idx()
        logical_token = _base.Int64(token)
        token = (
            token // _base.Int32(self.owner_piece_rows) * _base.Int32(self.owner_rows)
            + token % _base.Int32(self.owner_piece_rows)
            + _base.Int32(self.owner_piece * self.owner_piece_rows)
        )
        tidx = _base.Int32(_base.cute.arch.thread_idx()[0])
        lane = tidx % _base.Int32(32)
        warp = tidx // _base.Int32(32)
        nwarps = self.num_threads // 32
        smem = _base.cutlass_utils.SmemAllocator()
        storage = smem.allocate(_base._post_pre_prefill_gram_storage_cls())
        gram_sums = storage.gram_sums.get_tensor(
            _base.cute.make_layout((_base._GRAM_PAIRS, nwarps), stride=(nwarps, 1))
        )
        post_coeff = storage.post_coeff.get_tensor(
            _base.cute.make_layout((_base._MHC_MULT,), stride=(1,))
        )
        comb_coeff = storage.comb_coeff.get_tensor(
            _base.cute.make_layout(
                (_base._MHC_MULT, _base._MHC_MULT), stride=(_base._MHC_MULT, 1)
            )
        )
        if tidx < _base.Int32(_base._MHC_MULT):
            post_coeff[tidx] = prev_post[token, tidx]
        if tidx < _base.Int32(_base._MHC_MULT * _base._MHC_MULT):
            source = tidx // _base.Int32(_base._MHC_MULT)
            target = tidx - source * _base.Int32(_base._MHC_MULT)
            comb_coeff[source, target] = prev_comb[token, source, target]
        _base.cute.arch.sync_threads()
        gvals = _base.cute.make_rmem_tensor(
            _base.cute.make_layout((_base._GRAM_PAIRS,), stride=(1,)), _base.Float32
        )
        for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
            gvals[gp] = _base.Float32(0.0)
        token = _base.Int64(token)
        out_u32 = _base.cute.recast_tensor(out, _base.Uint32)
        for hidden_pair_iter in _base.cutlass.range_constexpr(self.hidden_pair_iters):
            h = _base.Int32(
                2 * hidden_pair_iter * self.num_threads
            ) + tidx * _base.Int32(2)
            if h < _base.Int32(self.hidden_size):
                x_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        x,
                        _base.Int64(logical_token) * _base.Int64(self.hidden_size) + h,
                    )
                )
                residual_in0_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual,
                        _base.Int64(token)
                        * _base.Int64(_base._MHC_MULT * self.hidden_size)
                        + h,
                    )
                )
                residual_in1_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual,
                        _base.Int64(token)
                        * _base.Int64(_base._MHC_MULT * self.hidden_size)
                        + _base.Int32(self.hidden_size)
                        + h,
                    )
                )
                residual_in2_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual,
                        _base.Int64(token)
                        * _base.Int64(_base._MHC_MULT * self.hidden_size)
                        + _base.Int32(2 * self.hidden_size)
                        + h,
                    )
                )
                residual_in3_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual,
                        _base.Int64(token)
                        * _base.Int64(_base._MHC_MULT * self.hidden_size)
                        + _base.Int32(3 * self.hidden_size)
                        + h,
                    )
                )
                x0, x1 = _base.bfloat2_to_float2_scaled(x_pair, _base.Float32(1.0))
                residual_in00, residual_in01 = _base.bfloat2_to_float2_scaled(
                    residual_in0_pair, _base.Float32(1.0)
                )
                residual_in10, residual_in11 = _base.bfloat2_to_float2_scaled(
                    residual_in1_pair, _base.Float32(1.0)
                )
                residual_in20, residual_in21 = _base.bfloat2_to_float2_scaled(
                    residual_in2_pair, _base.Float32(1.0)
                )
                residual_in30, residual_in31 = _base.bfloat2_to_float2_scaled(
                    residual_in3_pair, _base.Float32(1.0)
                )
                o_values = _base.cute.make_rmem_tensor(
                    _base.cute.make_layout((_base._MHC_MULT, 2), stride=(2, 1)),
                    _base.Float32,
                )
                for pair_lane in _base.cutlass.range_constexpr(2):
                    xh = x0
                    residual_in0 = residual_in00
                    residual_in1 = residual_in10
                    residual_in2 = residual_in20
                    residual_in3 = residual_in30
                    if _base.const_expr(pair_lane == 1):
                        xh = x1
                        residual_in0 = residual_in01
                        residual_in1 = residual_in11
                        residual_in2 = residual_in21
                        residual_in3 = residual_in31
                    o_values[0, pair_lane] = (
                        _base.Float32(post_coeff[0]) * xh
                        + _base.Float32(comb_coeff[0, 0]) * residual_in0
                        + _base.Float32(comb_coeff[1, 0]) * residual_in1
                        + _base.Float32(comb_coeff[2, 0]) * residual_in2
                        + _base.Float32(comb_coeff[3, 0]) * residual_in3
                    )
                    o_values[1, pair_lane] = (
                        _base.Float32(post_coeff[1]) * xh
                        + _base.Float32(comb_coeff[0, 1]) * residual_in0
                        + _base.Float32(comb_coeff[1, 1]) * residual_in1
                        + _base.Float32(comb_coeff[2, 1]) * residual_in2
                        + _base.Float32(comb_coeff[3, 1]) * residual_in3
                    )
                    o_values[2, pair_lane] = (
                        _base.Float32(post_coeff[2]) * xh
                        + _base.Float32(comb_coeff[0, 2]) * residual_in0
                        + _base.Float32(comb_coeff[1, 2]) * residual_in1
                        + _base.Float32(comb_coeff[2, 2]) * residual_in2
                        + _base.Float32(comb_coeff[3, 2]) * residual_in3
                    )
                    o_values[3, pair_lane] = (
                        _base.Float32(post_coeff[3]) * xh
                        + _base.Float32(comb_coeff[0, 3]) * residual_in0
                        + _base.Float32(comb_coeff[1, 3]) * residual_in1
                        + _base.Float32(comb_coeff[2, 3]) * residual_in2
                        + _base.Float32(comb_coeff[3, 3]) * residual_in3
                    )
                o0_pair = _base.pack_f32x2_to_bfloat2(o_values[0, 0], o_values[0, 1])
                o1_pair = _base.pack_f32x2_to_bfloat2(o_values[1, 0], o_values[1, 1])
                o2_pair = _base.pack_f32x2_to_bfloat2(o_values[2, 0], o_values[2, 1])
                o3_pair = _base.pack_f32x2_to_bfloat2(o_values[3, 0], o_values[3, 1])
                out_h = h // _base.Int32(2)
                out_u32[token, _base.Int32(0), out_h] = o0_pair
                out_u32[token, _base.Int32(1), out_h] = o1_pair
                out_u32[token, _base.Int32(2), out_h] = o2_pair
                out_u32[token, _base.Int32(3), out_h] = o3_pair
                r00, r01 = _base.bfloat2_to_float2_scaled(o0_pair, _base.Float32(1.0))
                r10, r11 = _base.bfloat2_to_float2_scaled(o1_pair, _base.Float32(1.0))
                r20, r21 = _base.bfloat2_to_float2_scaled(o2_pair, _base.Float32(1.0))
                r30, r31 = _base.bfloat2_to_float2_scaled(o3_pair, _base.Float32(1.0))
                gvals[0] += r00 * r00
                gvals[1] += r10 * r10
                gvals[2] += r20 * r20
                gvals[3] += r30 * r30
                gvals[4] += r00 * r10
                gvals[5] += r00 * r20
                gvals[6] += r00 * r30
                gvals[7] += r10 * r20
                gvals[8] += r10 * r30
                gvals[9] += r20 * r30
                gvals[0] += r01 * r01
                gvals[1] += r11 * r11
                gvals[2] += r21 * r21
                gvals[3] += r31 * r31
                gvals[4] += r01 * r11
                gvals[5] += r01 * r21
                gvals[6] += r01 * r31
                gvals[7] += r11 * r21
                gvals[8] += r11 * r31
                gvals[9] += r21 * r31
        for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
            gvals[gp] = _base._warp_allreduce_sum(gvals[gp])
        if lane == _base.Int32(0):
            for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                gram_sums[gp, warp] = gvals[gp]
        _base.cute.arch.sync_threads()
        if tidx == _base.Int32(0):
            total_sq = _base.Float32(0.0)
            for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                gtotal = _base.Float32(0.0)
                src = _base.Int32(0)
                while src < _base.Int32(nwarps):
                    gtotal += _base.Float32(gram_sums[gp, src])
                    src += _base.Int32(1)
                partials[logical_token, _base.Int32(1), gp] = gtotal
                if gp < 4:
                    total_sq += gtotal
            partials[logical_token, _base.Int32(0), _base.Int32(0)] = total_sq
        if _base.const_expr(_base._MHC_PDL):
            _base.cute.arch.sync_threads()
            _base.cute.arch.griddepcontrol_launch_dependents()


class GeneralOwnerMappedMHCPrefillTf32ProjectTmaKernel:
    """TMA-fed TF32 tensor-core projection for compact mHC prefill partials."""

    num_threads = _base._PREFILL_TF32_TMA_THREADS
    num_m_warps = _base._PREFILL_TF32_TMA_M_WARPS
    num_n_warps = _base._PREFILL_TF32_TMA_N_WARPS
    num_compute_warps = _base._PREFILL_TF32_TMA_COMPUTE_WARPS
    producer_warp = _base._PREFILL_TF32_TMA_COMPUTE_WARPS
    tile_m = _base._PREFILL_TF32_TMA_TILE_M
    tile_n = _base._PREFILL_TF32_TMA_TILE_N
    tile_k = _base._PREFILL_TF32_TMA_TILE_K
    num_stages = _base._PREFILL_TF32_TMA_STAGES
    buffer_align_bytes = 1024

    def __init__(
        self,
        *,
        hidden_size: int = _base._HIDDEN,
        split_k: int | None = None,
        tile_m: int | None = None,
        tile_n: int | None = None,
        tile_k: int | None = None,
        num_stages: int | None = None,
        num_m_warps: int | None = None,
        num_n_warps: int | None = None,
        k_splits: int | None = None,
        chunk_geometry: bool = False,
        long_geometry: bool = False,
        split_fp32_fn: bool = False,
        owner_parts: int = 1,
        owner_piece: int = 0,
        owner_rows: int = 2048,
    ):
        if (
            type(owner_parts) is not int
            or owner_parts not in (1, 2, 4, 8)
            or type(owner_piece) is not int
            or (not 0 <= owner_piece < owner_parts)
        ):
            raise ValueError("Invalid owner partition")
        if hidden_size != 5120:
            raise ValueError("Owner mapping validated only for hidden5120")
        if type(owner_rows) is not int or owner_rows <= 0 or owner_rows % owner_parts:
            raise ValueError("Invalid owner row capacity")
        self.owner_rows = owner_rows
        self.owner_parts = owner_parts
        self.owner_piece = owner_piece
        self.owner_piece_rows = owner_rows // owner_parts
        self.hidden_size = int(hidden_size)
        self.split_fp32_fn = bool(split_fp32_fn)
        use_4096_chunk_geometry = chunk_geometry and self.hidden_size == _base._HIDDEN
        use_4096_long_geometry = long_geometry and self.hidden_size == _base._HIDDEN
        explicit_geometry = (
            tile_m,
            tile_n,
            tile_k,
            num_stages,
            num_m_warps,
            num_n_warps,
            k_splits,
        )
        if any(value is not None for value in explicit_geometry):
            if not all(value is not None for value in explicit_geometry):
                raise ValueError("explicit TF32 projection geometry must be complete")
            assert tile_m is not None
            assert tile_n is not None
            assert tile_k is not None
            assert num_stages is not None
            assert num_m_warps is not None
            assert num_n_warps is not None
            assert k_splits is not None
            self.tile_m = int(tile_m)
            self.tile_n = int(tile_n)
            self.tile_k = int(tile_k)
            self.num_stages = int(num_stages)
            self.num_m_warps = int(num_m_warps)
            self.num_n_warps = int(num_n_warps)
            self.k_splits = int(k_splits)
        elif use_4096_long_geometry:
            self.num_m_warps = _base._PREFILL_TF32_TMA_LONG_4096_M_WARPS
            self.num_n_warps = _base._PREFILL_TF32_TMA_LONG_4096_N_WARPS
            self.tile_m = _base._PREFILL_TF32_TMA_LONG_4096_TILE_M
            self.tile_n = _base._PREFILL_TF32_TMA_LONG_4096_TILE_N
            self.tile_k = _base._PREFILL_TF32_TMA_LONG_4096_TILE_K
            self.num_stages = _base._PREFILL_TF32_TMA_LONG_4096_STAGES
            self.k_splits = _base._PREFILL_TF32_TMA_LONG_4096_K_SPLITS
        elif use_4096_chunk_geometry:
            self.num_m_warps = _base._PREFILL_TF32_TMA_CHUNK_4096_M_WARPS
            self.num_n_warps = _base._PREFILL_TF32_TMA_CHUNK_4096_N_WARPS
            self.tile_m = _base._PREFILL_TF32_TMA_CHUNK_4096_TILE_M
            self.tile_n = _base._PREFILL_TF32_TMA_CHUNK_4096_TILE_N
            self.tile_k = _base._PREFILL_TF32_TMA_CHUNK_4096_TILE_K
            self.num_stages = _base._PREFILL_TF32_TMA_CHUNK_4096_STAGES
            self.k_splits = _base._PREFILL_TF32_TMA_CHUNK_4096_K_SPLITS
        elif chunk_geometry:
            self.num_m_warps = _base._PREFILL_TF32_TMA_CHUNK_OTHER_M_WARPS
            self.num_n_warps = _base._PREFILL_TF32_TMA_CHUNK_OTHER_N_WARPS
            self.tile_m = _base._PREFILL_TF32_TMA_CHUNK_OTHER_TILE_M
            self.tile_n = _base._PREFILL_TF32_TMA_CHUNK_OTHER_TILE_N
            self.tile_k = _base._PREFILL_TF32_TMA_TILE_K
            self.num_stages = _base._PREFILL_TF32_TMA_STAGES
            self.k_splits = 1
        else:
            self.num_m_warps = _base._PREFILL_TF32_TMA_M_WARPS
            self.num_n_warps = _base._PREFILL_TF32_TMA_N_WARPS
            self.tile_m = _base._PREFILL_TF32_TMA_TILE_M
            self.tile_n = _base._PREFILL_TF32_TMA_TILE_N
            self.tile_k = _base._PREFILL_TF32_TMA_TILE_K
            self.num_stages = _base._PREFILL_TF32_TMA_STAGES
            self.k_splits = 1
        self.num_compute_warps = self.num_m_warps * self.num_n_warps
        self.producer_warp = self.num_compute_warps
        self.num_threads = (self.num_compute_warps + 1) * 32
        self.total_k = _base._MHC_MULT * self.hidden_size
        self.split_k = (
            _base._split_k_for_hidden(self.hidden_size)
            if split_k is None
            else int(split_k)
        )
        _base._validate_split_k(self.hidden_size, self.split_k)
        if self.total_k % self.tile_k != 0:
            raise ValueError(
                f"total_k={self.total_k} "
                f"must be divisible by TF32 TMA tile_k={self.tile_k}"
            )
        if self.tile_k % 8 != 0:
            raise ValueError(f"TF32 TMA tile_k={self.tile_k} must be divisible by 8")
        if self.tile_k < 32:
            raise ValueError(
                "TF32 TMA projection requires at least 32 FP32 weights per row"
            )
        if self.tile_n <= 0 or self.tile_n % 8 != 0:
            raise ValueError(
                f"TF32 TMA tile_n={self.tile_n} "
                f"must be a positive multiple of 8 for m16n8k8 warp MMA"
            )
        if self.num_n_warps <= 0 or self.tile_n // 8 % self.num_n_warps != 0:
            raise ValueError(
                f"TF32 TMA N warps={self.num_n_warps} "
                f"must divide tile_n/8={self.tile_n // 8}"
            )
        m_per_mma_group = self.num_m_warps * 16
        if self.tile_m != m_per_mma_group:
            raise ValueError(
                f"TF32 TMA tile_m={self.tile_m} "
                f"must equal num_compute_warps*16={m_per_mma_group}"
            )
        self.k_tiles = self.total_k // self.tile_k
        if self.k_splits <= 0 or self.k_tiles % self.k_splits != 0:
            raise ValueError(
                f"TF32 TMA k_splits={self.k_splits} "
                f"must be positive and divide k_tiles={self.k_tiles}"
            )
        if self.k_splits >= self.split_k:
            raise ValueError(
                f"TF32 TMA k_splits={self.k_splits} "
                f"must be less than partials split_k={self.split_k}"
            )
        self.k_tiles_per_split = self.k_tiles // self.k_splits
        self.n_tiles = (_base._MIXES + self.tile_n - 1) // self.tile_n
        self.n_mma_tiles = self.tile_n // 8
        self.n_mma_tiles_per_warp = self.n_mma_tiles // self.num_n_warps
        if self.owner_piece_rows % self.tile_m:
            raise ValueError("Owner region must align with original TMA M tile")

    def _get_smem_layouts(
        self,
    ) -> tuple[_base.cute.ComposedLayout, _base.cute.ComposedLayout]:
        a_layout_atom = _base.warpgroup.make_smem_layout_atom(
            _base.sm90_utils_basic.get_smem_layout_atom(
                _base.LayoutEnum.ROW_MAJOR, _base.cutlass.BFloat16, self.tile_k
            ),
            _base.cutlass.BFloat16,
        )
        b_layout_atom = _base.warpgroup.make_smem_layout_atom(
            _base.sm90_utils_basic.get_smem_layout_atom(
                _base.LayoutEnum.ROW_MAJOR, _base.cutlass.Float32, self.tile_k
            ),
            _base.cutlass.Float32,
        )
        sA_layout = _base.cute.tile_to_shape(
            a_layout_atom, (self.tile_m, self.tile_k, self.num_stages), order=(0, 1, 2)
        )
        sB_layout = _base.cute.tile_to_shape(
            b_layout_atom, (self.tile_n, self.tile_k, self.num_stages), order=(0, 1, 2)
        )
        return (sA_layout, sB_layout)

    def _get_shared_storage_cls(
        self, sA_layout: _base.cute.ComposedLayout, sB_layout: _base.cute.ComposedLayout
    ):

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "mbar_ptr": _base.cute.struct.MemRange[
                _base.cutlass.Int64, self.num_stages * 2
            ],
            "sA": _base.cute.struct.Align[
                _base.cute.struct.MemRange[
                    _base.cutlass.BFloat16, _base.cute.cosize(sA_layout)
                ],
                self.buffer_align_bytes,
            ],
            "sB": _base.cute.struct.Align[
                _base.cute.struct.MemRange[
                    _base.cutlass.Float32, _base.cute.cosize(sB_layout)
                ],
                self.buffer_align_bytes,
            ],
        }
        return _base.cute.struct(SharedStorage)

    @_base.cute.jit
    def __call__(
        self,
        out_flat: _base.cute.Tensor,
        fn: _base.cute.Tensor,
        partials: _base.cute.Tensor,
        num_tokens: _base.Int32,
        stream: _base.cuda.CUstream,
    ):
        if _base.const_expr(out_flat.element_type != _base.cutlass.BFloat16):
            raise TypeError("out_flat must be BFloat16")
        if _base.const_expr(fn.element_type != _base.cutlass.Float32):
            raise TypeError("fn must be Float32")
        if _base.const_expr(partials.element_type != _base.cutlass.Float32):
            raise TypeError("partials must be Float32")
        sA_layout, sB_layout = self._get_smem_layouts()
        SharedStorage = self._get_shared_storage_cls(sA_layout, sB_layout)
        sA_tma_layout = _base.cute.slice_(sA_layout, (None, None, 0))
        sB_tma_layout = _base.cute.slice_(sB_layout, (None, None, 0))
        out_tma = _base._assume_tma_source_aligned(out_flat)
        fn_tma = _base._assume_tma_source_aligned(fn)
        tma_atom_A, tma_tensor_A = _base.cpasync.make_tiled_tma_atom(
            _base.cpasync.CopyBulkTensorTileG2SOp(),
            out_tma,
            sA_tma_layout,
            (self.tile_m, self.tile_k),
            num_multicast=1,
        )
        tma_atom_B, tma_tensor_B = _base.cpasync.make_tiled_tma_atom(
            _base.cpasync.CopyBulkTensorTileG2SOp(),
            fn_tma,
            sB_tma_layout,
            (self.tile_n, self.tile_k),
            num_multicast=1,
        )
        grid_m = (num_tokens + _base.Int32(self.tile_m - 1)) // _base.Int32(self.tile_m)
        self.kernel(
            tma_tensor_A,
            tma_tensor_B,
            partials,
            tma_atom_A,
            tma_atom_B,
            sA_layout,
            sB_layout,
            SharedStorage,
            num_tokens,
        ).launch(
            grid=(grid_m, self.n_tiles, self.k_splits),
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=_base._MHC_PDL,
        )

    @_base.cute.kernel
    def kernel(
        self,
        out_flat: _base.cute.Tensor,
        fn: _base.cute.Tensor,
        partials: _base.cute.Tensor,
        tma_atom_A: _base.cute.CopyAtom,
        tma_atom_B: _base.cute.CopyAtom,
        sA_layout: _base.cute.ComposedLayout,
        sB_layout: _base.cute.ComposedLayout,
        SharedStorage: _base.cutlass.Constexpr,
        num_tokens: _base.Int32,
    ):
        tidx, _, _ = _base.cute.arch.thread_idx()
        m_tile, n_tile, k_split = _base.cute.arch.block_idx()
        source_m_tile = (
            m_tile
            // _base.Int32(self.owner_piece_rows // self.tile_m)
            * _base.Int32(self.owner_rows // self.tile_m)
            + m_tile % _base.Int32(self.owner_piece_rows // self.tile_m)
            + _base.Int32(self.owner_piece * (self.owner_piece_rows // self.tile_m))
        )
        warp_idx = _base.cute.arch.make_warp_uniform(_base.cute.arch.warp_idx())
        if _base.const_expr(_base._MHC_PDL):
            _base.cute.arch.griddepcontrol_wait()
        partial_row = k_split + _base.Int32(1)
        if k_split == _base.Int32(0):
            partial_row = _base.Int32(0)
        if tidx == 0:
            _base.cpasync.prefetch_descriptor(tma_atom_A)
            _base.cpasync.prefetch_descriptor(tma_atom_B)
        smem = _base.cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        tma_copy_bytes = (
            self.tile_m * self.tile_k * _base.cutlass.BFloat16.width // 8
            + self.tile_n * self.tile_k * _base.cutlass.Float32.width // 8
        )
        load_pipeline = _base.pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=_base.pipeline.CooperativeGroup(_base.pipeline.Agent.Thread),
            consumer_group=_base.pipeline.CooperativeGroup(
                _base.pipeline.Agent.Thread, self.num_compute_warps
            ),
            tx_count=tma_copy_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=_base.cute.make_layout((1, 1, 1, 1)),
        )
        gA = _base.cute.local_tile(out_flat, (self.tile_m, self.tile_k), (None, None))
        gB = _base.cute.local_tile(fn, (self.tile_n, self.tile_k), (None, None))
        cta_layout = _base.cute.make_layout(1)
        tAsA, tAgA = _base.cpasync.tma_partition(
            tma_atom_A,
            0,
            cta_layout,
            _base.cute.group_modes(sA, 0, 2),
            _base.cute.group_modes(gA, 0, 2),
        )
        tBsB, tBgB = _base.cpasync.tma_partition(
            tma_atom_B,
            0,
            cta_layout,
            _base.cute.group_modes(sB, 0, 2),
            _base.cute.group_modes(gB, 0, 2),
        )
        if warp_idx < _base.Int32(self.num_compute_warps):
            warp_m = warp_idx // _base.Int32(self.num_n_warps)
            warp_n = warp_idx % _base.Int32(self.num_n_warps)
            lane = tidx & _base.Int32(31)
            lane_group = lane >> _base.Int32(2)
            lane_in_group = lane & _base.Int32(3)
            lane_pair_base = lane_in_group * _base.Int32(2)
            warp_m_base = warp_m * _base.Int32(16)
            row0 = warp_m_base + lane_group
            row1 = row0 + _base.Int32(8)
            token0 = m_tile * _base.Int32(self.tile_m) + row0
            token1 = token0 + _base.Int32(8)
            acc = _base.cute.make_rmem_tensor(
                _base.cute.make_layout((self.n_mma_tiles_per_warp, 4), stride=(4, 1)),
                _base.Float32,
            )
            acc.fill(0.0)
            if _base.const_expr(self.split_fp32_fn):
                acc_low = _base.cute.make_rmem_tensor(
                    _base.cute.make_layout(
                        (self.n_mma_tiles_per_warp, 4), stride=(4, 1)
                    ),
                    _base.Float32,
                )
                acc_low.fill(0.0)
                acc_sum = _base.cute.make_rmem_tensor(
                    _base.cute.make_layout(
                        (self.n_mma_tiles_per_warp, 4), stride=(4, 1)
                    ),
                    _base.Float32,
                )
                acc_sum.fill(0.0)
            consumer_state = _base.pipeline.make_pipeline_state(
                _base.pipeline.PipelineUserType.Consumer, self.num_stages
            )
            for _k_tile in range(
                0,
                self.k_tiles_per_split,
                1,
                unroll=1,  # type: ignore[call-overload]
            ):
                load_pipeline.consumer_wait(consumer_state)
                for kk in _base.cutlass.range_constexpr(self.tile_k // 8):
                    k0 = _base.Int32(kk * 8)
                    a_k0 = k0 + lane_in_group
                    a_k1 = a_k0 + _base.Int32(4)
                    a0_f = _base.Float32(sA[row0, a_k0, consumer_state.index])
                    a1_f = _base.Float32(sA[row1, a_k0, consumer_state.index])
                    a2_f = _base.Float32(sA[row0, a_k1, consumer_state.index])
                    a3_f = _base.Float32(sA[row1, a_k1, consumer_state.index])
                    a0_tf32 = _base.f32_to_raw_bits(a0_f)
                    a1_tf32 = _base.f32_to_raw_bits(a1_f)
                    a2_tf32 = _base.f32_to_raw_bits(a2_f)
                    a3_tf32 = _base.f32_to_raw_bits(a3_f)
                    for warp_mma_n in _base.cutlass.range_constexpr(
                        self.n_mma_tiles_per_warp
                    ):
                        mma_n = _base.Int32(warp_mma_n * self.num_n_warps) + warp_n
                        b_mix_local = _base.Int32(mma_n * 8) + lane_group
                        b0_f = _base.Float32(
                            sB[b_mix_local, a_k0, consumer_state.index]
                        )
                        b1_f = _base.Float32(
                            sB[b_mix_local, a_k1, consumer_state.index]
                        )
                        b0_tf32 = _base.f32_to_raw_bits(b0_f)
                        b1_tf32 = _base.f32_to_raw_bits(b1_f)
                        if _base.const_expr(self.split_fp32_fn):
                            b0_tf32 = _base.f32_to_tf32_bits(b0_f)
                            b1_tf32 = _base.f32_to_tf32_bits(b1_f)
                            l0, l1, l2, l3 = _base.tf32_mma_m16n8k8_f32(
                                acc_low[warp_mma_n, 0],
                                acc_low[warp_mma_n, 1],
                                acc_low[warp_mma_n, 2],
                                acc_low[warp_mma_n, 3],
                                a0_tf32,
                                a1_tf32,
                                a2_tf32,
                                a3_tf32,
                                _base._tf32_residual_bits(b0_f, b0_tf32),
                                _base._tf32_residual_bits(b1_f, b1_tf32),
                            )
                            acc_low[warp_mma_n, 0] = l0
                            acc_low[warp_mma_n, 1] = l1
                            acc_low[warp_mma_n, 2] = l2
                            acc_low[warp_mma_n, 3] = l3
                        d0, d1, d2, d3 = _base.tf32_mma_m16n8k8_f32(
                            acc[warp_mma_n, 0],
                            acc[warp_mma_n, 1],
                            acc[warp_mma_n, 2],
                            acc[warp_mma_n, 3],
                            a0_tf32,
                            a1_tf32,
                            a2_tf32,
                            a3_tf32,
                            b0_tf32,
                            b1_tf32,
                        )
                        acc[warp_mma_n, 0] = d0
                        acc[warp_mma_n, 1] = d1
                        acc[warp_mma_n, 2] = d2
                        acc[warp_mma_n, 3] = d3
                        if _base.const_expr(self.split_fp32_fn and kk % 4 == 3):
                            for column in _base.cutlass.range_constexpr(4):
                                acc_sum[warp_mma_n, column] += (
                                    acc[warp_mma_n, column]
                                    + acc_low[warp_mma_n, column]
                                )
                                acc[warp_mma_n, column] = _base.Float32(0)
                                acc_low[warp_mma_n, column] = _base.Float32(0)
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()
            for warp_mma_n in _base.cutlass.range_constexpr(self.n_mma_tiles_per_warp):
                if _base.const_expr(self.split_fp32_fn):
                    for column in _base.cutlass.range_constexpr(4):
                        acc[warp_mma_n, column] = (
                            acc_sum[warp_mma_n, column]
                            + acc[warp_mma_n, column]
                            + acc_low[warp_mma_n, column]
                        )
                mma_n = _base.Int32(warp_mma_n * self.num_n_warps) + warp_n
                mix0 = (
                    n_tile * _base.Int32(self.tile_n)
                    + _base.Int32(mma_n * 8)
                    + lane_pair_base
                )
                mix1 = mix0 + _base.Int32(1)
                if token0 < num_tokens:
                    if mix0 < _base.Int32(_base._MIXES):
                        partials[token0, partial_row, mix0 + _base.Int32(1)] = acc[
                            warp_mma_n, 0
                        ]
                    if mix1 < _base.Int32(_base._MIXES):
                        partials[token0, partial_row, mix1 + _base.Int32(1)] = acc[
                            warp_mma_n, 1
                        ]
                if token1 < num_tokens:
                    if mix0 < _base.Int32(_base._MIXES):
                        partials[token1, partial_row, mix0 + _base.Int32(1)] = acc[
                            warp_mma_n, 2
                        ]
                    if mix1 < _base.Int32(_base._MIXES):
                        partials[token1, partial_row, mix1 + _base.Int32(1)] = acc[
                            warp_mma_n, 3
                        ]
        elif warp_idx == _base.Int32(self.producer_warp):
            producer_state = _base.pipeline.make_pipeline_state(
                _base.pipeline.PipelineUserType.Producer, self.num_stages
            )
            for _k_tile in range(
                0,
                self.k_tiles_per_split,
                1,
                unroll=1,  # type: ignore[call-overload]
            ):
                load_pipeline.producer_acquire(producer_state)
                k_tile = (
                    k_split * _base.Int32(self.k_tiles_per_split) + producer_state.count
                )
                _base.cute.copy(
                    tma_atom_A,
                    tAgA[None, source_m_tile, k_tile],
                    tAsA[None, producer_state.index],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                _base.cute.copy(
                    tma_atom_B,
                    tBgB[None, n_tile, k_tile],
                    tBsB[None, producer_state.index],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)
        if _base.const_expr(_base._MHC_PDL):
            _base.cute.arch.sync_threads()
            _base.cute.arch.griddepcontrol_launch_dependents()


class GeneralOwnerMappedMHCFinalizeGramKernel:
    """Multi-CTA fuse_norm finalize using the residual_out Gram matrix.

    The partial kernel (compute_gram=True) provides G[m,m'] in partials rows
    [32, 64), so sum_h y^2 = pre^T G pre is a scalar -- no per-h norm reduction.
    Each CTA owns one or more hidden tiles, redundantly reduces partials+Gram and
    runs the Sinkhorn (cheap), then writes its y tiles without cross-CTA sync.
    Compact prefill partials use one CTA per token because prefill has enough
    token parallelism and this avoids repeating the scalar finalize per tile.
    """

    num_threads = _base._GRAM_BLOCK_H
    block_h = _base._GRAM_BLOCK_H
    hidden_size = _base._HIDDEN
    source_tiles = _base._SOURCE_TILES
    source_warps = (_base._SOURCE_TILES + 31) // 32
    total_k = _base._TOTAL_K
    split_k = _base._SPLIT_K
    mixes = _base._MIXES
    partials = _base._PARTIALS
    gram_row0 = _base._GRAM_ROW0
    gram_pairs = _base._GRAM_PAIRS

    def __init__(
        self,
        *,
        hidden_size: int = _base._HIDDEN,
        split_k: int | None = None,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_eps: float,
        fuse_norm: bool = True,
        compact_partials: bool = False,
        compact_projection_splits: int = 1,
        single_cta: bool = False,
        single_cta_threads: int = _base._PREFILL_FINALIZE_THREADS,
        single_cta_groups: int = 1,
        active_source_splits: int = 0,
        lagged_mix: bool = False,
        lagged_prepared: bool = False,
        owner_parts: int = 1,
        owner_piece: int = 0,
        owner_rows: int = 2048,
    ):
        if (
            type(owner_parts) is not int
            or owner_parts not in (1, 2, 4, 8)
            or type(owner_piece) is not int
            or (not 0 <= owner_piece < owner_parts)
        ):
            raise ValueError("Invalid owner partition")
        if hidden_size != 5120:
            raise ValueError("Owner mapping validated only for hidden5120")
        if type(owner_rows) is not int or owner_rows <= 0 or owner_rows % owner_parts:
            raise ValueError("Invalid owner row capacity")
        self.owner_rows = owner_rows
        self.owner_parts = owner_parts
        self.owner_piece = owner_piece
        self.owner_piece_rows = owner_rows // owner_parts
        self.lagged_prepared = bool(lagged_prepared)
        if self.lagged_prepared and (
            not lagged_mix
            or compact_partials
            or single_cta
            or (
                active_source_splits
                not in (0, _base._source_tiles_for_hidden(hidden_size))
            )
        ):
            raise ValueError(
                "prepared lagged finalize requires standard full-source partials"
            )
        self.hidden_size = int(hidden_size)
        self.single_cta = bool(single_cta)
        self.single_cta_threads = int(single_cta_threads)
        self.single_cta_groups = int(single_cta_groups)
        if self.single_cta_groups <= 0:
            raise ValueError("single_cta_groups must be positive")
        if not self.single_cta and self.single_cta_groups != 1:
            raise ValueError("single_cta_groups requires single_cta=True")
        self.num_threads = (
            _base._GRAM_BLOCK_H
            if self.lagged_prepared
            else _base._PREFILL_FINALIZE_THREADS
            if lagged_mix
            else self.single_cta_threads
            if self.single_cta
            else _base._PREFILL_FINALIZE_THREADS
            if compact_partials
            else _base._GRAM_BLOCK_H
        )
        self.block_h = self.num_threads
        if self.hidden_size % self.block_h != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} "
                f"must be divisible by finalize block_h={self.block_h}"
            )
        if (
            self.single_cta
            and self.hidden_size % (2 * self.num_threads * self.single_cta_groups) != 0
        ):
            raise ValueError(
                f"hidden_size={self.hidden_size} "
                "must be divisible by the vectorized single-CTA group size"
            )
        self.source_tiles = _base._source_tiles_for_hidden(self.hidden_size)
        self.hidden_tiles = self.hidden_size // self.block_h
        if self.hidden_tiles % self.single_cta_groups != 0:
            raise ValueError(
                f"hidden tiles={self.hidden_tiles} "
                f"must be divisible by single_cta_groups={self.single_cta_groups}"
            )
        self.active_source_splits = int(active_source_splits)
        if self.active_source_splits == 0:
            self.active_source_splits = self.source_tiles
        if (
            self.active_source_splits <= 0
            or self.active_source_splits > self.source_tiles
        ):
            raise ValueError(
                f"active_source_splits "
                f"must be in [1, {self.source_tiles}], got {self.active_source_splits}"
            )
        self.source_warps = (self.active_source_splits + 31) // 32
        self.total_k = _base._MHC_MULT * self.hidden_size
        self.split_k = (
            _base._split_k_for_hidden(self.hidden_size)
            if split_k is None
            else int(split_k)
        )
        _base._validate_split_k(self.hidden_size, self.split_k)
        self.gram_row0 = self.source_tiles
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.norm_eps = float(norm_eps)
        self.lagged_mix = bool(lagged_mix)
        self.lagged_norm = bool(fuse_norm) and self.lagged_mix
        self.fuse_norm = bool(fuse_norm) and (not self.lagged_mix)
        self.compact_partials = bool(compact_partials)
        self.compact_projection_splits = int(compact_projection_splits)
        if self.compact_projection_splits <= 0:
            raise ValueError("compact_projection_splits must be positive")
        if not self.compact_partials and self.compact_projection_splits != 1:
            raise ValueError("compact_projection_splits requires compact_partials=True")
        if self.compact_partials and self.active_source_splits != self.source_tiles:
            raise ValueError(
                "active_source_splits is only valid for standard partial layouts"
            )
        if self.compact_projection_splits >= self.split_k:
            raise ValueError(
                "compact_projection_splits must be less than partials split_k"
            )
        self.tiles_per_cta = (
            1
            if self.lagged_prepared and self.lagged_norm
            else self.hidden_tiles
            if self.lagged_mix
            else self.hidden_tiles // self.single_cta_groups
            if self.single_cta
            else self.hidden_tiles
            if self.compact_partials
            else 1
        )
        if (self.compact_partials or self.single_cta) and self.hidden_size % (
            2 * self.num_threads
        ) != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} "
                "must be divisible by the vectorized finalize thread count"
            )

    @_base.cute.jit
    def __call__(
        self,
        residual: _base.cute.Tensor,
        partials: _base.cute.Tensor,
        scale: _base.cute.Tensor,
        bias: _base.cute.Tensor,
        y: _base.cute.Tensor,
        post: _base.cute.Tensor,
        comb: _base.cute.Tensor,
        norm_weight: _base.cute.Tensor,
        pre_mix: _base.cute.Tensor,
        pre_out: _base.cute.Tensor,
        num_tokens: _base.Int32,
        stream: _base.cuda.CUstream,
    ):
        if _base.const_expr(residual.element_type != _base.cutlass.BFloat16):
            raise TypeError("residual must be BFloat16")
        if _base.const_expr(partials.element_type != _base.cutlass.Float32):
            raise TypeError("partials must be Float32")
        if _base.const_expr(y.element_type != _base.cutlass.BFloat16):
            raise TypeError("y must be BFloat16")
        if _base.const_expr(
            (self.fuse_norm or self.lagged_norm)
            and norm_weight.element_type != _base.cutlass.BFloat16
            and (norm_weight.element_type != _base.cutlass.Float32)
        ):
            raise TypeError("norm_weight must be BFloat16 or Float32")
        self.kernel(
            residual,
            partials,
            scale,
            bias,
            y,
            post,
            comb,
            norm_weight,
            pre_mix,
            pre_out,
        ).launch(
            grid=(self.hidden_tiles // self.tiles_per_cta, num_tokens, 1),
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=_base._MHC_PDL,
        )

    @_base.cute.kernel
    def kernel(
        self,
        residual: _base.cute.Tensor,
        partials: _base.cute.Tensor,
        scale: _base.cute.Tensor,
        bias: _base.cute.Tensor,
        y: _base.cute.Tensor,
        post: _base.cute.Tensor,
        comb: _base.cute.Tensor,
        norm_weight: _base.cute.Tensor,
        pre_mix: _base.cute.Tensor,
        pre_out: _base.cute.Tensor,
    ):
        tile_group, token, _ = _base.cute.arch.block_idx()
        logical_token = _base.Int64(token)
        token = (
            token // _base.Int32(self.owner_piece_rows) * _base.Int32(self.owner_rows)
            + token % _base.Int32(self.owner_piece_rows)
            + _base.Int32(self.owner_piece * self.owner_piece_rows)
        )
        token = _base.Int64(token)
        tile_group = _base.Int32(tile_group)
        tidx = _base.Int32(_base.cute.arch.thread_idx()[0])
        if _base.const_expr(_base._MHC_PDL):
            _base.cute.arch.griddepcontrol_wait()
        smem = _base.cutlass_utils.SmemAllocator()
        storage = smem.allocate(_base._finalize_storage_cls(self.num_threads, False))
        s_pre = storage.pre.get_tensor(
            _base.cute.make_layout((_base._MHC_MULT,), stride=(1,))
        )
        s_post = storage.post.get_tensor(
            _base.cute.make_layout((_base._MHC_MULT,), stride=(1,))
        )
        s_comb = storage.comb.get_tensor(
            _base.cute.make_layout(
                (_base._MHC_MULT, _base._MHC_MULT), stride=(_base._MHC_MULT, 1)
            )
        )
        sums = _base.cute.make_rmem_tensor(
            _base.cute.make_layout((self.partials,), stride=(1,)), _base.Float32
        )
        gram = _base.cute.make_rmem_tensor(
            _base.cute.make_layout((self.gram_pairs,), stride=(1,)), _base.Float32
        )
        if _base.const_expr(self.single_cta):
            source_values = storage.partials.get_tensor(
                _base.cute.make_layout((self.num_threads,), stride=(1,))
            )
            if tidx < _base.Int32(_base._PARTIALS):
                total = _base.Float32(0.0)
                for source_split in _base.cutlass.range_constexpr(
                    self.active_source_splits
                ):
                    total += _base.Float32(partials[logical_token, source_split, tidx])
                source_values[tidx] = total
            # Keep the CuTe compile-time branch separate from the thread predicate.
            if _base.const_expr(self.fuse_norm):  # noqa: SIM102
                if tidx < _base.Int32(_base._GRAM_PAIRS):
                    total = _base.Float32(0.0)
                    for source_split in _base.cutlass.range_constexpr(
                        self.active_source_splits
                    ):
                        total += _base.Float32(
                            partials[
                                logical_token,
                                _base.Int32(self.gram_row0 + source_split),
                                tidx,
                            ]
                        )
                    source_values[_base.Int32(32) + tidx] = total
            _base.cute.arch.sync_threads()
        elif _base.const_expr(self.compact_partials):
            if tidx == _base.Int32(0):
                for column in _base.cutlass.range_constexpr(_base._PARTIALS):
                    sums[column] = _base.Float32(
                        partials[logical_token, _base.Int32(0), column]
                    )
                    if column > 0:
                        for projection_split in _base.cutlass.range_constexpr(
                            1, self.compact_projection_splits
                        ):
                            sums[column] += _base.Float32(
                                partials[
                                    logical_token,
                                    _base.Int32(projection_split + 1),
                                    column,
                                ]
                            )
                if _base.const_expr(self.fuse_norm):
                    for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                        gram[gp] = _base.Float32(
                            partials[logical_token, _base.Int32(1), gp]
                        )
        elif _base.const_expr(self.source_warps == 1):
            if tidx < _base.Int32(32):
                for column in _base.cutlass.range_constexpr(_base._PARTIALS):
                    value = _base.Float32(0.0)
                    if tidx < _base.Int32(self.active_source_splits):
                        value = _base.Float32(partials[logical_token, tidx, column])
                    sums[column] = _base._warp_allreduce_sum(value)
                if _base.const_expr(self.fuse_norm):
                    for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                        gvalue = _base.Float32(0.0)
                        if tidx < _base.Int32(self.active_source_splits):
                            gvalue = _base.Float32(
                                partials[
                                    logical_token,
                                    _base.Int32(self.gram_row0) + tidx,
                                    gp,
                                ]
                            )
                        gram[gp] = _base._warp_allreduce_sum(gvalue)
        elif _base.const_expr(self.source_warps == 2):
            lane = tidx % _base.Int32(32)
            warp = tidx // _base.Int32(32)
            source_tile = warp * _base.Int32(32) + lane
            source_sums = storage.partials.get_tensor(
                _base.cute.make_layout((self.num_threads,), stride=(1,))
            )
            if tidx < _base.Int32(64):
                for column in _base.cutlass.range_constexpr(_base._PARTIALS):
                    value = _base.Float32(0.0)
                    if source_tile < _base.Int32(self.active_source_splits):
                        value = _base.Float32(
                            partials[logical_token, source_tile, column]
                        )
                    value = _base._warp_allreduce_sum(value)
                    if lane == _base.Int32(0):
                        source_sums[_base.Int32(column * 2) + warp] = value
                if _base.const_expr(self.fuse_norm):
                    for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                        gvalue = _base.Float32(0.0)
                        if source_tile < _base.Int32(self.active_source_splits):
                            gvalue = _base.Float32(
                                partials[
                                    logical_token,
                                    _base.Int32(self.gram_row0) + source_tile,
                                    gp,
                                ]
                            )
                        gvalue = _base._warp_allreduce_sum(gvalue)
                        if lane == _base.Int32(0):
                            source_sums[
                                _base.Int32((_base._PARTIALS + gp) * 2) + warp
                            ] = gvalue
            _base.cute.arch.sync_threads()
            if tidx == _base.Int32(0):
                for column in _base.cutlass.range_constexpr(_base._PARTIALS):
                    sums[column] = _base.Float32(
                        source_sums[_base.Int32(column * 2)]
                    ) + _base.Float32(source_sums[_base.Int32(column * 2 + 1)])
                if _base.const_expr(self.fuse_norm):
                    for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                        gram[gp] = _base.Float32(
                            source_sums[_base.Int32((_base._PARTIALS + gp) * 2)]
                        ) + _base.Float32(
                            source_sums[_base.Int32((_base._PARTIALS + gp) * 2 + 1)]
                        )
        else:
            lane = tidx % _base.Int32(32)
            warp = tidx // _base.Int32(32)
            source_sums = storage.partials.get_tensor(
                _base.cute.make_layout((self.num_threads,), stride=(1,))
            )
            source_warp_threads = _base.Int32(self.source_warps * 32)
            for column in _base.cutlass.range_constexpr(_base._PARTIALS):
                value = _base.Float32(0.0)
                if tidx < source_warp_threads:
                    if tidx < _base.Int32(self.active_source_splits):
                        value = _base.Float32(partials[logical_token, tidx, column])
                    value = _base._warp_allreduce_sum(value)
                    if lane == _base.Int32(0):
                        source_sums[warp] = value
                _base.cute.arch.sync_threads()
                if tidx == _base.Int32(0):
                    total = _base.Float32(0.0)
                    src_warp = _base.Int32(0)
                    while src_warp < _base.Int32(self.source_warps):
                        total += _base.Float32(source_sums[src_warp])
                        src_warp += _base.Int32(1)
                    sums[column] = total
                _base.cute.arch.sync_threads()
            if _base.const_expr(self.fuse_norm):
                for gp in _base.cutlass.range_constexpr(_base._GRAM_PAIRS):
                    gvalue = _base.Float32(0.0)
                    if tidx < source_warp_threads:
                        if tidx < _base.Int32(self.active_source_splits):
                            gvalue = _base.Float32(
                                partials[
                                    logical_token,
                                    _base.Int32(self.gram_row0) + tidx,
                                    gp,
                                ]
                            )
                        gvalue = _base._warp_allreduce_sum(gvalue)
                        if lane == _base.Int32(0):
                            source_sums[warp] = gvalue
                    _base.cute.arch.sync_threads()
                    if tidx == _base.Int32(0):
                        gtotal = _base.Float32(0.0)
                        src_warp = _base.Int32(0)
                        while src_warp < _base.Int32(self.source_warps):
                            gtotal += _base.Float32(source_sums[src_warp])
                            src_warp += _base.Int32(1)
                        gram[gp] = gtotal
                    _base.cute.arch.sync_threads()
        if _base.const_expr(self.lagged_prepared and self.lagged_norm):
            norm_partials = storage.partials.get_tensor(
                _base.cute.make_layout((self.num_threads,), stride=(1,))
            )
            norm_base = _base.Int32(self.num_threads - self.source_warps)
            lagged_norm_value = _base.Float32(0.0)
            if tidx < _base.Int32(self.source_warps * 32):
                if tidx < _base.Int32(self.source_tiles):
                    lagged_norm_value = _base.Float32(
                        partials[logical_token, _base.Int32(self.gram_row0) + tidx, 0]
                    )
                lagged_norm_value = _base._warp_allreduce_sum(lagged_norm_value)
                if tidx % _base.Int32(32) == _base.Int32(0):
                    norm_partials[norm_base + tidx // _base.Int32(32)] = (
                        lagged_norm_value
                    )
            _base.cute.arch.sync_threads()
            lagged_norm_total = _base.Float32(0.0)
            if tidx == _base.Int32(0):
                for warp_idx in _base.cutlass.range_constexpr(self.source_warps):
                    lagged_norm_total += _base.Float32(
                        norm_partials[norm_base + _base.Int32(warp_idx)]
                    )
                gram[0] = lagged_norm_total
        if _base.const_expr(self.single_cta):
            lane = tidx % _base.Int32(32)
            if tidx == _base.Int32(0):
                s_post[0] = _base.cute.math.rsqrt(
                    _base.Float32(source_values[0]) / _base.Float32(self.total_k)
                    + _base.Float32(self.rms_eps),
                    fastmath=True,
                )
            _base.cute.arch.sync_threads()
            mix_value = _base.Float32(0.0)
            one_value = _base.Float32(1.0)
            value = _base.Float32(0.0)
            if tidx < _base.Int32(_base._MIXES):
                mix_value = _base.Float32(
                    source_values[tidx + _base.Int32(1)]
                ) * _base.Float32(s_post[0])
                if tidx < _base.Int32(4):
                    value = one_value / (
                        one_value
                        + _base.cute.math.exp(
                            -(
                                mix_value * _base.Float32(scale[0])
                                + _base.Float32(bias[tidx])
                            ),
                            fastmath=True,
                        )
                    ) + _base.Float32(self.hc_eps)
                    s_pre[tidx] = value
                elif tidx < _base.Int32(8):
                    value = _base.Float32(2.0) / (
                        one_value
                        + _base.cute.math.exp(
                            -(
                                mix_value * _base.Float32(scale[1])
                                + _base.Float32(bias[tidx])
                            ),
                            fastmath=True,
                        )
                    )
                    if tile_group == _base.Int32(0):
                        post[token, tidx - _base.Int32(4)] = value
                else:
                    cidx = tidx - _base.Int32(8)
                    row = cidx // _base.Int32(4)
                    col = cidx - row * _base.Int32(4)
                    s_comb[row, col] = mix_value * _base.Float32(
                        scale[2]
                    ) + _base.Float32(bias[tidx])
            _base.cute.arch.sync_threads()
            if tidx < _base.Int32(32):
                cvalue = _base.Float32(0.0)
                if lane < _base.Int32(16):
                    row = lane // _base.Int32(4)
                    col = lane - row * _base.Int32(4)
                    cvalue = _base.Float32(s_comb[row, col])
                row_max = _base._warp_quad_allreduce_max(cvalue)
                cvalue = _base.cute.math.exp(cvalue - row_max, fastmath=True)
                row_sum = _base._warp_quad_allreduce_sum(cvalue)
                cvalue = cvalue * _base.cute.arch.rcp_approx(row_sum) + _base.Float32(
                    self.hc_eps
                )
                col_sum = _base._warp_column4_allreduce_sum(cvalue) + _base.Float32(
                    self.hc_eps
                )
                cvalue = cvalue * _base.cute.arch.rcp_approx(col_sum)
                for _ in _base.cutlass.range_constexpr(self.sinkhorn_iters - 1):
                    row_sum = _base._warp_quad_allreduce_sum(cvalue) + _base.Float32(
                        self.hc_eps
                    )
                    cvalue = cvalue * _base.cute.arch.rcp_approx(row_sum)
                    col_sum = _base._warp_column4_allreduce_sum(cvalue) + _base.Float32(
                        self.hc_eps
                    )
                    cvalue = cvalue * _base.cute.arch.rcp_approx(col_sum)
                if lane < _base.Int32(16):
                    row = lane // _base.Int32(4)
                    col = lane - row * _base.Int32(4)
                    s_comb[row, col] = cvalue
                    if tile_group == _base.Int32(0):
                        comb[token, row, col] = cvalue
                if _base.const_expr(self.fuse_norm):
                    p0 = _base.Float32(s_pre[0])
                    p1 = _base.Float32(s_pre[1])
                    p2 = _base.Float32(s_pre[2])
                    p3 = _base.Float32(s_pre[3])
                    term = _base.Float32(0.0)
                    if lane == _base.Int32(0):
                        term = p0 * p0 * _base.Float32(source_values[_base.Int32(32)])
                    elif lane == _base.Int32(1):
                        term = p1 * p1 * _base.Float32(source_values[_base.Int32(33)])
                    elif lane == _base.Int32(2):
                        term = p2 * p2 * _base.Float32(source_values[_base.Int32(34)])
                    elif lane == _base.Int32(3):
                        term = p3 * p3 * _base.Float32(source_values[_base.Int32(35)])
                    elif lane == _base.Int32(4):
                        term = (
                            _base.Float32(2.0)
                            * p0
                            * p1
                            * _base.Float32(source_values[_base.Int32(36)])
                        )
                    elif lane == _base.Int32(5):
                        term = (
                            _base.Float32(2.0)
                            * p0
                            * p2
                            * _base.Float32(source_values[_base.Int32(37)])
                        )
                    elif lane == _base.Int32(6):
                        term = (
                            _base.Float32(2.0)
                            * p0
                            * p3
                            * _base.Float32(source_values[_base.Int32(38)])
                        )
                    elif lane == _base.Int32(7):
                        term = (
                            _base.Float32(2.0)
                            * p1
                            * p2
                            * _base.Float32(source_values[_base.Int32(39)])
                        )
                    elif lane == _base.Int32(8):
                        term = (
                            _base.Float32(2.0)
                            * p1
                            * p3
                            * _base.Float32(source_values[_base.Int32(40)])
                        )
                    elif lane == _base.Int32(9):
                        term = (
                            _base.Float32(2.0)
                            * p2
                            * p3
                            * _base.Float32(source_values[_base.Int32(41)])
                        )
                    sy2 = _base._warp_allreduce_sum(term)
                    if lane == _base.Int32(0):
                        s_post[0] = _base.cute.math.rsqrt(
                            sy2 / _base.Float32(self.hidden_size)
                            + _base.Float32(self.norm_eps),
                            fastmath=True,
                        )
        if tidx == _base.Int32(0) and _base.const_expr(not self.single_cta):
            total_sqsum = _base.Float32(sums[0])
            mixes = _base.cute.make_rmem_tensor(
                _base.cute.make_layout((self.mixes,), stride=(1,)), _base.Float32
            )
            for mix in _base.cutlass.range_constexpr(_base._MIXES):
                mixes[mix] = _base.Float32(sums[mix + 1])
            inv_rms = _base.cute.math.rsqrt(
                total_sqsum / _base.Float32(self.total_k) + _base.Float32(self.rms_eps),
                fastmath=True,
            )
            for mix in _base.cutlass.range_constexpr(_base._MIXES):
                mixes[mix] = mixes[mix] * inv_rms
            s0 = _base.Float32(scale[0])
            s1 = _base.Float32(scale[1])
            s2 = _base.Float32(scale[2])
            one = _base.Float32(1.0)
            two = _base.Float32(2.0)
            eps = _base.Float32(self.hc_eps)
            pre0 = (
                one
                / (
                    one
                    + _base.cute.math.exp(
                        -(mixes[0] * s0 + _base.Float32(bias[0])), fastmath=True
                    )
                )
                + eps
            )
            pre1 = (
                one
                / (
                    one
                    + _base.cute.math.exp(
                        -(mixes[1] * s0 + _base.Float32(bias[1])), fastmath=True
                    )
                )
                + eps
            )
            pre2 = (
                one
                / (
                    one
                    + _base.cute.math.exp(
                        -(mixes[2] * s0 + _base.Float32(bias[2])), fastmath=True
                    )
                )
                + eps
            )
            pre3 = (
                one
                / (
                    one
                    + _base.cute.math.exp(
                        -(mixes[3] * s0 + _base.Float32(bias[3])), fastmath=True
                    )
                )
                + eps
            )
            s_pre[0] = pre0
            s_pre[1] = pre1
            s_pre[2] = pre2
            s_pre[3] = pre3
            post0 = two / (
                one
                + _base.cute.math.exp(
                    -(mixes[4] * s1 + _base.Float32(bias[4])), fastmath=True
                )
            )
            post1 = two / (
                one
                + _base.cute.math.exp(
                    -(mixes[5] * s1 + _base.Float32(bias[5])), fastmath=True
                )
            )
            post2 = two / (
                one
                + _base.cute.math.exp(
                    -(mixes[6] * s1 + _base.Float32(bias[6])), fastmath=True
                )
            )
            post3 = two / (
                one
                + _base.cute.math.exp(
                    -(mixes[7] * s1 + _base.Float32(bias[7])), fastmath=True
                )
            )
            if tile_group == _base.Int32(0):
                post[token, 0] = post0
                post[token, 1] = post1
                post[token, 2] = post2
                post[token, 3] = post3
            c00 = mixes[8] * s2 + _base.Float32(bias[8])
            c01 = mixes[9] * s2 + _base.Float32(bias[9])
            c02 = mixes[10] * s2 + _base.Float32(bias[10])
            c03 = mixes[11] * s2 + _base.Float32(bias[11])
            c10 = mixes[12] * s2 + _base.Float32(bias[12])
            c11 = mixes[13] * s2 + _base.Float32(bias[13])
            c12 = mixes[14] * s2 + _base.Float32(bias[14])
            c13 = mixes[15] * s2 + _base.Float32(bias[15])
            c20 = mixes[16] * s2 + _base.Float32(bias[16])
            c21 = mixes[17] * s2 + _base.Float32(bias[17])
            c22 = mixes[18] * s2 + _base.Float32(bias[18])
            c23 = mixes[19] * s2 + _base.Float32(bias[19])
            c30 = mixes[20] * s2 + _base.Float32(bias[20])
            c31 = mixes[21] * s2 + _base.Float32(bias[21])
            c32 = mixes[22] * s2 + _base.Float32(bias[22])
            c33 = mixes[23] * s2 + _base.Float32(bias[23])
            m0 = c00
            if c01 > m0:
                m0 = c01
            if c02 > m0:
                m0 = c02
            if c03 > m0:
                m0 = c03
            m1 = c10
            if c11 > m1:
                m1 = c11
            if c12 > m1:
                m1 = c12
            if c13 > m1:
                m1 = c13
            m2 = c20
            if c21 > m2:
                m2 = c21
            if c22 > m2:
                m2 = c22
            if c23 > m2:
                m2 = c23
            m3 = c30
            if c31 > m3:
                m3 = c31
            if c32 > m3:
                m3 = c32
            if c33 > m3:
                m3 = c33
            c00 = _base.cute.math.exp(c00 - m0, fastmath=True)
            c01 = _base.cute.math.exp(c01 - m0, fastmath=True)
            c02 = _base.cute.math.exp(c02 - m0, fastmath=True)
            c03 = _base.cute.math.exp(c03 - m0, fastmath=True)
            c10 = _base.cute.math.exp(c10 - m1, fastmath=True)
            c11 = _base.cute.math.exp(c11 - m1, fastmath=True)
            c12 = _base.cute.math.exp(c12 - m1, fastmath=True)
            c13 = _base.cute.math.exp(c13 - m1, fastmath=True)
            c20 = _base.cute.math.exp(c20 - m2, fastmath=True)
            c21 = _base.cute.math.exp(c21 - m2, fastmath=True)
            c22 = _base.cute.math.exp(c22 - m2, fastmath=True)
            c23 = _base.cute.math.exp(c23 - m2, fastmath=True)
            c30 = _base.cute.math.exp(c30 - m3, fastmath=True)
            c31 = _base.cute.math.exp(c31 - m3, fastmath=True)
            c32 = _base.cute.math.exp(c32 - m3, fastmath=True)
            c33 = _base.cute.math.exp(c33 - m3, fastmath=True)
            r0s = c00 + c01 + c02 + c03
            r1s = c10 + c11 + c12 + c13
            r2s = c20 + c21 + c22 + c23
            r3s = c30 + c31 + c32 + c33
            inv_r0 = _base.cute.arch.rcp_approx(r0s)
            inv_r1 = _base.cute.arch.rcp_approx(r1s)
            inv_r2 = _base.cute.arch.rcp_approx(r2s)
            inv_r3 = _base.cute.arch.rcp_approx(r3s)
            c00 = c00 * inv_r0 + eps
            c01 = c01 * inv_r0 + eps
            c02 = c02 * inv_r0 + eps
            c03 = c03 * inv_r0 + eps
            c10 = c10 * inv_r1 + eps
            c11 = c11 * inv_r1 + eps
            c12 = c12 * inv_r1 + eps
            c13 = c13 * inv_r1 + eps
            c20 = c20 * inv_r2 + eps
            c21 = c21 * inv_r2 + eps
            c22 = c22 * inv_r2 + eps
            c23 = c23 * inv_r2 + eps
            c30 = c30 * inv_r3 + eps
            c31 = c31 * inv_r3 + eps
            c32 = c32 * inv_r3 + eps
            c33 = c33 * inv_r3 + eps
            col0 = c00 + c10 + c20 + c30 + eps
            col1 = c01 + c11 + c21 + c31 + eps
            col2 = c02 + c12 + c22 + c32 + eps
            col3 = c03 + c13 + c23 + c33 + eps
            inv_col0 = _base.cute.arch.rcp_approx(col0)
            inv_col1 = _base.cute.arch.rcp_approx(col1)
            inv_col2 = _base.cute.arch.rcp_approx(col2)
            inv_col3 = _base.cute.arch.rcp_approx(col3)
            c00 = c00 * inv_col0
            c10 = c10 * inv_col0
            c20 = c20 * inv_col0
            c30 = c30 * inv_col0
            c01 = c01 * inv_col1
            c11 = c11 * inv_col1
            c21 = c21 * inv_col1
            c31 = c31 * inv_col1
            c02 = c02 * inv_col2
            c12 = c12 * inv_col2
            c22 = c22 * inv_col2
            c32 = c32 * inv_col2
            c03 = c03 * inv_col3
            c13 = c13 * inv_col3
            c23 = c23 * inv_col3
            c33 = c33 * inv_col3
            for _ in _base.cutlass.range_constexpr(self.sinkhorn_iters - 1):
                r0s = c00 + c01 + c02 + c03 + eps
                r1s = c10 + c11 + c12 + c13 + eps
                r2s = c20 + c21 + c22 + c23 + eps
                r3s = c30 + c31 + c32 + c33 + eps
                inv_r0 = _base.cute.arch.rcp_approx(r0s)
                inv_r1 = _base.cute.arch.rcp_approx(r1s)
                inv_r2 = _base.cute.arch.rcp_approx(r2s)
                inv_r3 = _base.cute.arch.rcp_approx(r3s)
                c00 = c00 * inv_r0
                c01 = c01 * inv_r0
                c02 = c02 * inv_r0
                c03 = c03 * inv_r0
                c10 = c10 * inv_r1
                c11 = c11 * inv_r1
                c12 = c12 * inv_r1
                c13 = c13 * inv_r1
                c20 = c20 * inv_r2
                c21 = c21 * inv_r2
                c22 = c22 * inv_r2
                c23 = c23 * inv_r2
                c30 = c30 * inv_r3
                c31 = c31 * inv_r3
                c32 = c32 * inv_r3
                c33 = c33 * inv_r3
                col0 = c00 + c10 + c20 + c30 + eps
                col1 = c01 + c11 + c21 + c31 + eps
                col2 = c02 + c12 + c22 + c32 + eps
                col3 = c03 + c13 + c23 + c33 + eps
                inv_col0 = _base.cute.arch.rcp_approx(col0)
                inv_col1 = _base.cute.arch.rcp_approx(col1)
                inv_col2 = _base.cute.arch.rcp_approx(col2)
                inv_col3 = _base.cute.arch.rcp_approx(col3)
                c00 = c00 * inv_col0
                c10 = c10 * inv_col0
                c20 = c20 * inv_col0
                c30 = c30 * inv_col0
                c01 = c01 * inv_col1
                c11 = c11 * inv_col1
                c21 = c21 * inv_col1
                c31 = c31 * inv_col1
                c02 = c02 * inv_col2
                c12 = c12 * inv_col2
                c22 = c22 * inv_col2
                c32 = c32 * inv_col2
                c03 = c03 * inv_col3
                c13 = c13 * inv_col3
                c23 = c23 * inv_col3
                c33 = c33 * inv_col3
            if tile_group == _base.Int32(0):
                comb[token, 0, 0] = c00
                comb[token, 0, 1] = c01
                comb[token, 0, 2] = c02
                comb[token, 0, 3] = c03
                comb[token, 1, 0] = c10
                comb[token, 1, 1] = c11
                comb[token, 1, 2] = c12
                comb[token, 1, 3] = c13
                comb[token, 2, 0] = c20
                comb[token, 2, 1] = c21
                comb[token, 2, 2] = c22
                comb[token, 2, 3] = c23
                comb[token, 3, 0] = c30
                comb[token, 3, 1] = c31
                comb[token, 3, 2] = c32
                comb[token, 3, 3] = c33
            if _base.const_expr(self.fuse_norm):
                sy2 = (
                    pre0 * pre0 * _base.Float32(gram[0])
                    + pre1 * pre1 * _base.Float32(gram[1])
                    + pre2 * pre2 * _base.Float32(gram[2])
                    + pre3 * pre3 * _base.Float32(gram[3])
                    + two
                    * (
                        pre0 * pre1 * _base.Float32(gram[4])
                        + pre0 * pre2 * _base.Float32(gram[5])
                        + pre0 * pre3 * _base.Float32(gram[6])
                        + pre1 * pre2 * _base.Float32(gram[7])
                        + pre1 * pre3 * _base.Float32(gram[8])
                        + pre2 * pre3 * _base.Float32(gram[9])
                    )
                )
                s_post[0] = _base.cute.math.rsqrt(
                    sy2 / _base.Float32(self.hidden_size)
                    + _base.Float32(self.norm_eps),
                    fastmath=True,
                )
            elif _base.const_expr(self.lagged_prepared and self.lagged_norm):
                s_post[0] = _base.cute.math.rsqrt(
                    _base.Float32(gram[0]) / _base.Float32(self.hidden_size)
                    + _base.Float32(self.norm_eps),
                    fastmath=True,
                )
        _base.cute.arch.sync_threads()
        p0 = _base.Float32(s_pre[0])
        p1 = _base.Float32(s_pre[1])
        p2 = _base.Float32(s_pre[2])
        p3 = _base.Float32(s_pre[3])
        if _base.const_expr(self.lagged_mix):
            if tile_group == _base.Int32(0) and tidx < _base.Int32(_base._MHC_MULT):
                pre_out[token, tidx] = _base.Float32(s_pre[tidx])
            if _base.const_expr(self.lagged_prepared):
                if _base.const_expr(self.lagged_norm):
                    h = _base.Int64(tile_group) * _base.Int64(
                        self.num_threads
                    ) + _base.Int64(tidx)
                    value = _base.Float32(y[token, h])
                    value = (
                        value * _base.Float32(s_post[0]) * _base.Float32(norm_weight[h])
                    )
                    y[token, h] = value.to(_base.cutlass.BFloat16)
            else:
                p0 = _base.Float32(pre_mix[token, 0])
                p1 = _base.Float32(pre_mix[token, 1])
                p2 = _base.Float32(pre_mix[token, 2])
                p3 = _base.Float32(pre_mix[token, 3])
                values = _base.cute.make_rmem_tensor(
                    _base.cute.make_layout((self.hidden_tiles,), stride=(1,)),
                    _base.Float32,
                )
                square_sum = _base.Float32(0.0)
                for tile in _base.cutlass.range_constexpr(self.hidden_tiles):
                    h = _base.Int32(tile * self.num_threads) + tidx
                    value = _base._contract_four(
                        p0,
                        p1,
                        p2,
                        p3,
                        _base.Float32(residual[token, 0, h]),
                        _base.Float32(residual[token, 1, h]),
                        _base.Float32(residual[token, 2, h]),
                        _base.Float32(residual[token, 3, h]),
                    ).to(_base.cutlass.BFloat16)
                    values[tile] = _base.Float32(value)
                    square_sum += _base.Float32(value) * _base.Float32(value)
                if _base.const_expr(self.lagged_norm):
                    reductions = storage.partials.get_tensor(
                        _base.cute.make_layout((self.num_threads,), stride=(1,))
                    )
                    square_sum = _base._warp_allreduce_sum(square_sum)
                    if tidx % _base.Int32(32) == _base.Int32(0):
                        reductions[tidx // _base.Int32(32)] = square_sum
                    _base.cute.arch.sync_threads()
                    total = _base.Float32(0.0)
                    if tidx < _base.Int32(self.num_threads // 32):
                        total = _base.Float32(reductions[tidx])
                    total = _base._warp_allreduce_sum(total)
                    if tidx == _base.Int32(0):
                        s_post[0] = _base.cute.math.rsqrt(
                            total / _base.Float32(self.hidden_size)
                            + _base.Float32(self.norm_eps),
                            fastmath=True,
                        )
                    _base.cute.arch.sync_threads()
                for tile in _base.cutlass.range_constexpr(self.hidden_tiles):
                    h = _base.Int32(tile * self.num_threads) + tidx
                    value = _base.Float32(values[tile])
                    if _base.const_expr(self.lagged_norm):
                        value = (
                            value
                            * _base.Float32(s_post[0])
                            * _base.Float32(norm_weight[h])
                        )
                    y[token, h] = value.to(_base.cutlass.BFloat16)
        elif _base.const_expr(self.compact_partials or self.single_cta):
            y_u32 = _base.cute.recast_tensor(y, _base.Uint32)
            first_pair = _base.Int32(0)
            if _base.const_expr(self.single_cta and self.single_cta_groups > 1):
                first_pair = tile_group * _base.Int32(
                    self.hidden_size // (2 * self.single_cta_groups)
                )
            for pair_iter in _base.cutlass.range_constexpr(
                self.hidden_size // (2 * self.num_threads * self.single_cta_groups)
            ):
                h = (
                    first_pair + _base.Int32(pair_iter * self.num_threads) + tidx
                ) * _base.Int32(2)
                residual_base = token * _base.Int64(
                    _base._MHC_MULT * self.hidden_size
                ) + _base.Int64(h)
                ro0_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(residual, residual_base)
                )
                ro1_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual, residual_base + _base.Int32(self.hidden_size)
                    )
                )
                ro2_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual, residual_base + _base.Int32(2 * self.hidden_size)
                    )
                )
                ro3_pair = _base.ld_global_nc_u32(
                    _base.get_ptr_as_int64(
                        residual, residual_base + _base.Int32(3 * self.hidden_size)
                    )
                )
                ro00, ro01 = _base.bfloat2_to_float2_scaled(
                    ro0_pair, _base.Float32(1.0)
                )
                ro10, ro11 = _base.bfloat2_to_float2_scaled(
                    ro1_pair, _base.Float32(1.0)
                )
                ro20, ro21 = _base.bfloat2_to_float2_scaled(
                    ro2_pair, _base.Float32(1.0)
                )
                ro30, ro31 = _base.bfloat2_to_float2_scaled(
                    ro3_pair, _base.Float32(1.0)
                )
                norm0 = _base.Float32(1.0)
                norm1 = _base.Float32(1.0)
                if _base.const_expr(self.fuse_norm):
                    if _base.const_expr(
                        norm_weight.element_type == _base.cutlass.BFloat16
                    ):
                        norm_pair = _base.ld_global_nc_u32(
                            _base.get_ptr_as_int64(norm_weight, h)
                        )
                        norm0, norm1 = _base.bfloat2_to_float2_scaled(
                            norm_pair, _base.Float32(1.0)
                        )
                    else:
                        norm0 = _base.Float32(norm_weight[h])
                        norm1 = _base.Float32(norm_weight[h + _base.Int32(1)])
                y_pre0 = (p0 * ro00 + p1 * ro10 + p2 * ro20 + p3 * ro30).to(
                    _base.cutlass.BFloat16
                )
                y_pre1 = (p0 * ro01 + p1 * ro11 + p2 * ro21 + p3 * ro31).to(
                    _base.cutlass.BFloat16
                )
                y0 = _base.Float32(y_pre0)
                y1 = _base.Float32(y_pre1)
                if _base.const_expr(self.fuse_norm):
                    rms = _base.Float32(s_post[0])
                    y0 = y0 * rms * norm0
                    y1 = y1 * rms * norm1
                y_u32[token, h // _base.Int32(2)] = _base.pack_f32x2_to_bfloat2(y0, y1)
        else:
            first_tile_h = tile_group * _base.Int32(self.tiles_per_cta)
            for tile_iter in _base.cutlass.range_constexpr(self.tiles_per_cta):
                h = (first_tile_h + _base.Int32(tile_iter)) * _base.Int32(
                    self.block_h
                ) + tidx
                ro0 = _base.Float32(residual[token, 0, h])
                ro1 = _base.Float32(residual[token, 1, h])
                ro2 = _base.Float32(residual[token, 2, h])
                ro3 = _base.Float32(residual[token, 3, h])
                y_pre = (p0 * ro0 + p1 * ro1 + p2 * ro2 + p3 * ro3).to(
                    _base.cutlass.BFloat16
                )
                if _base.const_expr(self.fuse_norm):
                    rms = _base.Float32(s_post[0])
                    y[token, h] = (
                        _base.Float32(y_pre) * rms * _base.Float32(norm_weight[h])
                    ).to(_base.cutlass.BFloat16)
                else:
                    y[token, h] = y_pre
