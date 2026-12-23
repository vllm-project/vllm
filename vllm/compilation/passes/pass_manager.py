# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.system_utils import set_env_var

from .ir.clone_elimination import UnsafeCloneEliminationPass
from .ir.lowering_pass import VllmIRLoweringPass
from .vllm_inductor_pass import VllmInductorPass, VllmPatternMatcherPass

if rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled():
    from .fusion.allreduce_rms_fusion import (
        RocmAiterAllReduceFusionPass,
    )
    from .fusion.rocm_aiter_fusion import (
        MLADualRMSNormFusionPass,
        RocmAiterRMSNormQuantFusionPass,
        RocmAiterSiluMulFp8GroupQuantFusionPass,
        RocmAiterTritonAddRMSNormPadFusionPass,
    )

if current_platform.is_cuda_alike() or current_platform.is_xpu():
    from .fusion.add_rms_fusion import (
        AddRMSNormFusionPass,
        RMSNormReshapeFusionPass,
    )
    from .fusion.qk_norm_rope_fusion import QKNormRoPEFusionPass
    from .utility.split_coalescing import SplitCoalescingPass

if current_platform.is_cuda_alike():
    from .fusion.act_quant_fusion import ActivationQuantFusionPass
    from .fusion.attn_quant_fusion import AttnQuantFusionPass
    from .fusion.mla_attn_quant_fusion import MLAAttnQuantFusionPass
    from .fusion.mla_rope_kvcache_cat_fusion import MLARoPEKVCacheCatFusionPass
    from .fusion.qk_norm_rope_kvcache_fusion import QkNormRopeKvCacheFusionPass
    from .fusion.rms_quant_fusion import RMSNormQuantFusionPass
    from .fusion.rope_kvcache_fusion import RopeKVCacheFusionPass
    from .utility.scatter_split_replace import ScatterSplitReplacementPass

if current_platform.is_rocm() and rocm_aiter_ops.is_enabled():
    from vllm.platforms.rocm import on_gfx950

    from .fusion.muse_glimmer_qk_rope_cache_fusion import (
        MuseGlimmerQkRopeCacheFusionPass,
    )
    from .fusion.muse_glimmer_sandwich_norm_fusion import MuseSandwichNormFusionPass

if current_platform.is_cuda():
    from .fusion.allreduce_rms_fusion import AllReduceFusionPass

if current_platform.is_xpu():
    from .fusion.act_quant_fusion import ActivationQuantFusionPass
    from .fusion.rms_quant_fusion import RMSNormQuantFusionPass

from .inductor_pass import (
    CustomGraphPass,
    InductorPass,
    get_pass_context,
)
from .utility.fix_functionalization import FixFunctionalizationPass
from .utility.noop_elimination import NoOpEliminationPass

logger = init_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def with_pattern_match_debug(fn: Callable[P, R]) -> Callable[P, R]:
    """Function decorator that turns on inductor pattern match debug
    for the duration of the call.
    Used to avoid logging builtin Inductor pattern matching.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if (debug_val := envs.VLLM_PATTERN_MATCH_DEBUG) is not None:
            # optionally check rank here
            with set_env_var("TORCHINDUCTOR_PATTERN_MATCH_DEBUG", debug_val):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper


class PostGradPassManager(CustomGraphPass):  # type: ignore[misc]
    """The pass manager for post-grad passes.
    It handles configuration, adding custom passes, and running passes.
    It supports uuid for the Inductor code cache.

    The order of the post-grad post-passes is:
    1. passes (constructor parameter)
    2. default passes (NoopEliminationPass, FusionPass)
    3. config["post_grad_custom_post_pass"] (if it exists)
    4. fix_functionalization
    This way, all passes operate on a functionalized graph.
    """

    def __init__(self) -> None:
        self.passes: list[InductorPass] = []

    @with_pattern_match_debug
    def __call__(self, graph: torch.fx.Graph) -> None:
        VllmInductorPass.dump_prefix = 0  # reset dump index

        compile_range = get_pass_context().compile_range
        for pass_ in self.passes:
            if pass_.is_applicable_for_range(compile_range):
                pass_(graph)
                VllmInductorPass.dump_prefix += 1
            else:
                logger.debug("Skipping %s with compile range %s", pass_, compile_range)

        # perform the first post-cleanup before IR lowering to clean up fusion artifacts
        # and make sure no dead IR ops are lowered.
        self.post_cleanup(graph)
        VllmInductorPass.dump_prefix += 1

        # lowering before cleanup so DCE can clean up lowered ops.
        # DCE handles mutating ops correctly as well.
        self.ir_lowering(graph)
        VllmInductorPass.dump_prefix += 1
        if self.post_lowering_noop_elimination is not None:
            # Lowered impls add reshapes that can cancel out the caller's
            # (e.g. RoPE's per-head view after QK-norm); left in place, they
            # block Inductor fusions.
            self.post_lowering_noop_elimination(graph)
            VllmInductorPass.dump_prefix += 1
        self.clone_elimination(graph)
        VllmInductorPass.dump_prefix += 1

        # clean up after lowering again
        self.post_cleanup(graph)
        VllmInductorPass.dump_prefix += 1

        # always run fix_functionalization last
        self.fix_functionalization(graph)
        VllmInductorPass.dump_prefix = None  # Cleanup index

        VllmPatternMatcherPass.log_match_summary()

    def configure(self, config: VllmConfig) -> None:
        self.pass_config = config.compilation_config.pass_config
        model_config = config.model_config
        enable_transformers_norm_canonicalization = (
            (
                self.pass_config.fuse_act_padding
                or self.pass_config.fuse_allreduce_rms
                or self.pass_config.fuse_norm_quant
            )
            and model_config is not None
            and model_config.using_transformers_backend()
        )

        # Set the current vllm config to allow tracing CustomOp instances
        with set_current_vllm_config(config, check_compile=False):
            if self.pass_config.eliminate_noops:
                self.passes += [NoOpEliminationPass(config)]

            if enable_transformers_norm_canonicalization:
                self.passes += [AddRMSNormFusionPass(config)]

            if self.pass_config.fuse_act_padding and (
                rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled()
            ):
                # Run the more specific RMSNorm+router-pad fusion before
                # AR+RMS, since both consume fused_add_rms_norm.
                self.passes += [RocmAiterTritonAddRMSNormPadFusionPass(config)]

            if self.pass_config.fuse_allreduce_rms:
                if rocm_aiter_ops.is_enabled():
                    self.passes += [RocmAiterAllReduceFusionPass(config)]
                elif current_platform.is_cuda():
                    self.passes += [AllReduceFusionPass(config)]
                else:
                    logger.warning_once(
                        "Skipping all-reduce RMSNorm fusion: requires CUDA or "
                        "ROCm with AITER enabled."
                    )

            if enable_transformers_norm_canonicalization:
                # Let AR+RMS match before moving output reshapes ahead of the
                # remaining RMSNorms, exposing them to RMS+Quant fusion.
                self.passes += [RMSNormReshapeFusionPass(config)]

            if self.pass_config.fuse_norm_quant:
                if (
                    rocm_aiter_ops.is_enabled()
                    or rocm_aiter_ops.is_rdna_aiter_enabled()
                ):
                    self.passes += [
                        RocmAiterRMSNormQuantFusionPass(config),
                    ]
                self.passes += [RMSNormQuantFusionPass(config)]

            if self.pass_config.fuse_gemm_swiglu_quack:
                from vllm.model_executor.layers.quack_swiglu import (
                    quack_swiglu_available,
                )

                if envs.VLLM_BATCH_INVARIANT:
                    # The fused and unfused paths round differently, so a
                    # token's output would depend on its step's batch size.
                    logger.warning_once(
                        "fuse_gemm_swiglu_quack is disabled with "
                        "VLLM_BATCH_INVARIANT=1."
                    )
                elif quack_swiglu_available():
                    from .fusion.quack_swiglu_fusion import QuackSwigluFusionPass

                    self.passes += [QuackSwigluFusionPass(config)]
                else:
                    logger.warning_once(
                        "fuse_gemm_swiglu_quack needs SM100/SM103 and "
                        "quack-kernels; the fusion is disabled."
                    )

            if self.pass_config.fuse_act_quant:
                self.passes += [ActivationQuantFusionPass(config)]
                if (
                    self.pass_config.fuse_gemm_swiglu_quack
                    and not envs.VLLM_BATCH_INVARIANT
                ):
                    from vllm.model_executor.layers.quack_swiglu import (
                        quack_nvfp4_swiglu_available,
                    )

                    if quack_nvfp4_swiglu_available():
                        # Matches the fused SiLU-and-mul + NVFP4 quant that
                        # ActivationQuantFusionPass just produced.
                        from .fusion.quack_swiglu_fusion import (
                            QuackNvfp4SwigluFusionPass,
                        )

                        self.passes += [QuackNvfp4SwigluFusionPass(config)]
                if (
                    rocm_aiter_ops.is_enabled()
                    or rocm_aiter_ops.is_rdna_aiter_enabled()
                ):
                    self.passes += [RocmAiterSiluMulFp8GroupQuantFusionPass(config)]

            muse_sandwich_norm = (
                current_platform.is_rocm()
                and rocm_aiter_ops.is_enabled()
                and on_gfx950()
                and model_config is not None
                and model_config.dtype == torch.bfloat16
                and model_config.architecture
                in {
                    "MuseGlimmerForCausalLM",
                    "MuseGlimmerForConditionalGeneration",
                }
            )
            if muse_sandwich_norm:
                self.passes += [MuseSandwichNormFusionPass(config)]

            muse_qk_rope_cache = (
                current_platform.is_rocm()
                and rocm_aiter_ops.is_enabled()
                and model_config is not None
                and model_config.architecture
                in {
                    "MuseGlimmerForCausalLM",
                    "MuseGlimmerForConditionalGeneration",
                }
            )
            if self.pass_config.fuse_qk_norm_rope_kvcache or muse_qk_rope_cache:
                self.passes += [SplitCoalescingPass(config)]
                self.passes += [ScatterSplitReplacementPass(config)]
                if muse_qk_rope_cache:
                    self.passes += [MuseGlimmerQkRopeCacheFusionPass(config)]
                if self.pass_config.fuse_qk_norm_rope_kvcache:
                    self.passes += [QkNormRopeKvCacheFusionPass(config)]

            if self.pass_config.fuse_mla_dual_rms_norm and rocm_aiter_ops.is_enabled():
                self.passes += [MLADualRMSNormFusionPass(config)]

            if self.pass_config.fuse_rope_kvcache:
                self.passes += [SplitCoalescingPass(config)]
                self.passes += [ScatterSplitReplacementPass(config)]
                self.passes += [RopeKVCacheFusionPass(config)]

            if self.pass_config.fuse_rope_kvcache_cat_mla:
                self.passes += [MLARoPEKVCacheCatFusionPass(config)]

            if self.pass_config.fuse_attn_quant:
                self.passes += [AttnQuantFusionPass(config)]
                self.passes += [MLAAttnQuantFusionPass(config)]

            if self.pass_config.enable_qk_norm_rope_fusion:
                self.passes += [SplitCoalescingPass(config)]
                self.passes += [QKNormRoPEFusionPass(config)]

            self.ir_lowering = VllmIRLoweringPass(config)
            self.post_lowering_noop_elimination: NoOpEliminationPass | None = None
            if self.pass_config.eliminate_noops:
                self.post_lowering_noop_elimination = NoOpEliminationPass(
                    config, graph_may_mutate=True
                )
            self.clone_elimination = UnsafeCloneEliminationPass(config)
            self.post_cleanup = PostCleanupPass(config)
            self.fix_functionalization = FixFunctionalizationPass(config)

    def add(self, pass_: InductorPass) -> None:
        assert isinstance(pass_, InductorPass)
        self.passes.append(pass_)

    def uuid(self) -> str:
        """The PostGradPassManager is set as a custom pass in the Inductor and
        affects compilation caching. Its uuid depends on the UUIDs of all
        dependent passes and the pass config. See InductorPass for more info.
        """
        passes = []

        state: dict[str, Any] = {"pass_config": self.pass_config.compile_factors()}
        for pass_ in self.passes:
            passes.append(pass_.uuid())

        passes.append(self.post_cleanup.uuid())
        passes.append(self.ir_lowering.uuid())
        if self.post_lowering_noop_elimination is not None:
            passes.append(self.post_lowering_noop_elimination.uuid())
        passes.append(self.clone_elimination.uuid())
        passes.append(self.post_cleanup.uuid())
        passes.append(self.fix_functionalization.uuid())

        # Include the compile range in the uuid to ensure that inductor
        # recompiles the graph for the new dynamic compile range.
        state["compile_range"] = str(get_pass_context().compile_range)
        state["passes"] = passes
        return InductorPass.hash_dict(state)
