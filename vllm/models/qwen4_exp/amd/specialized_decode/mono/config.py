# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B monokernel geometry (vLLM's Qwen4Exp) and the build key of one
launch."""

import msgspec

# the text config's shapes, which the kernel builds in
HIDDEN = 2048
HC = 4
HC_DIM = HIDDEN * HC  # 8192: the hyper-connection residual streams
HC_LOWRANK = 256
EPS = 1e-6
# Gated DeltaNet
GDN_HK = 16
GDN_HV = 32
GDN_DK = 128
GDN_DV = 128
GDN_KEY_DIM = GDN_HK * GDN_DK  # 2048
GDN_VAL_DIM = GDN_HV * GDN_DV  # 4096
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VAL_DIM  # 8192
GDN_QKVZ = 2 * GDN_KEY_DIM + 2 * GDN_VAL_DIM  # 12288
GDN_CONV_K = 4  # conv1d kernel width
# MoE: 256 routed experts, top-8, and the shared expert at index 256
N_EXPERTS = 256
TOPK = 8
MOE_INTER = 512

# a launch's rows: R requests x L verify tokens (row t: request t // L, step t % L)
MAX_R = 16
MAX_L = 4
MAX_T = 32
# gfx942 (MI300X): the widest launch whose stages fit its 64 KB of LDS
GFX942_MAX_T = 12

# weight formats a launch is built for
MOE_FORMATS = ("mxfp4", "bf16")  # routed + shared experts


class MonoBuild(msgspec.Struct, frozen=True):  # type: ignore[call-arg]
    """One launch: its layers and rows, and the cache strides it is compiled for;
    every field is a scalar of the JIT cache key (`plan.key_tuple`)."""

    # the launch's layer kinds, comma-separated: gdn, or (first only) a QSA layer's
    # half after its attention: qsa (output gate, o_proj, combine, MLP mix, router,
    # MoE) or moe (from the combine of vLLM's o_proj output); or (last only, after
    # a gdn) mix, the next QSA layer's attention mix
    plan: str
    nreq: int  # R requests
    ntok: int  # of L verify tokens each
    moe: str = "mxfp4"  # the experts' weight format
    # vLLM's GDN caches: element strides of a conv state slot ([slot, channel,
    # window]), the conv window length (K - 1 + speculative tokens), and the int32
    # [R, L] spec state-index table's row stride
    conv_slot: int = GDN_CONV_DIM * (GDN_CONV_K - 1)
    conv_ch: int = GDN_CONV_K - 1
    conv_win: int = 1
    conv_len: int = GDN_CONV_K - 1
    ssm_slot: int = GDN_HV * GDN_DV * GDN_DK
    sidx_row: int = MAX_L
    # the GDN SSM states are bf16 (--mamba-ssm-cache-dtype bfloat16): the
    # recurrence stays f32 and the states are rounded when stored
    ssm_bf16: bool = False
    # the launch ends with the model-level hyper-connection mixer
    final_mix: bool = False
    # before layer 0: "" nothing, "ple" its PLE block (from the n-gram rows the
    # previous launch gathered), "mtp" the MTP draft's input fusion
    front: str = ""
    # the launch also gathers the step's PLE n-gram embedding rows (for the next)
    prelude: bool = False
    # vLLM's QSA caches (``att`` layers): main KV page tokens, compressed-key page
    # rows, bf16 elements of a raw index-key ring row, whose RoPE positions (3
    # int64) follow the key
    kv_page: int = 1152
    comp_page: int = 288
    raw_row: int = 140
    rope_in_ring: bool = True
    # bf16 main KV cache (else fp8, unit scales) / bf16 compressed index keys and
    # index q (else fp8); index-key segments of 8192 blocks the context spans at
    # most (max_model_len / 32768, from 9)
    kv_bf16: bool = False
    idx_bf16: bool = False
    nseg: int = 9

    def __post_init__(self) -> None:
        kinds = self.layers
        if "att" in kinds:
            if any(k not in ("gdn", "att") for k in kinds):
                raise ValueError(f"plan {self.plan!r}: gdn / att layers only")
        else:
            body = kinds[1:-1] if kinds[-1:] == ("mix",) else kinds[1:]
            if (
                not kinds
                or kinds[0] not in ("gdn", "moe", "qsa")
                or any(k != "gdn" for k in body)
                or (kinds[-1] == "mix" and kinds[-2:-1] != ("gdn",))
            ):
                raise ValueError(f"plan {self.plan!r}: [moe | qsa,] gdn, ... [, mix]")
        if self.front not in ("", "ple", "mtp") or (
            self.front == "ple" and kinds[0] != "gdn"
        ):
            raise ValueError(f"front {self.front!r} of plan {self.plan!r}")
        if self.final_mix and kinds[-1] == "mix":
            raise ValueError("a final mixer after a mix")
        if not 1 <= self.nseg <= 32:
            raise ValueError(f"{self.nseg} index segments (1..32: 1M tokens)")
        if self.kv_page % 4 or self.kv_page % self.comp_page or self.raw_row < 128:
            raise ValueError(f"QSA cache geometry {self.kv_page}, {self.comp_page}")
        if not (1 <= self.nreq <= MAX_R and 1 <= self.ntok <= MAX_L):
            raise ValueError(
                f"{self.nreq} requests x {self.ntok} tokens: the kernel takes "
                f"1..{MAX_R} requests of 1..{MAX_L} tokens"
            )
        if self.nreq * self.ntok > MAX_T:
            raise ValueError(f"{self.nreq * self.ntok} rows, past {MAX_T}")
        if self.moe not in MOE_FORMATS:
            raise ValueError(f"expert weight format {self.moe!r}")
        if self.conv_len < GDN_CONV_K - 1 + self.ntok - 1:
            raise ValueError(
                f"conv window of {self.conv_len} for {self.ntok} tokens a request"
            )

    @property
    def layers(self) -> tuple:
        return tuple(self.plan.split(",")) if self.plan else ()
