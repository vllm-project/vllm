"""GB300 GenPhase settings, fixed before importing the kernel modules.

The kernel modules read this table only. Process environment variables do not
reach them; `VLLM_K31_HYB_GENPHASE` is the one switch."""
_COMMON = {'TLLM_K31_ASTRA_GP8': '0',
 'TLLM_K31_L6_EP64_GP_OPT': '0',
 'TLLM_K31_L6_GP_DIRECT': '1',
 'TLLM_K31_L6_GP_E4_PIPE': '1',
 'TLLM_K31_L6_GP_SF_PLAIN': '1',
 'TLLM_K31_L6_INMEM_PTX_O2': '1',
 'TLLM_K31_L6_TC_EARLY_PUB': '1',
 'TLLM_K31_L6_TOPKRED_FAST': '1',
 'TLLM_K31_MEGAMOE_ATTN_TAIL_PF': '0',
 'TLLM_K31_MEGAMOE_ATTN_TAIL_PF_IN_MLA': '0',
 'TLLM_K31_MEGAMOE_EX_REFINE': '32',
 'TLLM_K31_MEGAMOE_FAST_HELPER': '1',
 'TLLM_K31_MEGAMOE_FUSED_RMSNORM': '1',
 'TLLM_K31_MEGAMOE_GENPHASE': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB': '48',
 'TLLM_K31_MEGAMOE_GENPHASE_COMPACT_EXCHANGE': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_EXCHANGE_PEERS': '2',
 'TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB': '48',
 'TLLM_K31_MEGAMOE_GENPHASE_LC': '76',
 'TLLM_K31_MEGAMOE_GENPHASE_PAR_SORT': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_PUSHERS': '12',
 'TLLM_K31_MEGAMOE_GENPHASE_PUSHER_STRIPE': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_SF_PUSHERS': '4',
 'TLLM_K31_MEGAMOE_GENPHASE_SYNC_OPT': '0',
 'TLLM_K31_MEGAMOE_GENPHASE_TCW': '1',
 'TLLM_K31_MEGAMOE_REREAD_POLICY': '2',
 'TLLM_K31_MEGAMOE_TR_CLUSTER': '2',
 'TLLM_K31_MEGAMOE_TR_OUTLIVE': '0',
 'TLLM_K31_T3B_TAIL_FUSE': '1',
 'TRTLLM_K31_LAMPORT_COL_TWOSHOT': '0',
 'TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS': '216'}
# Rows per rank: 8, 12, 16, 24 or 32 requests of 8 rows, 8, 12, 16, 24, 32, 40, 48 or
# 64 requests of 6 rows, over 8 TP ranks.
_WIDTH = {cap: {"TLLM_K31_MEGAMOE_2D_WEIGHT_KW": "512"} for cap in (6, 8, 9, 12, 16, 18, 24, 30, 32, 36, 48)}  # noqa: E501
ROWS = tuple(8 * cap for cap in _WIDTH)
# EP32 holds twice the experts per rank: the transport settings of the EP32
# kernel builder replace the EP64 ones.
_EP32 = {"TLLM_K31_MEGAMOE_GENPHASE_PUSHERS": "6",
 "TLLM_K31_MEGAMOE_GENPHASE_SF_PUSHERS": "2",
 "TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB": "64",
 "TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB": "32"}
_environment = {}
_cap = None


def configure(cap, dp=8):
    """Keep the CuTe specialization local to this worker's GenPhase modules."""
    global _cap
    if cap not in _WIDTH or (_cap is not None and cap != _cap):
        return False
    if _cap is None:
        _environment.update(_COMMON)
        _environment.update(_WIDTH[cap])
        if dp == 4:
            _environment.update(_EP32)
        _cap = cap
    return True
