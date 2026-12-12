# Decode instance cache lending

In PD disaggregation, a decode instance holds the prompt KV it received from
prefill. With `"role": "decode"`, its `PeerL1Connector` publishes these cached
KV blocks so that prefill instances can read them over RDMA instead of
recomputing a prefix. A decode instance never reads from peers; the PD
connector still loads all of its requests.

## Requirements

- The [Peer L1 requirements](peer_l1_share.md#requirements) and the
  [cross-instance setup](peer_l1_share.md#enable-sharing-across-instances).
- MoRIIO in READ mode with
  [`pd_replay_retention`](moriio_connector_usage.md#retaining-replay-tails)
  enabled on both PD instances.

## Enable decode lending

On the decode instance, combine the PD consumer with a `PeerL1Connector` child
in the `decode` role. Pass this object to `--kv-transfer-config`, and add the
usual [MoRIIO](moriio_connector_usage.md) settings to the MoRIIO child:

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MoRIIOConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "read_mode": true,
          "pd_replay_retention": true
        }
      },
      {
        "kv_connector": "PeerL1Connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "role": "decode",
          "instance_id": "decode-b",
          "kv_compatibility_id": "weights-and-config-v1",
          "control_host": "10.0.0.2",
          "control_port": 28600,
          "peer_seeds": ["tcp://10.0.0.1:28500"],
          "shared_secret_env": "PEER_L1_SECRET"
        }
      }
    ]
  }
}
```

Configure the prefill instance as in
[Prefill instances in PD disaggregation](peer_l1_share.md#prefill-instances-in-pd-disaggregation),
in the default `full` role, with `"pd_replay_retention": true` in its MoRIIO
child and the decode control endpoint in its `peer_seeds`. Both instances need
the same `kv_compatibility_id` and secret. Prefill reads from decode like from
any other instance, and same-instance sources of equal length stay preferred.

## Effect on the decode instance

A decode instance stops accepting new peer reads while it is short of free KV
blocks or while requests wait to be scheduled. Reads it has already accepted
are not cancelled.

`protected_cap_blocks` bounds how much KV capacity lending can take from
decode, counting blocks held by peer reads and blocks set aside for new reads.
The default is twice the KV blocks of one `max_model_len` prompt, at most
65536. Set a smaller value to lose less capacity, or `0` to stop lending. All
options are listed in the [options table](peer_l1_share.md#options). Peer reads
also use HBM and network bandwidth, so lending can still affect decode latency.

When decode is short of free blocks, it evicts cached blocks that a prefill
instance also caches before its other cached blocks. Placement information can
be out of date, so this is best effort: evicting the last copy of a block costs
a later prefix-cache miss, not wrong output.

## Metrics

All metrics are listed in the [metric table](peer_l1_share.md#metrics). These
are specific to decode lending:

- On prefill, `vllm:peer_l1_reader_tokens_total{transport="rdma",owner_role="decode"}`
  counts prompt tokens selected from decode instances. `owner_role="decode"`
  selects decode sources in `worker_copy_bytes_total` and
  `worker_rdma_failures_total` too.
- `owner_protected_blocks` and `owner_protected_high_water` on decode show the
  capacity used by lending, to compare with `protected_cap_blocks`.
- `decode_gate_open` on decode is `1` while it accepts new peer reads.
  `owner_rejections_total{reason="gate"}` counts reads refused while it was
  not, and `reason="protected_cap"` or `reason="budget"` counts reads refused
  by `protected_cap_blocks`.
- `decode_order_blocks_total` on decode counts eviction-order changes by
  `action`: `front` for freed blocks moved ahead because prefill also caches
  them, `retired` for blocks moved to the end of the eviction order after the
  prefill copy disappeared, and `scanned` for blocks checked again.

## Security

Decode lending uses the cross-instance control and RDMA ports, which must stay
on a trusted network. See
[Peer L1 KV cache sharing](../usage/security.md#peer-l1-kv-cache-sharing) in
the security guide and the [design document](../design/peer_l1_decode_lending.md).
