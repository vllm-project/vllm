# NUMA Affinity Plugin

The affinity plugin supplies device-to-NUMA topology for platforms that can run
inference but cannot return a complete, correctly ordered NUMA mapping through
`Platform.get_all_device_numa_nodes()`. It does not implement its own binding
policy: binding stays in vLLM's `numactl` launch path, and the plugin only fills
in the NUMA node selection that path consumes.

## Enablement

The plugin is an `vllm.general_plugins` entry point named `kpaffinity`. It is
inert until requested; when the module is not installed or `KPAFFINITY_MODE=off`,
nothing is patched.

| Environment variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `KPAFFINITY_MODE` | `off`, `auto`, `strict` | `auto` | `off` disables the hook; `auto` warns and falls back; `strict` raises on discovery failure |
| `KPAFFINITY_PROVIDER` | `auto`, `vllm-platform-pci`, `iluvatar-runtime-pci` | `auto` | Forces one identity provider; unknown values fail with `PROVIDER_NOT_FOUND` |
| `KPAFFINITY_CPU_POLICY` | `node` | `node` | `exact` is rejected; the plugin does not select CPU subsets |
| `KPAFFINITY_DIAGNOSTIC_LEVEL` | `error`, `summary`, `detail` | `summary` | Verbosity of `[kpaffinity]` decision logs |
| `KPAFFINITY_CONFIG` | path | unset | JSON configuration file; environment variables take precedence |
| `KPAFFINITY_IXSMI` | path | `ixsmi` | Runtime inventory utility used by the `iluvatar-runtime-pci` provider |
| `KPAFFINITY_VLLM_FORCE_GENERIC` | `1` | unset | Bypasses the native query to isolate the generic path during verification |

With an explicit `--numa-bind` and no `--numa-bind-nodes`, the plugin resolves
one node per visible device before the framework launches each subprocess:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export KPAFFINITY_MODE=auto
vllm serve <model> --tensor-parallel-size 4 --numa-bind
```

The plugin deliberately does not act when `numa_bind` is unset (`None`), the
framework's own automatic mode, so it never races `_can_auto_bind`. When the
user passes `--numa-bind-nodes` or `--numa-bind-cpus`, the explicit configuration
is delegated unchanged.

## Resolution

Discovery runs in order and stops at the first usable result:

1. **Native.** `numa_utils.get_auto_numa_nodes()` is called and its result
   validated (list of non-negative integers, length equal to the platform's
   visible device count). A valid result is delegated to the framework.
2. **Generic.** Otherwise the plugin maps each logical device to a PCI BDF and
   walks the Linux PCIe parent chain to the NUMA node and CPU set.

Identity comes from one of two providers:

- `vllm-platform-pci` uses the platform contracts
  `get_all_gpu_pci_bus_ids()` and `device_id_to_physical_device_id()`.
- `iluvatar-runtime-pci` joins the platform's `get_device_uuid()` with a
  host-wide UUID-to-BDF inventory from the runtime utility. It is the fallback
  when the platform does not expose PCI BDFs.

`auto` prefers the platform provider and falls back to the runtime inventory.

## Validation and Failure Behavior

All visible devices are validated as one batch; a partial mapping is never
committed. The result is written to `parallel_config.numa_bind_nodes` as a
single transaction with a rollback path, and an inherited marker is revalidated
in each spawned child against its local rank.

Failures split by mode: `auto` logs `decision=skip` and starts without
additional binding (or delegates to the framework's CPU binding when the user
set `--numa-bind-cpus`); `strict` raises an `AffinityIntegrationError` carrying
the discovery error code. Invalid native results never silently become generic
results.

## Diagnostics

`kpaffinity-topology` prints the resolved mapping without importing the model
runtime:

```bash
kpaffinity-topology --platform
```

## Relationship to the Platform Contract

The plugin is a stop-gap. The durable fix is the platform topology contract
proposed in [RFC #70013](https://github.com/vllm-project/vllm/issues/70013),
where a platform returns the ordered mapping directly and no plugin is needed.
