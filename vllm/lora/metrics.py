# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from prometheus_client import Gauge, Histogram

from vllm.config.lora import LoRAConfig
from vllm.logger import init_logger
from vllm.lora.load_event import LoRALoadEvent
from vllm.v1.metrics.prometheus import (
    PresenceGauge,
    ProcessLocalPresenceGaugeCollector,
)
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.metrics.utils import PromMetric, create_metric_per_engine

logger = init_logger(__name__)


class LoRAProm:
    """Record LoRA adapter metrics in Prometheus."""

    _gauge_cls = Gauge
    _histogram_cls = Histogram
    _presence_gauge_cls: type[PresenceGauge] = ProcessLocalPresenceGaugeCollector

    def __init__(
        self,
        lora_config: LoRAConfig | None,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        self.per_engine_labelvalues = per_engine_labelvalues
        self.gauge_lora_info: Gauge | None = None
        self.lora_adapter_loaded: PresenceGauge | None = None
        self.histogram_lora_load_seconds: dict[tuple[int, str], Histogram] = {}
        self.gauge_lora_gpu_adapters: dict[int, PromMetric] = {}
        self.gauge_lora_cpu_adapters: dict[int, PromMetric] = {}

        if lora_config is None:
            return

        if len(per_engine_labelvalues) > 1:
            logger.warning(
                "vllm:lora_requests_info prometheus metrics may be "
                "incorrect/misleading with data parallel deployments."
            )

        self.labelname_max_lora = "max_lora"
        self.labelname_waiting_lora_adapters = "waiting_lora_adapters"
        self.labelname_running_lora_adapters = "running_lora_adapters"
        self.max_lora = lora_config.max_loras
        self.gauge_lora_info = self._gauge_cls(
            name="vllm:lora_requests_info",
            documentation=(
                "Running stats on lora requests. "
                "DEPRECATED: encodes adapter names into comma-separated "
                "label values; superseded by vllm:lora_adapter_loaded, "
                "vllm:num_gpu_loaded_lora_adapters and "
                "vllm:num_cpu_loaded_lora_adapters."
            ),
            multiprocess_mode="sum",
            labelnames=[
                self.labelname_max_lora,
                self.labelname_waiting_lora_adapters,
                self.labelname_running_lora_adapters,
            ],
        )

        def lora_gauge(name: str, documentation: str) -> dict[int, PromMetric]:
            gauge = self._gauge_cls(
                name=name,
                documentation=documentation,
                multiprocess_mode="mostrecent",
                labelnames=labelnames,
            )
            return create_metric_per_engine(gauge, per_engine_labelvalues)

        self.gauge_lora_gpu_adapters = lora_gauge(
            "vllm:num_gpu_loaded_lora_adapters",
            "Number of LoRA adapters loaded into GPU slots.",
        )
        self.gauge_lora_cpu_adapters = lora_gauge(
            "vllm:num_cpu_loaded_lora_adapters",
            "Number of LoRA adapters resident in the worker's CPU "
            "cache (superset of the GPU-loaded set).",
        )
        for gauge in lora_gauge(
            "vllm:max_gpu_lora_adapters", "Number of GPU LoRA slots (max_loras)."
        ).values():
            gauge.set(lora_config.max_loras)
        for gauge in lora_gauge(
            "vllm:max_cpu_lora_adapters",
            "Number of CPU cache LoRA slots (max_cpu_loras).",
        ).values():
            gauge.set(lora_config.max_cpu_loras)

        self.lora_adapter_loaded = self._presence_gauge_cls(
            name="vllm:lora_adapter_loaded",
            documentation=(
                "Whether a LoRA adapter is loaded in the worker's adapter "
                "caches. The series exists (value 1) while the adapter is "
                "resident; 'level' is 'gpu' when the adapter is active in "
                "a GPU slot and 'cpu' when it is only in the host cache. "
                "'rank' is the adapter's LoRA rank."
            ),
            labelnames=labelnames + ["adapter_name", "level", "pinned", "rank"],
        )

        histogram_lora_load_seconds = self._histogram_cls(
            name="vllm:lora_adapter_load_seconds",
            documentation=(
                "Histogram of LoRA adapter transition time on the worker "
                "in seconds. 'transition' is 'load' for a read from disk "
                "into the CPU cache and 'activate' for the host time to "
                "start the copy from the CPU cache into a GPU slot; the "
                "copy itself runs asynchronously and is not included."
            ),
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            labelnames=labelnames + ["transition"],
        )
        self.histogram_lora_load_seconds = {
            (idx, transition): histogram_lora_load_seconds.labels(
                *labelvalues, transition
            )
            for transition in ("load", "activate")
            for idx, labelvalues in per_engine_labelvalues.items()
        }

    def observe_scheduler_stats(self, scheduler_stats: SchedulerStats) -> None:
        if self.gauge_lora_info is None:
            return
        running_lora_adapters = ",".join(scheduler_stats.running_lora_adapters.keys())
        waiting_lora_adapters = ",".join(scheduler_stats.waiting_lora_adapters.keys())
        lora_info_labels = {
            self.labelname_running_lora_adapters: running_lora_adapters,
            self.labelname_waiting_lora_adapters: waiting_lora_adapters,
            self.labelname_max_lora: self.max_lora,
        }
        self.gauge_lora_info.labels(**lora_info_labels).set_to_current_time()

    def observe_load_event(self, event: LoRALoadEvent, engine_idx: int = 0) -> None:
        if self.lora_adapter_loaded is None:
            return
        for timing in event.load_times:
            self.histogram_lora_load_seconds[engine_idx, timing.transition].observe(
                timing.seconds
            )
        self.gauge_lora_gpu_adapters[engine_idx].set(len(event.gpu_adapters))
        self.gauge_lora_cpu_adapters[engine_idx].set(len(event.cpu_adapters))

        model_name, engine_label = self.per_engine_labelvalues[engine_idx]
        gpu_adapters = set(event.gpu_adapters)
        pinned_adapters = set(event.pinned_adapters)
        series: set[tuple[str, ...]] = {
            (
                str(model_name),
                str(engine_label),
                adapter_name,
                "gpu" if adapter_name in gpu_adapters else "cpu",
                str(adapter_name in pinned_adapters).lower(),
                str(event.ranks.get(adapter_name, 0)),
            )
            for adapter_name in event.cpu_adapters
        }
        self.lora_adapter_loaded.set_series(engine_idx, series)
