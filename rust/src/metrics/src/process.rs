// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Standard Prometheus process metrics read from `/proc`.
//!
//! The Python frontend exports these through the default `prometheus_client`
//! registry. Series names, types and help text follow its `ProcessCollector`:
//! <https://github.com/prometheus/client_python/blob/v0.26.0/prometheus_client/process_collector.py>

use std::fmt;
use std::fs;

use prometheus_client::collector::Collector;
use prometheus_client::encoding::{DescriptorEncoder, EncodeMetric};
use prometheus_client::metrics::counter::ConstCounter;
use prometheus_client::metrics::gauge::ConstGauge;
use prometheus_client::registry::Registry;
use rustix::process::{Resource, getrlimit};

/// Collects CPU time, memory, start time and file descriptor usage of the
/// current process on each scrape.
#[derive(Debug)]
pub(crate) struct ProcessCollector {
    /// System boot time in seconds since the Unix epoch.
    boot_time: f64,
    /// `SC_CLK_TCK`, the unit of the CPU and start times in `/proc/self/stat`.
    clock_ticks: f64,
    /// Page size in bytes, the unit of the resident set size in
    /// `/proc/self/statm`.
    page_size: u64,
}

impl ProcessCollector {
    /// Register the collector, unless `/proc/stat` cannot provide the boot
    /// time, in which case no process series are exported.
    pub(crate) fn register(registry: &mut Registry) {
        let Some(boot_time) = read_boot_time() else {
            return;
        };
        registry.register_collector(Box::new(Self {
            boot_time,
            clock_ticks: rustix::param::clock_ticks_per_second() as f64,
            page_size: rustix::param::page_size() as u64,
        }));
    }
}

impl Collector for ProcessCollector {
    fn encode(&self, mut encoder: DescriptorEncoder) -> fmt::Result {
        // A series whose source cannot be read is left out of this scrape
        // rather than failing the whole `/metrics` response.
        if let Some(stat) = ProcStat::read() {
            encode_metric(
                &mut encoder,
                "process_virtual_memory_bytes",
                "Virtual memory size in bytes.",
                ConstGauge::new(stat.vsize),
            )?;
            encode_metric(
                &mut encoder,
                "process_start_time_seconds",
                "Start time of the process since unix epoch in seconds.",
                ConstGauge::new(self.boot_time + stat.start_time as f64 / self.clock_ticks),
            )?;
            // `prometheus-client` appends the `_total` suffix to counters.
            encode_metric(
                &mut encoder,
                "process_cpu_seconds",
                "Total user and system CPU time spent in seconds.",
                ConstCounter::new((stat.utime + stat.stime) as f64 / self.clock_ticks),
            )?;
        }
        if let Some(resident_pages) = read_resident_pages() {
            encode_metric(
                &mut encoder,
                "process_resident_memory_bytes",
                "Resident memory size in bytes.",
                ConstGauge::new(resident_pages * self.page_size),
            )?;
        }
        if let Ok(fds) = fs::read_dir("/proc/self/fd") {
            encode_metric(
                &mut encoder,
                "process_open_fds",
                "Number of open file descriptors.",
                ConstGauge::new(fds.count() as u64),
            )?;
        }
        if let Some(max_fds) = getrlimit(Resource::Nofile).current {
            encode_metric(
                &mut encoder,
                "process_max_fds",
                "Maximum number of open file descriptors.",
                ConstGauge::new(max_fds),
            )?;
        }
        Ok(())
    }
}

/// Encode one unlabeled metric with its descriptor.
fn encode_metric(
    encoder: &mut DescriptorEncoder,
    name: &str,
    help: &str,
    metric: impl EncodeMetric,
) -> fmt::Result {
    let metric_encoder = encoder.encode_descriptor(name, help, None, metric.metric_type())?;
    metric.encode(metric_encoder)
}

/// Read the `btime` line of `/proc/stat`.
fn read_boot_time() -> Option<f64> {
    let stat = fs::read_to_string("/proc/stat").ok()?;
    let btime = stat.lines().find_map(|line| line.strip_prefix("btime "))?;
    btime.trim().parse().ok()
}

/// Read the resident set size in pages from `/proc/self/statm`.
///
/// The `rss` field of `/proc/self/stat`, which `prometheus_client` reads, misses
/// updates still batched in per-CPU counters. With many CPUs and 64 KiB pages it
/// can read 0.
fn read_resident_pages() -> Option<u64> {
    let statm = fs::read_to_string("/proc/self/statm").ok()?;
    statm.split_ascii_whitespace().nth(1)?.parse().ok()
}

/// The fields of `/proc/self/stat` this collector reads, in the units of
/// `proc_pid_stat(5)`.
struct ProcStat {
    /// User mode CPU time in clock ticks.
    utime: u64,
    /// Kernel mode CPU time in clock ticks.
    stime: u64,
    /// Time the process started after system boot, in clock ticks.
    start_time: u64,
    /// Virtual memory size in bytes.
    vsize: u64,
}

impl ProcStat {
    fn read() -> Option<Self> {
        let stat = fs::read_to_string("/proc/self/stat").ok()?;
        // Field 2 (`comm`) is parenthesized and may itself contain spaces or
        // `)`, so fields are counted from its last `)`, starting at field 3.
        let (_, rest) = stat.rsplit_once(')')?;
        let fields: Vec<&str> = rest.split_ascii_whitespace().collect();
        let field = |number: usize| fields.get(number - 3)?.parse().ok();
        Some(Self {
            utime: field(14)?,
            stime: field(15)?,
            start_time: field(22)?,
            vsize: field(23)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use expect_test::expect;
    use itertools::Itertools;

    use crate::Metrics;

    #[test]
    fn render_includes_process_metrics() {
        let rendered = Metrics::new().render().unwrap();
        let lines = rendered
            .lines()
            .filter(|line| {
                line.starts_with("process_")
                    || line.starts_with("# HELP process_")
                    || line.starts_with("# TYPE process_")
            })
            .collect_vec();

        // Values vary per run; snapshot descriptors and sample names only.
        let shape = lines
            .iter()
            .map(|line| match line.split_once(' ') {
                Some((name, _)) if !line.starts_with('#') => name,
                _ => line,
            })
            .join("\n");
        expect![[r#"
            # HELP process_virtual_memory_bytes Virtual memory size in bytes.
            # TYPE process_virtual_memory_bytes gauge
            process_virtual_memory_bytes
            # HELP process_start_time_seconds Start time of the process since unix epoch in seconds.
            # TYPE process_start_time_seconds gauge
            process_start_time_seconds
            # HELP process_cpu_seconds Total user and system CPU time spent in seconds.
            # TYPE process_cpu_seconds counter
            process_cpu_seconds_total
            # HELP process_resident_memory_bytes Resident memory size in bytes.
            # TYPE process_resident_memory_bytes gauge
            process_resident_memory_bytes
            # HELP process_open_fds Number of open file descriptors.
            # TYPE process_open_fds gauge
            process_open_fds
            # HELP process_max_fds Maximum number of open file descriptors.
            # TYPE process_max_fds gauge
            process_max_fds"#]]
        .assert_eq(&shape);

        let value = |name: &str| -> f64 {
            let value = lines.iter().find_map(|line| line.strip_prefix(name)?.strip_prefix(' '));
            value.unwrap().parse().unwrap()
        };
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
        let start_time = value("process_start_time_seconds");
        assert!(
            start_time <= now + 1.0 && now - start_time < 600.0,
            "start time {start_time} is not within the last 10 minutes of {now}"
        );
        for name in [
            "process_virtual_memory_bytes",
            "process_resident_memory_bytes",
            "process_open_fds",
            "process_max_fds",
        ] {
            assert!(value(name) > 0.0, "{name} is not positive");
        }
        assert!(value("process_resident_memory_bytes") < value("process_virtual_memory_bytes"));
    }
}
