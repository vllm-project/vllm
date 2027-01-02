// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared tracing subscriber and log formatting for vLLM Rust binaries.

mod json;
pub mod timing;

use std::io::{IsTerminal as _, Write};
use std::str::FromStr;
use std::sync::{Mutex, PoisonError};
use std::{env, fmt, process};

use serde::{Deserialize, Serialize};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use time::UtcOffset;
use time::macros::format_description;
use tracing::level_filters::LevelFilter;
use tracing::subscriber::DefaultGuard;
use tracing::{Event, Level, Subscriber};
use tracing_appender::non_blocking::{ErrorCounter, NonBlocking, NonBlockingBuilder, WorkerGuard};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::fmt::format::{FormatEvent, FormatFields, Writer};
use tracing_subscriber::fmt::time::FormatTime;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::fmt::{FmtContext, FormattedFields};
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt as _;
use tracing_subscriber::{Layer, Registry};

use crate::json::{JsonFields, VllmJsonEventFormatter};

const CYAN: &str = "\x1b[0;36m";
const GREY: &str = "\x1b[90m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const WHITE: &str = "\x1b[37m";
const RESET: &str = "\x1b[0m";

/// A compile-time `time` format description, as `format_description!` builds.
pub(crate) type TimeFormat = &'static [time::format_description::FormatItem<'static>];

/// Python vLLM's text `datefmt`, `%m-%d %H:%M:%S`.
const VLLM_TIME_FORMAT: TimeFormat = format_description!("[month]-[day] [hour]:[minute]:[second]");

/// Python's logging level names, as `--log-level`, `--logging-config` and
/// `VLLM_LOGGING_LEVEL` spell them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, SerializeDisplay, DeserializeFromStr)]
pub enum LogLevel {
    Critical,
    Error,
    Warning,
    Info,
    Debug,
    Notset,
}

impl LogLevel {
    /// The level from `VLLM_LOGGING_LEVEL`, `INFO` when it is unset or invalid.
    pub fn from_env() -> Self {
        Self::from_env_value(env::var("VLLM_LOGGING_LEVEL").ok().as_deref())
    }

    fn from_env_value(value: Option<&str>) -> Self {
        value.and_then(|value| value.parse().ok()).unwrap_or(Self::Info)
    }

    /// The Python level name, which Python's `--log-level` choices accept.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Critical => "CRITICAL",
            Self::Error => "ERROR",
            Self::Warning => "WARNING",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
            Self::Notset => "NOTSET",
        }
    }
}

/// Case-insensitive, with Python logging's `WARN` and `FATAL` aliases.
impl FromStr for LogLevel {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_uppercase().as_str() {
            "CRITICAL" | "FATAL" => Ok(Self::Critical),
            "ERROR" => Ok(Self::Error),
            "WARNING" | "WARN" => Ok(Self::Warning),
            "INFO" => Ok(Self::Info),
            "DEBUG" => Ok(Self::Debug),
            "NOTSET" => Ok(Self::Notset),
            _ => Err(format!(
                "`{value}` is not a log level; expected one of CRITICAL, ERROR, WARNING, INFO, \
                 DEBUG, NOTSET"
            )),
        }
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<LogLevel> for LevelFilter {
    fn from(level: LogLevel) -> Self {
        match level {
            LogLevel::Critical | LogLevel::Error => LevelFilter::ERROR,
            LogLevel::Warning => LevelFilter::WARN,
            LogLevel::Info => LevelFilter::INFO,
            LogLevel::Debug => LevelFilter::DEBUG,
            // Python's `vllm` logger at NOTSET defers to the root logger,
            // which is at WARNING unless something else configures it.
            LogLevel::Notset => LevelFilter::WARN,
        }
    }
}

/// Python's `LoggingConfig.formatter`: vLLM's text lines, or one JSON object
/// per line with the keys of Python's `pythonjsonlogger` formatter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LogFormatter {
    #[default]
    Text,
    Json,
}

/// Python's `VLLM_LOGGING_STREAM`: where logs are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogStream {
    Stdout,
    Stderr,
}

impl LogStream {
    /// The stream from `VLLM_LOGGING_STREAM`, stdout unless it names stderr.
    pub fn from_env() -> Self {
        match env::var("VLLM_LOGGING_STREAM").as_deref() {
            Ok("ext://sys.stderr") => Self::Stderr,
            _ => Self::Stdout,
        }
    }

    fn is_terminal(self) -> bool {
        match self {
            Self::Stdout => std::io::stdout().is_terminal(),
            Self::Stderr => std::io::stderr().is_terminal(),
        }
    }

    fn make_writer(self) -> BoxMakeWriter {
        match self {
            Self::Stdout => BoxMakeWriter::new(std::io::stdout),
            Self::Stderr => BoxMakeWriter::new(std::io::stderr),
        }
    }

    /// The stream as the sink of a background writer.
    fn sink(self) -> Box<dyn Write + Send> {
        match self {
            Self::Stdout => Box::new(std::io::stdout()),
            Self::Stderr => Box::new(std::io::stderr()),
        }
    }
}

/// Background writer of the process-wide subscriber: its guard and the count
/// of lines it dropped. It stays here until [`flush_tracing`] takes it, which
/// writes out the lines still queued.
static LOG_WRITER: Mutex<Option<(WorkerGuard, ErrorCounter)>> = Mutex::new(None);

/// Install the process-wide vLLM-style tracing subscriber at `log_level`.
///
/// Log lines are written to `stream` by a background thread; call
/// [`flush_tracing`] before the process exits so queued lines are not lost.
pub fn init_tracing(
    process_label: &str,
    log_level: LogLevel,
    formatter: LogFormatter,
    stream: LogStream,
) {
    let (writer, guard) = non_blocking_writer(stream.sink());
    let dropped = writer.error_counter();
    let installed = install_global(tracing_subscriber::registry().with(vllm_fmt_layer(
        process_label,
        log_level,
        formatter,
        writer,
        stream.is_terminal(),
    )));
    keep_log_writer(installed, guard, dropped);
}

/// Install the vLLM-style tracing subscriber at `log_level` on the current
/// thread until the guard drops, for events emitted before the process-wide
/// level and formatter are known.
pub fn set_default_tracing(process_label: &str, log_level: LogLevel) -> DefaultGuard {
    tracing_subscriber::registry()
        .with({
            let stream = LogStream::from_env();
            vllm_fmt_layer(
                process_label,
                log_level,
                LogFormatter::Text,
                stream.make_writer(),
                stream.is_terminal(),
            )
        })
        .set_default()
}

/// Install the process-wide vLLM-style tracing subscriber, with an
/// additional layer (e.g. the multimodal preprocessing timing collector).
///
/// Like [`init_tracing`], call [`flush_tracing`] before the process exits.
pub fn init_tracing_with<L>(process_label: &str, log_level: LogLevel, layer: L)
where
    L: Layer<Registry> + Send + Sync + 'static,
{
    let stream = LogStream::from_env();
    let (writer, guard) = non_blocking_writer(stream.sink());
    let dropped = writer.error_counter();
    let installed = install_global(tracing_subscriber::registry().with(layer).with(
        vllm_fmt_layer(
            process_label,
            log_level,
            LogFormatter::Text,
            writer,
            stream.is_terminal(),
        ),
    ));
    keep_log_writer(installed, guard, dropped);
}

/// Install `subscriber` as the global default and forward `log` records to it,
/// as `try_init` does. Return whether the subscriber was installed.
///
/// `try_init` also fails when only the `log` bridge was already set, which
/// `set_default` does (`vllm-rs` calls [`set_default_tracing`] while parsing
/// the CLI), even though the subscriber itself was installed. The background
/// writer must keep running in that case.
fn install_global<S>(subscriber: S) -> bool
where
    S: Subscriber + Send + Sync + 'static,
{
    let installed = tracing::subscriber::set_global_default(subscriber).is_ok();
    let _ = tracing_log::LogTracer::builder()
        .with_max_level(tracing_log::AsLog::as_log(&LevelFilter::current()))
        .init();
    installed
}
/// Write out the log lines still queued for the log stream and stop the background
/// writer. Later log lines are dropped, so call this only right before exit.
///
/// If the queue overflowed while the process ran, this reports how many lines
/// were dropped.
pub fn flush_tracing() {
    let writer = LOG_WRITER.lock().unwrap_or_else(PoisonError::into_inner).take();
    finish_log_writer(writer);
}

/// Like [`flush_tracing`], for the panic hook: it must not wait on a lock the
/// panicking thread may already hold.
#[cfg(panic = "abort")]
fn flush_tracing_on_panic() {
    let writer = match LOG_WRITER.try_lock() {
        Ok(mut writer) => writer.take(),
        Err(std::sync::TryLockError::Poisoned(writer)) => writer.into_inner().take(),
        Err(std::sync::TryLockError::WouldBlock) => None,
    };
    finish_log_writer(writer);
}

/// Drop the writer's guard, which writes out the queued lines (it waits about
/// a second at most), then report lines dropped while the queue was full.
fn finish_log_writer(writer: Option<(WorkerGuard, ErrorCounter)>) {
    let Some((guard, dropped)) = writer else {
        return;
    };
    drop(guard);
    let dropped = dropped.dropped_lines();
    if dropped > 0 {
        eprintln!("{dropped} log lines were dropped because the log stream could not keep up");
    }
}

/// Keep a newly installed subscriber's writer. When a subscriber was already
/// installed, the new writer was never used and its guard drops here, leaving
/// the installed subscriber's writer running.
///
/// With `panic = "abort"` (the vLLM release and dev profiles) a panic ends the
/// process before `main` returns, so a panic hook writes out the queued lines
/// first; they are often the ones that explain the panic.
fn keep_log_writer(installed: bool, guard: WorkerGuard, dropped: ErrorCounter) {
    if !installed {
        return;
    }
    *LOG_WRITER.lock().unwrap_or_else(PoisonError::into_inner) = Some((guard, dropped));
    #[cfg(panic = "abort")]
    {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            flush_tracing_on_panic();
            default_hook(info);
        }));
    }
}

/// Return a writer that hands each formatted log line to a background thread,
/// which writes it to `sink`.
///
/// Logging must never block a Tokio worker. The log stream (stdout or stderr)
/// is usually a pipe (to the Python supervisor, a container runtime, or a log
/// shipper); when its reader stalls, a direct write blocks the thread that
/// logs. Every worker of the HTTP runtime logs (the access log alone writes one
/// line per request), so a stall of a few seconds would freeze all requests,
/// `/health` and the periodic stats logger until the pipe drains. The queue is lossy: when it is full, new lines
/// are dropped instead of waiting.
fn non_blocking_writer<W: Write + Send + 'static>(sink: W) -> (NonBlocking, WorkerGuard) {
    NonBlockingBuilder::default()
        .lossy(true)
        .thread_name("vllm-log-writer")
        .finish(sink)
}

/// The vLLM-style fmt layer filtered by `log_level` / `RUST_LOG`.
///
/// `is_terminal` says whether the stream behind `writer` is a terminal, for
/// the color rules.
fn vllm_fmt_layer<S, W>(
    process_label: &str,
    log_level: LogLevel,
    formatter: LogFormatter,
    writer: W,
    is_terminal: bool,
) -> Box<dyn Layer<S> + Send + Sync + 'static>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
    W: for<'writer> MakeWriter<'writer> + Send + Sync + 'static,
{
    let filter = build_targets_filter(log_level, env::var("RUST_LOG").ok().as_deref());
    let layer = tracing_subscriber::fmt::layer().with_writer(writer);

    match formatter {
        LogFormatter::Text => layer
            .with_ansi(use_color(|name| env::var(name).ok(), is_terminal))
            .event_format(VllmEventFormatter::new(process_label))
            .with_filter(filter)
            .boxed(),
        LogFormatter::Json => layer
            .with_ansi(false)
            .fmt_fields(JsonFields)
            .event_format(VllmJsonEventFormatter::new(process_label))
            .with_filter(filter)
            .boxed(),
    }
}

/// Whether text logs are colored, by Python's `_use_color` rules for the
/// stream they are written to.
fn use_color(var: impl Fn(&str) -> Option<String>, is_terminal: bool) -> bool {
    let is_set = |name| var(name).is_some_and(|value| value != "0");
    let logging_color = var("VLLM_LOGGING_COLOR");
    if is_set("NO_COLOR") || logging_color.as_deref() == Some("0") {
        return false;
    }
    logging_color.as_deref() == Some("1") || is_set("FORCE_COLOR") || is_terminal
}

/// Build the CLI log filter by merging the vLLM-style default level with
/// Rust-style target overrides.
///
/// Precedence:
/// - Start from `log_level` (by default `VLLM_LOGGING_LEVEL`) as the default level for all
///   targets.
/// - If `RUST_LOG` contains a global default level such as `warn`, it overrides `log_level`.
/// - Any explicit target directives in `RUST_LOG`, such as `hyper=info`, override whichever default
///   level is active for those targets only.
fn build_targets_filter(log_level: LogLevel, rust_log: Option<&str>) -> Targets {
    let mut filter = Targets::new().with_default(LevelFilter::from(log_level));

    if let Some(rust_log) = rust_log
        && !rust_log.is_empty()
    {
        let rust_log_targets: Targets = rust_log.parse().expect("failed to parse `RUST_LOG`");
        if let Some(default_level) = rust_log_targets.default_level() {
            filter = filter.with_default(default_level);
        }
        filter = filter.with_targets(rust_log_targets);
    }

    filter
}

/// Writes the current local time, as Python's `logging` does, in `format`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VllmLocalTimer {
    local_offset: UtcOffset,
    format: TimeFormat,
}

impl VllmLocalTimer {
    pub(crate) fn new(format: TimeFormat) -> Self {
        let local_offset = UtcOffset::current_local_offset().unwrap_or(UtcOffset::UTC);
        Self {
            local_offset,
            format,
        }
    }
}

impl FormatTime for VllmLocalTimer {
    fn format_time(&self, w: &mut Writer<'_>) -> fmt::Result {
        let now = time::OffsetDateTime::now_utc().to_offset(self.local_offset);
        let formatted = now.format(self.format).map_err(|_| fmt::Error)?;
        w.write_str(&formatted)
    }
}

/// Python's name for `level`, as both formatters write it.
pub(crate) fn level_name(level: &Level) -> &'static str {
    match *level {
        Level::TRACE => "TRACE",
        Level::DEBUG => "DEBUG",
        Level::INFO => "INFO",
        Level::WARN => "WARNING",
        Level::ERROR => "ERROR",
    }
}

#[derive(Debug, Clone)]
struct VllmEventFormatter {
    /// Python's `VLLM_LOGGING_PREFIX`, uncolored before the process prefix.
    logging_prefix: String,
    prefix: String,
    timer: VllmLocalTimer,
}

impl VllmEventFormatter {
    fn new(process_label: &str) -> Self {
        Self {
            logging_prefix: env::var("VLLM_LOGGING_PREFIX").unwrap_or_default(),
            prefix: format!("({process_label} pid={})", process::id()),
            timer: VllmLocalTimer::new(VLLM_TIME_FORMAT),
        }
    }

    fn write_process_prefix(&self, writer: &mut Writer<'_>, ansi: bool) -> fmt::Result {
        writer.write_str(&self.logging_prefix)?;
        write_colored(writer, ansi, Some(CYAN), &self.prefix)?;
        writer.write_char(' ')
    }

    fn write_level(&self, writer: &mut Writer<'_>, level: &Level, ansi: bool) -> fmt::Result {
        let color = match *level {
            Level::TRACE | Level::DEBUG => WHITE,
            Level::INFO => GREEN,
            Level::WARN => YELLOW,
            Level::ERROR => RED,
        };
        write_colored(writer, ansi, Some(color), level_name(level))
    }

    fn write_timestamp(&self, writer: &mut Writer<'_>, ansi: bool) -> fmt::Result {
        if ansi {
            writer.write_str(GREY)?;
        }
        if self.timer.format_time(writer).is_err() {
            writer.write_str("<unknown time>")?;
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        Ok(())
    }

    fn write_location(
        &self,
        writer: &mut Writer<'_>,
        file: Option<&str>,
        line: Option<u32>,
        full_path: bool,
        ansi: bool,
    ) -> fmt::Result {
        let Some(file) = file else {
            return Ok(());
        };
        let file = if full_path {
            file
        } else {
            shorten_file_path(file)
        };
        if ansi {
            writer.write_str(GREY)?;
        }
        match line {
            Some(line) => write!(writer, "[{file}:{line}]")?,
            None => write!(writer, "[{file}]")?,
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        Ok(())
    }

    fn write_scope<S, N>(&self, ctx: &FmtContext<'_, S, N>, writer: &mut Writer<'_>) -> fmt::Result
    where
        S: Subscriber + for<'lookup> LookupSpan<'lookup>,
        N: for<'writer> FormatFields<'writer> + 'static,
    {
        let Some(scope) = ctx.event_scope() else {
            return Ok(());
        };

        let mut seen = false;
        for span in scope.from_root() {
            if seen {
                writer.write_str(":")?;
            }
            seen = true;
            writer.write_str(span.metadata().name())?;

            let ext = span.extensions();
            if let Some(fields) = ext.get::<FormattedFields<N>>()
                && !fields.is_empty()
            {
                write!(writer, "{{{fields}}}")?;
            }
        }

        if seen {
            writer.write_str(": ")?;
        }

        Ok(())
    }
}

impl<S, N> FormatEvent<S, N> for VllmEventFormatter
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
    N: for<'writer> FormatFields<'writer> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let meta = event.metadata();
        let ansi = writer.has_ansi_escapes();

        self.write_process_prefix(&mut writer, ansi)?;
        self.write_level(&mut writer, meta.level(), ansi)?;
        writer.write_char(' ')?;
        self.write_timestamp(&mut writer, ansi)?;
        writer.write_char(' ')?;
        // Use the full file path only when DEBUG (or more verbose) is enabled anywhere,
        // independent of the level of this particular event. Filenames alone are often
        // ambiguous, but full paths are too noisy for normal INFO-level operation.
        let full_path = LevelFilter::current() >= LevelFilter::DEBUG;
        self.write_location(&mut writer, meta.file(), meta.line(), full_path, ansi)?;
        writer.write_char(' ')?;
        self.write_scope(ctx, &mut writer)?;
        ctx.format_fields(writer.by_ref(), event)?;
        writer.write_char('\n')
    }
}

/// Shorten a source file path for log output while preserving enough context
/// for common Rust entrypoint and module filenames.
///
/// - For `mod.rs`, keep the parent directory as `parent/mod.rs`.
/// - For `src/lib.rs` and `src/main.rs`, keep one additional component as `crate/src/lib.rs` or
///   `crate/src/main.rs` when available.
/// - Other files are displayed as just the basename.
fn shorten_file_path(file: &str) -> &str {
    let mut parts = file.rsplit('/');
    let name = parts.next().unwrap_or(file);
    let parent = parts.next();
    let grandparent = parts.next();

    let Some(parent) = parent else {
        return file;
    };

    if name == "mod.rs" {
        return &file[file.len() - parent.len() - 1 - name.len()..];
    }

    if !matches!(name, "lib.rs" | "main.rs") || parent != "src" {
        return name;
    }
    let Some(grandparent) = grandparent else {
        return file;
    };

    &file[file.len() - grandparent.len() - 1 - parent.len() - 1 - name.len()..]
}

fn write_colored(
    writer: &mut Writer<'_>,
    ansi: bool,
    color: Option<&str>,
    text: &str,
) -> fmt::Result {
    if ansi {
        if let Some(color) = color {
            writer.write_str(color)?;
        }
        writer.write_str(text)?;
        if color.is_some() {
            writer.write_str(RESET)?;
        }
        return Ok(());
    }

    writer.write_str(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatter_prefix_uses_process_label() {
        let formatter = VllmEventFormatter::new("Bench");

        assert_eq!(formatter.prefix, format!("(Bench pid={})", process::id()));
    }

    #[test]
    fn use_color_follows_python_rules() {
        let use_color_with = |vars: &[(&str, &str)], is_terminal| {
            use_color(
                |name| {
                    vars.iter().find(|(key, _)| *key == name).map(|(_, value)| value.to_string())
                },
                is_terminal,
            )
        };

        assert!(use_color_with(&[], true));
        assert!(!use_color_with(&[], false));
        assert!(use_color_with(&[("NO_COLOR", "0")], true));
        assert!(!use_color_with(
            &[("VLLM_LOGGING_COLOR", "0"), ("FORCE_COLOR", "1")],
            true
        ));
        assert!(use_color_with(&[("VLLM_LOGGING_COLOR", "1")], false));
        assert!(use_color_with(&[("FORCE_COLOR", "1")], false));
        assert!(!use_color_with(
            &[("VLLM_LOGGING_COLOR", "1"), ("NO_COLOR", "1")],
            true
        ));
    }

    #[test]
    fn rust_log_target_overrides_are_merged_with_vllm_default_level() {
        let filter = build_targets_filter(LogLevel::Debug, Some("hyper=warn,tower=error"));

        assert_eq!(filter.to_string(), "tower=error,hyper=warn,debug");
    }

    #[test]
    fn rust_log_default_level_overrides_vllm_default_level() {
        let filter = build_targets_filter(LogLevel::Debug, Some("warn,hyper=info"));

        assert_eq!(filter.to_string(), "hyper=info,warn");
    }

    #[test]
    fn notset_level_matches_python_root_logger_default() {
        let filter = build_targets_filter(LogLevel::Notset, None);

        assert_eq!(filter.to_string(), "warn");
    }

    #[test]
    fn invalid_vllm_level_falls_back_to_info() {
        assert_eq!(LogLevel::from_env_value(Some("bogus")), LogLevel::Info);
        assert_eq!(LogLevel::from_env_value(None), LogLevel::Info);
        assert_eq!(LogLevel::from_env_value(Some("warn")), LogLevel::Warning);
    }

    #[test]
    fn location_path_uses_filename_for_non_ambiguous_files() {
        assert_eq!(shorten_file_path("src/cmd/src/logging.rs"), "logging.rs");
        assert_eq!(shorten_file_path("src/chat/lib.rs"), "lib.rs");
        assert_eq!(shorten_file_path("src/chat/main.rs"), "main.rs");
        assert_eq!(shorten_file_path("src/chat/src/xmod.rs"), "xmod.rs");
    }

    #[test]
    fn location_path_keeps_more_context_for_common_entrypoint_filenames() {
        assert_eq!(shorten_file_path("src/lib.rs"), "src/lib.rs");
        assert_eq!(shorten_file_path("src/chat/src/lib.rs"), "chat/src/lib.rs");
        assert_eq!(shorten_file_path("src/cmd/src/main.rs"), "cmd/src/main.rs");
        assert_eq!(shorten_file_path("mod.rs"), "mod.rs");
        assert_eq!(shorten_file_path("src/chat/src/tool/mod.rs"), "tool/mod.rs");
    }

    /// A sink whose writes block until the test releases it, like a pipe whose
    /// reader has stopped.
    struct StalledSink(std::sync::mpsc::Receiver<()>);

    impl Write for StalledSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let _ = self.0.recv();
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn logging_does_not_block_when_the_sink_stalls() {
        let (release, stalled) = std::sync::mpsc::channel();
        let (writer, guard) = non_blocking_writer(StalledSink(stalled));
        let dropped = writer.error_counter();
        let subscriber = tracing_subscriber::registry().with(vllm_fmt_layer(
            "Test",
            LogLevel::Info,
            LogFormatter::Text,
            writer,
            false,
        ));

        // Far more lines than the queue holds: a blocking writer hangs on the
        // first event; a lossy one drops the overflow and returns.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            tracing::subscriber::with_default(subscriber, || {
                for i in 0..200_000 {
                    tracing::info!(i, "log line");
                }
            });
            let _ = done_tx.send(());
        });
        let finished = done_rx.recv_timeout(std::time::Duration::from_secs(30));

        drop(release);
        drop(guard);
        assert!(finished.is_ok(), "logging blocked on a stalled sink");
        assert!(
            dropped.dropped_lines() > 0,
            "the full queue should drop lines"
        );
    }
}
