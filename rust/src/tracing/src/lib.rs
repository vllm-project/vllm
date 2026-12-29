// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared tracing subscriber and log formatting for vLLM Rust binaries.

mod json;
pub mod timing;

use std::io::IsTerminal as _;
use std::str::FromStr;
use std::{env, fmt, process};

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use time::UtcOffset;
use time::macros::format_description;
use tracing::level_filters::LevelFilter;
use tracing::subscriber::DefaultGuard;
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::filter::Targets;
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

impl FromStr for LogStream {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ext://sys.stdout" => Ok(Self::Stdout),
            "ext://sys.stderr" => Ok(Self::Stderr),
            _ => Err("expected `ext://sys.stdout` or `ext://sys.stderr`".to_string()),
        }
    }
}

impl LogStream {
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
}

/// Python's `VLLM_LOGGING_COLOR`: whether text logs are colored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogColor {
    /// Colored on a terminal, or under `FORCE_COLOR`.
    Auto,
    Never,
    /// Colored unless `NO_COLOR` is set.
    Always,
}

impl FromStr for LogColor {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "0" => Ok(Self::Never),
            "1" => Ok(Self::Always),
            _ => Err("expected `auto`, `0` or `1`".to_string()),
        }
    }
}

/// How a process logs. As command-line arguments, the defaults that the
/// environment sets, through the variables Python reads.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct LogConfig {
    /// Log level, one of Python's level names.
    #[arg(
        id = "logging_level",
        long = "logging-level",
        hide = true,
        env = "VLLM_LOGGING_LEVEL",
        default_value = "INFO"
    )]
    pub level: LogLevel,
    #[arg(skip)]
    pub formatter: LogFormatter,
    /// Where logs are written, `ext://sys.stdout` or `ext://sys.stderr`.
    #[arg(
        id = "logging_stream",
        long = "logging-stream",
        hide = true,
        env = "VLLM_LOGGING_STREAM",
        default_value = "ext://sys.stdout"
    )]
    pub stream: LogStream,
    /// Whether text logs are colored: `auto` for only on a terminal, `0` for
    /// never, `1` for always. `NO_COLOR` and `FORCE_COLOR` apply as in Python.
    #[arg(
        id = "logging_color",
        long = "logging-color",
        hide = true,
        env = "VLLM_LOGGING_COLOR",
        default_value = "auto"
    )]
    pub color: LogColor,
    /// Text put before every text log line.
    #[arg(
        id = "logging_prefix",
        long = "logging-prefix",
        hide = true,
        env = "VLLM_LOGGING_PREFIX",
        default_value = ""
    )]
    pub prefix: String,
}

/// Install the process-wide vLLM-style tracing subscriber.
pub fn init_tracing(process_label: &str, config: LogConfig) {
    let _ = tracing_subscriber::registry()
        .with(vllm_fmt_layer(process_label, config))
        .try_init();
}

/// Install a vLLM-style tracing subscriber on the current thread until the
/// guard drops, so that events emitted while the command line is parsed are
/// not lost. The user's logging settings are not known yet, so its own are
/// fixed: `INFO` text lines on stderr, where usage errors go too.
pub fn set_default_tracing(process_label: &str) -> DefaultGuard {
    let config = LogConfig {
        level: LogLevel::Info,
        formatter: LogFormatter::Text,
        stream: LogStream::Stderr,
        color: LogColor::Auto,
        prefix: String::new(),
    };
    tracing_subscriber::registry()
        .with(vllm_fmt_layer(process_label, config))
        .set_default()
}

/// Install the process-wide vLLM-style tracing subscriber, with an
/// additional layer (e.g. the multimodal preprocessing timing collector).
pub fn init_tracing_with<L>(process_label: &str, config: LogConfig, layer: L)
where
    L: Layer<Registry> + Send + Sync + 'static,
{
    let _ = tracing_subscriber::registry()
        .with(layer)
        .with(vllm_fmt_layer(process_label, config))
        .try_init();
}

/// The vLLM-style fmt layer filtered by `config.level` / `RUST_LOG`.
fn vllm_fmt_layer<S>(
    process_label: &str,
    config: LogConfig,
) -> Box<dyn Layer<S> + Send + Sync + 'static>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    let LogConfig {
        level,
        formatter,
        stream,
        color,
        prefix,
    } = config;
    let filter = build_targets_filter(level, env::var("RUST_LOG").ok().as_deref());
    let layer = tracing_subscriber::fmt::layer().with_writer(stream.make_writer());

    match formatter {
        LogFormatter::Text => layer
            .with_ansi(use_color(
                color,
                env_flag("NO_COLOR"),
                env_flag("FORCE_COLOR"),
                stream.is_terminal(),
            ))
            .event_format(VllmEventFormatter::new(process_label, prefix))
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

/// Whether the environment variable `name` is set to anything but `0`, as
/// Python reads `NO_COLOR` and `FORCE_COLOR`.
fn env_flag(name: &str) -> bool {
    env::var_os(name).is_some_and(|value| value != "0")
}

/// Whether text logs are colored, by Python's `_use_color` rules for the
/// stream they are written to.
fn use_color(color: LogColor, no_color: bool, force_color: bool, is_terminal: bool) -> bool {
    match color {
        _ if no_color => false,
        LogColor::Never => false,
        LogColor::Always => true,
        LogColor::Auto => force_color || is_terminal,
    }
}

/// Build the CLI log filter by merging the vLLM-style default level with
/// Rust-style target overrides.
///
/// Precedence:
/// - Start from `log_level` as the default level for all targets.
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
    fn new(process_label: &str, logging_prefix: String) -> Self {
        Self {
            logging_prefix,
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
        let formatter = VllmEventFormatter::new("Bench", String::new());

        assert_eq!(formatter.prefix, format!("(Bench pid={})", process::id()));
    }

    #[test]
    fn use_color_follows_python_rules() {
        // (color, no_color, force_color, is_terminal)
        assert!(use_color(LogColor::Auto, false, false, true));
        assert!(!use_color(LogColor::Auto, false, false, false));
        assert!(use_color(LogColor::Auto, false, true, false));
        assert!(!use_color(LogColor::Never, false, true, true));
        assert!(use_color(LogColor::Always, false, false, false));
        assert!(!use_color(LogColor::Always, true, true, true));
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
}
