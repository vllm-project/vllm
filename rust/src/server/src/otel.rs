// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! OpenTelemetry trace-exporter bootstrap: a gRPC OTLP exporter (plaintext
//! `http://` by default, TLS with system trust roots for `https://`) feeding a
//! batch span processor on a `TracerProvider` tagged with the `vllm.*` resource
//! attributes. No span is emitted here; this module only stands up the provider
//! and flushes it on shutdown.

use std::borrow::Cow;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use opentelemetry::KeyValue;
use opentelemetry_otlp::{SpanExporter, WithExportConfig, WithTonicConfig};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tokio::time::Instant;
use tonic::transport::ClientTlsConfig;
use tracing::{info, warn};

use crate::config::ObservabilityConfig;

/// Env var selecting the OTLP transport.
const OTEL_TRACES_PROTOCOL_ENV: &str = "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL";

/// Instrumenting-module name set on every span's resource.
const INSTRUMENTING_MODULE_NAME: &str = "vllm.llm_engine";

/// Minimum flush budget, so a span buffered right before shutdown survives even
/// when `shutdown_timeout` is 0 (the default).
const MIN_FLUSH: Duration = Duration::from_secs(3);

/// Validate the OTLP transport selected by the environment, failing closed.
pub(crate) fn validate_protocol_env() -> Result<()> {
    validate_protocol(std::env::var(OTEL_TRACES_PROTOCOL_ENV).ok().as_deref())
}

/// Validate an OTLP transport value, failing closed. Only gRPC is wired;
/// `http/protobuf` is recognized but unimplemented, anything else rejected.
fn validate_protocol(protocol: Option<&str>) -> Result<()> {
    match protocol {
        None | Some("") | Some("grpc") => Ok(()),
        Some("http/protobuf") => bail!(
            "OTLP protocol 'http/protobuf' is not implemented in the Rust frontend yet; \
             use 'grpc' (the default) via {OTEL_TRACES_PROTOCOL_ENV}"
        ),
        Some(other) => bail!("unsupported OTLP protocol '{other}' is configured"),
    }
}

/// Validate the OTLP endpoint before startup, so an unsupported scheme fails
/// closed instead of silently failing to export later.
pub(crate) fn validate_endpoint(endpoint: &str) -> Result<()> {
    let endpoint = endpoint.trim();
    if endpoint.is_empty() {
        bail!("OTLP traces endpoint must not be empty");
    }
    let rest = match endpoint.split_once("://") {
        Some((scheme, rest)) => {
            if !scheme.eq_ignore_ascii_case("http")
                && !scheme.eq_ignore_ascii_case("https")
                && !scheme.eq_ignore_ascii_case("grpc")
            {
                bail!(
                    "unsupported OTLP traces endpoint scheme '{scheme}'; use http://, https://, or grpc://"
                );
            }
            rest
        }
        // Scheme-less `host:port` is normalized to `http://` below.
        None => endpoint,
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = authority.rsplit_once(':').map_or(authority, |(host, _)| host);
    if host.trim().is_empty() {
        bail!("OTLP traces endpoint '{endpoint}' is missing a host");
    }
    Ok(())
}

/// Default a scheme-less endpoint to plaintext `http://`, so a bare `host:port`
/// is accepted. `grpc://` is accepted as an alias for plaintext gRPC (as used by
/// vLLM's OpenTelemetry examples) and mapped to `http://`, the URI scheme tonic
/// expects.
fn normalize_endpoint(endpoint: &str) -> Cow<'_, str> {
    let endpoint = endpoint.trim();
    if let Some((scheme, rest)) = endpoint.split_once("://") {
        if scheme.eq_ignore_ascii_case("grpc") {
            Cow::Owned(format!("http://{rest}"))
        } else {
            Cow::Borrowed(endpoint)
        }
    } else {
        Cow::Owned(format!("http://{endpoint}"))
    }
}

fn is_https_endpoint(endpoint: &str) -> bool {
    endpoint
        .split_once("://")
        .is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("https"))
}

/// Build the `Resource` carrying the same `vllm.*` attributes Python's
/// `init_otel_tracer` sets.
fn build_resource() -> Resource {
    Resource::builder()
        .with_attributes([
            KeyValue::new("vllm.instrumenting_module_name", INSTRUMENTING_MODULE_NAME),
            KeyValue::new("vllm.process_id", std::process::id().to_string()),
        ])
        .build()
}

/// Build the OTLP trace provider and register it globally; returns the flush
/// handle, or `None` when no endpoint is set. Protocol is assumed already validated.
pub(crate) fn init_tracer_provider(obs: &ObservabilityConfig) -> Result<Option<SdkTracerProvider>> {
    let Some(endpoint) = obs.otlp_traces_endpoint.as_deref() else {
        return Ok(None);
    };

    let endpoint_url = normalize_endpoint(endpoint);
    let mut tonic_builder =
        SpanExporter::builder().with_tonic().with_endpoint(endpoint_url.as_ref());
    if is_https_endpoint(&endpoint_url) {
        // `SpanExporter::builder().with_tonic()` passes a bare `ClientTlsConfig`
        // to tonic, which has no trust roots of its own. Attach the system trust
        // store explicitly so `https://` endpoints verify certificates.
        tonic_builder = tonic_builder.with_tls_config(ClientTlsConfig::new().with_native_roots());
    }
    let exporter = tonic_builder.build().context("failed to build OTLP gRPC span exporter")?;

    let provider = SdkTracerProvider::builder()
        .with_resource(build_resource())
        .with_batch_exporter(exporter)
        .build();

    opentelemetry::global::set_tracer_provider(provider.clone());
    info!(endpoint = %endpoint_url, "OpenTelemetry trace exporter initialized (gRPC)");
    Ok(Some(provider))
}

/// Flush and shut down the provider before `deadline` (floored by `MIN_FLUSH`), so
/// a span buffered right before shutdown still ships. The calls block, so they run
/// on a blocking task.
pub(crate) async fn shutdown_provider(provider: SdkTracerProvider, deadline: Instant) {
    let budget = deadline.saturating_duration_since(Instant::now()).max(MIN_FLUSH);
    let flush = tokio::task::spawn_blocking(move || {
        // `shutdown_with_timeout` flushes and shuts down the provider under one
        // budget; bare `shutdown()` would use its own 5s default on top of a
        // separate `force_flush()`.
        if let Err(error) = provider.shutdown_with_timeout(budget) {
            warn!(%error, "failed to flush/shut down OpenTelemetry provider");
        }
    });
    if tokio::time::timeout(budget, flush).await.is_err() {
        warn!(
            ?budget,
            "OpenTelemetry flush did not finish within the shutdown budget"
        );
    }
}

#[cfg(test)]
mod tests {
    use opentelemetry::Key;

    use super::{
        INSTRUMENTING_MODULE_NAME, ObservabilityConfig, build_resource, init_tracer_provider,
        is_https_endpoint, normalize_endpoint, validate_endpoint, validate_protocol,
    };

    #[test]
    fn no_provider_when_tracing_disabled() {
        assert!(init_tracer_provider(&ObservabilityConfig::default()).unwrap().is_none());
    }

    #[test]
    fn endpoint_gets_a_scheme_only_when_missing() {
        assert_eq!(
            normalize_endpoint("localhost:4317"),
            "http://localhost:4317"
        );
        assert_eq!(normalize_endpoint("http://x:4317"), "http://x:4317");
        assert_eq!(normalize_endpoint("https://x:4317"), "https://x:4317");
        assert_eq!(normalize_endpoint("grpc://x:4317"), "http://x:4317");
        assert_eq!(normalize_endpoint("GRPC://x:4317"), "http://x:4317");
    }

    #[test]
    fn https_scheme_is_detected_case_insensitively() {
        assert!(is_https_endpoint("https://x:4317"));
        assert!(is_https_endpoint("HTTPS://x:4317"));
        assert!(!is_https_endpoint("http://x:4317"));
        assert!(!is_https_endpoint("x:4317"));
    }

    /// `normalize_endpoint` accepts `https://`, but that is only meaningful if
    /// the exporter can actually be built with TLS enabled and roots attached.
    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial]
    async fn https_endpoint_builds_exporter() {
        let obs = ObservabilityConfig {
            otlp_traces_endpoint: Some("https://localhost:4317".to_string()),
            collect_detailed_traces: None,
        };
        let provider = init_tracer_provider(&obs).unwrap().expect("provider initialized");
        super::shutdown_provider(provider, tokio::time::Instant::now()).await;
    }

    /// Documented vLLM setup passes a `grpc://` endpoint; it must build as
    /// plaintext gRPC after normalization to `http://`.
    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial]
    async fn grpc_endpoint_builds_exporter() {
        let obs = ObservabilityConfig {
            otlp_traces_endpoint: Some("grpc://localhost:4317".to_string()),
            collect_detailed_traces: None,
        };
        let provider = init_tracer_provider(&obs).unwrap().expect("provider initialized");
        super::shutdown_provider(provider, tokio::time::Instant::now()).await;
    }

    #[test]
    fn endpoint_scheme_is_validated() {
        validate_endpoint("localhost:4317").unwrap();
        validate_endpoint("http://localhost:4317").unwrap();
        validate_endpoint("https://collector.example:4317").unwrap();
        validate_endpoint("HTTPS://collector.example:4317").unwrap();
        validate_endpoint("grpc://collector.example:4317").unwrap();
        validate_endpoint("GRPC://collector.example:4317").unwrap();
        validate_endpoint("grpcs://collector.example:4317").unwrap_err();
        validate_endpoint("ftp://collector.example:4317").unwrap_err();
        validate_endpoint("https://").unwrap_err();
        validate_endpoint("http://:4317").unwrap_err();
        validate_endpoint("grpc://:4317").unwrap_err();
        validate_endpoint(":4317").unwrap_err();
        validate_endpoint("   ").unwrap_err();
    }

    #[test]
    fn protocol_defaults_and_grpc_are_accepted() {
        validate_protocol(None).unwrap();
        validate_protocol(Some("")).unwrap();
        validate_protocol(Some("grpc")).unwrap();
    }

    #[test]
    fn http_protobuf_fails_closed_with_guidance() {
        let err = validate_protocol(Some("http/protobuf")).unwrap_err().to_string();
        assert!(err.contains("not implemented"), "{err}");
    }

    #[test]
    fn unknown_protocol_is_rejected() {
        let err = validate_protocol(Some("carrier-pigeon")).unwrap_err().to_string();
        assert!(err.contains("unsupported OTLP protocol"), "{err}");
    }

    #[test]
    fn resource_carries_vllm_attributes() {
        let resource = build_resource();
        assert_eq!(
            resource
                .get(&Key::from_static_str("vllm.instrumenting_module_name"))
                .map(|value| value.to_string())
                .as_deref(),
            Some(INSTRUMENTING_MODULE_NAME)
        );
        let process_id = std::process::id().to_string();
        assert_eq!(
            resource
                .get(&Key::from_static_str("vllm.process_id"))
                .map(|value| value.to_string())
                .as_deref(),
            Some(process_id.as_str())
        );
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use std::time::Duration;

    use opentelemetry::global;
    use opentelemetry::trace::Tracer as _;
    use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::{
        TraceService, TraceServiceServer,
    };
    use opentelemetry_proto::tonic::collector::trace::v1::{
        ExportTraceServiceRequest, ExportTraceServiceResponse,
    };
    use tokio::sync::mpsc;
    use tokio::time::Instant;
    use tonic::transport::server::TcpIncoming;
    use tonic::{Request, Response, Status};

    use super::{ObservabilityConfig, init_tracer_provider, shutdown_provider};

    /// In-process OTLP gRPC collector that forwards each export over a channel for
    /// assertions.
    struct FakeCollector {
        exports: mpsc::UnboundedSender<ExportTraceServiceRequest>,
    }

    #[tonic::async_trait]
    impl TraceService for FakeCollector {
        async fn export(
            &self,
            request: Request<ExportTraceServiceRequest>,
        ) -> Result<Response<ExportTraceServiceResponse>, Status> {
            let _ = self.exports.send(request.into_inner());
            Ok(Response::new(ExportTraceServiceResponse::default()))
        }
    }

    /// The shutdown flush delivers a buffered span with the `vllm.*` resource attrs.
    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial]
    async fn shutdown_flush_delivers_a_buffered_span_to_the_collector() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let server = tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(TraceServiceServer::new(FakeCollector { exports: tx }))
                .serve_with_incoming(TcpIncoming::from(listener))
                .await
        });

        let obs = ObservabilityConfig {
            otlp_traces_endpoint: Some(format!("http://{addr}")),
            collect_detailed_traces: None,
        };
        let provider = init_tracer_provider(&obs).unwrap().expect("provider initialized");

        // Emit and end a span but do not flush it; the shutdown flush must deliver it.
        drop(global::tracer("test").start("llm_request"));

        shutdown_provider(provider, Instant::now() + Duration::from_secs(10)).await;

        let export = tokio::time::timeout(Duration::from_secs(10), rx.recv())
            .await
            .expect("collector received an export within the budget")
            .expect("export payload present");
        let resource = export.resource_spans[0].resource.as_ref().expect("resource present");
        let keys: Vec<&str> = resource.attributes.iter().map(|kv| kv.key.as_str()).collect();
        assert!(keys.contains(&"vllm.instrumenting_module_name"), "{keys:?}");
        assert!(keys.contains(&"vllm.process_id"), "{keys:?}");

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial]
    async fn shutdown_flush_returns_within_budget_when_endpoint_is_unreachable() {
        let obs = ObservabilityConfig {
            // Reserved port 1: connection is refused.
            otlp_traces_endpoint: Some("http://127.0.0.1:1".to_string()),
            collect_detailed_traces: None,
        };
        let provider = init_tracer_provider(&obs).unwrap().expect("provider initialized");
        drop(global::tracer("test").start("llm_request"));

        let start = Instant::now();
        shutdown_provider(provider, start + Duration::from_secs(2)).await;
        assert!(
            start.elapsed() < Duration::from_secs(9),
            "flush must not hang"
        );
    }
}
