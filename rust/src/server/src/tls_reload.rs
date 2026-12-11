// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Hot-reload of the TLS certificate material (`--enable-ssl-refresh`), mirroring
//! Python's `SSLCertRefresher`: when the cert/key/CA files change on disk, new
//! handshakes serve the new material without a restart.
//!
//! OpenSSL's [`SslContext`] is immutable once built, so a change rebuilds it and
//! swaps it into a [`ReloadableTls`] cell read per handshake; in-flight
//! connections keep the context they negotiated with.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context as _, Result};
use arc_swap::ArcSwap;
use notify::{PollWatcher, RecursiveMode, Watcher as _};
use openssl::ssl::SslContext;
use thiserror_ext::AsReport as _;
use tls_listener::AsyncTls;
use tokio::io::{AsyncRead, AsyncWrite};
use tracing::{info, warn};

use crate::config::TlsConfig;
use crate::tls;

/// How often the certificate files are re-read. Rotations land well ahead of
/// expiry, and a Kubernetes Secret update itself takes up to a minute to reach
/// the pod, so a few seconds of delay costs nothing.
const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// A swappable OpenSSL context: the acceptor reads the current context per
/// handshake, so a reloader can install a rebuilt one at runtime.
#[derive(Clone)]
pub(crate) struct ReloadableTls(Arc<ArcSwap<SslContext>>);

impl ReloadableTls {
    pub(crate) fn new(context: SslContext) -> Self {
        Self(Arc::new(ArcSwap::from_pointee(context)))
    }

    fn store(&self, context: SslContext) {
        self.0.store(Arc::new(context));
    }

    /// The context new handshakes use.
    #[cfg(test)]
    pub(crate) fn current(&self) -> Arc<SslContext> {
        self.0.load_full()
    }
}

/// Delegate to the crate's own `SslContext` acceptor. `accept` snapshots the
/// context into a fresh `Ssl` and returns an owned future, so the loaded handle
/// may drop.
impl<C> AsyncTls<C> for ReloadableTls
where
    C: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    type Stream = tokio_openssl::SslStream<C>;
    type Error = openssl::ssl::Error;
    type AcceptFuture = <SslContext as AsyncTls<C>>::AcceptFuture;

    fn accept(&self, conn: C) -> Self::AcceptFuture {
        self.0.load_full().accept(conn)
    }
}

/// The TLS acceptors of one server: the HTTP listener's and, when the server
/// also serves gRPC, the gRPC listener's (same material, ALPN `h2`). With
/// [`TlsConfig::enable_ssl_refresh`], a watcher keeps both current with the
/// certificate files until this is dropped.
pub(crate) struct ServerTls {
    pub(crate) http: ReloadableTls,
    pub(crate) grpc: Option<ReloadableTls>,
    _watcher: Option<PollWatcher>,
}

impl ServerTls {
    /// Build the contexts once, up front, so a bad cert/key fails fast, and
    /// start watching the files right away, so a rotation while the model
    /// loads is not missed.
    pub(crate) fn build(tls: &TlsConfig, grpc: bool) -> Result<Self> {
        Self::build_with_poll_interval(tls, grpc, POLL_INTERVAL)
    }

    pub(crate) fn build_with_poll_interval(
        tls: &TlsConfig,
        grpc: bool,
        poll_interval: Duration,
    ) -> Result<Self> {
        let http = ReloadableTls::new(tls::build_server_config(tls)?);
        let grpc = grpc
            .then(|| tls::build_grpc_server_config(tls))
            .transpose()?
            .map(ReloadableTls::new);
        let watcher = tls
            .enable_ssl_refresh
            .then(|| watch(tls, &http, grpc.as_ref(), poll_interval))
            .transpose()?;
        Ok(Self {
            http,
            grpc,
            _watcher: watcher,
        })
    }
}

/// Poll the certificate files and rebuild the contexts whenever one changes.
///
/// Polling compares each file's contents, read through its path, with the
/// previous poll, rather than subscribing to inotify events: a read is not a
/// change (every reload reads the files), other files in the directory do not
/// count, and a symlink re-pointed anywhere on the path (the Kubernetes
/// `..data` swap, or a symlinked directory) is followed on the next poll.
fn watch(
    tls: &TlsConfig,
    http: &ReloadableTls,
    grpc: Option<&ReloadableTls>,
    poll_interval: Duration,
) -> Result<PollWatcher> {
    let handler = {
        let (tls, http, grpc) = (tls.clone(), http.clone(), grpc.cloned());
        move |event: notify::Result<notify::Event>| match event {
            Ok(event) => match reload(&tls, &http, grpc.as_ref()) {
                Ok(()) => info!(files = ?event.paths, "Reloaded SSL certificate chain"),
                Err(err) => warn!(
                    error = %format_args!("{err:#}"),
                    "SSL certificate reload failed; keeping the current certificate"
                ),
            },
            Err(err) => {
                warn!(error = %err.as_report(), "SSL certificate watcher reported an error")
            }
        }
    };
    let config = notify::Config::default()
        .with_poll_interval(poll_interval)
        .with_compare_contents(true);
    let mut watcher =
        PollWatcher::new(handler, config).context("failed to start the SSL certificate watcher")?;

    // The files the contexts are built from: the cert chain, the key when it
    // is a separate file, and the CA when client certificates are verified.
    let files: Vec<&str> = [
        tls.cert_file.as_deref(),
        tls.key_file.as_deref(),
        tls.ca_certs.as_deref().filter(|_| tls.cert_reqs != 0),
    ]
    .into_iter()
    .flatten()
    .collect();
    for file in &files {
        watcher
            .watch(Path::new(file), RecursiveMode::NonRecursive)
            .with_context(|| format!("failed to watch SSL certificate file {file:?}"))?;
    }
    info!(?files, "watching SSL certificate files for changes");
    Ok(watcher)
}

/// Rebuild the active TLS context(s) and swap them in, all-or-nothing: if any
/// rebuild fails (a partial or malformed write), keep the current certificate,
/// never serving a half-updated pair.
pub(crate) fn reload(
    tls: &TlsConfig,
    http: &ReloadableTls,
    grpc: Option<&ReloadableTls>,
) -> Result<()> {
    let http_context = tls::build_server_config(tls)?;
    let grpc_context = grpc.map(|_| tls::build_grpc_server_config(tls)).transpose()?;

    http.store(http_context);
    if let (Some(cell), Some(context)) = (grpc, grpc_context) {
        cell.store(context);
    }
    Ok(())
}
