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
    fn current(&self) -> Arc<SslContext> {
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

    fn build_with_poll_interval(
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

#[cfg(test)]
mod tests {
    use axum::Router;
    use axum::routing::get;
    use openssl::x509::X509;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::config::HttpListenerMode;
    use crate::listener::{Listener, MaybeTlsListener};
    use crate::serve_connections;
    use crate::tls::tests::{TEST_TIMEOUTS, TestCerts, connect_tls, server_tls};

    /// Poll interval for the watcher tests, so a rotation is seen quickly.
    const TEST_POLL_INTERVAL: Duration = Duration::from_millis(50);

    /// Serve a trivial HTTPS router whose certificate is read from `cell`, so a test
    /// can reload the cell and observe the change on a fresh connection.
    async fn spawn_reloadable_server(cell: ReloadableTls) -> (String, CancellationToken) {
        let listener = Listener::bind(
            "test",
            &HttpListenerMode::BindTcp {
                host: "127.0.0.1".to_string(),
                port: 0,
            },
        )
        .await
        .expect("bind listener");
        let addr = listener.local_addr_display().expect("local addr");
        let app = Router::new().route("/health", get(|| async { "ok" }));
        let shutdown = CancellationToken::new();
        let server_shutdown = shutdown.clone();
        tokio::spawn(async move {
            let listener = MaybeTlsListener::tls(listener, cell);
            let _ = serve_connections(
                listener,
                app,
                server_shutdown.cancelled_owned(),
                TEST_TIMEOUTS,
            )
            .await;
        });
        (addr, shutdown)
    }

    /// DER of the leaf certificate the server presents on a fresh handshake, used to
    /// detect (or rule out) a hot-reload swap.
    async fn served_cert_der(certs: &TestCerts, addr: &str) -> Vec<u8> {
        let stream = connect_tls(certs, addr, None).await.expect("tls connect");
        stream
            .ssl()
            .peer_certificate()
            .expect("peer certificate")
            .to_der()
            .expect("cert der")
    }

    /// DER of the leaf (first) certificate of a PEM chain file.
    fn leaf_der(path: impl AsRef<std::path::Path>) -> Vec<u8> {
        let pem = std::fs::read(path).expect("read cert");
        X509::stack_from_pem(&pem).expect("parse cert")[0].to_der().expect("cert der")
    }

    /// Overwrite the server cert+key fixtures with a different, still CA-trusted
    /// certificate (the "chain" leaf, signed by an intermediate).
    fn rotate_cert_files(certs: &TestCerts) {
        std::fs::copy(certs.path("server_chain.pem"), certs.path("server.pem"))
            .expect("rotate cert");
        std::fs::copy(certs.path("server_chain.key"), certs.path("server.key"))
            .expect("rotate key");
    }

    /// Build `tls`'s contexts with refresh on and a fast-polling watcher.
    fn watched_tls(tls: TlsConfig, grpc: bool) -> ServerTls {
        let tls = TlsConfig {
            enable_ssl_refresh: true,
            ..tls
        };
        ServerTls::build_with_poll_interval(&tls, grpc, TEST_POLL_INTERVAL).expect("build TLS")
    }

    /// Wait (bounded) for the watcher to swap `cell` away from `before`.
    async fn swapped(cell: &ReloadableTls, before: &Arc<SslContext>) -> bool {
        for _ in 0..100 {
            tokio::time::sleep(TEST_POLL_INTERVAL).await;
            if !Arc::ptr_eq(&cell.current(), before) {
                return true;
            }
        }
        false
    }

    /// Copy the `cert`/`key` fixtures into `dir` as `tls.crt`/`tls.key`, the
    /// file names of a Kubernetes TLS Secret.
    fn write_secret_dir(certs: &TestCerts, dir: &std::path::Path, cert: &str, key: &str) {
        std::fs::create_dir(dir).expect("mkdir");
        std::fs::copy(certs.path(cert), dir.join("tls.crt")).expect("copy cert");
        std::fs::copy(certs.path(key), dir.join("tls.key")).expect("copy key");
    }

    /// Atomically re-point the symlink `link` at `target`, as Kubernetes does.
    fn swap_symlink(link: &std::path::Path, target: &str) {
        let staged = link.with_file_name("staged-link");
        std::os::unix::fs::symlink(target, &staged).expect("stage link");
        std::fs::rename(&staged, link).expect("atomic swap");
    }

    /// TLS config serving `tls.crt`/`tls.key` under `dir`.
    fn secret_tls(dir: &std::path::Path) -> TlsConfig {
        let file = |name: &str| Some(dir.join(name).to_str().expect("utf-8").to_string());
        TlsConfig {
            cert_file: file("tls.crt"),
            key_file: file("tls.key"),
            ca_certs: None,
            cert_reqs: 0,
            ciphers: None,
            enable_ssl_refresh: true,
        }
    }

    #[tokio::test]
    async fn reload_serves_the_new_certificate() {
        let certs = TestCerts::generate();
        let tls = server_tls(&certs, 0);
        let cell = ReloadableTls::new(tls::build_server_config(&tls).expect("build context"));
        let (addr, shutdown) = spawn_reloadable_server(cell.clone()).await;
        let before = served_cert_der(&certs, &addr).await;

        rotate_cert_files(&certs);
        reload(&tls, &cell, None).expect("reload");

        assert_ne!(
            served_cert_der(&certs, &addr).await,
            before,
            "reload did not swap the certificate"
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn reload_keeps_the_current_certificate_on_a_bad_write() {
        let certs = TestCerts::generate();
        let tls = server_tls(&certs, 0);
        let cell = ReloadableTls::new(tls::build_server_config(&tls).expect("build context"));
        let (addr, shutdown) = spawn_reloadable_server(cell.clone()).await;
        let before = served_cert_der(&certs, &addr).await;

        // A truncated / half-written cert must not clear the live certificate.
        std::fs::write(
            certs.path("server.pem"),
            b"-----BEGIN CERTIFICATE-----\nnope\n",
        )
        .expect("write partial cert");
        assert!(reload(&tls, &cell, None).is_err());

        assert_eq!(
            served_cert_der(&certs, &addr).await,
            before,
            "a bad write must keep the old cert"
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn watcher_reloads_both_listeners_once_per_rotation() {
        let certs = TestCerts::generate();
        let server = watched_tls(server_tls(&certs, 0), true);
        let grpc = server.grpc.clone().expect("gRPC context");
        let (http_before, grpc_before) = (server.http.current(), grpc.current());

        // Rotate before anything serves, as a rotation while the model loads would.
        rotate_cert_files(&certs);
        assert!(
            swapped(&server.http, &http_before).await,
            "HTTP context was not reloaded"
        );
        assert!(
            swapped(&grpc, &grpc_before).await,
            "gRPC context was not reloaded"
        );

        // A reload reads the files, which must not count as another change.
        tokio::time::sleep(TEST_POLL_INTERVAL * 5).await;
        let reloaded = server.http.current();
        tokio::time::sleep(TEST_POLL_INTERVAL * 10).await;
        assert!(
            Arc::ptr_eq(&reloaded, &server.http.current()),
            "watcher kept reloading after the rotation"
        );

        let (addr, shutdown) = spawn_reloadable_server(server.http.clone()).await;
        assert_eq!(
            served_cert_der(&certs, &addr).await,
            leaf_der(certs.path("server_chain.pem"))
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn watcher_reloads_across_atomic_symlink_swap() {
        let certs = TestCerts::generate();
        let mount = tempfile::tempdir().expect("tempdir");
        let root = mount.path();

        // A Kubernetes Secret volume: the leaf names link through `..data`, which
        // a rotation atomically re-points at a new timestamped directory.
        //   <root>/..v1/{tls.crt,tls.key}   real cert files
        //   <root>/..data   -> ..v1
        //   <root>/tls.crt  -> ..data/tls.crt
        //   <root>/tls.key  -> ..data/tls.key
        write_secret_dir(&certs, &root.join("..v1"), "server.pem", "server.key");
        std::os::unix::fs::symlink("..v1", root.join("..data")).expect("..data");
        std::os::unix::fs::symlink("..data/tls.crt", root.join("tls.crt")).expect("tls.crt link");
        std::os::unix::fs::symlink("..data/tls.key", root.join("tls.key")).expect("tls.key link");
        let server = watched_tls(secret_tls(root), false);
        let before = server.http.current();

        write_secret_dir(
            &certs,
            &root.join("..v2"),
            "server_chain.pem",
            "server_chain.key",
        );
        swap_symlink(&root.join("..data"), "..v2");
        std::fs::remove_dir_all(root.join("..v1")).expect("remove ..v1");

        assert!(
            swapped(&server.http, &before).await,
            "watcher did not reload after the symlink swap"
        );
        let (addr, shutdown) = spawn_reloadable_server(server.http.clone()).await;
        assert_eq!(
            served_cert_der(&certs, &addr).await,
            leaf_der(certs.path("server_chain.pem"))
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn watcher_follows_a_swapped_symlinked_directory() {
        let certs = TestCerts::generate();
        let mount = tempfile::tempdir().expect("tempdir");
        let root = mount.path();

        // The configured paths go through a symlinked directory, re-pointed while
        // the old target stays in place:
        //   <root>/v1/{tls.crt,tls.key}, <root>/current -> v1
        write_secret_dir(&certs, &root.join("v1"), "server.pem", "server.key");
        std::os::unix::fs::symlink("v1", root.join("current")).expect("current");
        let server = watched_tls(secret_tls(&root.join("current")), false);
        let before = server.http.current();

        write_secret_dir(
            &certs,
            &root.join("v2"),
            "server_chain.pem",
            "server_chain.key",
        );
        swap_symlink(&root.join("current"), "v2");

        assert!(
            swapped(&server.http, &before).await,
            "watcher did not follow the re-pointed directory"
        );
    }
}
