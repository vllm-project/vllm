// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixDatagram;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail};

const POLICY_FD_ENV: &str = "_VLLM_INTERNAL_DIRECT_ENGINE_FD";
const GRACE_BYTES: usize = size_of::<f64>();

/// Offer a direct launch to Python without changing the CLI used by older wheels.
/// Hold the second socket open until the command has spawned.
pub(super) fn offer(command: &mut Command) -> Result<(UnixDatagram, UnixDatagram)> {
    use std::os::unix::process::CommandExt as _;

    let (parent, child) = UnixDatagram::pair().context("creating direct engine policy channel")?;
    parent.set_nonblocking(true)?;
    let fd = child.as_raw_fd();
    command.env(POLICY_FD_ENV, fd.to_string());
    // Clear CLOEXEC only in this child. Both sockets remain CLOEXEC in Rust.
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok((parent, child))
}

/// Extend the remaining budget by Python's immediate-abort cleanup grace.
/// Python sends no datagram when it selects the process manager.
pub(super) fn shutdown_timeout(
    policy: &UnixDatagram,
    remaining: Duration,
) -> Result<Option<Duration>> {
    let mut message = [0; GRACE_BYTES + 1];
    match policy.recv(&mut message) {
        Ok(GRACE_BYTES) => {}
        Ok(_) => bail!("invalid direct engine shutdown policy length"),
        // macOS reports a reset after a peer closes without sending a policy.
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::ConnectionReset
            ) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error).context("reading direct engine shutdown policy"),
    }
    let [payload @ .., _] = message;
    // A negative worker grace from the environment means an immediate deadline.
    let seconds = f64::from_be_bytes(payload);
    let grace = Duration::try_from_secs_f64(if seconds < 0.0 { 0.0 } else { seconds })
        .context("invalid direct engine shutdown grace")?;
    Ok(Some(remaining.max(grace)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_policy_uses_remaining_budget_or_abort_grace() {
        let (parent, child) = UnixDatagram::pair().unwrap();
        parent.set_nonblocking(true).unwrap();
        let remaining = Duration::from_secs(2);
        assert_eq!(shutdown_timeout(&parent, remaining).unwrap(), None);

        child.send(&0.0_f64.to_be_bytes()).unwrap();
        assert_eq!(
            shutdown_timeout(&parent, remaining).unwrap(),
            Some(remaining)
        );

        child.send(&(-1.0_f64).to_be_bytes()).unwrap();
        assert_eq!(
            shutdown_timeout(&parent, Duration::ZERO).unwrap(),
            Some(Duration::ZERO)
        );

        child.send(&1.0_f64.to_be_bytes()).unwrap();
        drop(child);
        assert_eq!(
            shutdown_timeout(&parent, Duration::ZERO).unwrap(),
            Some(Duration::from_secs(1))
        );
        assert_eq!(shutdown_timeout(&parent, remaining).unwrap(), None);
    }
}
