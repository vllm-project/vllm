// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Authentication of shared-memory handles consumed by Python workers.

use crate::Result;
use crate::ring_buffer::AUTH_SECRET_BYTES;

/// HMAC-SHA256 over `sha256(key) + address_le8 + monotonic_id_le4`,
/// keyed by the secret stored at the start of the shared memory.
pub(super) fn sign(
    secret: &[u8; AUTH_SECRET_BYTES],
    key: &str,
    address: usize,
    monotonic_id: u32,
) -> Result<[u8; 32]> {
    let mut payload = [0; 44];
    payload[32..40].copy_from_slice(&(address as u64).to_le_bytes());
    payload[40..].copy_from_slice(&monotonic_id.to_le_bytes());

    #[cfg(feature = "openssl-auth")]
    {
        use openssl::hash::{MessageDigest, hash};
        use openssl::pkey::PKey;
        use openssl::sign::Signer;

        let digest = MessageDigest::sha256();
        payload[..32].copy_from_slice(&hash(digest, key.as_bytes())?);
        let key = PKey::hmac(secret)?;
        let mut mac = Signer::new(digest, &key)?;
        mac.update(&payload)?;
        let mut signature = [0; 32];
        if mac.sign(&mut signature)? != signature.len() {
            return Err(crate::Error::InvalidSignatureLength);
        }
        Ok(signature)
    }
    #[cfg(not(feature = "openssl-auth"))]
    {
        use hmac::{Hmac, Mac as _};
        use sha2::{Digest as _, Sha256};

        payload[..32].copy_from_slice(&Sha256::digest(key.as_bytes()));
        let mut mac =
            Hmac::<Sha256>::new_from_slice(secret).expect("HMAC accepts keys of any size");
        mac.update(&payload);
        Ok(mac.finalize().into_bytes().into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_matches_python_reader() {
        // SingleWriterShmObjectStorage._make_signature with a fixed segment secret.
        let signature = sign(&[0xab; 32], "image:🐈", 0x0102030405060708, 0x11223344).unwrap();
        assert_eq!(
            signature,
            [
                166, 233, 196, 226, 140, 183, 101, 162, 25, 160, 7, 168, 74, 26, 186, 191, 243,
                245, 2, 148, 247, 50, 158, 189, 58, 28, 200, 44, 145, 213, 201, 240,
            ]
        );
    }
}
