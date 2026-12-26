// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use llm_multimodal::{FrameSampling, ImageFetchConfig, VideoFetchConfig, hasher};
use openssl::hash::{Hasher, MessageDigest};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Digest algorithm for content-addressed multimodal cache entries.
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    strum::AsRefStr,
    strum::EnumString,
    Serialize,
    Deserialize,
)]
#[strum(serialize_all = "lowercase")]
#[serde(rename_all = "lowercase")]
pub enum MmHasherAlgorithm {
    #[default]
    Blake3,
    Sha256,
    Sha512,
}

impl MmHasherAlgorithm {
    /// Whether this was left at the default, for serializing frontend options.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub(super) fn image(self, bytes: &[u8], config: &ImageFetchConfig) -> Result<String> {
        if self == Self::Blake3 {
            return Ok(hasher::hash_image_with_transparency(
                bytes,
                config.max_long_side_pixel,
                config.transparency,
            ));
        }
        self.hash(&[
            b"image",
            bytes,
            &config.max_long_side_pixel.unwrap_or_default().to_le_bytes(),
            config.transparency.as_str().as_bytes(),
        ])
    }

    pub(super) fn video(self, bytes: &[u8], config: &VideoFetchConfig) -> Result<String> {
        if self == Self::Blake3 {
            return Ok(hasher::hash_video_with_sampling(
                bytes,
                config.sample_fps,
                config.max_long_side_pixel,
                config.sampling,
            ));
        }
        let (sampling, first, second) = match config.sampling {
            FrameSampling::Even => (b"even".as_slice(), 0, 0),
            FrameSampling::Interval => (b"interval".as_slice(), 0, 0),
            FrameSampling::EvenRounded => (b"even-rounded".as_slice(), 0, 0),
            FrameSampling::UpTo { max_frames } => (b"up-to".as_slice(), max_frames, 0),
            FrameSampling::UpToThenRate {
                max_frames,
                rate_max_frames,
            } => (b"up-to-then-rate".as_slice(), max_frames, rate_max_frames),
            FrameSampling::RateWalk {
                max_frames,
                temporal_patch_size,
            } => (b"rate-walk".as_slice(), max_frames, temporal_patch_size),
            FrameSampling::TemporalGroups {
                frame_factor,
                max_frames,
            } => (b"temporal-groups".as_slice(), frame_factor, max_frames),
            FrameSampling::SteppedGroups {
                temporal_patch_size,
                max_frames,
            } => (
                b"stepped-groups".as_slice(),
                temporal_patch_size,
                max_frames,
            ),
        };
        self.hash(&[
            b"video",
            bytes,
            &config.sample_fps.to_le_bytes(),
            &config.max_long_side_pixel.unwrap_or_default().to_le_bytes(),
            &(config.min_frames as u64).to_le_bytes(),
            &(config.max_frames as u64).to_le_bytes(),
            sampling,
            &(first as u64).to_le_bytes(),
            &(second as u64).to_le_bytes(),
        ])
    }

    pub(super) fn audio(self, bytes: &[u8]) -> Result<String> {
        if self == Self::Blake3 {
            return Ok(hasher::hash_audio(bytes));
        }
        self.hash(&[b"audio", bytes])
    }

    /// Align the decoded media's identity with the frontend cache lookup.
    /// A caller-supplied UUID takes its own path through the cache.
    pub(super) fn apply_content_hash(self, key: &str, decoded_hash: &mut String) {
        if let Some(hash) = key.strip_prefix("content:") {
            if self == Self::Blake3 {
                debug_assert_eq!(decoded_hash, hash);
            } else {
                hash.clone_into(decoded_hash);
            }
        }
    }

    fn hash(self, fields: &[&[u8]]) -> Result<String> {
        let (name, digest) = match self {
            Self::Sha256 => ("sha256", MessageDigest::sha256()),
            Self::Sha512 => ("sha512", MessageDigest::sha512()),
            Self::Blake3 => unreachable!("BLAKE3 uses the existing multimodal hasher"),
        };
        let mut hasher = Hasher::new(digest).map_err(Error::MediaHash)?;
        hasher.update(b"vllm.media.v1").map_err(Error::MediaHash)?;
        for field in fields {
            // Length prefixes distinguish bytes appended to the media from
            // changes to settings that follow the media in the key.
            hasher.update(&(field.len() as u64).to_le_bytes()).map_err(Error::MediaHash)?;
            hasher.update(field).map_err(Error::MediaHash)?;
        }
        let digest = hasher.finish().map_err(Error::MediaHash)?;
        Ok(format!("{name}:{}", hex::encode(digest)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_cache_keys_use_versioned_framing_and_distinct_algorithms() {
        assert_eq!(
            MmHasherAlgorithm::Sha256.audio(b"abc").unwrap(),
            "sha256:e2f52c09a6a5944ebce8f2e2a6afb19e7c76fb33022b8788f504c2d1d1f6c2ea"
        );
        assert_eq!(
            MmHasherAlgorithm::Sha512.audio(b"abc").unwrap(),
            concat!(
                "sha512:f1edca677261073e95a674c96f466892089b8500ed2b44c34a4c66af51326990d",
                "b919a6820883a872b679d3d733184b06e643bede5b025f322627a240cdfbfa1"
            )
        );
        assert_eq!(
            MmHasherAlgorithm::default().audio(b"abc").unwrap(),
            hasher::hash_audio(b"abc")
        );
    }
}
