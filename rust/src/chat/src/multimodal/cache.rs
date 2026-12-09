// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prepare multimodal items using the SHM processor cache.

use std::collections::{HashMap, hash_map::Entry};
use std::num::NonZeroUsize;

use itertools::izip;

use super::media::MediaItem;
use super::{MmCacheItem, MmProcessorCache};
use crate::error::Result;

/// Resolve each item of one modality from the cache, in request order,
/// computing only the misses.
pub(super) async fn prepare_media(
    items: Vec<MediaItem>,
    mm_cache: Option<&MmProcessorCache>,
    compute: impl AsyncFnOnce(Vec<MediaItem>) -> Result<Vec<MmCacheItem>>,
) -> Result<Vec<MmCacheItem>> {
    let Some(cache) = mm_cache else {
        return compute(items).await;
    };
    let count = items.len();
    let mut slots = vec![None; count];
    let mut pending = Vec::new();
    let mut positions: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut content_misses = HashMap::<String, usize>::new();
    for (index, item) in items.into_iter().enumerate() {
        if let Some(entry) = cache.get_cached(&item.key) {
            slots[index] = Some(entry);
            continue;
        }
        // A client UUID can name different media within the same cold batch.
        if count > 1 && item.key.starts_with("content:") {
            match content_misses.entry(item.key.clone()) {
                Entry::Occupied(entry) => {
                    let (_, duplicates) = &mut positions[*entry.get()];
                    duplicates.push(index);
                    continue;
                }
                Entry::Vacant(entry) => {
                    entry.insert(pending.len());
                }
            }
        }
        pending.push(item);
        positions.push((index, Vec::new()));
    }

    if !pending.is_empty() {
        let keys = pending.iter().map(|item| item.key.clone()).collect::<Vec<_>>();
        let computed = compute(pending).await?;
        for ((first, duplicates), key, entry) in izip!(positions, keys, computed) {
            let occurrences = NonZeroUsize::MIN.saturating_add(duplicates.len());
            let entry = cache.put_or_inline(&key, entry, occurrences);
            for index in duplicates {
                slots[index] = Some(entry.clone());
            }
            slots[first] = Some(entry);
        }
    }
    Ok(slots.into_iter().map(|slot| slot.expect("one result per media item")).collect())
}
