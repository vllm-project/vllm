// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::ffi::CStr;
use std::sync::LazyLock;

const VERSION_SLOT_LEN: usize = 128;

/// The slot that `tools/build_rust.py --stamp` fills after linking, so a
/// cached binary can take a new version without relinking. The value is a
/// NUL-terminated string, empty until stamped.
#[repr(C)]
struct VersionSlot {
    magic: [u8; 24],
    value: [u8; VERSION_SLOT_LEN],
}

#[used]
static VERSION_SLOT: VersionSlot = VersionSlot {
    magic: *b"@@VLLM_RS_VERSION_SLOT@@",
    value: [0; VERSION_SLOT_LEN],
};

/// The version supplied at compile time. Direct Cargo builds fall back to the
/// internal crate version.
const COMPILED_VERSION: &str = match option_env!("VLLM_RS_BUILD_VERSION") {
    Some(version) => version,
    None => env!("CARGO_PKG_VERSION"),
};

static VERSION: LazyLock<String> = LazyLock::new(|| {
    // SAFETY: `VERSION_SLOT` is a valid, aligned static. The read is volatile
    // so the optimizer cannot fold in the unstamped contents.
    let value = unsafe { std::ptr::read_volatile(&raw const VERSION_SLOT.value) };
    let stamped = CStr::from_bytes_until_nul(&value)
        .expect("the stamped version is NUL-terminated")
        .to_str()
        .expect("the stamped version is UTF-8");
    if stamped.is_empty() {
        COMPILED_VERSION.to_owned()
    } else {
        stamped.to_owned()
    }
});

/// The vLLM package version: the stamped one if the binary was stamped,
/// otherwise the one supplied at compile time.
pub fn version() -> &'static str {
    &VERSION
}
