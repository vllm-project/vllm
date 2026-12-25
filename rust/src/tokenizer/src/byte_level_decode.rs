// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Fast GPT-2 byte-level detokenization that writes into a single `Vec<u8>`,
//! avoiding the `Vec<String>` / `String::join` assembly in fastokens' generic
//! `Decoder::decode` pipeline.
//!
//! It also maps raw bytes to their byte-level vocabulary key
//! ([`encode_byte_level`]); fastokens keeps its own table private.

/// Reverse GPT-2 byte-to-unicode mapping: codepoint → original byte. The GPT-2
/// table only emits codepoints in U+0000..U+0143, so a flat array suffices.
/// Codepoints in that range the table never emits, such as raw whitespace in
/// an added token's content, map to `None`.
const CHAR_TO_BYTE: [Option<u8>; 324] = build_char_to_byte();

const fn is_nice(b: u8) -> bool {
    (b >= b'!' && b <= b'~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE
}

const fn build_char_to_byte() -> [Option<u8>; 324] {
    let mut table = [None; 324];
    let mut b: u16 = 0;
    while b < 256 {
        let cp = if is_nice(b as u8) {
            b as u32
        } else {
            256 + nice_offset(b as u8)
        };
        table[cp as usize] = Some(b as u8);
        b += 1;
    }
    table
}

const fn nice_offset(b: u8) -> u32 {
    let mut i: u16 = 0;
    let mut n: u32 = 0;
    while i < b as u16 {
        if !is_nice(i as u8) {
            n += 1;
        }
        i += 1;
    }
    n
}

/// Decode byte-level encoded token strings into the bytes they encode,
/// matching the HuggingFace `tokenizers` `ByteLevel` decoder.
pub fn decode_byte_level<'a, I: IntoIterator<Item = &'a str>>(tokens: I) -> Vec<u8> {
    let iter = tokens.into_iter();
    let (lower, _) = iter.size_hint();
    let mut bytes: Vec<u8> = Vec::with_capacity(lower.saturating_mul(4));
    for token in iter {
        push_token_bytes(token, &mut bytes);
    }
    bytes
}

/// The bytes each token ID decodes to, computed once so that decoding
/// concatenates slices instead of mapping every character back to a byte.
#[derive(Debug, Default)]
pub(crate) struct ByteLevelTable {
    /// Token `id` decodes to `bytes[starts[id]..starts[id + 1]]`.
    bytes: Box<[u8]>,
    starts: Box<[u32]>,
}

impl ByteLevelTable {
    /// Build the table from the token string of each ID in order, `None` for
    /// an undefined ID, which decodes to nothing.
    pub(crate) fn new<'a>(tokens: impl IntoIterator<Item = Option<&'a str>>) -> Self {
        let mut bytes = Vec::new();
        let starts = std::iter::once(0)
            .chain(tokens.into_iter().map(|token| {
                bytes.extend(decode_byte_level(token));
                u32::try_from(bytes.len()).expect("vocabulary bytes fit in u32")
            }))
            .collect();
        Self {
            bytes: bytes.into(),
            starts,
        }
    }

    /// The bytes `id` decodes to, or `None` for an ID past the table.
    pub(crate) fn get(&self, id: u32) -> Option<&[u8]> {
        let id = id as usize;
        let &[start, end] = self.starts.get(id..id + 2)? else {
            return None;
        };
        Some(&self.bytes[start as usize..end as usize])
    }
}

/// Return the raw bytes of one byte-level encoded token string.
pub fn byte_level_token_bytes(token: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(token.len());
    push_token_bytes(token, &mut bytes);
    bytes
}

/// Append the raw bytes of one byte-level encoded token string to `bytes`.
fn push_token_bytes(token: &str, bytes: &mut Vec<u8>) {
    let start = bytes.len();
    for c in token.chars() {
        if let Some(&Some(b)) = CHAR_TO_BYTE.get(c as usize) {
            bytes.push(b);
        } else {
            // As in HF, a token with any non-GPT2 codepoint is raw text and
            // passes through whole: DeepSeek's U+FF5C and U+2581, or raw
            // characters in added tokens (e.g. `\n</parameter>`).
            bytes.truncate(start);
            bytes.extend_from_slice(token.as_bytes());
            break;
        }
    }
}

/// GPT-2 byte-to-unicode mapping, the inverse of [`CHAR_TO_BYTE`].
const BYTE_TO_CHAR: [char; 256] = build_byte_to_char();

const fn build_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut cp = 0;
    while cp < CHAR_TO_BYTE.len() {
        if let Some(b) = CHAR_TO_BYTE[cp] {
            table[b as usize] = char::from_u32(cp as u32).unwrap();
        }
        cp += 1;
    }
    table
}

/// Byte-level encode raw bytes: the vocabulary key a byte-level BPE model
/// stores for them.
pub(crate) fn encode_byte_level(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| BYTE_TO_CHAR[b as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_byte_level<'a>(tokens: impl IntoIterator<Item = &'a str>) -> String {
        String::from_utf8_lossy(&super::decode_byte_level(tokens)).into_owned()
    }

    fn build_byte_to_char_ref() -> [char; 256] {
        let mut table = ['\0'; 256];
        let mut next: u32 = 256;
        for b in 0..=255u8 {
            let cp = if is_nice(b) {
                b as u32
            } else {
                let cp = next;
                next += 1;
                cp
            };
            table[b as usize] = char::from_u32(cp).unwrap();
        }
        table
    }

    #[test]
    fn char_to_byte_roundtrips_every_byte() {
        let byte_to_char = build_byte_to_char_ref();
        for b in 0..=255u8 {
            let cp = byte_to_char[b as usize] as usize;
            assert!(cp < CHAR_TO_BYTE.len());
            assert_eq!(CHAR_TO_BYTE[cp], Some(b), "mismatch for byte {b:#x}");
        }
    }

    #[test]
    fn decode_ascii() {
        assert_eq!(decode_byte_level(["Hello"]), "Hello");
    }

    #[test]
    fn decode_space_marker() {
        // GPT-2 maps 0x20 → Ġ (U+0120).
        assert_eq!(
            decode_byte_level(["\u{120}Hello", "\u{120}world"]),
            " Hello world",
        );
    }

    #[test]
    fn decode_multibyte_euro() {
        // € → 0xE2 0x82 0xAC, each mapped to a specific GPT-2 char.
        let byte_to_char = build_byte_to_char_ref();
        let encoded: String =
            [0xE2u8, 0x82, 0xAC].iter().map(|&b| byte_to_char[b as usize]).collect();
        assert_eq!(decode_byte_level([encoded.as_str()]), "€");
    }

    #[test]
    fn decode_preserves_non_gpt2_chars() {
        let tok = "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>";
        assert_eq!(decode_byte_level([tok]), "<｜begin▁of▁sentence｜>");
    }

    #[test]
    fn decode_preserves_raw_chars_outside_gpt2_table() {
        // Added tokens store raw text, which may contain codepoints below
        // U+0144 that the GPT-2 table never emits.
        let toks = [
            "<parameter name=\"",
            "city",
            "\">",
            "\n</parameter>",
            "\t\u{7F}\u{A0}\u{AD}",
        ];
        assert_eq!(
            decode_byte_level(toks),
            "<parameter name=\"city\">\n</parameter>\t\u{7F}\u{A0}\u{AD}",
        );
    }

    #[test]
    fn decode_passes_through_whole_token_with_raw_chars() {
        // Characters that the GPT-2 table does emit (`Ġ`, `é`) stay verbatim
        // in a raw token instead of decoding to bytes 0x20 and 0xE9.
        assert_eq!(decode_byte_level(["\u{120}x\n"]), "\u{120}x\n");
        assert_eq!(decode_byte_level(["\ncafé"]), "\ncafé");
    }

    #[test]
    fn encode_byte_level_matches_gpt2_table() {
        let byte_to_char = build_byte_to_char_ref();
        for b in 0u8..=255 {
            assert_eq!(
                encode_byte_level(&[b]),
                byte_to_char[b as usize].to_string()
            );
        }
        let bytes = "é I'\n".as_bytes();
        assert_eq!(
            decode_byte_level([encode_byte_level(bytes).as_str()]),
            "é I'\n"
        );
    }
}
