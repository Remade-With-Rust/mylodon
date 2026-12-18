//! A model's own `tokenizer.json`, read by the house `tokenizers` fork (`onig` redirected to
//! `rusty_expressions`: no C). The ids are the ones Hugging Face's `AutoTokenizer` gives.

use std::path::Path;

use mylodon_core::Error;

use crate::dataset::Encode;

/// Token ids and each one's byte range in the text ([`HfTokenizer::encode_offsets`]).
pub type Encoded = (Vec<u32>, Vec<(usize, usize)>);

/// Tokenizer encode calls, for the work census.
pub static ENCODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tokens decoded ([`HfTokenizer::decode`]), for the work census.
pub static DECODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tokens encoded ([`HfTokenizer::encode`], [`HfTokenizer::encode_offsets`]), for the work census.
pub static ENCODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An earlier text and its [`HfTokenizer::encode_offsets`], borrowed: what
/// [`HfTokenizer::encode_offsets_reusing`] reuses.
pub type EncodedRef<'a> = (&'a str, &'a [u32], &'a [(usize, usize)]);

/// A Hugging Face tokenizer (`tokenizer.json`).
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
}

impl HfTokenizer {
    /// Read `tokenizer.json`.
    ///
    /// # Errors
    /// [`Error::MissingArtifact`] when the file is absent, [`Error::Format`] when it does not parse.
    pub fn from_file(path: &Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path).map_err(|_| Error::MissingArtifact)?;
        Self::from_bytes(&bytes)
    }

    /// Parse the contents of a `tokenizer.json`.
    ///
    /// # Errors
    /// [`Error::Format`] when it does not parse.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes).map_err(|_| Error::Format)?;
        Ok(Self { inner })
    }

    /// Encode without the tokenizer's own special tokens (no `BOS` is added: a chat template
    /// writes its own).
    ///
    /// # Errors
    /// [`Error::Format`] when the tokenizer fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        ENCODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let ids = self.inner.encode(text, false).map_err(|_| Error::Format)?.get_ids().to_vec();
        ENCODED.fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(ids)
    }

    /// [`Self::encode`] with each token's byte range in `text`.
    ///
    /// # Errors
    /// [`Error::Format`] when the tokenizer fails.
    pub fn encode_offsets(&self, text: &str) -> Result<Encoded, Error> {
        ENCODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let e = self.inner.encode(text, false).map_err(|_| Error::Format)?;
        ENCODED.fetch_add(e.get_ids().len() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok((e.get_ids().to_vec(), e.get_offsets().to_vec()))
    }

    /// `text` encoded with each token's byte range, reusing `prev` (an earlier text and its
    /// [`Self::encode_offsets`]): its ids through the last token of `clean`
    /// ([`Self::clean_boundary_ids`]) whose text `text` also starts with are kept, and only the
    /// rest of `text` is encoded (behind that token, whose id is then dropped). The same ids and
    /// ranges as encoding `text` whole: the text after a clean token tokenizes as it would after
    /// that token anywhere. With no such token (or no `prev`), all of it.
    ///
    /// # Errors
    /// [`Error::Format`] when the tokenizer fails.
    pub fn encode_offsets_reusing(
        &self,
        prev: Option<EncodedRef<'_>>,
        clean: &[u32],
        text: &str,
    ) -> Result<Encoded, Error> {
        let kept = prev.and_then(|(prev, ids, offsets)| {
            (0..ids.len().min(offsets.len())).rev().find_map(|k| {
                let cut = offsets[k].1;
                (clean.binary_search(&ids[k]).is_ok()
                    && cut <= prev.len()
                    && text.is_char_boundary(cut)
                    && text.as_bytes().starts_with(&prev.as_bytes()[..cut]))
                .then_some((k + 1, cut, ids, offsets))
            })
        });
        let Some((k, _, ids, offsets)) = kept else { return self.encode_offsets(text) };
        // The rest is encoded with the clean token itself in front, and that token's id dropped:
        // the text after it then sits where it does in the whole text, not at its start. (A
        // Metaspace pre-tokenizer that prepends `▁` to the first piece only -- Mistral's,
        // Llama 2's -- gave the rest alone a `▁` the whole text does not have.)
        let start = offsets[k - 1].0;
        let (tail, tail_offsets) = self.encode_offsets(&text[start..])?;
        if tail.first() != Some(&ids[k - 1]) {
            return self.encode_offsets(text);
        }
        let mut all = Vec::with_capacity(k + tail.len());
        all.extend_from_slice(&ids[..k]);
        all.extend_from_slice(&tail[1..]);
        let mut at = Vec::with_capacity(all.len());
        at.extend_from_slice(&offsets[..k]);
        at.extend(tail_offsets[1..].iter().map(|&(a, b)| (a + start, b + start)));
        Ok((all, at))
    }

    /// The added special tokens after which text tokenizes as it would alone: special, and not
    /// single-word, stripping, or normalized. The tokenizer splits added tokens out before
    /// anything else, so the text between two of them is tokenized by itself; a split of a text
    /// right after one of these encodes the rest as the whole text's encoding has it. Sorted.
    #[must_use]
    pub fn clean_boundary_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .inner
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, t)| t.special && !t.single_word && !t.lstrip && !t.rstrip && !t.normalized)
            .map(|(id, _)| id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Decode, special tokens included.
    ///
    /// # Errors
    /// [`Error::Format`] when the tokenizer fails.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        DECODED.fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
        self.inner.decode(ids, false).map_err(|_| Error::Format)
    }

    /// The id of `token` (a special token such as `<|eot_id|>`), if the vocabulary has it.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Each id's bytes as the model writes them (`None` for a special token): byte-level BPE's
    /// pieces (`GPT-2`'s byte-to-character map undone: Qwen, Llama 3) or `SentencePiece`'s (`▁` a
    /// space, `<0xNN>` a byte: Llama 2, Mistral, Gemma). What a grammar matches tokens by, where
    /// [`Self::decode`] of one id loses a partial character.
    #[must_use]
    pub fn token_bytes(&self) -> Vec<Option<Vec<u8>>> {
        let n = self.vocab_size();
        let mut out = vec![None; n];
        let vocab = self.inner.get_vocab(true);
        let special: std::collections::HashSet<u32> =
            self.inner.get_added_tokens_decoder().iter().filter(|(_, t)| t.special).map(|(&id, _)| id).collect();
        // (The added tokens aside: Phi-4's padding one is `<｜PAD▁TOKEN｜>`.)
        let byte_level = byte_level(self.inner.get_vocab(false).keys().map(String::as_str));
        let unbyte = byte_unmap();
        for (piece, &id) in &vocab {
            let Some(slot) = out.get_mut(id as usize) else { continue };
            if special.contains(&id) {
                continue;
            }
            *slot = if byte_level {
                piece.chars().map(|c| unbyte.get(&c).copied()).collect::<Option<Vec<u8>>>()
            } else if let Some(hex) = piece.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) {
                u8::from_str_radix(hex, 16).ok().map(|b| vec![b])
            } else {
                Some(piece.replace('\u{2581}', " ").into_bytes())
            };
        }
        out
    }

    /// Vocabulary size, added tokens included.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

impl Encode for HfTokenizer {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode(text)
    }
}

/// Whether a vocabulary's pieces are byte-level BPE's. `Ġ` and `Ċ` are its space and newline, but also
/// letters a large `SentencePiece` vocabulary holds as themselves (Gemma's); `▁` (that one's space)
/// is never a byte-level piece's character.
fn byte_level<'a>(pieces: impl Iterator<Item = &'a str>) -> bool {
    let mut stands_in = false;
    for p in pieces {
        if p.contains('\u{2581}') {
            return false;
        }
        stands_in |= p.contains('\u{120}') || p.contains('\u{10a}');
    }
    stands_in
}

/// GPT-2's byte-level map undone: each printable stand-in character to its byte.
fn byte_unmap() -> std::collections::HashMap<char, u8> {
    let mut printable: Vec<u8> = (b'!'..=b'~').chain(0xa1..=0xac).chain(0xae..=0xff).collect();
    let mut map: std::collections::HashMap<char, u8> = printable.iter().map(|&b| (char::from(b), b)).collect();
    let mut next = 256u32;
    for b in 0..=255u8 {
        if !printable.contains(&b) {
            if let Some(c) = char::from_u32(next) {
                map.insert(c, b);
            }
            next += 1;
            printable.push(b);
        }
    }
    map
}

