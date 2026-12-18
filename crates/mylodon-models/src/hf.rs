//! A small safetensors reader and writer for `F32` tensors, plus the `config.json` beside it, and
//! where a model lives ([`resolve_model`]: a directory, or a repo id in the Hugging Face cache).
//!
//! The writer is the layout the loader reads. A real `Llama-3.2-1B` blob is not in this
//! repo; that forward stays pending.

use std::path::{Path, PathBuf};

use mylodon_core::Error;

/// The weight files of the checkpoint in `dir`: `model.safetensors`, or every shard named by
/// `model.safetensors.index.json` (each once, in the index's order, kept inside `dir`).
///
/// # Errors
/// [`Error::MissingArtifact`] when neither is there, [`Error::Format`] on an index that does not
/// parse or names a file outside `dir`.
pub fn checkpoint_files(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let text = std::fs::read_to_string(dir.join("model.safetensors.index.json")).map_err(|_| Error::MissingArtifact)?;
    let index: serde_json::Value = serde_json::from_str(&text).map_err(|_| Error::Format)?;
    let mut files: Vec<PathBuf> = Vec::new();
    for shard in index["weight_map"].as_object().ok_or(Error::Format)?.values() {
        let name = shard.as_str().ok_or(Error::Format)?;
        if name.is_empty() || name.contains(['/', '\\', ':']) || name.starts_with('.') {
            return Err(Error::Format);
        }
        let path = dir.join(name);
        if !files.contains(&path) {
            files.push(path);
        }
    }
    if files.is_empty() { Err(Error::Format) } else { Ok(files) }
}

