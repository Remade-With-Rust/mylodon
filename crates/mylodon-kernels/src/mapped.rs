//! A file read by mapping it into memory: a checkpoint's bytes for a load, an export or a merge
//! without a heap copy of the whole file (the 1B's 1.03 GB, the 8B's 5.7 GB, read whole before).

use std::fs::File;
use std::path::Path;

/// A file's bytes, mapped read-only. Derefs to `[u8]`.
pub struct Mapped(memmap2::Mmap);

impl std::ops::Deref for Mapped {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// Map `path` read-only.
///
/// The bytes are the file's as the operating system pages them in: the file must not be changed
/// while the mapping lives. The callers map model checkpoints, which a load, a merge or an
/// export only reads and nothing in the process writes (on Windows a mapped file cannot be
/// truncated or deleted at all).
///
/// # Errors
/// The file's open or map errors.
#[allow(unsafe_code)]
pub fn map(path: &Path) -> std::io::Result<Mapped> {
    let file = File::open(path)?;
    // SAFETY: `Mmap::map` is unsafe because the mapped file may change underneath it; these are
    // checkpoints nothing in the process writes while they are mapped.
    unsafe { memmap2::Mmap::map(&file) }.map(Mapped)
}
