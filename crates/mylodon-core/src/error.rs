//! The one `Error`. It is `Copy`, it crosses crate boundaries without conversion, and every
//! variant names a condition a caller can act on. `unwrap()` on a user-reachable path is a
//! review finding; this is what those paths return instead.

/// Every failure a `mylodon` op can report. Mirrors the shape of the Kairos family's one
/// `Copy` error: no payloads, no `Box<dyn Error>`, no allocation — it has to exist on the
/// GPU side of the `Isa` seam too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Two operands that must agree in shape do not (rows, columns, or lengths).
    ShapeMismatch,
    /// A dimension is zero where the kernel needs at least one element.
    Empty,
    /// A size does not fit the launch geometry (e.g. more columns than the lowering's lanes
    /// can stride, or more rows than a grid dimension holds).
    Geometry,
    /// The requested lowering (PTX, SPIR-V, …) is not compiled into this build.
    LoweringUnavailable,
    /// The device refused the launch or the module (the underlying driver error is logged by
    /// the runtime crate; this is the typed summary).
    Device,
    /// A required artifact — a PTX file, a golden vector — is missing on disk.
    MissingArtifact,
    /// A file's contents are malformed or not a layout this crate reads (a GGUF, a safetensors
    /// file, a bitsandbytes quant state, a tokenizer).
    Format,
    /// The operation is one this program refuses (llama.cpp, a yt-dlp wrapper).
    Rejected,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Error::ShapeMismatch => "shape mismatch",
            Error::Empty => "empty dimension",
            Error::Geometry => "launch geometry out of range",
            Error::LoweringUnavailable => "kernel lowering not compiled into this build",
            Error::Device => "device error",
            Error::MissingArtifact => "missing artifact",
            Error::Format => "malformed or unsupported file contents",
            Error::Rejected => "operation refused",
        };
        f.write_str(s)
    }
}

impl core::error::Error for Error {}
