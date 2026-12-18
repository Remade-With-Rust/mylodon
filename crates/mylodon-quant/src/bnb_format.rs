//! The `*-bnb-4bit` safetensors layout: read a 4-bit tensor out of a checkpoint, write one back.
//!
//! For a parameter `name` (e.g. `model.layers.0.mlp.down_proj.weight`) bitsandbytes stores:
//!
//! | key | dtype | shape |
//! |---|---|---|
//! | `name` | `U8` | `[numel / 2, 1]` — packed nibbles, high nibble first |
//! | `name.absmax` | `U8` (double-quant) or `F32` | one per block |
//! | `name.quant_map` | `F32` | `[16]` — the 4-bit codebook |
//! | `name.nested_absmax` | `F32` | one per 256 absmax (double-quant only) |
//! | `name.nested_quant_map` | `F32` | `[256]` — the dynamic 8-bit map (double-quant only) |
//! | `name.quant_state.bitsandbytes__nf4` (or `__fp4`) | `U8` | the UTF-8 of `json.dumps` of the non-tensor fields |

use mylodon_core::Error;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::codebook::QuantType;
use crate::quant4::{ComputeDtype, DoubleQuant, QuantState, expand_absmax};

/// Suffix of the JSON component, before `nf4` / `fp4`.
const STATE_SUFFIX: &str = ".quant_state.bitsandbytes__";

/// Where a checkpoint's tensors are looked up by name: one safetensors file, or the shards of a
/// sharded checkpoint (`model-0000i-of-0000n.safetensors`), searched in turn.
pub trait Tensors {
    /// The tensor `name`, if any file holds it.
    fn view(&self, name: &str) -> Option<TensorView<'_>>;
    /// Every tensor name.
    fn tensor_names(&self) -> Vec<&str>;
}

impl Tensors for SafeTensors<'_> {
    fn view(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensor(name).ok()
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.names()
    }
}

impl Tensors for [SafeTensors<'_>] {
    fn view(&self, name: &str) -> Option<TensorView<'_>> {
        self.iter().find_map(|f| f.tensor(name).ok())
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.iter().flat_map(SafeTensors::names).collect()
    }
}

fn get<'a, F: Tensors + ?Sized>(file: &'a F, key: &str, dtype: Dtype) -> Result<(Vec<usize>, &'a [u8]), Error> {
    let t = file.view(key).ok_or(Error::Format)?;
    if t.dtype() != dtype {
        return Err(Error::Format);
    }
    Ok((t.shape().to_vec(), t.data()))
}

fn f32s(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    let (chunks, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(Error::Format);
    }
    Ok(chunks.iter().copied().map(f32::from_le_bytes).collect())
}

/// The fields of the `quant_state` JSON.
#[derive(serde::Deserialize)]
struct Meta {
    quant_type: String,
    blocksize: usize,
    dtype: String,
    shape: Vec<usize>,
    nested_blocksize: Option<usize>,
    nested_offset: Option<f64>,
}

/// A [`read_parts`] result: the state, its packed nibbles and its double-quant codes (borrowed).
pub type StateParts<'a> = (QuantState, &'a [u8], Option<&'a [u8]>);

/// `read_with` with the packed nibbles and a double-quant's codes left in the file: the state
/// (its `packed` and `nested.codes` empty) and those two slices, for a reader that only copies
/// them on (a model's load uploads them; they were copied out of the checkpoint first).
///
/// # Errors
/// As [`read`].
pub fn read_parts<'a, F: Tensors + ?Sized>(file: &'a F, name: &str, expand: bool) -> Result<StateParts<'a>, Error> {
    let (kind, meta_key) = [QuantType::Nf4, QuantType::Fp4]
        .into_iter()
        .map(|k| (k, format!("{name}{STATE_SUFFIX}{}", k.as_str())))
        .find(|(_, key)| file.view(key).is_some())
        .ok_or(Error::Format)?;
    let (_, meta_bytes) = get(file, &meta_key, Dtype::U8)?;
    let meta: Meta = serde_json::from_slice(meta_bytes).map_err(|_| Error::Format)?;
    if QuantType::parse(&meta.quant_type) != Some(kind) {
        return Err(Error::Format);
    }
    let dtype = ComputeDtype::parse(&meta.dtype).ok_or(Error::Format)?;
    let numel = crate::quant4::shape_numel(&meta.shape)?;
    let (_, packed) = get(file, name, Dtype::U8)?;
    if packed.len() != numel.div_ceil(2) {
        return Err(Error::Format);
    }
    let (_, qmap) = get(file, &format!("{name}.quant_map"), Dtype::F32)?;
    let code = f32s(qmap)?;
    if code.len() != 16 {
        return Err(Error::Format);
    }
    let nblocks = numel.div_ceil(meta.blocksize);
    let (absmax, nested, codes) = match (meta.nested_blocksize, meta.nested_offset) {
        (Some(nbs), Some(offset)) => {
            let (_, codes) = get(file, &format!("{name}.absmax"), Dtype::U8)?;
            let (_, nested_absmax) = get(file, &format!("{name}.nested_absmax"), Dtype::F32)?;
            let (_, nested_map) = get(file, &format!("{name}.nested_quant_map"), Dtype::F32)?;
            if codes.len() != nblocks {
                return Err(Error::Format);
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the offset is a float32 written through a Python float"
            )]
            let nested = DoubleQuant {
                codes: Vec::new(),
                absmax: f32s(nested_absmax)?,
                offset: offset as f32,
                blocksize: nbs,
                code: f32s(nested_map)?,
            };
            let absmax = if expand {
                expand_absmax(&DoubleQuant { codes: codes.to_vec(), ..nested.clone() })?
            } else {
                Vec::new()
            };
            (absmax, Some(nested), Some(codes))
        }
        (None, None) => {
            let (_, abs) = get(file, &format!("{name}.absmax"), Dtype::F32)?;
            (f32s(abs)?, None, None)
        }
        _ => return Err(Error::Format),
    };
    if absmax.len() != nblocks && !(absmax.is_empty() && nested.is_some()) {
        return Err(Error::Format);
    }
    Ok((
        QuantState {
            packed: Vec::new(),
            absmax,
            quant_type: kind,
            blocksize: meta.blocksize,
            shape: meta.shape,
            nested,
            dtype,
            code,
        },
        packed,
        codes,
    ))
}

