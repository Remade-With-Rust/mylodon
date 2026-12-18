//! `GGUF` as bitnet.cpp writes a ternary model: the tensor types involved, and a strict reader
//! over a file's bytes (mapped or read; nothing is copied but names and metadata).
//!
//! A file is untrusted: every count and length is checked against the bytes that are left
//! before anything is allocated or indexed, and a tensor's bytes are handed out only when its
//! type's size rule and the file agree.

use crate::Error;

/// `GGML_TYPE_F32`.
pub const TYPE_F32: u32 = 0;
/// `GGML_TYPE_F16`.
pub const TYPE_F16: u32 = 1;
/// `GGML_TYPE_I2_S`: ternary weights, two bits each ([`crate::i2s`]).
pub const TYPE_I2_S: u32 = 36;
/// `GGML_TYPE_Q5_0`: 32 values a block of 22 bytes (an `f16` scale, the 32 fifth bits, 16
/// bytes of low nibbles).
pub const TYPE_Q5_0: u32 = 6;
/// `GGML_TYPE_Q8_0`: 32 values a block of 34 bytes.
pub const TYPE_Q8_0: u32 = 8;
/// `GGML_TYPE_Q4_K`: 256 values a block of 144 bytes.
pub const TYPE_Q4_K: u32 = 12;
/// `GGML_TYPE_Q5_K`: 256 values a block of 176 bytes.
pub const TYPE_Q5_K: u32 = 13;
/// `GGML_TYPE_Q6_K`: 256 values a block of 210 bytes.
pub const TYPE_Q6_K: u32 = 14;
/// `GGML_TYPE_BF16`.
pub const TYPE_BF16: u32 = 30;

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Any of the unsigned integer types.
    Unsigned(u64),
    /// Any of the signed integer types.
    Signed(i64),
    /// `f32` or `f64`.
    Float(f64),
    /// `bool`.
    Bool(bool),
    /// A string.
    Text(String),
    /// An array (a tokenizer's tokens, scores, merges).
    Array(Vec<Value>),
    /// An array [`Gguf::parse_lazy`] checked but did not build: read it with [`Gguf::strings`]
    /// or [`Gguf::array`].
    Lazy(LazyArray),
}

/// Where an unbuilt array sits in the file. Its bounds, element types and text were all checked
/// at parse time, so reading it back cannot run off the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazyArray {
    of: u32,
    len: usize,
    /// The first element's byte, from the start of the file.
    at: usize,
}

impl LazyArray {

    /// The number of elements.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether it has no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Value {
    /// The value as an unsigned integer, when it is one.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Unsigned(v) => Some(*v),
            Self::Signed(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// The value as text, when it is text.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s),
            _ => None,
        }
    }
}

/// A tensor's entry in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    /// Its name (`blk.0.attn_q.weight`).
    pub name: String,
    /// Its dimensions as `GGUF` writes them: innermost first (`[cols, rows]` for a weight
    /// that multiplies as `[rows, cols]`).
    pub dims: Vec<u64>,
    /// Its `GGML` type.
    pub ty: u32,
    /// Where its bytes start, from the start of the tensor data.
    pub offset: u64,
}

impl TensorInfo {
    /// The number of elements.
    #[must_use]
    pub fn elements(&self) -> Option<usize> {
        self.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
    }

    /// The bytes the tensor takes: the types a ternary model holds, and the block types of a
    /// llama.cpp quantisation (whole blocks only).
    #[must_use]
    pub fn byte_len(&self) -> Option<usize> {
        let n = self.elements()?;
        let blocks = |values: usize, bytes: usize| n.is_multiple_of(values).then(|| (n / values).checked_mul(bytes))?;
        match self.ty {
            TYPE_F32 => n.checked_mul(4),
            TYPE_F16 | TYPE_BF16 => n.checked_mul(2),
            TYPE_I2_S => Some(crate::i2s::packed_len(n)),
            TYPE_Q5_0 => blocks(32, 22),
            TYPE_Q8_0 => blocks(32, 34),
            TYPE_Q4_K => blocks(256, 144),
            TYPE_Q5_K => blocks(256, 176),
            TYPE_Q6_K => blocks(256, 210),
            _ => None,
        }
    }
}

/// A parsed file: its metadata and its tensors' entries, over the file's bytes.
#[derive(Debug)]
pub struct Gguf<'a> {
    bytes: &'a [u8],
    /// The metadata, in the file's order.
    pub metadata: Vec<(String, Value)>,
    /// The tensors, in the file's order.
    pub tensors: Vec<TensorInfo>,
    data: usize,
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or(Error::Format)?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        self.take(N)?.try_into().map_err(|_| Error::Format)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// A count of things at least `each` bytes long: refused when the file cannot hold them.
    fn count(&mut self, each: usize) -> Result<usize, Error> {
        let n = usize::try_from(self.u64()?).map_err(|_| Error::Format)?;
        let left = self.bytes.len() - self.at;
        if n.checked_mul(each.max(1)).is_none_or(|need| need > left) {
            return Err(Error::Format);
        }
        Ok(n)
    }

    fn text(&mut self) -> Result<String, Error> {
        Ok(self.text_ref()?.to_owned())
    }

    /// A string, borrowed from the file.
    fn text_ref(&mut self) -> Result<&'a str, Error> {
        let n = self.count(1)?;
        std::str::from_utf8(self.take(n)?).map_err(|_| Error::Format)
    }

    /// An array's element type and count, the count refused when the file cannot hold it.
    fn array_head(&mut self, depth: u32) -> Result<(u32, usize), Error> {
        // An array of arrays is legal GGUF; nothing here writes one deeper than this.
        if depth >= 4 {
            return Err(Error::Format);
        }
        let of = self.u32()?;
        let each = match of {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            _ => 8,
        };
        Ok((of, self.count(each)?))
    }

    /// Step over a value, checking it as [`Self::value`] would, without building it.
    fn skip(&mut self, ty: u32, depth: u32) -> Result<(), Error> {
        match ty {
            0 | 1 | 7 => drop(self.take(1)?),
            2 | 3 => drop(self.take(2)?),
            4..=6 => drop(self.take(4)?),
            8 => drop(self.text_ref()?),
            9 => {
                let (of, n) = self.array_head(depth)?;
                self.skip_items(of, n, depth + 1)?;
            }
            10..=12 => drop(self.take(8)?),
            _ => return Err(Error::Format),
        }
        Ok(())
    }

    fn skip_items(&mut self, of: u32, n: usize, depth: u32) -> Result<(), Error> {
        let fixed = match of {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        };
        match fixed {
            // `count` already showed the file holds `n` of them.
            Some(each) => drop(self.take(n * each)?),
            None => {
                for _ in 0..n {
                    self.skip(of, depth)?;
                }
            }
        }
        Ok(())
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, Error> {
        Ok(match ty {
            0 => Value::Unsigned(u64::from(self.array::<1>()?[0])),
            1 => Value::Signed(i64::from(i8::from_le_bytes(self.array()?))),
            2 => Value::Unsigned(u64::from(u16::from_le_bytes(self.array()?))),
            3 => Value::Signed(i64::from(i16::from_le_bytes(self.array()?))),
            4 => Value::Unsigned(u64::from(self.u32()?)),
            5 => Value::Signed(i64::from(i32::from_le_bytes(self.array()?))),
            6 => Value::Float(f64::from(f32::from_le_bytes(self.array()?))),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Text(self.text()?),
            9 => {
                let (of, n) = self.array_head(depth)?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value(of, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::Unsigned(self.u64()?),
            11 => Value::Signed(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            _ => return Err(Error::Format),
        })
    }
}

impl<'a> Gguf<'a> {
    /// Parse a `GGUF` v3 file's header, metadata and tensor entries.
    ///
    /// # Errors
    /// [`Error::Format`] on anything that is not one: the magic, the version, a count or
    /// length the file cannot hold, an unknown metadata type, an alignment that is not a power
    /// of two.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        Self::parse_with(bytes, false)
    }

    /// [`Self::parse`], but each metadata array (a tokenizer's 128K tokens and 280K merges) is
    /// checked in place and left unbuilt, as a [`Value::Lazy`]: a load that never reads the
    /// vocabulary allocates nothing for it, and one that does reads it borrowed through
    /// [`Self::strings`]. Refuses exactly the files [`Self::parse`] refuses.
    ///
    /// # Errors
    /// As [`Self::parse`].
    pub fn parse_lazy(bytes: &'a [u8]) -> Result<Self, Error> {
        Self::parse_with(bytes, true)
    }

    fn parse_with(bytes: &'a [u8], lazy: bool) -> Result<Self, Error> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != b"GGUF" || r.u32()? != 3 {
            return Err(Error::Format);
        }
        // A tensor's entry is at least 24 bytes, a metadata pair at least 12.
        let n_tensors = r.count(24)?;
        let n_meta = r.count(12)?;
        let mut metadata = Vec::with_capacity(n_meta);
        for _ in 0..n_meta {
            let key = r.text()?;
            let ty = r.u32()?;
            let value = if lazy && ty == 9 {
                let (of, len) = r.array_head(0)?;
                let at = r.at;
                r.skip_items(of, len, 1)?;
                Value::Lazy(LazyArray { of, len, at })
            } else {
                r.value(ty, 0)?
            };
            metadata.push((key, value));
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.text()?;
            let rank = r.u32()? as usize;
            if rank > 4 {
                return Err(Error::Format);
            }
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(r.u64()?);
            }
            tensors.push(TensorInfo { name, dims, ty: r.u32()?, offset: r.u64()? });
        }
        let align = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => usize::try_from(v.as_u64().ok_or(Error::Format)?).map_err(|_| Error::Format)?,
            None => 32,
        };
        if !align.is_power_of_two() {
            return Err(Error::Format);
        }
        let data = r.at.checked_next_multiple_of(align).filter(|&d| d <= bytes.len()).ok_or(Error::Format)?;
        Ok(Self { bytes, metadata, tensors, data })
    }

    /// A metadata value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// A text array's strings, borrowed from the file (one allocation, for the list), from a file
    /// read by [`Self::parse_lazy`].
    ///
    /// # Errors
    /// [`Error::Format`] when the key is missing or is not a [`Value::Lazy`] array of text (an
    /// eager parse owns its strings: use [`Self::get`]).
    pub fn strings(&self, key: &str) -> Result<Vec<&'a str>, Error> {
        match self.get(key) {
            Some(Value::Lazy(a)) if a.of == 8 => {
                let mut r = Reader { bytes: self.bytes, at: a.at };
                // Sized up front: a collect through `Result` cannot know the length.
                let mut out = Vec::with_capacity(a.len);
                for _ in 0..a.len {
                    out.push(r.text_ref()?);
                }
                Ok(out)
            }
            _ => Err(Error::Format),
        }
    }

    /// An array's values, built: the key's [`Value::Lazy`] array as [`Self::parse`] would have
    /// read it, or a clone of an eager [`Value::Array`].
    ///
    /// # Errors
    /// [`Error::Format`] when the key is missing or is not an array.
    pub fn array(&self, key: &str) -> Result<Vec<Value>, Error> {
        match self.get(key) {
            Some(Value::Lazy(a)) => {
                let mut r = Reader { bytes: self.bytes, at: a.at };
                (0..a.len).map(|_| r.value(a.of, 1)).collect()
            }
            Some(Value::Array(v)) => Ok(v.clone()),
            _ => Err(Error::Format),
        }
    }

    /// A tensor's entry by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// A tensor's bytes: all of them, by its type's size rule.
    ///
    /// # Errors
    /// [`Error::Format`] for a type whose size this reader does not know, or bytes that run
    /// off the file.
    pub fn bytes_of(&self, tensor: &TensorInfo) -> Result<&'a [u8], Error> {
        let len = tensor.byte_len().ok_or(Error::Format)?;
        let start = usize::try_from(tensor.offset).ok().and_then(|o| self.data.checked_add(o)).ok_or(Error::Format)?;
        let end = start.checked_add(len).filter(|&e| e <= self.bytes.len()).ok_or(Error::Format)?;
        Ok(&self.bytes[start..end])
    }
}

