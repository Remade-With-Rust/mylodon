//! Buffers on a backend, and launches on them. Intermediates between launches stay on the card: an
//! operation that chains launches never stages through the host.

#![allow(clippy::many_single_char_names, reason = "the slots are named a b c d e f, as in `kernel::row`")]
#![allow(
    clippy::match_wildcard_for_single_variants,
    reason = "which `Backend` and `Store` variants exist depends on the compiled lowerings"
)]

use mylodon_core::{Bf16, Element, Error, F16};

use crate::Lowering;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for mylodon_core::Bf16 {}
    impl Sealed for mylodon_core::F16 {}
    impl Sealed for i32 {}
}

#[cfg(feature = "cuda")]
mod scores;

/// The words a buffer holds: the storage types `f32`, [`Bf16`] and [`F16`], and `i32`
/// labels, positions and packed bytes.
pub trait Word: Copy + Default + Send + Sync + 'static + sealed::Sealed {
    /// Bytes per word.
    const BYTES: usize;
    /// Little-endian bytes.
    fn put(self, out: &mut Vec<u8>);
    /// From little-endian bytes (`BYTES` of them).
    fn get(b: &[u8]) -> Self;
    /// The device representation (`Bf16` travels as its `u16` bits).
    #[cfg(feature = "cuda")]
    type Dev: cudarc::driver::DeviceRepr
        + cudarc::driver::ValidAsZeroBits
        + Copy
        + Default
        + Unpin
        + Send
        + Sync
        + 'static;
    /// To the device representation.
    #[cfg(feature = "cuda")]
    fn dev(self) -> Self::Dev;
    /// A slice of words as device words, without a copy: each `Word` has its device word's
    /// layout (`f32` and `i32` are their own, `Bf16` / `F16` are `repr(transparent)` over `u16`).
    #[cfg(feature = "cuda")]
    fn dev_slice(src: &[Self]) -> &[Self::Dev];
    /// From the device representation.
    #[cfg(feature = "cuda")]
    fn host(d: Self::Dev) -> Self;
    /// The device's zero-length stand-in for an unused slot of this word type.
    #[cfg(feature = "cuda")]
    fn dummy(d: &crate::cuda::Dummies) -> &cudarc::driver::CudaSlice<Self::Dev>;
}

impl Word for f32 {
    const BYTES: usize = 4;
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn get(b: &[u8]) -> Self {
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
    #[cfg(feature = "cuda")]
    type Dev = f32;
    #[cfg(feature = "cuda")]
    fn dev(self) -> f32 {
        self
    }
    #[cfg(feature = "cuda")]
    fn dev_slice(src: &[f32]) -> &[f32] {
        src
    }
    #[cfg(feature = "cuda")]
    fn host(d: f32) -> Self {
        d
    }
    #[cfg(feature = "cuda")]
    fn dummy(d: &crate::cuda::Dummies) -> &cudarc::driver::CudaSlice<f32> {
        &d.f32
    }
}

impl Word for Bf16 {
    const BYTES: usize = 2;
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn get(b: &[u8]) -> Self {
        Bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))
    }
    #[cfg(feature = "cuda")]
    type Dev = u16;
    #[cfg(feature = "cuda")]
    fn dev(self) -> u16 {
        self.to_bits()
    }
    #[cfg(feature = "cuda")]
    #[allow(unsafe_code)]
    fn dev_slice(src: &[Self]) -> &[u16] {
        // SAFETY: the word is `#[repr(transparent)]` over a `u16` (`mylodon_core::element`),
        // so a slice of it has exactly a `u16` slice's size, alignment and layout, and every
        // `u16` value is valid. The result borrows `src`, so it cannot outlive it, and both are
        // shared (read-only) views. `dev_slice_is_the_bits` checks it against `to_bits`.
        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u16>(), src.len()) }
    }
    #[cfg(feature = "cuda")]
    fn host(d: u16) -> Self {
        Bf16::from_bits(d)
    }
    #[cfg(feature = "cuda")]
    fn dummy(d: &crate::cuda::Dummies) -> &cudarc::driver::CudaSlice<u16> {
        &d.u16
    }
}

impl Word for F16 {
    const BYTES: usize = 2;
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn get(b: &[u8]) -> Self {
        F16::from_bits(u16::from_le_bytes([b[0], b[1]]))
    }
    #[cfg(feature = "cuda")]
    type Dev = u16;
    #[cfg(feature = "cuda")]
    fn dev(self) -> u16 {
        self.to_bits()
    }
    #[cfg(feature = "cuda")]
    #[allow(unsafe_code)]
    fn dev_slice(src: &[Self]) -> &[u16] {
        // SAFETY: the word is `#[repr(transparent)]` over a `u16` (`mylodon_core::element`),
        // so a slice of it has exactly a `u16` slice's size, alignment and layout, and every
        // `u16` value is valid. The result borrows `src`, so it cannot outlive it, and both are
        // shared (read-only) views. `dev_slice_is_the_bits` checks it against `to_bits`.
        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u16>(), src.len()) }
    }
    #[cfg(feature = "cuda")]
    fn host(d: u16) -> Self {
        F16::from_bits(d)
    }
    #[cfg(feature = "cuda")]
    fn dummy(d: &crate::cuda::Dummies) -> &cudarc::driver::CudaSlice<u16> {
        &d.u16
    }
}

impl Word for i32 {
    const BYTES: usize = 4;
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn get(b: &[u8]) -> Self {
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
    #[cfg(feature = "cuda")]
    type Dev = i32;
    #[cfg(feature = "cuda")]
    fn dev(self) -> i32 {
        self
    }
    #[cfg(feature = "cuda")]
    fn dev_slice(src: &[i32]) -> &[i32] {
        src
    }
    #[cfg(feature = "cuda")]
    fn host(d: i32) -> Self {
        d
    }
    #[cfg(feature = "cuda")]
    fn dummy(d: &crate::cuda::Dummies) -> &cudarc::driver::CudaSlice<i32> {
        &d.i32
    }
}

/// A buffer of `len` words on one backend.
pub struct Buffer<E: Word> {
    len: usize,
    store: Store<E>,
    /// The device whose scratch pool this buffer returns to when dropped ([`Backend::scratch`]);
    /// `None` for every other buffer.
    home: Option<usize>,
    /// A window of another buffer's memory ([`View`], [`ViewMut`]): dropping it, wherever that
    /// happens, releases the handle without freeing the memory, which its parent owns.
    alias: bool,
}

impl<E: Word> Drop for Buffer<E> {
    fn drop(&mut self) {
        if self.alias {
            #[cfg(feature = "cuda")]
            if let Store::Cuda(s) = std::mem::replace(&mut self.store, Store::Host(Vec::new())) {
                let _ = s.leak();
            }
            return;
        }
        if let Some(device) = self.home.take() {
            let store = std::mem::replace(&mut self.store, Store::Host(Vec::new()));
            pool::give(device, Buffer { len: self.len, store, home: None, alias: false });
        }
    }
}

/// The llama.cpp block types read in place beyond `Q4_K` and `Q6_K` (`kq8`, `kq5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KqMore {
    /// `Q8_0`: 32 weights a 34-byte block (an `f16` scale, 32 `int8`).
    Q8,
    /// `Q5_K`: 256 weights a 176-byte block.
    Q5,
}

impl KqMore {
    /// Weights in a block.
    #[must_use]
    pub fn values(self) -> usize {
        match self {
            Self::Q8 => 32,
            Self::Q5 => 256,
        }
    }

    /// Device words a block takes (`Q8_0` re-laid).
    #[cfg(feature = "vulkan")]
    fn words(self) -> usize {
        match self {
            Self::Q8 => 9,
            Self::Q5 => 44,
        }
    }
}

enum Store<E: Word> {
    Host(Vec<E>),
    #[cfg(feature = "cuda")]
    Cuda(cudarc::driver::CudaSlice<E::Dev>),
    #[cfg(feature = "vulkan")]
    Vulkan(wgpu::Buffer),
}

impl<E: Word> Buffer<E> {
    /// Words in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer holds no words.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes of device (or host) memory this buffer holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.len * E::BYTES
    }

    /// Words the storage holds: [`Self::len`], or on CUDA a pooled scratch buffer's size class
    /// ([`size_class`]), of which the first `len` are the buffer.
    fn capacity(&self) -> usize {
        match &self.store {
            #[cfg(feature = "cuda")]
            Store::Cuda(s) => s.len().max(self.len),
            _ => self.len,
        }
    }

}

/// One launch's opcode and words (see [`mylodon_core::kernel::row`] for what each op reads).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowOp {
    /// Opcode.
    pub op: u32,
    /// `rows` word.
    pub rows: usize,
    /// `cols` word.
    pub cols: usize,
    /// `p0` word.
    pub p0: u32,
    /// `p1` word.
    pub p1: u32,
    /// `p2` parameter.
    pub p2: f32,
    /// `p3` parameter.
    pub p3: f32,
}

impl RowOp {
    /// An opcode with `rows` and `cols` and every other word zero.
    #[must_use]
    pub fn new(op: u32, rows: usize, cols: usize) -> Self {
        Self { op, rows, cols, p0: 0, p1: 0, p2: 0.0, p3: 0.0 }
    }
}

/// The buffers one launch binds. `None` is an unused slot (bound at length zero).
pub struct RowArgs<'a, T: Word> {
    /// Storage-type input `a`.
    pub a: Option<&'a Buffer<T>>,
    /// Storage-type input `b`.
    pub b: Option<&'a Buffer<T>>,
    /// Storage-type input `c`.
    pub c: Option<&'a Buffer<T>>,
    /// Storage-type output `d`.
    pub d: Option<&'a mut Buffer<T>>,
    /// Storage-type output `e`.
    pub e: Option<&'a mut Buffer<T>>,
    /// Storage-type output `f`.
    pub f: Option<&'a mut Buffer<T>>,
    /// `f32` input `fa`.
    pub fa: Option<&'a Buffer<f32>>,
    /// `f32` input `fb`.
    pub fb: Option<&'a Buffer<f32>>,
    /// `f32` output `fc`.
    pub fc: Option<&'a mut Buffer<f32>>,
    /// `f32` output `fd`.
    pub fd: Option<&'a mut Buffer<f32>>,
    /// `i32` input `ia`.
    pub ia: Option<&'a Buffer<i32>>,
}

/// One group of [`Backend::try_gemv_kq4_group_at`]: `(weight, output, rows, at)`, the output
/// written from element `at`.
pub type Kq4GroupAt<'a, T> = Option<(&'a crate::kq4::Kq4Buffers, &'a mut Buffer<T>, usize, usize)>;

/// A norm fused after a one-token product ([`Backend::try_gemv_t2_norm`]): the operands of
/// [`Backend::try_rms_fwd_tc`] for the product's row -- with `add` (`res`, `x_out`) the residual
/// `x_out = res + alpha * y` first; with `q` its activation quantiser.
pub struct NormAfter<'a, T: Word> {
    /// The norm's epsilon.
    pub eps: f32,
    /// The product's weight in the residual sum (`x_out = res + alpha * y`).
    pub alpha: f32,
    /// The residual `res` and the sum's output `x_out`; none normalises `y` itself.
    pub add: Option<(&'a Buffer<T>, &'a mut Buffer<T>)>,
    /// The norm's weight `[cols]`.
    pub w: &'a Buffer<T>,
    /// The normalised row.
    pub y: &'a mut Buffer<T>,
    /// The row's `1 / rms`.
    pub rstd: &'a mut Buffer<f32>,
    /// The normalised row's activation quantiser, when wanted.
    pub q: Option<&'a mut Buffer<T>>,
}

/// A buffer parked off the device by [`Backend::park`].
pub struct Parked<E: Word> {
    len: usize,
    store: ParkedStore<E>,
}

enum ParkedStore<E: Word> {
    Host(Vec<E>),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::Parked<E::Dev>),
}

impl<E: Word> Parked<E> {
    /// Words parked.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// The parked words on the host: a wait for the park's own copy alone (work the stream was
    /// given after it runs on), where a download waits for the whole stream.
    ///
    /// # Errors
    /// [`Error::Device`] if the wait fails.
    pub fn read(&self) -> Result<Vec<E>, Error> {
        match &self.store {
            ParkedStore::Host(v) => Ok(v.clone()),
            #[cfg(feature = "cuda")]
            ParkedStore::Cuda(p) => Ok(p.read()?.iter().map(|&w| E::host(w)).collect()),
        }
    }

    /// Whether nothing is parked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Word> Default for RowArgs<'_, T> {
    fn default() -> Self {
        Self { a: None, b: None, c: None, d: None, e: None, f: None, fa: None, fb: None, fc: None, fd: None, ia: None }
    }
}

/// The size class of `n` words (CUDA scratch, [`Backend::scratch`]): `n` itself up to 64, else the
/// least of `p`, `1.25 p`, `1.5 p`, `1.75 p` and `2 p` (`p` the power of two at or below `n`)
/// that holds it -- at most a quarter more than asked for.
#[must_use]
pub fn size_class(n: usize) -> usize {
    if n <= 64 {
        return n;
    }
    let p = 1usize << (usize::BITS - 1 - n.leading_zeros());
    let q = p / 4;
    n.div_ceil(q) * q
}

/// `len` words of another buffer, from word `at`, on the device where it is ([`Backend::view`]):
/// a launch that takes a `&Buffer` reads the parent's memory in place, where a device copy out of
/// it was made. Lives no longer than the borrow of its parent.
pub struct View<'a, E: Word> {
    buf: Buffer<E>,
    _parent: std::marker::PhantomData<&'a Buffer<E>>,
}

impl<E: Word> std::ops::Deref for View<'_, E> {
    type Target = Buffer<E>;

    fn deref(&self) -> &Buffer<E> {
        &self.buf
    }
}

/// [`View`] for writing ([`Backend::view_mut`]): a launch writes the parent's words in place,
/// where it wrote a buffer of its own that was then copied in. The parent is borrowed exclusively.
pub struct ViewMut<'a, E: Word> {
    buf: Buffer<E>,
    _parent: std::marker::PhantomData<&'a mut Buffer<E>>,
}

impl<E: Word> std::ops::Deref for ViewMut<'_, E> {
    type Target = Buffer<E>;

    fn deref(&self) -> &Buffer<E> {
        &self.buf
    }
}

impl<E: Word> std::ops::DerefMut for ViewMut<'_, E> {
    fn deref_mut(&mut self) -> &mut Buffer<E> {
        &mut self.buf
    }
}

/// A buffer, or a window of one ([`Backend::part`]): what a launch reads either way.
pub enum Part<'a, E: Word> {
    /// The whole buffer.
    Whole(&'a Buffer<E>),
    /// A window of it, in place.
    View(View<'a, E>),
}

impl<E: Word> std::ops::Deref for Part<'_, E> {
    type Target = Buffer<E>;

    fn deref(&self) -> &Buffer<E> {
        match self {
            Part::Whole(b) => b,
            Part::View(v) => v,
        }
    }
}

/// The scratch pool: buffers by device, word type and length (see [`Backend::scratch`]).
pub(crate) mod pool {
    use std::any::{Any, TypeId};
    use std::collections::{HashMap, VecDeque};
    use std::sync::{LazyLock, Mutex};

    use mylodon_core::{Bf16, F16};

    use super::{Buffer, Word};

    /// Bytes kept per device at least. Past its cap ([`set_room`]) the oldest buffers are freed.
    pub(super) const KEEP_BYTES: usize = 1 << 30;

    /// Device memory the pool leaves free when it keeps more than [`KEEP_BYTES`].
    pub(super) const ROOM_BYTES: usize = 2 << 30;

    /// A buffer's pool slot: its device, word type and length.
    type Key = (usize, TypeId, usize);

    /// One word type's slots, by device and length: a stack of (insertion number, bytes, buffer)
    /// each. Held typed, one map per [`Word`], so pooling a buffer allocates nothing (a boxed
    /// `dyn Any` an entry before: one allocation every time a scratch buffer was dropped).
    type Stacks<E> = HashMap<(usize, usize), Vec<(u64, usize, Buffer<E>)>>;

    /// The pool: a stack of buffers per slot, the newest (still warm in cache) on top, and every
    /// insertion in order, so eviction frees the oldest first. An `order` entry whose buffer was
    /// taken since is skipped when it comes up.
    #[derive(Default)]
    struct Pool {
        f32s: Stacks<f32>,
        bf16s: Stacks<Bf16>,
        f16s: Stacks<F16>,
        i32s: Stacks<i32>,
        order: VecDeque<(u64, Key)>,
        bytes: HashMap<usize, usize>,
        /// Each device's cap: [`KEEP_BYTES`], or more while the device has room ([`set_room`]).
        caps: HashMap<usize, usize>,
        /// Bytes of each device's pooled buffers out on loan (taken, not yet given back).
        lent: HashMap<usize, usize>,
        /// Bytes of each device's buffers freed past its cap since [`evicted`] last said so.
        evicted: HashMap<usize, usize>,
        next: u64,
    }

    /// Whether `bytes` or more of `device`'s buffers were freed past its cap since this last said so.
    #[cfg(feature = "vulkan")]
    pub(super) fn evicted(device: usize, bytes: usize) -> bool {
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let many = pool.evicted.get(&device).is_some_and(|&b| b >= bytes);
        if many {
            pool.evicted.remove(&device);
        }
        many
    }

    /// Re-size `device`'s cap from its free memory (read at a pool miss): what the pool holds
    /// plus the room past [`ROOM_BYTES`], never under [`KEEP_BYTES`]. A working set larger than
    /// the fixed cap (checkpoints kept whole) is then kept, not freed and allocated again every
    /// pass, while a device short of memory falls back to the fixed cap.
    pub(super) fn set_room(device: usize, free: usize) {
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // The working set is what the pool holds and what it has lent (a forward's activations,
        // given back by its backward): a cap from the pool alone, read mid-forward, freed them.
        let held = pool.bytes.get(&device).copied().unwrap_or(0) + pool.lent.get(&device).copied().unwrap_or(0);
        let cap = (held + free).saturating_sub(ROOM_BYTES).max(KEEP_BYTES);
        pool.caps.insert(device, cap);
    }

    /// `bytes` of `device`'s scratch handed out (taken from the pool or newly allocated).
    pub(super) fn lend(device: usize, bytes: usize) {
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *pool.lent.entry(device).or_default() += bytes;
    }

    static POOL: LazyLock<Mutex<Pool>> = LazyLock::new(|| Mutex::new(Pool::default()));

    impl Pool {
        /// The slots of `E` (one of the four sealed [`Word`] types).
        fn stacks<E: Word>(&mut self) -> &mut Stacks<E> {
            let t = TypeId::of::<E>();
            let any: &mut dyn Any = if t == TypeId::of::<f32>() {
                &mut self.f32s
            } else if t == TypeId::of::<Bf16>() {
                &mut self.bf16s
            } else if t == TypeId::of::<F16>() {
                &mut self.f16s
            } else {
                &mut self.i32s
            };
            any.downcast_mut().expect("`Word` is sealed to f32, Bf16, F16 and i32")
        }

        /// Free the buffer inserted as `seq` in slot `k`, if it is still pooled: its bytes.
        fn evict(&mut self, k: Key, seq: u64) -> Option<usize> {
            fn out<E: Word>(s: &mut Stacks<E>, k: (usize, usize), seq: u64) -> Option<usize> {
                let stack = s.get_mut(&k)?;
                let at = stack.iter().position(|e| e.0 == seq)?;
                Some(stack.remove(at).1)
            }
            let (t, slot) = (k.1, (k.0, k.2));
            if t == TypeId::of::<f32>() {
                out(&mut self.f32s, slot, seq)
            } else if t == TypeId::of::<Bf16>() {
                out(&mut self.bf16s, slot, seq)
            } else if t == TypeId::of::<F16>() {
                out(&mut self.f16s, slot, seq)
            } else {
                out(&mut self.i32s, slot, seq)
            }
        }

        /// Buffers pooled, for `device` or (`None`) every device.
        fn count(&self, device: Option<usize>) -> usize {
            fn n<E: Word>(s: &Stacks<E>, device: Option<usize>) -> usize {
                s.iter().filter(|(k, _)| device.is_none_or(|d| k.0 == d)).map(|(_, v)| v.len()).sum()
            }
            n(&self.f32s, device) + n(&self.bf16s, device) + n(&self.f16s, device) + n(&self.i32s, device)
        }

        /// Drop the `order` entries whose buffers were taken since, by looking each up in its own
        /// slot's stack (a set of every pooled insertion number was built for this before).
        fn compact(&mut self) {
            fn pooled<E: Word>(s: &Stacks<E>, k: (usize, usize), seq: u64) -> bool {
                s.get(&k).is_some_and(|stack| stack.iter().any(|e| e.0 == seq))
            }
            let Self { order, f32s, bf16s, f16s, i32s, .. } = self;
            order.retain(|&(seq, (device, t, n))| {
                let k = (device, n);
                if t == TypeId::of::<f32>() {
                    pooled(f32s, k, seq)
                } else if t == TypeId::of::<Bf16>() {
                    pooled(bf16s, k, seq)
                } else if t == TypeId::of::<F16>() {
                    pooled(f16s, k, seq)
                } else {
                    pooled(i32s, k, seq)
                }
            });
        }
    }

    /// Slots probed by `take`, and the most buffers the pool has held (the lookup's cost).
    pub(crate) static SCANNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    pub(crate) static HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    pub(super) fn take<E: Word>(device: usize, n: usize) -> Option<Buffer<E>> {
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        SCANNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (_, bytes, b) = pool.stacks::<E>().get_mut(&(device, n))?.pop()?;
        *pool.bytes.entry(device).or_default() -= bytes;
        Some(b)
    }

    /// Buffers pooled for `device`.
    pub(super) fn held(device: usize) -> usize {
        let pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.count(Some(device))
    }

    /// Free every pooled buffer of `device`.
    pub(super) fn release(device: usize) {
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.f32s.retain(|k, _| k.0 != device);
        pool.bf16s.retain(|k, _| k.0 != device);
        pool.f16s.retain(|k, _| k.0 != device);
        pool.i32s.retain(|k, _| k.0 != device);
        pool.order.retain(|(_, k)| k.0 != device);
        pool.bytes.remove(&device);
    }

    /// Pool `b` (whose `home` is `None`, so dropping it later frees it).
    pub(super) fn give<E: Word>(device: usize, b: Buffer<E>) {
        let mut guard = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let pool = &mut *guard;
        let cap = b.capacity();
        let (key, bytes, seq) = ((device, TypeId::of::<E>(), cap), cap * E::BYTES, pool.next);
        pool.next += 1;
        pool.stacks::<E>().entry((device, cap)).or_default().push((seq, bytes, b));
        let lent = pool.lent.entry(device).or_default();
        *lent = lent.saturating_sub(bytes);
        pool.order.push_back((seq, key));
        *pool.bytes.entry(device).or_default() += bytes;
        let held = pool.count(None);
        HELD.fetch_max(held as u64, std::sync::atomic::Ordering::Relaxed);
        // Evict this device's oldest until it is under the cap.
        let cap = pool.caps.get(&device).copied().unwrap_or(KEEP_BYTES);
        let mut i = 0;
        while pool.bytes.get(&device).copied().unwrap_or(0) > cap && i < pool.order.len() {
            let (seq, k) = pool.order[i];
            if k.0 != device {
                i += 1;
                continue;
            }
            pool.order.remove(i);
            if let Some(freed) = pool.evict(k, seq) {
                *pool.bytes.entry(device).or_default() -= freed;
                *pool.evicted.entry(device).or_default() += freed;
            }
        }
        // Drop `order` entries whose buffers were taken, so it stays the size of the pool.
        if pool.order.len() > 2 * held.max(64) {
            pool.compact();
        }
    }
}

/// Bytes of evicted scratch that may stay on a Vulkan card, kept by cached bind groups, before those go.
#[cfg(feature = "vulkan")]
const EVICTED_MOST: usize = 128 << 20;

/// Count a host copy made to convert words for the device (while profiling).
#[cfg(feature = "cuda")]
fn staged(bytes: usize) {
    if crate::profile::enabled() {
        crate::profile::plumb(crate::profile::Plumb::Staged, bytes, std::time::Duration::ZERO);
    }
}

/// Whether [`Backend::graph_step`] captures. Read once. Off under the scratch poison (its fill is a
/// host copy) and the profiler (it times on the host).
#[cfg(feature = "cuda")]
fn graphs() -> bool {
    !crate::profile::enabled()
}

/// `n` zero words, allocated zeroed: large blocks arrive as the OS's demand-zero pages, zeroed
/// on first touch by whichever worker writes them, instead of by one thread here.
///
/// `vec![E::default(); n]` cannot do this for `Bf16` / `F16` (std's zeroed-allocation path knows
/// only primitive zeros), so it wrote every byte serially: 18.6 GB over an S11 run.
#[allow(unsafe_code)]
#[expect(clippy::same_length_and_capacity, reason = "the allocation is exactly `n` elements, all initialised")]
fn zeroed_vec<E: Word>(n: usize) -> Vec<E> {
    let layout = std::alloc::Layout::array::<E>(n).expect("a buffer larger than the address space");
    if layout.size() == 0 {
        return vec![E::default(); n];
    }
    // SAFETY: `layout` has non-zero size. `alloc_zeroed` returns memory valid for `n` `E`s at
    // `E`'s alignment, or null (handled). Every `Word` is one of `f32`, `Bf16`, `F16`, `i32`
    // (the trait is sealed), each plain data whose all-zero bit pattern is a valid value (`0.0`,
    // `+0.0`, `+0.0`, `0`) and equal to `E::default()`, so all `n` elements are initialised.
    // The pointer comes from the global allocator with exactly `layout`, which is the capacity
    // and element type `Vec::from_raw_parts` needs to free it.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<E>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(ptr, n, n)
    }
}

#[cfg(feature = "cuda")]
fn len<E: Word>(b: Option<&Buffer<E>>) -> usize {
    b.map_or(0, Buffer::len)
}

/// The operands' layouts for [`Backend::try_gemm_tc_lay`]: `c = a · b` with `a` `[M, K]` and
/// `b` `[K, N]` (`Nn`), `a` stored `[K, M]` (`Tn`, `aᵀ · b`), or `b` stored `[N, K]` (`Nt`,
/// `a · bᵀ`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcLayout {
    /// `a · b`.
    Nn,
    /// `aᵀ · b`.
    Tn,
    /// `a · bᵀ`.
    Nt,
}

/// Where launches run.
#[derive(Debug, Clone, Copy)]
pub enum Backend {
    /// The host, one lane.
    Cpu,
    /// A CUDA device through one of its two PTX modules.
    #[cfg(feature = "cuda")]
    Cuda(&'static crate::cuda::Device),
    /// A Vulkan device through the SPIR-V module.
    #[cfg(feature = "vulkan")]
    Vulkan(&'static crate::vulkan::Device),
}

/// A head's weight `[vocab, hidden]` as the greedy screen and the scores read it. Either way the same
/// values, so the same screen, ids and scores.
#[derive(Clone, Copy)]
pub enum HeadWeight<'a, T: Word> {
    /// Its `bf16` table.
    Dense(&'a Buffer<T>),
    /// Its `Q6_K` blocks as the device holds them ([`crate::kq6::Kq6Buffers::raw`]), each weight
    /// rounded to `bf16` as the table's expansion rounds it. CUDA; `hidden` a multiple of 256.
    Kq6(&'a Buffer<i32>),
}

impl<'a, T: Word> From<&'a Buffer<T>> for HeadWeight<'a, T> {
    fn from(w: &'a Buffer<T>) -> Self {
        Self::Dense(w)
    }
}

#[cfg(feature = "cuda")]
impl<T: Word + Element> HeadWeight<'_, T> {
    /// Whether it holds exactly `[n, k]` in a form the kernels read.
    fn holds(&self, n: usize, k: usize) -> bool {
        match self {
            Self::Dense(w) => w.len() == n * k,
            Self::Kq6(raw) => k.is_multiple_of(256) && raw.len() == n * k / 256 * 56,
        }
    }

    /// Its device address.
    fn addr(&self, dev: &crate::cuda::Device) -> Result<u64, Error> {
        match self {
            Self::Dense(w) => cuda_addr(dev, w),
            Self::Kq6(raw) => cuda_addr(dev, raw),
        }
    }
}

/// The weight formats the batch-invariant tensor-core decode products read
/// ([`Backend::try_gemv_kq_tc`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcKind {
    /// llama.cpp's `Q4_K`.
    Q4,
    /// `Q5_K`.
    Q5,
    /// `Q6_K`, re-laid on 56 words a block.
    Q6,
    /// `Q8_0`, re-laid on 9 words a block of 32.
    Q8,
}

impl TcKind {
    /// Device words 256 weights take.
    #[must_use]
    pub fn words(self) -> usize {
        match self {
            Self::Q4 => 36,
            Self::Q5 => 44,
            Self::Q6 => 56,
            Self::Q8 => 72,
        }
    }

    /// Threads a block of its products takes for up to 8 tokens and up to 16 (where not split onto
    /// 256: `Device::tc_kq_split`).
    #[cfg(feature = "cuda")]
    fn threads(self) -> (u32, u32) {
        match self {
            Self::Q4 | Self::Q5 | Self::Q6 => (128, 128),
            Self::Q8 => (256, 512),
        }
    }
}

impl Backend {
    /// Open the backend for `lowering` (device 0).
    ///
    /// # Errors
    /// [`Error::LoweringUnavailable`] if it is not compiled in, [`Error::Device`] if the
    /// device does not open.
    pub fn open(lowering: Lowering) -> Result<Self, Error> {
        match lowering {
            Lowering::Cpu => Ok(Backend::Cpu),
            #[cfg(feature = "cuda")]
            Lowering::Nvptx => Ok(Backend::Cuda(crate::cuda::Device::open(0)?)),
            #[cfg(feature = "cuda")]
            Lowering::Nvvm => Ok(Backend::Cuda(crate::cuda::Device::open_nvvm(0)?)),
            #[cfg(feature = "vulkan")]
            Lowering::SpirV => Ok(Backend::Vulkan(crate::vulkan::Device::open()?)),
            #[allow(unreachable_patterns)]
            _ => Err(Error::LoweringUnavailable),
        }
    }

    /// The lowering this backend runs.
    #[must_use]
    pub fn lowering(&self) -> Lowering {
        match self {
            Backend::Cpu => Lowering::Cpu,
            #[cfg(feature = "cuda")]
            Backend::Cuda(d) => d.lowering(),
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(_) => Lowering::SpirV,
        }
    }

    /// Lanes per block: 1 on the CPU, one warp / subgroup on a GPU.
    #[must_use]
    pub fn lanes(&self) -> usize {
        match self {
            Backend::Cpu => 1,
            #[allow(unreachable_patterns)]
            _ => 32,
        }
    }

    /// Whether this backend stores `T`. Every lowering has an `f32` and a `bf16` entry; the
    /// check stays so that another storage width fails as [`Error::LoweringUnavailable`]
    /// rather than as a miscompute.
    #[must_use]
    pub fn stores<T: Element>(&self) -> bool {
        matches!(<T as Element>::BYTES, 2 | 4)
    }

    /// Copy host words to a new buffer.
    ///
    /// # Errors
    /// [`Error::Device`] on a failed allocation or copy.
    #[track_caller]
    pub fn upload<E: Word>(&self, src: &[E]) -> Result<Buffer<E>, Error> {
        if !crate::profile::enabled() {
            return self.upload_inner(src);
        }
        crate::profile::upload_site(std::panic::Location::caller(), src.len() * E::BYTES);
        let t0 = std::time::Instant::now();
        let r = self.upload_inner(src);
        crate::profile::plumb(crate::profile::Plumb::Upload, src.len() * E::BYTES, t0.elapsed());
        r
    }

    /// `bytes`, a whole number of little-endian `E` words, uploaded: on CUDA copied straight into
    /// the buffer's memory; `None` elsewhere (the caller forms the words on the host). A
    /// checkpoint's tensor already in the model's element type, which was decoded word by word
    /// into a host vector first.
    ///
    /// # Errors
    /// As [`Self::upload`]; [`Error::ShapeMismatch`] if `bytes` is not whole words.
    #[track_caller]
    #[allow(unused_variables, reason = "the CPU-only build has no device")]
    pub fn try_upload_le<E: Word>(&self, bytes: &[u8]) -> Result<Option<Buffer<E>>, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(d) = self {
            if crate::profile::enabled() {
                crate::profile::upload_site(std::panic::Location::caller(), bytes.len());
                crate::profile::plumb(crate::profile::Plumb::Upload, bytes.len(), std::time::Duration::ZERO);
            }
            let s = d.upload_le::<E::Dev>(bytes)?;
            return Ok(Some(Buffer { len: bytes.len() / E::BYTES, store: Store::Cuda(s), home: None, alias: false }));
        }
        Ok(None)
    }

    /// `bytes` as little-endian 32-bit words (the last zero-padded), uploaded: on CUDA copied
    /// straight into the words' memory, elsewhere through `quant4::words`. A 4-bit tensor's packed
    /// nibbles, which were rebuilt as words on the host first (a host copy of every one).
    ///
    /// # Errors
    /// As [`Self::upload`].
    #[track_caller]
    pub fn upload_le_words(&self, bytes: &[u8]) -> Result<Buffer<i32>, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(d) = self {
            let n = bytes.len().div_ceil(4);
            if crate::profile::enabled() {
                crate::profile::upload_site(std::panic::Location::caller(), bytes.len());
                crate::profile::plumb(crate::profile::Plumb::Upload, bytes.len(), std::time::Duration::ZERO);
            }
            return Ok(Buffer { len: n, store: Store::Cuda(d.upload_le_words(bytes)?), home: None, alias: false });
        }
        self.upload(&crate::quant4::words(bytes))
    }

    /// Whether this backend's kernels read `Q4_K` weights in [`crate::kq4::by_lane`]'s order
    /// ([`crate::vulkan::Device::reads_lane_order`]): only where every product of them runs on tensor
    /// cores, since the row entries and the expansions read the file's order alone.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    #[must_use]
    pub fn reads_lane_order(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(d) => crate::ops::tensor_cores() && self.has_tensor_core_prefill() && d.reads_lane_order(),
            _ => false,
        }
    }

    /// Whether `raw` is a `Q4_K` weight [`Self::upload_lane_order`] uploaded.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    #[allow(clippy::unused_self, unused_variables, reason = "only Vulkan has the order")]
    #[must_use]
    pub fn in_lane_order(&self, raw: &Buffer<i32>) -> bool {
        #[cfg(feature = "vulkan")]
        if let Store::Vulkan(b) = &raw.store {
            return crate::vulkan::in_lane_order(b);
        }
        false
    }

    /// `bytes` ([`crate::kq4::by_lane`]'s) uploaded and marked as in that order, and with `wide` as holding large
    /// scales ([`crate::kq4::wide_scales`]); `None` off Vulkan.
    ///
    /// # Errors
    /// [`Error::Device`] on a failed upload.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    #[allow(unused_variables, clippy::unnecessary_wraps, reason = "only Vulkan has the order")]
    pub fn upload_lane_order(&self, bytes: &[u8], wide: bool) -> Result<Option<Buffer<i32>>, Error> {
        match self {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(d) => Ok(Some(Buffer {
                len: bytes.len() / 4,
                store: Store::Vulkan(d.storage_lanes(bytes, wide)),
                home: None,
                alias: false,
            })),
            _ => Ok(None),
        }
    }

    /// Overwrite `dst` with `src` (the same length) in place: the new contents of a buffer
    /// that lives on, with no allocation (the optimiser's adapter update, each step).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] on a length mismatch, [`Error::LoweringUnavailable`] if `dst`
    /// is not this backend's, [`Error::Device`] on a failed copy.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    #[track_caller]
    pub fn write<E: Word>(&self, dst: &mut Buffer<E>, src: &[E]) -> Result<(), Error> {
        crate::profile::kind_site("write", std::panic::Location::caller(), src.len() * E::BYTES);
        if dst.len != src.len() {
            return Err(Error::ShapeMismatch);
        }
        let t0 = crate::profile::enabled().then(std::time::Instant::now);
        match (self, &mut dst.store) {
            (Backend::Cpu, Store::Host(v)) => v.copy_from_slice(src),
            #[cfg(feature = "cuda")]
            (Backend::Cuda(d), Store::Cuda(s)) => {
                if !src.is_empty() {
                    d.write(s, E::dev_slice(src))?;
                }
            }
            #[cfg(feature = "vulkan")]
            (Backend::Vulkan(d), Store::Vulkan(b)) => {
                let mut bytes = Vec::with_capacity(src.len() * E::BYTES);
                for &w in src {
                    w.put(&mut bytes);
                }
                d.write_storage(b, &bytes);
            }
            #[allow(unreachable_patterns)]
            _ => return Err(Error::LoweringUnavailable),
        }
        if let Some(t0) = t0 {
            crate::profile::plumb(crate::profile::Plumb::Write, src.len() * E::BYTES, t0.elapsed());
        }
        Ok(())
    }

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        clippy::unnecessary_wraps,
        clippy::unused_self,
        reason = "one body for every compiled lowering; on the CPU-only build some arms vanish"
    )]
    fn upload_inner<E: Word>(&self, src: &[E]) -> Result<Buffer<E>, Error> {
        let store = match self {
            Backend::Cpu => Store::Host(src.to_vec()),
            #[cfg(feature = "cuda")]
            Backend::Cuda(d) => {
                if src.is_empty() {
                    staged(E::BYTES);
                    Store::Cuda(d.upload(&[E::Dev::default()])?)
                } else {
                    Store::Cuda(d.upload(E::dev_slice(src))?)
                }
            }
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(d) => {
                let mut bytes = Vec::with_capacity(src.len() * E::BYTES);
                for &w in src {
                    w.put(&mut bytes);
                }
                Store::Vulkan(d.storage(&bytes))
            }
        };
        Ok(Buffer { len: src.len(), store, home: None, alias: false })
    }

    /// A new zero-filled buffer of `n` words.
    ///
    /// # Errors
    /// [`Error::Device`] on a failed allocation.
    #[track_caller]
    pub fn zeros<E: Word>(&self, n: usize) -> Result<Buffer<E>, Error> {
        if !crate::profile::enabled() {
            return self.zeros_inner(n);
        }
        crate::profile::alloc_site(std::panic::Location::caller(), n * E::BYTES);
        let t0 = std::time::Instant::now();
        let r = self.zeros_inner(n);
        crate::profile::plumb(crate::profile::Plumb::Alloc, n * E::BYTES, t0.elapsed());
        r
    }

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        clippy::unnecessary_wraps,
        clippy::unused_self,
        reason = "one body for every compiled lowering; on the CPU-only build some arms vanish"
    )]
    fn zeros_inner<E: Word>(&self, n: usize) -> Result<Buffer<E>, Error> {
        let store = match self {
            Backend::Cpu => Store::Host(zeroed_vec(n)),
            // Inside a captured step a pooled buffer, zeroed on the stream: dropped, it goes back
            // to the pool, where a buffer of its own would be freed inside the graph.
            #[cfg(feature = "cuda")]
            Backend::Cuda(d) if d.capturing() => {
                let mut b = self.scratch::<E>(n)?;
                let Store::Cuda(s) = &mut b.store else { return Err(Error::LoweringUnavailable) };
                d.zero(s)?;
                return Ok(b);
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(d) => Store::Cuda(d.zeros::<E::Dev>(n.max(1))?),
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(d) => Store::Vulkan(d.storage_zeros(n * E::BYTES)?),
        };
        Ok(Buffer { len: n, store, home: None, alias: false })
    }

    /// A buffer of `n` words whose contents are **unspecified**, for a caller whose next op
    /// overwrites every element before anything reads one (a dequantised weight, a GEMM or
    /// elementwise output). When this device's scratch pool holds a buffer of exactly `n` words
    /// of `E`, it is returned as it was left: no allocation and no zero fill. Otherwise it is a
    /// new [`Backend::zeros`]. Either way the buffer goes back to the pool when it is dropped.
    ///
    /// # Errors
    /// As [`Backend::zeros`].
    #[track_caller]
    pub fn scratch<E: Word>(&self, n: usize) -> Result<Buffer<E>, Error> {
        let device = self.pool_key();
        // On CUDA a buffer's storage is its size class: lengths within a class share pooled
        // buffers (a pass's lengths vary with its padding, and every layer's tensors are live at
        // once when checkpoints are kept whole), where each exact length was its own allocation.
        let class = match self {
            #[cfg(feature = "cuda")]
            // (Zero words still take a one-word allocation: its class is one.)
            Backend::Cuda(_) => size_class(n.max(1)),
            _ => n,
        };
        let mut b = if let Some(b) = pool::take::<E>(device, class) {
            if crate::profile::enabled() {
                crate::profile::plumb(crate::profile::Plumb::Scratch, n * E::BYTES, std::time::Duration::ZERO);
            }
            b
        } else {
            // A miss: the pool's cap follows the room the device has.
            if let Some(free) = self.free_bytes() {
                pool::set_room(device, free);
            }
            // On Vulkan a cached bind group keeps an evicted buffer alive: a dropped KV cache of 2.4 GB stayed on the
            // card beside the next one.
            #[cfg(feature = "vulkan")]
            if let Backend::Vulkan(dev) = self
                && pool::evicted(device, EVICTED_MOST)
            {
                dev.free_dropped(false)?;
            }
            match self.fresh(class) {
                Ok(b) => b,
                // Out of memory with buffers pooled, or (Vulkan) dropped and still on the card: free them, try once more.
                Err(e) => {
                    if pool::held(device) == 0 && self.lowering() != Lowering::SpirV {
                        return Err(e);
                    }
                    pool::release(device);
                    #[cfg(feature = "vulkan")]
                    if let Backend::Vulkan(dev) = self {
                        dev.free_dropped(true)?;
                    }
                    self.fresh(class)?
                }
            }
        };
        b.len = n;
        pool::lend(device, b.capacity() * E::BYTES);
        b.home = Some(device);
        Ok(b)
    }

    /// `len` words of `b` from word `at`, in place ([`View`]): `None` (the caller copies instead)
    /// where the backend has no device views (only CUDA does).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] past `b`'s end.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn view<'a, E: Word>(&self, b: &'a Buffer<E>, at: usize, len: usize) -> Result<Option<View<'a, E>>, Error> {
        if at.checked_add(len).is_none_or(|end| end > b.len) {
            return Err(Error::ShapeMismatch);
        }
        #[cfg(feature = "cuda")]
        if let (Backend::Cuda(d), Store::Cuda(s)) = (self, &b.store) {
            use cudarc::driver::DevicePtr as _;
            let base = s.device_ptr(d.stream()).0;
            let store = Store::Cuda(d.alias::<E::Dev>(base, at, len));
            return Ok(Some(View {
                buf: Buffer { len, store, home: None, alias: true },
                _parent: std::marker::PhantomData,
            }));
        }
        Ok(None)
    }

    /// Whether [`Self::view`] gives views here (CUDA).
    #[must_use]
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn has_views(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(_) = self {
            return true;
        }
        false
    }

    /// `len` words of `b` from `at`: `b` itself when that is all of it, else a [`View`].
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] past `b`'s end; [`Error::LoweringUnavailable`] for a window where
    /// the backend has no views.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn part<'a, E: Word>(&self, b: &'a Buffer<E>, at: usize, len: usize) -> Result<Part<'a, E>, Error> {
        if at == 0 && len == b.len {
            return Ok(Part::Whole(b));
        }
        self.view(b, at, len)?.map(Part::View).ok_or(Error::LoweringUnavailable)
    }

    /// [`Self::view`] for writing ([`ViewMut`]).
    ///
    /// # Errors
    /// As [`Self::view`].
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn view_mut<'a, E: Word>(
        &self,
        b: &'a mut Buffer<E>,
        at: usize,
        len: usize,
    ) -> Result<Option<ViewMut<'a, E>>, Error> {
        if at.checked_add(len).is_none_or(|end| end > b.len) {
            return Err(Error::ShapeMismatch);
        }
        #[cfg(feature = "cuda")]
        if let (Backend::Cuda(d), Store::Cuda(s)) = (self, &mut b.store) {
            use cudarc::driver::DevicePtrMut as _;
            let base = s.device_ptr_mut(d.stream()).0;
            let store = Store::Cuda(d.alias::<E::Dev>(base, at, len));
            return Ok(Some(ViewMut {
                buf: Buffer { len, store, home: None, alias: true },
                _parent: std::marker::PhantomData,
            }));
        }
        Ok(None)
    }

    /// A new buffer for [`Backend::scratch`]'s pool miss. On CUDA it is allocated without the
    /// zero fill, since scratch contents are unspecified anyway. The host's `zeros` is already
    /// demand-zero pages, and wgpu zero-initialises every buffer itself.
    #[track_caller]
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn fresh<E: Word>(&self, n: usize) -> Result<Buffer<E>, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(d) = self {
            let t0 = crate::profile::enabled().then(std::time::Instant::now);
            let s = d.alloc_uninit::<E::Dev>(n.max(1))?;
            if let Some(t0) = t0 {
                crate::profile::plumb(crate::profile::Plumb::Fresh, n * E::BYTES, t0.elapsed());
            }
            return Ok(Buffer { len: n, store: Store::Cuda(s), home: None, alias: false });
        }
        self.zeros(n)
    }

    /// A pooled buffer holding a copy of `src`: [`Backend::scratch`] of `src.len()` words, then
    /// [`Backend::write`]. For per-step inputs (token ids, labels, an offloaded checkpoint) that
    /// would otherwise be a new device buffer every call. It returns to the pool when dropped.
    ///
    /// # Errors
    /// As [`Backend::scratch`] and [`Backend::write`].
    #[track_caller]
    pub fn upload_scratch<E: Word>(&self, src: &[E]) -> Result<Buffer<E>, Error> {
        if src.is_empty() {
            return self.upload(src);
        }
        let mut b = self.scratch::<E>(src.len())?;
        self.write(&mut b, src)?;
        Ok(b)
    }

    /// Free every buffer in this device's scratch pool: memory handed back to the allocator (or
    /// the driver), for a caller that is done with a model, or a measurement that must start
    /// from an empty pool. Buffers still alive return to the pool when dropped, as usual.
    pub fn release_scratch(&self) {
        pool::release(self.pool_key());
        // Cached bind groups and work not finished keep the buffers alive: with them the memory really goes.
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            // A lost device is reported by the next launch or wait.
            let _ = dev.free_dropped(true);
        }
        // And the driver's own pool, which keeps what the scratch pool just freed (CUDA).
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            dev.trim_driver_pool();
        }
    }

    /// Which device a pooled buffer belongs to: 0 for the host, the device's address otherwise
    /// (the nvptx and nvvm rows are different devices, each with its own context).
    /// A zeroed buffer of at least `n` words of `E` on this device, kept for the process (grown
    /// when a longer one is asked for; each is allocated once and never freed): the `x · Aᵀ` of an
    /// adapter whose `B` is still zero, read where it would have been formed (`Adapter::zero_b`).
    ///
    /// # Errors
    /// As [`Self::zeros`].
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn zeros_kept<E: Word>(&self, n: usize) -> Result<&'static Buffer<E>, Error>
    where
        Buffer<E>: Send + Sync,
    {
        use std::any::{Any, TypeId};
        type Kept = Vec<(usize, TypeId, usize, &'static (dyn Any + Send + Sync))>;
        static KEPT: std::sync::Mutex<Kept> = std::sync::Mutex::new(Vec::new());
        let (key, ty) = (self.pool_key(), TypeId::of::<E>());
        let mut kept = KEPT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(b) =
            kept.iter().filter(|e| e.0 == key && e.1 == ty && e.2 >= n).find_map(|e| e.3.downcast_ref::<Buffer<E>>())
        {
            return Ok(b);
        }
        let b: &'static Buffer<E> = Box::leak(Box::new(self.zeros::<E>(n.max(1 << 12))?));
        kept.push((key, ty, b.len(), b));
        Ok(b)
    }

    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn pool_key(&self) -> usize {
        match self {
            Backend::Cpu => 0,
            #[cfg(feature = "cuda")]
            Backend::Cuda(d) => std::ptr::from_ref::<crate::cuda::Device>(d) as usize,
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(d) => std::ptr::from_ref::<crate::vulkan::Device>(d) as usize,
        }
    }

    /// Copy a buffer back to the host (after every launch before it has finished).
    ///
    /// # Errors
    /// [`Error::Device`] on a failed copy.
    #[track_caller]
    pub fn download<E: Word>(&self, b: &Buffer<E>) -> Result<Vec<E>, Error> {
        crate::profile::kind_site("download", std::panic::Location::caller(), b.len() * E::BYTES);
        if !crate::profile::enabled() {
            return self.download_inner(b);
        }
        let t0 = std::time::Instant::now();
        let r = self.download_inner(b);
        crate::profile::plumb(crate::profile::Plumb::Download, b.len() * E::BYTES, t0.elapsed());
        r
    }

    /// [`Self::download`] of `out.len()` words of an `i32` buffer into `out` (no vector): the
    /// same transfer, counted as one.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] past `b`'s end, device errors.
    #[track_caller]
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn download_into(&self, b: &Buffer<i32>, out: &mut [i32]) -> Result<(), Error> {
        if out.len() > b.len {
            return Err(Error::ShapeMismatch);
        }
        crate::profile::kind_site("download", std::panic::Location::caller(), out.len() * 4);
        let t0 = crate::profile::enabled().then(std::time::Instant::now);
        match &b.store {
            Store::Host(v) => out.copy_from_slice(&v[..out.len()]),
            #[cfg(feature = "cuda")]
            Store::Cuda(s) => {
                let Backend::Cuda(d) = self else { return Err(Error::LoweringUnavailable) };
                d.download_into(&s.slice(0..out.len()), out)?;
            }
            #[cfg(feature = "vulkan")]
            Store::Vulkan(_) => {
                let words = self.download_inner(b)?;
                out.copy_from_slice(&words[..out.len()]);
            }
        }
        if let Some(t0) = t0 {
            crate::profile::plumb(crate::profile::Plumb::Download, out.len() * 4, t0.elapsed());
        }
        Ok(())
    }

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        clippy::unnecessary_wraps,
        clippy::unused_self,
        reason = "one body for every compiled lowering; on the CPU-only build some arms vanish"
    )]
    fn download_inner<E: Word>(&self, b: &Buffer<E>) -> Result<Vec<E>, Error> {
        match &b.store {
            Store::Host(v) => Ok(v.clone()),
            #[cfg(feature = "cuda")]
            Store::Cuda(s) => {
                let Backend::Cuda(d) = self else { return Err(Error::LoweringUnavailable) };
                // The buffer's own words: a pooled one's storage may run past them.
                let words = d.download_view(&s.slice(0..b.len))?;
                Ok(words.into_iter().map(E::host).collect())
            }
            #[cfg(feature = "vulkan")]
            Store::Vulkan(buf) => {
                let Backend::Vulkan(d) = self else { return Err(Error::LoweringUnavailable) };
                let bytes = d.read(buf, b.len * E::BYTES)?;
                #[expect(
                    clippy::chunks_exact_to_as_chunks,
                    reason = "`E::BYTES` is a generic associated const; `as_chunks` needs a literal"
                )]
                let words = bytes.chunks_exact(E::BYTES).map(E::get).collect();
                Ok(words)
            }
        }
    }

    /// Run `body`, whose device work is a decode step's launches, as one CUDA graph: its launches
    /// captured, then the graph launched (the kept instance updated with the new arguments). Every
    /// launch of a one-token step went to the device by itself, ~1.9 us of gap after each (244 a
    /// step: 0.46 ms of a ~6.5 ms step, nsys). The same kernels with the same arguments in the same
    /// order: the same bits.
    ///
    /// # Errors
    /// `body`'s errors; [`Error::Device`] if the capture or its launch is refused.
    pub fn graph_step<R>(&self, body: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(d) = self
            && graphs()
            && !d.capturing()
        {
            d.graph_begin()?;
            let r = body();
            let ended = d.graph_end(r.is_ok());
            let r = r?;
            ended?;
            return Ok(r);
        }
        body()
    }

    /// Park `b` off the device: its words in host memory until [`Backend::unpark`] sends them
    /// back. On CUDA the copy goes to pinned memory in stream order, and the host does not wait
    /// for it (the host never reads a parked buffer); elsewhere it is a [`Backend::download`].
    ///
    /// # Errors
    /// As [`Backend::download`].
    pub fn park<E: Word>(&self, b: &Buffer<E>) -> Result<Parked<E>, Error> {
        let t0 = crate::profile::enabled().then(std::time::Instant::now);
        let store = match (self, &b.store) {
            #[cfg(feature = "cuda")]
            (Backend::Cuda(d), Store::Cuda(s)) if b.len > 0 => ParkedStore::Cuda(d.park(s)?),
            _ => ParkedStore::Host(self.download_inner(b)?),
        };
        if let Some(t0) = t0 {
            crate::profile::plumb(crate::profile::Plumb::Park, b.len * E::BYTES, t0.elapsed());
        }
        Ok(Parked { len: b.len, store })
    }

    /// Copy `n` words from `src[src_at..]` to `dst[dst_at..]`, on the device.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a range falls outside its buffer, [`Error::Device`] if the
    /// copy is refused.
    #[track_caller]
    pub fn copy<E: Word>(
        &self,
        src: &Buffer<E>,
        src_at: usize,
        dst: &mut Buffer<E>,
        dst_at: usize,
        n: usize,
    ) -> Result<(), Error> {
        crate::profile::kind_site("copy", std::panic::Location::caller(), n * E::BYTES);
        if src_at.checked_add(n).is_none_or(|e| e > src.len) || dst_at.checked_add(n).is_none_or(|e| e > dst.len) {
            return Err(Error::ShapeMismatch);
        }
        if n == 0 {
            return Ok(());
        }
        // The host time to issue the copy (on CUDA an enqueue on the stream; the device time is
        // in the kernels' events around it).
        let t0 = crate::profile::enabled().then(std::time::Instant::now);
        let r = match (&src.store, &mut dst.store) {
            (Store::Host(a), Store::Host(b)) => {
                b[dst_at..dst_at + n].copy_from_slice(&a[src_at..src_at + n]);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Store::Cuda(a), Store::Cuda(b)) => {
                let Backend::Cuda(d) = self else { return Err(Error::LoweringUnavailable) };
                d.copy(&a.slice(src_at..src_at + n), &mut b.slice_mut(dst_at..dst_at + n))
            }
            #[cfg(feature = "vulkan")]
            (Store::Vulkan(a), Store::Vulkan(b)) => {
                let Backend::Vulkan(d) = self else { return Err(Error::LoweringUnavailable) };
                d.copy(E::BYTES, a, src_at * E::BYTES, b, dst_at * E::BYTES, n * E::BYTES)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::LoweringUnavailable),
        };
        if let Some(t0) = t0 {
            crate::profile::plumb(crate::profile::Plumb::Copy, n * E::BYTES, t0.elapsed());
        }
        r
    }

    /// Wait for every launch so far.
    ///
    /// # Errors
    /// [`Error::Device`] if the device fails.
    pub fn sync(&self) -> Result<(), Error> {
        match self {
            Backend::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            Backend::Cuda(d) => d.sync(),
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(d) => d.wait(),
        }
    }

    /// Lane groups to launch for an `m × n × k` GEMM on this backend: every row's tile is
    /// 4 × 8; the rows differ in their `k <= 32` outputs per lane. The shape never changes a
    /// result.
    #[must_use]
    pub fn gemm_groups(&self, m: usize, n: usize, k: usize) -> usize {
        match self.lowering() {
            // rustc-NVPTX's crate enables `small-outs`; NVVM's, `small-outs-4`.
            Lowering::Nvptx => mylodon_core::kernel::gemm::groups_with(m, n, k, 4, 8, 8),
            Lowering::Nvvm => mylodon_core::kernel::gemm::groups_with(m, n, k, 4, 8, 4),
            _ => mylodon_core::kernel::gemm::groups(m, n, k),
        }
    }

    /// Tensor-core `c = r(alpha · a · bᵀ)`, or `r(alpha · a · bᵀ + c)` when `accumulate`: `a` is
    /// `[m, k]`, `b` `[n, k]`, `bf16`. Returns `Ok(false)` — having done nothing — when this
    /// backend cannot take it (not CUDA, no `sm_80` module, not `bf16`, `n % 8 != 0`, `k % 16 !=
    /// 0`), so the caller runs the bit-identical GEMM instead.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc<T: Word + Element>(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        accumulate: bool,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16" || m == 0 || !n.is_multiple_of(8) || !k.is_multiple_of(16) {
                return Ok(false);
            }
            let Some((func, (bm, bn))) = dev.tc_function(m, n) else { return Ok(false) };
            // At least the operands' extents: the loss head reuses chunk-sized scratch, larger than
            // a short last chunk's rows. The kernel touches only the first `m·k`, `n·k`, `m·n`.
            if a.len() < m * k || b.len() < n * k || c.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            if self.try_gemm_tc_blk(dev, (m, n, k, false, false), alpha, accumulate, (a, b), c, Blk::Bf16)? {
                return Ok(true);
            }
            // A long `K` on the 32 x 64 tile: split it (`gemm_tc_bf16_split`), so the blocks in
            // flight share one slice of each operand -- the loss head's `dX` (`K = 128256`) walked
            // whole re-read its 65 MB `A` from DRAM once per column-tile.
            let tiles = m.div_ceil(bm) * n.div_ceil(bn);
            let splits = tc_splitk(k);
            if splits > 1
                && m > 16
                && k.is_multiple_of(64)
                && tiles <= crate::cuda::TC_SPLIT_TILES
                && let Some((sfunc, (sbm, sbn), counts)) = dev.tc_split()
                && (sbm, sbn) == (bm, bn)
            {
                let part = self.scratch::<f32>(splits * tiles * bm * bn)?;
                let (Store::Cuda(sa), Store::Cuda(sb), Store::Cuda(sc), Store::Cuda(sp)) =
                    (&a.store, &b.store, &mut c.store, &part.store)
                else {
                    return Err(Error::LoweringUnavailable);
                };
                let grid = u(tiles * splits)?;
                let (mu, nu, ku, su, acc) = (u(m)?, u(n)?, u(k)?, u(splits)?, u32::from(accumulate));
                let mut run =
                    || launch_tc_lay(dev, sfunc, grid, sa, sb, &mut *sc, sp, counts, mu, nu, ku, su, alpha, acc);
                if crate::profile::enabled() {
                    let (r, t) = dev.gpu_time(&mut run)?;
                    r?;
                    crate::profile::record(crate::profile::GEMM_TC, t);
                    crate::profile::record_shape(crate::profile::GEMM_TC, m, n, ku, t);
                } else {
                    run()?;
                }
                return Ok(true);
            }
            let (Store::Cuda(sa), Store::Cuda(sb), Store::Cuda(sc)) = (&a.store, &b.store, &mut c.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let grid = u32::try_from(m.div_ceil(bm) * n.div_ceil(bn)).map_err(|_| Error::Geometry)?;
            let (mu, nu, ku) = (u(m)?, u(n)?, u(k)?);
            let acc = u32::from(accumulate);
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(|| launch_tc(dev, func, grid, sa, sb, sc, mu, nu, ku, alpha, acc))?;
                r?;
                crate::profile::record(crate::profile::GEMM_TC, t);
                crate::profile::record_shape(crate::profile::GEMM_TC, m, n, ku, t);
            } else {
                launch_tc(dev, func, grid, sa, sb, sc, mu, nu, ku, alpha, acc)?;
            }
            return Ok(true);
        }
        // Vulkan: the cooperative-matrix GEMM (`wgsl/gemm_coop.wgsl`) where the adapter has one.
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            if <T as Element>::NAME != "bf16" || !dev.has_coop() {
                return Ok(false);
            }
            if a.len() < m * k || b.len() < n * k || c.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Vulkan(sa), Store::Vulkan(sb), Store::Vulkan(sc)) = (&a.store, &b.store, &c.store) else {
                return Ok(false);
            };
            return coop_timed(dev, crate::profile::GEMM_TC, (m, n, k), &mut || {
                dev.gemm_coop(m, n, k, alpha, accumulate, sa, (sb, crate::vulkan::CoopB::Bf16), sc)
            });
        }
        Ok(false)
    }

    /// [`Self::try_gemm_tc`]'s block-tiled route (`gemm_tc_bf16_blk`); `Ok(false)` when it does
    /// not apply.
    ///
    /// 128 x 128 block tiles with both operands through shared memory (`gemm_tc_bf16_blk`,
    /// three swizzled `cp.async` stages, one barrier a 32-`k` step), so every operand element
    /// crosses from L2 once per block instead of once per warp tile; `K` split until the grid has
    /// [`blk_target`] blocks an SM. The loss head: `dX` 6.64 -> 4.96 ms, the logits 4.58 -> 4.41
    /// ms (the two-stage version lost there, 4.88: latency on two barriers a step).
    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_arguments,
        clippy::trivially_copy_pass_by_ref,
        reason = "the product's operands; `Backend`'s size depends on the compiled lowerings"
    )]
    fn try_gemm_tc_blk<S: Word, T: Word>(
        &self,
        dev: &crate::cuda::Device,
        (m, n, k, kn, ab): (usize, usize, usize, bool, bool),
        alpha: f32,
        accumulate: bool,
        (a, b): (&Buffer<S>, &Buffer<S>),
        c: &mut Buffer<T>,
        kind: Blk<'_>,
    ) -> Result<bool, Error> {
        if m > 64
            && k.is_multiple_of(32)
            && n.is_multiple_of(if kn { 128 } else { 2 })
            && let Some((bfunc, counts, threads)) = match (kind, ab, dev.tc_blk64(kn)) {
                (Blk::H16(rs), ..) => dev.tc_h16(usize::from(rs.is_some())).map(|(f, c)| (f, c, 128)),
                (Blk::Bf16, true, _) => dev.tc_blk_ab().map(|(f, c)| (f, c, 128)),
                (Blk::Bf16, false, Some((f, c))) if true => Some((f, c, 128)),
                (Blk::Bf16, false, _) => dev.tc_blk(kn).map(|(f, c)| (f, c, 256)),
            }
        {
            let tiles = m.div_ceil(128) * n.div_ceil(128);
            if tiles <= crate::cuda::TC_SPLIT_TILES {
                let splits = (blk_target() * dev.sms()).div_ceil(tiles).clamp(1, (k / 256).max(1));
                // `blocks` a tile, and the entry's argument (`gemm_blk`'s `INNER` entries).
                let (blocks, su) = match kind {
                    Blk::Bf16 if !ab && !kn && threads == 128 => blk_slices((m, k), splits),
                    _ => (splits, splits),
                };
                // A last partial row block on 32-row tiles (`gemm_tc_bf16_blk_w64m`, the same bits,
                // at the full product's `splits`): 898 tokens, 7 + 1 small row blocks for 8 of 128.
                let (bfunc, launched) = match (kind, ab, kn, threads, dev.tc_blk_w64m()) {
                    (Blk::Bf16, false, false, 128, Some(f)) if m >= 128 && !m.is_multiple_of(128) => {
                        (f, (m / 128 + (m % 128).div_ceil(32)) * n.div_ceil(128))
                    }
                    _ => (bfunc, tiles),
                };
                // Tiles left over from whole rounds of the SMs, on quarter tiles ([`blk_cut`]).
                let (bfunc, launched, cut) = match (kind, ab, kn, threads, dev.tc_blk_w64m()) {
                    (Blk::Bf16, false, false, 128, Some(f))
                        if blocks == 1 && m.is_multiple_of(128) && blk_cut(tiles, dev.sms()) > 0 =>
                    {
                        let cut = blk_cut(tiles, dev.sms());
                        BLK_CUT_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        (f, tiles + 3 * cut, cut)
                    }
                    _ => (bfunc, launched, 0),
                };
                let part = if blocks > 1 {
                    Some(self.scratch::<f32>(blocks * tiles.max(launched) * 128 * 128)?)
                } else {
                    None
                };
                let (Store::Cuda(sa), Store::Cuda(sb), Store::Cuda(sc)) = (&a.store, &b.store, &mut c.store) else {
                    return Err(Error::LoweringUnavailable);
                };
                let sp: &cudarc::driver::CudaSlice<f32> = match part.as_ref().map(|p| &p.store) {
                    Some(Store::Cuda(p)) => p,
                    _ => &dev.dummies().f32,
                };
                let grid = u(launched * blocks)?;
                let (mu, nu, ku, su, acc) = (u(m)?, u(n)?, u(k)?, u(su)?, u32::from(accumulate) | (u(cut)? << 16));
                let rs = match kind {
                    Blk::H16(Some(Buffer { store: Store::Cuda(r), .. })) => Some(r),
                    Blk::H16(Some(_)) => return Err(Error::LoweringUnavailable),
                    _ => None,
                };
                let mut run = || {
                    launch_tc_lay_with(
                        dev,
                        bfunc,
                        (grid, threads),
                        sa,
                        sb,
                        &mut *sc,
                        sp,
                        counts,
                        mu,
                        nu,
                        ku,
                        su,
                        alpha,
                        acc,
                        rs,
                    )
                };
                if crate::profile::enabled() {
                    let (r, t) = dev.gpu_time(&mut run)?;
                    r?;
                    crate::profile::record(crate::profile::GEMM_TC, t);
                    crate::profile::record_shape(crate::profile::GEMM_TC, m, n, ku, t);
                } else {
                    run()?;
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Up to three `c_g = r(a · b_gᵀ)` of one `a` (`[m, k]`; `b_g` `[n_g, k]`) in one launch: each
    /// product the bits [`crate::ops::gemm_nt`] gives it alone (the same tiles, and the `K` splits
    /// [`Self::try_gemm_tc_blk`] picks for it), the narrow ones' blocks filling the wide one's last
    /// wave -- a layer's q / k / v, where k and v alone were 2.3 waves of the card. `Ok(false)`,
    /// having done nothing, unless CUDA with the entry, `bf16`, `m > 64`, `k % 32 == 0` and each
    /// `n_g % 2 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_blk3<T: Word + Element>(
        &self,
        (m, k): (usize, usize),
        a: &Buffer<T>,
        products: [(&Buffer<T>, usize, &mut Buffer<T>); 3],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some((func, counts)) = dev.tc_blk_g3() else { return Ok(false) };
            let tiles = |n: usize| m.div_ceil(128) * n.div_ceil(128);
            let ok = |n: usize| n > 0 && n.is_multiple_of(2) && tiles(n) <= crate::cuda::TC_SPLIT_TILES;
            if <T as Element>::NAME != "bf16"
                || m <= 64
                || k == 0
                || !k.is_multiple_of(32)
                || !products.iter().all(|(_, n, _)| ok(*n) && n.is_multiple_of(8))
            {
                return Ok(false);
            }
            if a.len() < m * k || products.iter().any(|(b, n, c)| b.len() < n * k || c.len() < m * n) {
                return Err(Error::ShapeMismatch);
            }
            // Each product's own launch: its splits of its 128-row tiles, its mixed tiles.
            let splits = products
                .each_ref()
                .map(|(_, n, _)| (blk_target() * dev.sms()).div_ceil(tiles(*n)).clamp(1, (k / 256).max(1)));
            // Each one's blocks a tile, and the entry's argument ([`blk_slices`]).
            let slices = splits.map(|s| blk_slices((m, k), s));
            let launched = products.each_ref().map(|(_, n, _)| (m / 128 + (m % 128).div_ceil(32)) * n.div_ceil(128));
            if launched.iter().sum::<usize>() > crate::cuda::TC_SPLIT_TILES {
                return Ok(false);
            }
            let blocks: usize = launched.iter().zip(&slices).map(|(t, (b, _))| t * b).sum();
            let part =
                if slices.iter().any(|&(b, _)| b > 1) { Some(self.scratch::<f32>(blocks * 128 * 128)?) } else { None };
            let sp: &cudarc::driver::CudaSlice<f32> = match part.as_ref().map(|p| &p.store) {
                Some(Store::Cuda(p)) => p,
                _ => &dev.dummies().f32,
            };
            let [(b0, n0, c0), (b1, n1, c1), (b2, n2, c2)] = products;
            let (Store::Cuda(sa), Store::Cuda(sb0), Store::Cuda(sb1), Store::Cuda(sb2)) =
                (&a.store, &b0.store, &b1.store, &b2.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (Store::Cuda(sc0), Store::Cuda(sc1), Store::Cuda(sc2)) = (&mut c0.store, &mut c1.store, &mut c2.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (grid, mu, ku) = (u(blocks)?, u(m)?, u(k)?);
            let (nu, su) = ([u(n0)?, u(n1)?, u(n2)?], [u(slices[0].1)?, u(slices[1].1)?, u(slices[2].1)?]);
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa).arg(sb0).arg(sb1).arg(sb2).arg(&mut *sc0).arg(&mut *sc1).arg(&mut *sc2).arg(sp).arg(counts);
                l.arg(&mu).arg(&nu[0]).arg(&nu[1]).arg(&nu[2]).arg(&ku).arg(&su[0]).arg(&su[1]).arg(&su[2]);
                go(l, grid, 128)
            };
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(&mut run)?;
                r?;
                crate::profile::record(crate::profile::GEMM_TC, t);
                crate::profile::record_shape(crate::profile::GEMM_TC, m, n0 + n1 + n2, ku, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// `dst[..n] = f16(src[..n])`: the `f16` products' operands. `Ok(false)`, having done nothing,
    /// unless CUDA with the entry, `src` `bf16`, `n % 8 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_to_f16<T: Word + Element>(
        &self,
        src: &Buffer<T>,
        n: usize,
        dst: &mut Buffer<F16>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16" || n == 0 || !n.is_multiple_of(8) {
                return Ok(false);
            }
            let Some((func, _)) = dev.tc_h16(2) else { return Ok(false) };
            if src.len() < n || dst.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(ss), Store::Cuda(sd)) = (&src.store, &mut dst.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (nu, grid) = (u(n)?, u((n / 8).div_ceil(256))?);
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(ss).arg(&mut *sd).arg(&nu);
                go(l, grid, 256)
            };
            timed(dev, crate::profile::TO_F16, &mut run)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether this backend has the `f16`-sum products of a long prompt ([`Self::try_gemm_half`]).
    #[must_use]
    pub fn has_half_products(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return (0..2).all(|i| dev.tc_half(i).is_some()) && dev.tc_h16(2).is_some() && dev.dq_half_ready();
        }
        false
    }

    /// One or three products `c_g = r(a · b_gᵀ)` of one `a` (`[m, k]`; `b_g` `[n_g, k]`) on `f16`
    /// operands and 32-`k` `f16` sums added into `f32` ones: up to twice the `bf16` products' rate,
    /// other bits, the same however the rows are tiled. A sum past 65,504 sets the device's
    /// overflow word ([`Self::half_overflowed`]). `Ok(false)`, having done nothing, unless CUDA
    /// with the entries, `c` `bf16`, `m > 64`, `k % 32 == 0` and each `n_g % 8 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_half<T: Word + Element>(
        &self,
        (m, k): (usize, usize),
        a: &Buffer<F16>,
        products: &mut [(&Buffer<F16>, usize, &mut Buffer<T>)],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let three = products.len() == 3;
            let Some((func, counts)) = dev.tc_half(usize::from(three)) else { return Ok(false) };
            if !(three || products.len() == 1)
                || <T as Element>::NAME != "bf16"
                || m <= 64
                || k == 0
                || !k.is_multiple_of(32)
                || products.iter().any(|(_, n, _)| *n == 0 || !n.is_multiple_of(8))
            {
                return Ok(false);
            }
            if a.len() < m * k || products.iter().any(|(b, n, c)| b.len() < n * k || c.len() < m * n) {
                return Err(Error::ShapeMismatch);
            }
            let rows = m / 128 + (m % 128).div_ceil(32);
            let tiles: usize = products.iter().map(|(_, n, _)| rows * n.div_ceil(128)).sum();
            let cut = if !three && m.is_multiple_of(128) { blk_cut(tiles, dev.sms()) } else { 0 };
            let (mu, ku, grid, over) = (u(m)?, u(k)?, u(tiles + 3 * cut)?, &dev.dummies().overflowed);
            let mut out = Vec::with_capacity(3);
            for (b, n, c) in &mut *products {
                let (Store::Cuda(b), Store::Cuda(c)) = (&b.store, &mut c.store) else {
                    return Err(Error::LoweringUnavailable);
                };
                out.push((b, u(*n)?, c));
            }
            let Store::Cuda(sa) = &a.store else { return Err(Error::LoweringUnavailable) };
            let (one, alpha, add) = (1u32, 1.0f32, u(cut)? << 16);
            let ns: Vec<u32> = out.iter().map(|(_, n, _)| *n).collect();
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa);
                for (b, ..) in &out {
                    l.arg(*b);
                }
                for (.., c) in &mut out {
                    l.arg(&mut **c);
                }
                l.arg(over).arg(counts).arg(&mu);
                for n in &ns {
                    l.arg(n);
                }
                l.arg(&ku).arg(&one);
                if three {
                    l.arg(&one).arg(&one);
                } else {
                    l.arg(&alpha).arg(&add);
                }
                go(l, grid, 128)
            };
            timed(dev, crate::profile::GEMM_TC, &mut run)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether any [`Self::try_gemm_half`] on this device has overflowed since it was opened (waits
    /// for the work queued so far). It stays set: the caller gives up `f16` sums for good.
    ///
    /// # Errors
    /// [`Error::Device`] if the read fails.
    pub fn half_overflowed(&self) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let mut word = [0.0f32];
            dev.stream().memcpy_dtoh(&dev.dummies().overflowed, &mut word).map_err(crate::cuda::dev_err)?;
            dev.stream().synchronize().map_err(crate::cuda::dev_err)?;
            return Ok(word[0] != 0.0);
        }
        Ok(false)
    }

    /// Free device memory in bytes (CUDA), for a caller deciding whether an optional buffer fits:
    /// on Windows an allocation past it does not fail, it pages to host memory and every kernel
    /// slows. `None` where the backend does not say.
    #[must_use]
    pub fn free_bytes(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return dev.mem_info().map(|(free, _)| free);
        }
        None
    }

    /// Free and total device memory in bytes, on CUDA and on Vulkan, for a caller deciding what to
    /// load or admit. The engine's own choices read [`Backend::free_bytes`], which stays silent on
    /// Vulkan: there it would change how a long prompt is cut and where a reply's cache is refused.
    /// `None` where the driver does not say.
    #[must_use]
    pub fn card_memory(&self) -> Option<(usize, usize)> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return dev.mem_info();
        }
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            let m = dev.memory()?;
            return Some((usize::try_from(m.free?).ok()?, usize::try_from(m.total).ok()?));
        }
        None
    }

    /// [`Backend::try_gemm_tc`] generic over the operands' layouts (`layout`): `c = r(alpha ·
    /// op(a) · op(b) [+ c])`, `K` split across blocks and summed in one launch when the output is
    /// too few tiles to fill the GPU. `Ok(false)`, having done nothing, when this backend cannot
    /// take it (not CUDA, no `sm_80` module, not `bf16`, `k % 16 != 0`, `n` odd, an `nt` product wide in
    /// both `N` and `K`, which is [`Backend::try_gemm_tc`]'s). Not bit-identical to the other
    /// rows (the tensor cores' own summation order); fast mode only.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_lay<T: Word + Element>(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        accumulate: bool,
        layout: TcLayout,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            // `N` even: the entries store each lane's output pair as one word.
            if <T as Element>::NAME != "bf16"
                || m == 0
                || n == 0
                || k == 0
                || !k.is_multiple_of(16)
                || !n.is_multiple_of(2)
            {
                return Ok(false);
            }
            let Some((func, (bm, bn), counts)) = dev.tc_lay_function(layout, m, n, k) else { return Ok(false) };
            if a.len() < m * k || b.len() < n * k || c.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            // Split `K` until the launch fills the GPU: these products' outputs are small (a
            // `256 x 16` `dY . B` is eight warp tiles) and their `K` long, so one warp per tile
            // would walk `K` alone ([`tc_splits`]).
            let tiles = m.div_ceil(bm) * n.div_ceil(bn);
            let splits = if tiles <= crate::cuda::TC_SPLIT_TILES { tc_splits(tiles, k) } else { 1 };
            let part = if splits > 1 { Some(self.scratch::<f32>(splits * tiles * bm * bn)?) } else { None };
            let (Store::Cuda(sa), Store::Cuda(sb), Store::Cuda(sc)) = (&a.store, &b.store, &mut c.store) else {
                return Err(Error::LoweringUnavailable);
            };
            // No split: the kernel never writes `part`, so the shared one-word dummy stands in
            // (bound read-only; one stream orders every use).
            let sp: &cudarc::driver::CudaSlice<f32> = match part.as_ref().map(|p| &p.store) {
                Some(Store::Cuda(p)) => p,
                _ => &dev.dummies().f32,
            };
            let grid = u32::try_from(tiles * splits).map_err(|_| Error::Geometry)?;
            let (mu, nu, ku, su) = (u(m)?, u(n)?, u(k)?, u(splits)?);
            let acc = u32::from(accumulate);
            let mut run = || launch_tc_lay(dev, func, grid, sa, sb, &mut *sc, sp, counts, mu, nu, ku, su, alpha, acc);
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(&mut run)?;
                r?;
                crate::profile::record(crate::profile::GEMM_TC, t);
                crate::profile::record_shape(crate::profile::GEMM_TC, m, n, ku, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Fast mode's flash attention forward on the tensor cores: `out` and `lse` as the
    /// bit-identical kernel defines them, to tolerance. `Ok(false)`, having done nothing, when this
    /// backend cannot take it (not CUDA, no `sm_80` module, not `bf16`, a head dimension other than
    /// 64, 96 or 128, more than 32 query heads per key / value head). One sequence, no window, no
    /// softcap: the caller's to check.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_attn_tc_fwd<T: Word + Element>(
        &self,
        tokens: usize,
        seqs: usize,
        heads: usize,
        kv_heads: usize,
        d: usize,
        scale: f32,
        causal: bool,
        varlen: Option<(&Buffer<i32>, usize)>,
        q: &Buffer<T>,
        k: &Buffer<T>,
        v: &Buffer<T>,
        out: &mut Buffer<T>,
        lse: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some((seqs, per, cu)) = attn_spans(dev, tokens, seqs, varlen)? else { return Ok(false) };
            if <T as Element>::NAME != "bf16"
                || kv_heads == 0
                || !heads.is_multiple_of(kv_heads)
                || heads / kv_heads > 32
            {
                return Ok(false);
            }
            if dev.tc_attn(d).is_none() && dev.tc_attn_s(d).is_none() {
                return Ok(false);
            }
            if q.len() < tokens * heads * d
                || k.len() < tokens * kv_heads * d
                || v.len() < tokens * kv_heads * d
                || out.len() < tokens * heads * d
                || lse.len() < tokens * heads
            {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sq), Store::Cuda(sk), Store::Cuda(sv), Store::Cuda(so), Store::Cuda(sl)) =
                (&q.store, &k.store, &v.store, &mut out.store, &mut lse.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            // The shared-memory entry (`qt` 16-query tiles a block, `K` / `V` staged once for them):
            // four tiles where the block fits the function's register-limited maximum (3B @ 1024
            // tokens 1397 -> 718 us), else two (the `d = 128` entry's 255 registers hold 256
            // threads: at four query heads a `K` / `V` head the four-tile block never fitted).
            // The sequences back to back: one grid `z` each, sized for the longest (`per`, each
            // one's length when they are equal, and then the `tokens` word).
            let (group, z) = (heads / kv_heads, u(seqs)?);
            let shared = dev
                .tc_attn_s(d)
                .and_then(|f| [4, 2].into_iter().find(|&qt| fits(f, 32 * qt * group)).map(|qt| (f, qt)));
            // Else the register entry, a warp a head: `hb` heads a block, the most dividing the group
            // that fit (at `d = 64` / 128 its 172 / 238 registers hold 352 / 256 threads: a group of
            // 16 at `d = 64` takes two blocks of 8, where the one block of 512 was refused).
            let (func, grid, block) = match (shared, dev.tc_attn(d)) {
                (Some((f, qt)), _) => (f, (u(per.div_ceil(16 * qt))?, u(kv_heads)?, z), u(32 * qt * group)?),
                (None, Some(func)) => {
                    let hb = (1..=group).rev().find(|&hb| group.is_multiple_of(hb) && fits(func, 32 * hb)).unwrap_or(1);
                    (func, (u(per.div_ceil(16))?, u(heads / hb)?, z), u(32 * hb)?)
                }
                // No register entry at this width (96), and too many heads a key head for the shared one.
                (None, None) => return Ok(false),
            };
            let (tu, hu, ku, causal) = (u(per)?, u(heads)?, u(kv_heads)?, u32::from(causal));
            let mut run = || {
                launch_attn_tc(dev, func, grid, block, sq, sk, sv, &mut *so, &mut *sl, tu, hu, ku, scale, causal, cu)
            };
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(&mut run)?;
                r?;
                crate::profile::record(mylodon_core::kernel::row::ATTN_FWD, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        // Vulkan: a prompt's causal attention, one sequence of at most `ATTN_PART_KEYS` tokens, on
        // the WGSL decode attention from position 0 (`Device::attn_prefill`, `lse` written too).
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self
            && <T as Element>::NAME == "bf16"
            && seqs == 1
            && varlen.is_none()
            && causal
        {
            if q.len() < tokens * heads * d
                || k.len() < tokens * kv_heads * d
                || v.len() < tokens * kv_heads * d
                || out.len() < tokens * heads * d
                || lse.len() < tokens * heads
            {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Vulkan(sq), Store::Vulkan(sk), Store::Vulkan(sv), Store::Vulkan(so), Store::Vulkan(sl)) =
                (&q.store, &k.store, &v.store, &out.store, &lse.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            // The tiled path's scores (`Device::attn_scores_len`; none where it will not run).
            let len = dev.attn_scores_len((tokens, heads, kv_heads, d));
            let scores = if len > 0 { Some(self.scratch::<f32>(len)?) } else { None };
            let ss = match scores.as_ref().map(|b| &b.store) {
                Some(Store::Vulkan(s)) => Some(s),
                _ => None,
            };
            let mut run = || dev.attn_prefill((tokens, heads, kv_heads, d), scale, (sq, sk, sv), so, sl, ss);
            return coop_timed(dev, mylodon_core::kernel::row::ATTN_FWD, (tokens, heads, d), &mut run);
        }
        Ok(false)
    }

    /// [`Self::try_attn_tc_ext`] for heads 256 wide (Gemma 3: `attn_tc_fwdx_d256`) with a sliding
    /// `window` (0: none): each query sees its own last `window` keys. With `past` 0 it is a whole
    /// causal prompt's attention. `Ok(false)`, having done nothing, where it does not run.
    ///
    /// # Errors
    /// As [`Self::try_attn_tc_ext`].
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_attn_tc_window<T: Word + Element>(
        &self,
        (tokens, past): (usize, usize),
        (heads, kv_heads, d): (usize, usize, usize),
        (scale, window): (f32, usize),
        q: &Buffer<T>,
        (k, v): (&Buffer<T>, &Buffer<T>),
        out: &mut Buffer<T>,
        lse: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16"
                || d != 256
                || tokens == 0
                || kv_heads == 0
                || !heads.is_multiple_of(kv_heads)
            {
                return Ok(false);
            }
            let Some(func) = dev.tc_attn_window() else { return Ok(false) };
            // Two warps a head's 16-query tile.
            let group = heads / kv_heads;
            let Some(qt) = [4, 2, 1].into_iter().find(|&qt| 64 * qt * group <= 1024 && fits(func, 64 * qt * group))
            else {
                return Ok(false);
            };
            let keys = past + tokens;
            if q.len() < tokens * heads * d
                || k.len() < keys * kv_heads * d
                || v.len() < keys * kv_heads * d
                || out.len() < tokens * heads * d
                || lse.len() < tokens * heads
            {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sq), Store::Cuda(sk), Store::Cuda(sv), Store::Cuda(so), Store::Cuda(sl)) =
                (&q.store, &k.store, &v.store, &mut out.store, &mut lse.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (tu, hu, ku, pu, wu) = (u(tokens)?, u(heads)?, u(kv_heads)?, u(past)?, u(window)?);
            let (grid, block) = ((u(tokens.div_ceil(16 * qt))?, ku), u(64 * qt * group)?);
            timed(dev, mylodon_core::kernel::row::ATTN_FWD, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sq).arg(sk).arg(sv).arg(&mut *so).arg(&mut *sl);
                l.arg(&tu).arg(&hu).arg(&ku).arg(&scale).arg(&pu).arg(&wu);
                go_xy(l, grid, block)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// A cache extension's attention on the tensor cores: `tokens` queries `q` (`[tokens, heads,
    /// d]`) at positions `past ..`, causal, against the cache's `k`, `v` (`[cap, kv_heads, d]`,
    /// rows `0 ..+ past + tokens` written), into `out` and `lse`. The prefill's shared-memory flash
    /// attention with its queries offset: where an extension of many tokens ran the decode
    /// attention a query at a time (an extension ~3.5x a prefill's time a token on Qwen3-4B).
    /// `Ok(false)`, having done nothing, where it does not run.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] for short buffers; [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_attn_tc_ext<T: Word + Element>(
        &self,
        (tokens, past): (usize, usize),
        (heads, kv_heads, d): (usize, usize, usize),
        scale: f32,
        q: &Buffer<T>,
        (k, v): (&Buffer<T>, &Buffer<T>),
        out: &mut Buffer<T>,
        lse: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16"
                || tokens == 0
                || kv_heads == 0
                || !heads.is_multiple_of(kv_heads)
                || heads / kv_heads > 32
            {
                return Ok(false);
            }
            let Some(func) = dev.tc_attn_x(d) else { return Ok(false) };
            let group = heads / kv_heads;
            let Some(qt) = [4, 2].into_iter().find(|&qt| fits(func, 32 * qt * group)) else { return Ok(false) };
            let keys = past + tokens;
            if q.len() < tokens * heads * d
                || k.len() < keys * kv_heads * d
                || v.len() < keys * kv_heads * d
                || out.len() < tokens * heads * d
                || lse.len() < tokens * heads
            {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sq), Store::Cuda(sk), Store::Cuda(sv), Store::Cuda(so), Store::Cuda(sl)) =
                (&q.store, &k.store, &v.store, &mut out.store, &mut lse.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let grid = (u(tokens.div_ceil(16 * qt))?, u(kv_heads)?, 1);
            let words = (u(tokens)?, u(heads)?, u(kv_heads)?, scale, u(past)?);
            let mut run =
                || launch_attn_tc_ext(dev, func, (grid, u(32 * qt * group)?), [sq, sk, sv], &mut *so, &mut *sl, words);
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(&mut run)?;
                r?;
                crate::profile::record(mylodon_core::kernel::row::ATTN_FWD, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        // Vulkan: the one-pass prompt attention with its queries at `past ..` (`Device::attn_flash_ext`).
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self
            && <T as Element>::NAME == "bf16"
            && tokens > 0
        {
            let keys = past + tokens;
            if q.len() < tokens * heads * d
                || k.len() < keys * kv_heads * d
                || v.len() < keys * kv_heads * d
                || out.len() < tokens * heads * d
                || lse.len() < tokens * heads
            {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Vulkan(sq), Store::Vulkan(sk), Store::Vulkan(sv), Store::Vulkan(so), Store::Vulkan(sl)) =
                (&q.store, &k.store, &v.store, &out.store, &lse.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let mut run =
                || dev.attn_flash_ext((tokens, past), (heads, kv_heads, d), scale, (sq, sk, sv), (so, sl));
            return coop_timed(dev, mylodon_core::kernel::row::ATTN_FWD, (tokens, heads, d), &mut run);
        }
        Ok(false)
    }

    /// [`Self::try_gemm_tc_tail`] with `b` the 4-bit weight `W` `[n, k]` itself: the nibbles are
    /// expanded in registers inside the product, each to the `bf16` `dequantize_4bit` writes, so
    /// `c` is bit-for-bit the dequantise-then-GEMM's — with no `bf16` weight written or read.
    /// `Ok(false)`, having done nothing, unless as there and also blocksize 64, `k % 64 == 0`, a
    /// 16-entry table and finite values.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_q4<T: Word + Element>(
        &self,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
        a: &Buffer<T>,
        q: &crate::quant4::Quant4Buffers,
        ta: &Buffer<T>,
        tb: &Buffer<T>,
        tb_kn: bool,
        scale: f32,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let (packed, absmax, lut, blocksize, finite) = q.parts();
            if <T as Element>::NAME != "bf16"
                || m <= 16
                || n <= 16
                || !n.is_multiple_of(8)
                || !k.is_multiple_of(64)
                || blocksize != 64
                || lut.len() != 16
                || !finite
                || q.numel() != n * k
            {
                return Ok(false);
            }
            let Some((func, (bm, bn))) = dev.tc_q4() else { return Ok(false) };
            // Fewer blocks than SMs (`k` / `v`, `n = 512`: 16 blocks on 24 SMs) measured slower than
            // dequantising and the `bf16` product (59.8 against ~53 us): the caller does that.
            let blocks = m.div_ceil(bm) * n.div_ceil(bn);
            if blocks < dev.sms() {
                return Ok(false);
            }
            // A grid that fills four blocks an SM takes the 128-register twin (four resident where
            // 141 registers fit three): gate / up 422 -> 404 us; below that the cap only spills
            // (q / o / down, 64 blocks: 122 -> 127 us).
            let func = match dev.tc_q4_r128() {
                Some(f) if blocks >= 4 * dev.sms() => f,
                _ => func,
            };
            if a.len() < m * k
                || packed.len() < n * k / 8
                || absmax.len() < n * k / 64
                || c.len() < m * n
                || ta.len() < m * 16
                || tb.len() < n * 16
            {
                return Err(Error::ShapeMismatch);
            }
            let (
                Store::Cuda(sa),
                Store::Cuda(sp),
                Store::Cuda(sm),
                Store::Cuda(sl),
                Store::Cuda(sc),
                Store::Cuda(sta),
                Store::Cuda(stb),
            ) = (&a.store, &packed.store, &absmax.store, &lut.store, &c.store, &ta.store, &tb.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let grid = u(m.div_ceil(bm) * n.div_ceil(bn))?;
            let (mu, nu, ku, acc, mode, alpha) =
                (u(m)?, u(n)?, u(k)?, u32::from(accumulate), if tb_kn { 2u32 } else { 1 }, 1.0f32);
            let run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa)
                    .arg(sp)
                    .arg(sm)
                    .arg(sl)
                    .arg(sc)
                    .arg(&mu)
                    .arg(&nu)
                    .arg(&ku)
                    .arg(&alpha)
                    .arg(&acc)
                    .arg(sta)
                    .arg(stb)
                    .arg(&mode)
                    .arg(&scale);
                go(l, grid, 128)
            };
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(run)?;
                r?;
                crate::profile::record(crate::profile::GEMM_TC, t);
                crate::profile::record_shape(crate::profile::GEMM_TC, m, n, ku, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_gemm_tc_q4`] with `b` a `BitNet` ternary weight `W` `[n, k]`: its `I2_S` codes
    /// are expanded inside the product, each to the `bf16` `dequant_ternary` writes, so `c` is
    /// bit-for-bit the expand-then-GEMM's -- with no `bf16` weight written or read. `Ok(false)`,
    /// having done nothing, unless `bf16`, `m > 16`, `n % 32 == 0` and `k % 128 == 0`.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_t2<T: Word + Element>(
        &self,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
        a: &Buffer<T>,
        w: &crate::ternary::TernaryBuffers,
        ta: &Buffer<T>,
        tb: &Buffer<T>,
        tb_kn: bool,
        scale: f32,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16"
                || m <= 16
                || !n.is_multiple_of(32)
                || !k.is_multiple_of(128)
                || w.shape() != (n, k)
            {
                return Ok(false);
            }
            let Some(big) = dev.tc_t2() else { return Ok(false) };
            // The row tile that pads `M` least, the smaller on a tie (`ternary_clock`, `bf16` 2B
            // shapes: at 170 tokens 192 rows ran 0.78x the 256-row tile, at 2048 the 128-row tile
            // -- 96 registers, five blocks an SM -- 0.93-0.95x; 128 divides 256, so the 256-row
            // tile is never taken).
            let [m3, m2] = dev.tc_t2_rows();
            let (func, (bm, bn)) = [Some(big), m3, m2]
                .into_iter()
                .flatten()
                .min_by_key(|(_, (bm, _))| (m.div_ceil(*bm) * bm, *bm))
                .unwrap_or(big);
            let blocks = m.div_ceil(bm) * n.div_ceil(bn);
            if blocks < t2_grid_floor(dev.sms()) {
                return Ok(false);
            }
            let codes = w.codes();
            if a.len() < m * k || codes.len() < n * k / 16 || c.len() < m * n || ta.len() < m * 16 || tb.len() < n * 16
            {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sa), Store::Cuda(sw), Store::Cuda(sc), Store::Cuda(sta), Store::Cuda(stb)) =
                (&a.store, &codes.store, &c.store, &ta.store, &tb.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let grid = u(blocks)?;
            let (mu, nu, ku, acc, mode, alpha, wscale) =
                (u(m)?, u(n)?, u(k)?, u32::from(accumulate), if tb_kn { 2u32 } else { 1 }, 1.0f32, w.scale());
            let run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa)
                    .arg(sw)
                    .arg(&wscale)
                    .arg(sc)
                    .arg(&mu)
                    .arg(&nu)
                    .arg(&ku)
                    .arg(&alpha)
                    .arg(&acc)
                    .arg(sta)
                    .arg(stb)
                    .arg(&mode)
                    .arg(&scale);
                go(l, grid, 128)
            };
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(run)?;
                r?;
                crate::profile::record(crate::profile::GEMM_T2, t);
                crate::profile::record_shape(crate::profile::GEMM_T2, m, n, ku, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// A mixture-of-experts layer's 4-bit products for every expert in one launch: for each
    /// `(start, rows, w)` of `jobs`, rows `start .. start + rows` of `c` (`[_, n]`) are those rows
    /// of `a` (`[_, k]`) times `wᵀ` (`w` `[n, k]`, 4-bit), each tile the 4-bit product's.
    /// `Ok(false)`, having done nothing, unless CUDA with the entry, `bf16`, `n % 32 == 0`, `k % 64
    /// == 0`, and every weight 64-blocked, finite and `[n, k]`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `a` or `c` is too short for a job, [`Error::Device`] if the
    /// launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_q4_moe<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        a: &Buffer<T>,
        jobs: &[(usize, usize, &crate::quant4::Quant4Buffers)],
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(funcs) = dev.tc_q4_moe() else { return Ok(false) };
            return self.q4_moe_launch(dev, funcs, (n, k, k, n, 32), None, a, jobs, c);
        }
        Ok(false)
    }

    /// The grouped 4-bit launches' common part: checks, the job table (ten words a job: start,
    /// rows, its first block, a pad, three addresses), the launch. `dims` is `(n, k, a's row width,
    /// c's row width, n's multiple)`; `accumulate` is the backward form's argument.
    #[cfg(feature = "cuda")]
    #[allow(
        clippy::too_many_arguments,
        clippy::trivially_copy_pass_by_ref,
        reason = "one launcher for both entries; `Backend`'s size depends on the compiled lowerings"
    )]
    fn q4_moe_launch<T: Word + Element>(
        &self,
        dev: &crate::cuda::Device,
        [long, short, mid]: [&crate::cuda::Kernel; 3],
        (n, k, a_row, c_row, n_mult): (usize, usize, usize, usize, usize),
        accumulate: Option<bool>,
        a: &Buffer<T>,
        jobs: &[(usize, usize, &crate::quant4::Quant4Buffers)],
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        if <T as Element>::NAME != "bf16"
            || jobs.is_empty()
            || n == 0
            || !n.is_multiple_of(n_mult)
            || k == 0
            || !k.is_multiple_of(64)
            || jobs.iter().any(|&(_, rows, q)| {
                let (_, _, lut, blocksize, finite) = q.parts();
                rows == 0 || blocksize != 64 || lut.len() != 16 || !finite || q.numel() != n * k
            })
        {
            return Ok(false);
        }
        if jobs.iter().any(|&(start, rows, _)| a.len() < (start + rows) * a_row || c.len() < (start + rows) * c_row) {
            return Err(Error::ShapeMismatch);
        }
        // Each expert on the shortest tile height that holds it of 64, 128 and 256 rows (more than
        // 256: 256): a short expert's 256-row tile computed mostly rows past its end. Disjoint
        // rows, so the launches' order is free.
        let tier = |rows: usize| {
            if rows <= 64 {
                64
            } else if rows <= 128 {
                128
            } else {
                256
            }
        };
        for (func, tile) in [(long, 256), (mid, 128), (short, 64)] {
            let mut table: Vec<i32> = Vec::with_capacity(10 * jobs.len());
            let (mut first, mut count) = (0usize, 0usize);
            for &(start, rows, q) in jobs.iter().filter(|j| tier(j.1) == tile) {
                let (packed, absmax, lut, _, _) = q.parts();
                table.extend([u(start)?, u(rows)?, u(first)?, 0].map(u32::cast_signed));
                for b in [cuda_addr(dev, packed)?, cuda_addr(dev, absmax)?, cuda_addr(dev, lut)?] {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "an address split into two words, bit for bit"
                    )]
                    table.extend([b as u32, (b >> 32) as u32].map(u32::cast_signed));
                }
                first += rows.div_ceil(tile) * n.div_ceil(32);
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let tb = self.upload_scratch(&table)?;
            let (Store::Cuda(sa), Store::Cuda(st), Store::Cuda(sc)) = (&a.store, &tb.store, &mut c.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (cnt, nu, ku, grid) = (u(count)?, u(n)?, u(k)?, u(first)?);
            timed(dev, crate::profile::GEMM_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(&*sa).arg(&*st).arg(&cnt).arg(&nu).arg(&ku);
                let acc = accumulate.map(u32::from);
                if let Some(acc) = &acc {
                    l.arg(acc);
                }
                l.arg(&mut *sc);
                go(l, grid, 128)
            })?;
        }
        Ok(true)
    }

    /// `dst[..len] = src[off..off + len]` for every `(dst, off, len)` of `dsts`, in one launch.
    /// `Ok(false)`, having done nothing, unless CUDA with the entry, 2- or 4-byte elements, and
    /// every `off` and `len` a whole number of 16-byte runs.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a range is outside its buffer, [`Error::Device`] if the launch is
    /// refused.
    pub fn try_scatter<T: Word + Element>(
        &self,
        src: &Buffer<T>,
        dsts: &mut [(&mut Buffer<T>, usize, usize)],
    ) -> Result<bool, Error> {
        self.try_scatter_kept(src, dsts, &mut None)
    }

    /// [`Self::try_scatter`] keeping its table in `kept` between calls: the table is formed on the
    /// host every call, and uploaded only when it differs from the kept one word for word (so a
    /// destination replaced since is never written through its old address). A model's adapter
    /// refresh after every step names the same buffers each time: one upload, not one a step.
    ///
    /// # Errors
    /// As [`Self::try_scatter`].
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_scatter_kept<T: Word + Element>(
        &self,
        src: &Buffer<T>,
        dsts: &mut [(&mut Buffer<T>, usize, usize)],
        kept: &mut Option<ScatterTable>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let Some(func) = dev.tc_scatter() else { return Ok(false) };
            // The kernel moves 16-byte runs of 2-byte units: a 4-byte element is two of them.
            let unit = <T as Word>::BYTES / 2;
            if !matches!(<T as Word>::BYTES, 2 | 4)
                || dsts.is_empty()
                || dsts.iter().any(|(_, off, len)| (unit * off) % 8 != 0 || (unit * len) % 8 != 0)
            {
                return Ok(false);
            }
            let mut table = Vec::with_capacity(4 * dsts.len());
            for (d, off, len) in dsts.iter_mut() {
                if *off + *len > src.len() || *len > d.len() {
                    return Err(Error::ShapeMismatch);
                }
                let Store::Cuda(s) = &mut d.store else { return Err(Error::LoweringUnavailable) };
                let (addr, _sync) = s.device_ptr_mut(dev.stream());
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "an address split into two words, bit for bit"
                )]
                table.extend([
                    addr as u32 as i32,
                    (addr >> 32) as u32 as i32,
                    i32::try_from(unit * *off).map_err(|_| Error::Geometry)?,
                    i32::try_from(unit * *len).map_err(|_| Error::Geometry)?,
                ]);
            }
            if kept.as_ref().is_none_or(|k| k.words != table) {
                // Its own allocation (not pooled scratch): it lives as long as `kept`.
                *kept = Some(ScatterTable { buffer: self.upload(&table)?, words: table });
            }
            let tb = kept.as_ref().map(|k| &k.buffer).ok_or(Error::Format)?;
            let (Store::Cuda(ss), Store::Cuda(st)) = (&src.store, &tb.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let n = u(dsts.len())?;
            let mut l = crate::cuda::Launch::new(dev.stream(), func);
            l.arg(ss).arg(st).arg(&n);
            go(l, n, 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// The embedding lookup `out[t, :] = table[ids[t], :]` on CUDA for 2-byte elements.
    /// `Ok(false)`, having done nothing, off CUDA, without the entry, or for a width not a multiple
    /// of 8.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_embed<T: Word + Element>(
        &self,
        hidden: usize,
        ids: &Buffer<i32>,
        table: &Buffer<T>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_embed() else { return Ok(false) };
            if <T as Element>::BYTES != 2 || hidden == 0 || !hidden.is_multiple_of(8) || ids.is_empty() {
                return Ok(false);
            }
            let (Store::Cuda(si), Store::Cuda(st), Store::Cuda(so)) = (&ids.store, &table.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (rows, h) = (u(table.len() / hidden)?, u(hidden)?);
            let mut l = crate::cuda::Launch::new(dev.stream(), func);
            l.arg(si).arg(st).arg(so).arg(&rows).arg(&h);
            go_xy(l, (u(hidden.div_ceil(2048))?, u(ids.len())?), 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_embed`] from a table held as its `Q6_K` blocks: the rows of its `bf16`
    /// expansion, bit for bit. `Ok(false)`, having done nothing, off CUDA, without the entry, not
    /// `bf16`, or for a width not a multiple of 256.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `out` is short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_embed_kq6<T: Word + Element>(
        &self,
        hidden: usize,
        ids: &Buffer<i32>,
        raw: &Buffer<i32>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some([.., func]) = dev.tc_table_kq6() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || hidden == 0 || !hidden.is_multiple_of(256) || ids.is_empty() {
                return Ok(false);
            }
            if out.len() < ids.len() * hidden {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(si), Store::Cuda(st), Store::Cuda(so)) = (&ids.store, &raw.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (rows, h) = (u(raw.len() / 56 / (hidden / 256))?, u(hidden)?);
            let mut l = crate::cuda::Launch::new(dev.stream(), func);
            l.arg(si).arg(st).arg(so).arg(&rows).arg(&h);
            go_xy(l, (u(hidden.div_ceil(2048))?, u(ids.len())?), 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether [`Self::try_embed_kq4`] runs here (CUDA with the entry).
    #[must_use]
    pub fn embeds_from_kq4(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return dev.tc_embed_kq4().is_some();
        }
        false
    }

    /// [`Self::try_embed`] from a table held as its `Q4_K` blocks: the rows its `bf16` expansion
    /// holds, bit for bit. `Ok(false)`, having done nothing, off CUDA, without the entry, not
    /// `bf16`, or for a width not a multiple of 256.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `out` is short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_embed_kq4<T: Word + Element>(
        &self,
        hidden: usize,
        ids: &Buffer<i32>,
        raw: &Buffer<i32>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_embed_kq4() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || hidden == 0 || !hidden.is_multiple_of(256) || ids.is_empty() {
                return Ok(false);
            }
            if out.len() < ids.len() * hidden {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(si), Store::Cuda(st), Store::Cuda(so)) = (&ids.store, &raw.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            // A `Q4_K` block is 36 words.
            let (rows, h) = (u(raw.len() / 36 / (hidden / 256))?, u(hidden)?);
            let mut l = crate::cuda::Launch::new(dev.stream(), func);
            l.arg(si).arg(st).arg(so).arg(&rows).arg(&h);
            go_xy(l, (u((hidden / 8).div_ceil(256))?, u(ids.len())?), 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// The first largest of `x`'s `bf16` values on the device, as `elementwise::argmax`:
    /// `Ok(None)`, having done nothing, unless CUDA with the entry and `bf16`.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    pub fn try_argmax<T: Word + Element>(&self, x: &Buffer<T>) -> Result<Option<u32>, Error> {
        self.try_argmax_kept(x, &mut None)
    }

    /// [`Self::try_argmax`] leaving the index on the device too, in `kept` (one `i32`, made on
    /// first use): a decode step's next id, there for the next step's embedding.
    ///
    /// # Errors
    /// As [`Self::try_argmax`].
    pub fn try_argmax_kept<T: Word + Element>(
        &self,
        x: &Buffer<T>,
        kept: &mut Option<Buffer<i32>>,
    ) -> Result<Option<u32>, Error> {
        if !self.try_argmax_launch(x, kept)? {
            return Ok(None);
        }
        let out = kept.as_ref().ok_or(Error::Format)?;
        // The id read into a word on the stack (a vector a token before).
        let mut id = [0i32; 1];
        self.download_into(out, &mut id)?;
        Ok(Some(u32::try_from(id[0]).map_err(|_| Error::Geometry)?))
    }

    /// Whether [`Self::try_argmax_launch`] runs here (CUDA with the entry): a caller skips work
    /// that only pays with a device argmax (a step queued before its id is read).
    #[must_use]
    #[allow(clippy::unused_self, reason = "the CPU-only build has no device argmax")]
    pub fn argmax_launch_ready(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return dev.tc_argmax().is_some();
        }
        false
    }

    /// [`Self::try_argmax_kept`]'s launch alone: the index into `kept` on the device, nothing read
    /// back (a decode step whose id the host reads later, [`Self::park`]ed). `Ok(false)`, having
    /// done nothing, where the device argmax does not run.
    ///
    /// # Errors
    /// As [`Self::try_argmax`].
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_argmax_launch<T: Word + Element>(
        &self,
        x: &Buffer<T>,
        kept: &mut Option<Buffer<i32>>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_argmax() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || x.is_empty() || x.len() > i32::MAX as usize {
                return Ok(false);
            }
            if kept.as_ref().is_none_or(|k| k.len() != 1) {
                *kept = Some(self.scratch::<i32>(1)?);
            }
            let out = kept.as_mut().ok_or(Error::Format)?;
            let (Store::Cuda(sx), Store::Cuda(so)) = (&x.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let n = u(x.len())?;
            // Past a few thousand values the whole GPU's (`argmax_bf16_wide`: the same index), its
            // counter and the blocks' pairs in a zeroed word buffer; one warp below that.
            if let Some(wide) = dev.tc_argmax_wide().filter(|_| x.len() >= Self::ARGMAX_WIDE_MIN) {
                let blocks = Self::ARGMAX_BLOCKS;
                let mut work = self.zeros::<i32>(1 + 2 * blocks as usize)?;
                let Store::Cuda(sw) = &mut work.store else { return Err(Error::LoweringUnavailable) };
                let mut l = crate::cuda::Launch::new(dev.stream(), wide);
                l.arg(sx).arg(&n).arg(&mut *so).arg(sw);
                go(l, blocks, 256)?;
            } else {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sx).arg(&n).arg(so);
                go(l, 1, 32)?;
            }
            return Ok(true);
        }
        // Vulkan: `wgsl/argmax.wgsl`, the index alone read back where the whole row was.
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", Store::Vulkan(sx)) = (self, <T as Element>::NAME, &x.store) {
            if x.is_empty() || x.len() > i32::MAX as usize {
                return Ok(false);
            }
            if kept.as_ref().is_none_or(|k| k.len() != 1) {
                *kept = Some(self.scratch::<i32>(1)?);
            }
            let out = kept.as_ref().ok_or(Error::Format)?;
            let Store::Vulkan(so) = &out.store else { return Err(Error::LoweringUnavailable) };
            let mut run = || dev.argmax(x.len(), sx, so);
            return coop_timed(dev, mylodon_core::kernel::row::ARGMAX, (1, x.len(), 1), &mut run);
        }
        Ok(false)
    }

    /// [`Self::try_argmax_launch`] over `f32` scores ([`Self::try_gemv_kq6_f32`]'s): the first
    /// largest's index into `kept` on the device. `Ok(false)`, having done nothing, unless CUDA
    /// or Vulkan with the entry.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "a build without a GPU has no such argmax")]
    pub fn try_argmax_f32_launch(&self, x: &Buffer<f32>, kept: &mut Option<Buffer<i32>>) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if matches!(self, Backend::Cuda(_)) {
            return self.cuda_argmax_f32(x, kept);
        }
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), Store::Vulkan(sx)) = (self, &x.store) {
            if x.is_empty() || x.len() > i32::MAX as usize {
                return Ok(false);
            }
            if kept.as_ref().is_none_or(|k| k.len() != 1) {
                *kept = Some(self.scratch::<i32>(1)?);
            }
            let out = kept.as_ref().ok_or(Error::Format)?;
            let Store::Vulkan(so) = &out.store else { return Err(Error::LoweringUnavailable) };
            let mut run = || dev.argmax_f32(x.len(), sx, so);
            return coop_timed(dev, mylodon_core::kernel::row::ARGMAX, (1, x.len(), 1), &mut run);
        }
        Ok(false)
    }

    /// Greedy decoding's head screen for the `bf16` head `w` (`[n, k]`): its `int8` codes, row
    /// scales and bound coefficients, a byte a weight beside the head's two. `None`, having done
    /// nothing, unless CUDA with the entries, `bf16`, `k % 16 == 0` and `k <= 4096`.
    ///
    /// # Errors
    /// [`Error::Device`] if an allocation or the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_head_screen<'a, T: Word + Element + 'a>(
        &self,
        (n, k): (usize, usize),
        w: impl Into<HeadWeight<'a, T>>,
    ) -> Result<Option<HeadScreen>, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some((prep, _, _)) = dev.tc_head_q8() else { return Ok(None) };
            let w: HeadWeight<'_, T> = w.into();
            let prep = match w {
                HeadWeight::Dense(_) => prep,
                HeadWeight::Kq6(_) => {
                    let Some([f, ..]) = dev.tc_table_kq6() else { return Ok(None) };
                    f
                }
            };
            if <T as Element>::NAME != "bf16"
                || n == 0
                || k % 16 != 0
                || k > 4096
                || !w.holds(n, k)
                || n * k > u32::MAX as usize
            {
                return Ok(None);
            }
            // The kernel writes every word of all three: no zero fill.
            let (mut q, mut sc, mut bc) =
                (self.scratch::<i32>(n * k / 4)?, self.scratch::<f32>(n)?, self.scratch::<f32>(n)?);
            let wa = w.addr(dev)?;
            let (Store::Cuda(sq), Store::Cuda(ss), Store::Cuda(sb)) = (&mut q.store, &mut sc.store, &mut bc.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (nn, kk) = (u(n)?, u(k)?);
            let mut l = crate::cuda::Launch::new(dev.stream(), prep);
            l.arg(&wa).arg(&nn).arg(&kk).arg(sq).arg(ss).arg(sb);
            go(l, nn.div_ceil(4), 128)?;
            return Ok(Some(HeadScreen { q, sc, bc, rows: n, cols: k }));
        }
        Ok(None)
    }

    /// Greedy decoding's next token through `screen`: the first largest of the `bf16` logits `w ·
    /// x` into `kept` on the device, [`Self::try_argmax_launch`] of [`Self::try_gemv`]'s logits
    /// to the bit, the logits never formed. The screen bounds every row's logit from its `int8`
    /// codes (`head_q8_screen`, half the head's bytes); the rows it cannot rule out are recomputed
    /// as the GEMV forms them (`head_q8_verify`). `Ok(false)`, having done nothing, where it does
    /// not run.
    ///
    /// # Errors
    /// As [`Self::try_argmax`].
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_head_argmax_launch<'a, T: Word + Element + 'a>(
        &self,
        screen: &HeadScreen,
        w: impl Into<HeadWeight<'a, T>>,
        x: &Buffer<T>,
        kept: &mut Option<Buffer<i32>>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return Ok(self.head_screened(dev, screen, w.into(), x, kept)?.is_some());
        }
        Ok(false)
    }

    /// [`Self::try_head_argmax_launch`] for each of `m` tokens at once (`x` `[m, k]`, `1 <= m <=
    /// 16`): token `t`'s first largest logit into word `t` of `out` (`[m]`), the id it gets alone
    /// (the same survivors' bits, `gemv_bf16`'s), the head's `int8` codes read once for all of
    /// them eight at a time (`head_q8_screen_m8`, then `head_q8_verify_m`). `Ok(false)`, having done
    /// nothing, where it does not run.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `x` or `out` is short; as [`Self::try_argmax`].
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_head_argmax_rows<'a, T: Word + Element + 'a>(
        &self,
        screen: &HeadScreen,
        w: impl Into<HeadWeight<'a, T>>,
        x: &Buffer<T>,
        m: usize,
        out: &mut Buffer<i32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some((scr, ver)) = dev.tc_head_q8_m() else {
                return Ok(false);
            };
            let w: HeadWeight<'_, T> = w.into();
            let Some(ver) = verify_entry(dev, &w, ver) else { return Ok(false) };
            let (n, k) = (screen.rows, screen.cols);
            if <T as Element>::NAME != "bf16" || !(1..=16).contains(&m) || !w.holds(n, k) || n * m > u32::MAX as usize {
                return Ok(false);
            }
            if x.len() < m * k || out.len() < m {
                return Err(Error::ShapeMismatch);
            }
            let blocks = u(dev.sms() * Self::HEAD_SCREEN_BLOCKS_PER_SM)?;
            let vblocks = Self::ARGMAX_BLOCKS;
            let ws = 4 + 2 * vblocks;
            // Every token's row of bounds is written before the verify reads it: no zero fill.
            let mut hi = self.scratch::<f32>(m * n)?;
            let mut work = self.zeros::<i32>(m * ws as usize)?;
            let (nn, kk, mm) = (u(n)?, u(k)?, u(m)?);
            {
                let (
                    Store::Cuda(sq),
                    Store::Cuda(ss),
                    Store::Cuda(sb),
                    Store::Cuda(sx),
                    Store::Cuda(sh),
                    Store::Cuda(sw),
                ) = (&screen.q.store, &screen.sc.store, &screen.bc.store, &x.store, &mut hi.store, &mut work.store)
                else {
                    return Err(Error::LoweringUnavailable);
                };
                // Eight tokens a pass: a sixteen-token pass holds too many sums for two blocks an
                // SM and lost to two eight-token passes (5.75 vs ~3.7 ms on Qwen3-4B's head).
                // Above 8 tokens, one pass on the tensor cores (the codes read once; its bound
                // widened for the tensor cores' sums: `head_q8_screen_tc16`).
                let tc16 = dev.tc_head_q8_tc16().filter(|_| m > 8 && k.is_multiple_of(64) && k <= 4096);
                if let Some(tc16) = tc16 {
                    let grid = u(dev.sms() * 6)?;
                    timed(dev, crate::profile::GEMV_TC, &mut || {
                        let mut l = crate::cuda::Launch::new(dev.stream(), tc16);
                        l.arg(sq)
                            .arg(ss)
                            .arg(sb)
                            .arg(sx)
                            .arg(&nn)
                            .arg(&kk)
                            .arg(&mm)
                            .arg(&mut *sh)
                            .arg(&mut *sw)
                            .arg(&ws);
                        go(l, grid, 128)
                    })?;
                } else {
                    timed(dev, crate::profile::GEMV_TC, &mut || {
                        for t0 in (0..m).step_by(8) {
                            let mt = u((m - t0).min(8))?;
                            let (vx, mut vh) = (sx.slice(t0 * k..m * k), sh.slice_mut(t0 * n..m * n));
                            let mut vw = sw.slice_mut(t0 * ws as usize..m * ws as usize);
                            let mut l = crate::cuda::Launch::new(dev.stream(), scr);
                            l.arg(sq)
                                .arg(ss)
                                .arg(sb)
                                .arg(&vx)
                                .arg(&nn)
                                .arg(&kk)
                                .arg(&mt)
                                .arg(&mut vh)
                                .arg(&mut vw)
                                .arg(&ws);
                            go(l, blocks, 256)?;
                        }
                        Ok(())
                    })?;
                }
            }
            let wa = w.addr(dev)?;
            let (Store::Cuda(sx), Store::Cuda(sh), Store::Cuda(so), Store::Cuda(sk)) =
                (&x.store, &hi.store, &mut out.store, &mut work.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let mut l = crate::cuda::Launch::new(dev.stream(), ver);
            l.arg(&wa).arg(sx).arg(sh).arg(&nn).arg(&kk).arg(so).arg(sk);
            go_xy(l, (vblocks, mm), 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_head_argmax_launch`]'s launches; their work words (the screen's two maxima, the
    /// arrival counter, the survivors' count, the blocks' pairs), `None` where they do not run.
    #[cfg(feature = "cuda")]
    fn head_screened<T: Word + Element>(
        self,
        dev: &crate::cuda::Device,
        screen: &HeadScreen,
        w: HeadWeight<'_, T>,
        x: &Buffer<T>,
        kept: &mut Option<Buffer<i32>>,
    ) -> Result<Option<Buffer<i32>>, Error> {
        let Some((_, scr, ver)) = dev.tc_head_q8() else { return Ok(None) };
            let Some(ver) = verify_entry(dev, &w, ver) else { return Ok(None) };
            let (n, k) = (screen.rows, screen.cols);
            if <T as Element>::NAME != "bf16" || x.len() != k || !w.holds(n, k) {
                return Ok(None);
            }
            if kept.as_ref().is_none_or(|b| b.len() != 1) {
                *kept = Some(self.scratch::<i32>(1)?);
            }
            let out = kept.as_mut().ok_or(Error::Format)?;
            let blocks = u(dev.sms() * Self::HEAD_SCREEN_BLOCKS_PER_SM)?;
            let vblocks = Self::ARGMAX_BLOCKS;
            // Every row's bound is written before the second pass reads it: no zero fill.
            let mut hi = self.scratch::<f32>(n)?;
            let mut work = self.zeros::<i32>(4 + 2 * vblocks as usize)?;
            let (nn, kk) = (u(n)?, u(k)?);
            crate::profile::count("greedy steps screened", 1);
            {
                let (
                    Store::Cuda(sq),
                    Store::Cuda(ss),
                    Store::Cuda(sb),
                    Store::Cuda(sx),
                    Store::Cuda(sh),
                    Store::Cuda(sw),
                ) = (&screen.q.store, &screen.sc.store, &screen.bc.store, &x.store, &mut hi.store, &mut work.store)
                else {
                    return Err(Error::LoweringUnavailable);
                };
                let mut l = crate::cuda::Launch::new(dev.stream(), scr);
                l.arg(sq).arg(ss).arg(sb).arg(sx).arg(&nn).arg(&kk).arg(sh).arg(sw);
                go(l, blocks, 256)?;
            }
            let wa = w.addr(dev)?;
            let (Store::Cuda(sx), Store::Cuda(sh), Store::Cuda(so), Store::Cuda(sk)) =
                (&x.store, &hi.store, &mut out.store, &mut work.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let mut l = crate::cuda::Launch::new(dev.stream(), ver);
            l.arg(&wa).arg(sx).arg(sh).arg(&nn).arg(&kk).arg(so).arg(sk);
            go(l, vblocks, 256)?;
            Ok(Some(work))
    }

    /// A GLM-4-MoE layer's routed experts for every (token, expert) pair at once: pair `p`'s row of
    /// `ye` (`[pairs, hidden]`) is its expert's `down(r(r(e · σ(e)) · g))` of its token's row of
    /// `x` (`[tokens, k]`), each product formed as the one-token 4-bit GEMV forms it and the
    /// activation as fast mode's `SwiGLU` (the bits of the expert-by-expert launches). `Ok(false)`,
    /// having done nothing, unless CUDA with the entries, `bf16`, `k` and `inter` multiples of 8
    /// and one block size (a multiple of 8).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a weight, `x` or `ye` does not fit, [`Error::Device`] if a
    /// launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_moe_q4<T: Word + Element>(
        &self,
        (k, inter, hidden): (usize, usize, usize),
        x: &Buffer<T>,
        pairs: &[MoePair<'_>],
        ye: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some((fs, fd)) = dev.tc_moe_q4() else { return Ok(false) };
            let Some(first) = pairs.first() else { return Ok(false) };
            let blocksize = first.gate.parts().3;
            if <T as Element>::NAME != "bf16"
                || k == 0
                || inter == 0
                || hidden == 0
                || !k.is_multiple_of(8)
                || !inter.is_multiple_of(8)
                || blocksize == 0
                || !blocksize.is_multiple_of(8)
                || pairs.iter().any(|p| {
                    [p.gate, p.up, p.down].iter().any(|q| {
                        let (_, _, lut, bs, _) = q.parts();
                        bs != blocksize || lut.len() != 16
                    })
                })
            {
                return Ok(false);
            }
            let tokens = x.len() / k;
            if ye.len() < pairs.len() * hidden
                || pairs.iter().any(|p| {
                    p.token >= tokens
                        || p.gate.numel() != inter * k
                        || p.up.numel() != inter * k
                        || p.down.numel() != hidden * inter
                })
            {
                return Err(Error::ShapeMismatch);
            }
            // Each pair 16 words: seven addresses (two words each), the token and a pad.
            let mut table: Vec<i32> = Vec::with_capacity(16 * pairs.len());
            for p in pairs {
                let (gp, ga, lut, _, _) = p.gate.parts();
                let (up, ua, _, _, _) = p.up.parts();
                let (dp, da, _, _, _) = p.down.parts();
                let addrs = [
                    cuda_addr(dev, gp)?,
                    cuda_addr(dev, ga)?,
                    cuda_addr(dev, up)?,
                    cuda_addr(dev, ua)?,
                    cuda_addr(dev, dp)?,
                    cuda_addr(dev, da)?,
                    cuda_addr(dev, lut)?,
                ];
                for b in addrs {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "an address split into two words, bit for bit"
                    )]
                    table.extend([b as u32, (b >> 32) as u32].map(u32::cast_signed));
                }
                table.extend([u(p.token)?, 0].map(u32::cast_signed));
            }
            let tb = self.upload_scratch(&table)?;
            let mut h = self.scratch::<T>(pairs.len() * inter)?;
            let (Store::Cuda(st), Store::Cuda(sx), Store::Cuda(sh), Store::Cuda(sy)) =
                (&tb.store, &x.store, &mut h.store, &mut ye.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (bs, kk, ni, nh, np) = (u(blocksize)?, u(k)?, u(inter)?, u(hidden)?, u(pairs.len())?);
            timed(dev, crate::profile::MOE_Q4, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), fs);
                l.arg(&*st).arg(&bs).arg(&*sx).arg(&kk).arg(&ni).arg(&mut *sh);
                go_xy(l, (ni.div_ceil(4), np), 128)
            })?;
            timed(dev, crate::profile::MOE_Q4, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), fd);
                l.arg(&*st).arg(&bs).arg(&*sh).arg(&ni).arg(&nh).arg(&mut *sy);
                go_xy(l, (nh.div_ceil(4), np), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// A GLM-4-MoE router's `f32` logits on the device: `out[t, e] = Σ h[t, c] · w[e, c]` for the
    /// `m` rows of `h`, summed in the host's sixteen-lane order (the same bits). `Ok(false)`,
    /// having done nothing, unless CUDA with the entry and `bf16`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_router_logits<T: Word + Element>(
        &self,
        (m, experts, hidden): (usize, usize, usize),
        h: &Buffer<T>,
        w: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_router() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || m == 0 || experts == 0 || hidden == 0 {
                return Ok(false);
            }
            if h.len() < m * hidden || w.len() < experts * hidden || out.len() < m * experts {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sh), Store::Cuda(sw), Store::Cuda(so)) = (&h.store, &w.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (mm, ee, hh) = (u(m)?, u(experts)?, u(hidden)?);
            let blocks = u((m * experts).div_ceil(8))?;
            timed(dev, crate::profile::ROUTER, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(&*sh).arg(&*sw).arg(&mm).arg(&ee).arg(&hh).arg(&mut *so);
                go(l, blocks, 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// GLM-4-MoE's combine on the device: for each of the `m` tokens, `out[t] = r(shared[t] +
    /// acc)`, `acc` the sum from zero, in slot order, of `r(w[t, j] · ye[slots[t, j]])` (`k` slots
    /// a token, rows of `hidden`), each partial sum rounded. `slots` and `w` are sent with the
    /// launch (checked against `ye` first). `Ok(false)`, having done nothing, unless CUDA with the
    /// entry, `bf16` and `hidden % 8 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short or a slot is past `ye`, [`Error::Device`]
    /// if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_moe_combine<T: Word + Element>(
        &self,
        (m, k, hidden): (usize, usize, usize),
        ye: &Buffer<T>,
        shared: &Buffer<T>,
        slots: &[i32],
        w: &[f32],
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_moe_combine() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || m == 0 || k == 0 || hidden == 0 || !hidden.is_multiple_of(8) {
                return Ok(false);
            }
            let rows = ye.len() / hidden;
            if shared.len() < m * hidden
                || out.len() < m * hidden
                || slots.len() != m * k
                || w.len() != m * k
                || slots.iter().any(|&s| usize::try_from(s).is_ok_and(|s| s >= rows) || s < 0)
            {
                return Err(Error::ShapeMismatch);
            }
            let (slots, w) = (self.upload_scratch(slots)?, self.upload_scratch(w)?);
            let (Store::Cuda(sy), Store::Cuda(ss), Store::Cuda(sl), Store::Cuda(sw), Store::Cuda(so)) =
                (&ye.store, &shared.store, &slots.store, &w.store, &mut out.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (k32, h32, m32) = (u(k)?, u(hidden)?, u(m)?);
            timed(dev, crate::profile::MOE_COMBINE, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(&*sy).arg(&*ss).arg(&*sl).arg(&*sw).arg(&k32).arg(&h32).arg(&mut *so);
                go(l, m32, 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = w · x` for one token (`w` `[n, k]`) on the device. `Ok(false)`, having done nothing,
    /// unless CUDA with the entry, `bf16` and `k % 8 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        w: &Buffer<T>,
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_gemv() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || n == 0 || k == 0 || !k.is_multiple_of(8) {
                return Ok(false);
            }
            if w.len() < n * k || x.len() < k || y.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sw), Store::Cuda(sx), Store::Cuda(sy)) = (&w.store, &x.store, &mut y.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (nn, kk) = (u(n)?, u(k)?);
            timed(dev, crate::profile::GEMV_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sw).arg(sx).arg(&mut *sy).arg(&nn).arg(&kk);
                go(l, nn.div_ceil(4), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = W · x + s · B · xa` for one token, `W` the 4-bit `[n, k]` `q` and the adapter's `(xa,
    /// B, s)` when given. `Ok(false)`, having done nothing, unless CUDA with the entry, `bf16`, `k
    /// % 8 == 0`, a blocksize a multiple of 8, the 16-entry table and a rank of at most 32.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_q4<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        q: &crate::quant4::Quant4Buffers,
        x: &Buffer<T>,
        lora: Option<(&Buffer<T>, &Buffer<T>, f32)>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_gemv_q4() else { return Ok(false) };
            let (packed, absmax, lut, blocksize, _) = q.parts();
            let rank = lora.map_or(0, |(xa, _, _)| xa.len());
            if <T as Element>::NAME != "bf16"
                || n == 0
                || k == 0
                || !k.is_multiple_of(8)
                || blocksize == 0
                || !blocksize.is_multiple_of(8)
                || lut.len() != 16
                || rank > 32
                || q.numel() != n * k
            {
                return Ok(false);
            }
            if x.len() < k || y.len() < n || lora.is_some_and(|(_, b, _)| b.len() < n * rank) {
                return Err(Error::ShapeMismatch);
            }
            // With no adapter the `xa` and `B` slots are bound to `x` and never read (`rank = 0`).
            let (xa, b, s) = lora.unwrap_or((x, x, 0.0));
            let (
                Store::Cuda(sp),
                Store::Cuda(sa),
                Store::Cuda(sl),
                Store::Cuda(sx),
                Store::Cuda(sxa),
                Store::Cuda(sb),
                Store::Cuda(sy),
            ) = (&packed.store, &absmax.store, &lut.store, &x.store, &xa.store, &b.store, &mut y.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (nn, kk, bs, r) = (u(n)?, u(k)?, u(blocksize)?, u(rank)?);
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sp)
                    .arg(sa)
                    .arg(sl)
                    .arg(&bs)
                    .arg(sx)
                    .arg(sxa)
                    .arg(sb)
                    .arg(&s)
                    .arg(&mut *sy)
                    .arg(&nn)
                    .arg(&kk)
                    .arg(&r);
                go(l, nn.div_ceil(4), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = W · x` for `m` tokens on the tensor cores, `W` a `kind` `[n, k]`
    /// as the device holds it (`gemv_kq{4,5,6,8}_tc{8,16}`): each token's row the same bits whatever the other tokens and however
    /// many (16 a launch). `Ok(false)`, having done nothing, where the entries or the shape do not
    /// run (`k % 256 != 0`, not `bf16`, not CUDA).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] for buffers too small; launch errors.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq_tc<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        (raw, kind): (&Buffer<i32>, TcKind),
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let Some([eight, sixteen]) = dev.tc_kq_tc(kind) else { return Ok(false) };
            // Above 8 tokens on a small grid, two halves of a 256-thread block (the same bits).
            let (sixteen, threads16) = match dev.tc_kq_split(kind) {
                Some([one, _]) if tc_split(n.div_ceil(16)) => (one, 256),
                _ => (sixteen, kind.threads().1),
            };
            if <T as Element>::NAME != "bf16" || m == 0 || n == 0 || k == 0 || !k.is_multiple_of(256) {
                return Ok(false);
            }
            if x.len() < m * k || y.len() < m * n || raw.len() < n * k / 256 * kind.words() {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            let (wa, xa) = (cuda_addr(dev, raw)?, cuda_addr(dev, x)?);
            let Store::Cuda(sy) = &mut y.store else { return Err(Error::LoweringUnavailable) };
            let ya = sy.device_ptr_mut(stream).0;
            let (nn, kk) = (u(n)?, u(k)?);
            let mut t = 0usize;
            while t < m {
                let take = (m - t).min(16);
                let func = if take > 8 { sixteen } else { eight };
                let (xt, yt, mm) = (xa + (t * k * 2) as u64, ya + (t * n * 2) as u64, u(take)?);
                let threads = if take > 8 { threads16 } else { kind.threads().0 };
                timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, func);
                    l.arg(&wa).arg(&xt).arg(&yt).arg(&nn).arg(&kk).arg(&mm);
                    go(l, nn.div_ceil(16), threads)
                })?;
                t += take;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_gemv_kq_tc`] for up to three weights of one `kind` and one input `x`
    /// (`m` tokens of `k`), in one launch a 16 tokens (`gemv_kq{4,5,6,8}_tc{8,16}_g3`): each group's
    /// rows the bits its own launch gives. A group is `(the device blocks, y, n)`, `y` `[m, n]`.
    /// `Ok(false)`, having done nothing, where the entries or the shapes do not run.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] for buffers too small; launch errors.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq_tc_group<T: Word + Element>(
        &self,
        (m, k, kind): (usize, usize, TcKind),
        x: &Buffer<T>,
        groups: &mut [(&Buffer<i32>, &mut Buffer<T>, usize)],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let Some([eight, sixteen]) = dev.tc_kq_tc_g3(kind) else { return Ok(false) };
            let words = kind.words();
            if <T as Element>::NAME != "bf16"
                || groups.is_empty()
                || groups.len() > 3
                || m == 0
                || k == 0
                || !k.is_multiple_of(256)
                || groups.iter().any(|(_, _, n)| *n == 0)
            {
                return Ok(false);
            }
            if x.len() < m * k || groups.iter().any(|(raw, y, n)| y.len() < m * n || raw.len() < n * k / 256 * words) {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            let count = groups.len();
            let mut rows = [crate::cuda::Kq4Rows::default(); 3];
            let mut widest = 0u32;
            for (i, (raw, y, n)) in groups.iter_mut().enumerate() {
                let Store::Cuda(c) = &mut y.store else { return Err(Error::LoweringUnavailable) };
                rows[i] = crate::cuda::Kq4Rows { raw: cuda_addr(dev, raw)?, y: c.device_ptr_mut(stream).0, n: u(*n)? };
                widest = widest.max(rows[i].n);
            }
            // An unused slot repeats the last group: its grid row is never launched.
            for i in count..3 {
                rows[i] = rows[count - 1];
            }
            let xa = cuda_addr(dev, x)?;
            let (kk, groups_y) = (u(k)?, u(count)?);
            let (sixteen, threads16) = match dev.tc_kq_split(kind) {
                Some([_, g3]) if tc_split(widest.div_ceil(16) as usize * count) => (g3, 256),
                _ => (sixteen, kind.threads().1),
            };
            let mut t = 0usize;
            while t < m {
                let take = (m - t).min(16);
                let func = if take > 8 { sixteen } else { eight };
                // Token `t`'s rows of `x` and of each group's `y` (two bytes an element).
                let mut at = rows;
                for r in &mut at {
                    r.y += (t * r.n as usize * 2) as u64;
                }
                let (xt, mm) = (xa + (t * k * 2) as u64, u(take)?);
                let threads = if take > 8 { threads16 } else { kind.threads().0 };
                timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, func);
                    l.arg(&at[0]).arg(&at[1]).arg(&at[2]).arg(&xt).arg(&kk).arg(&mm);
                    go_xy(l, (widest.div_ceil(16), groups_y), threads)
                })?;
                t += take;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = x · Wᵀ` for `m` tokens (`x` `[m, k]`, `y` `[m, n]`), `W` a served `Q4_K` or `Q6_K`
    /// `[n, k]` given as its device words `raw` (`six`: `Q6_K`), read in place: launches of
    /// sixteen, eight and four tokens (`gemv_kq4_m16` …) and single ones for the rest, each
    /// reading the weight once for its tokens. `Ok(false)`, having done nothing, unless CUDA with
    /// the entries, `bf16` and a `k` the product takes.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if a launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq_many<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        (raw, six): (&Buffer<i32>, bool),
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let (Some(many), Some(one)) =
                (dev.tc_kq_m(six), if six { dev.tc_kq6().map(|f| f[1]) } else { dev.tc_kq4().map(|f| f[1]) })
            else {
                return Ok(false);
            };
            let step = if six { 128 } else { 64 };
            if <T as Element>::NAME != "bf16" || m == 0 || n == 0 || k == 0 || !k.is_multiple_of(step) {
                return Ok(false);
            }
            if x.len() < m * k || y.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            // `R` rows a warp where `crate::lora::kq_many_rows` picks one for the launch's token
            // count (each row's bits unchanged), the warp-a-row entry where it does not.
            let pick = |i: usize, tokens: usize| {
                let r = crate::lora::kq_many_rows(six, tokens);
                dev.tc_kq_mr(six, r).map_or((many[i], 4), |f| (f[i], 4 * r))
            };
            let stream = dev.stream();
            let (wa, xa) = (cuda_addr(dev, raw)?, cuda_addr(dev, x)?);
            let Store::Cuda(sy) = &mut y.store else { return Err(Error::LoweringUnavailable) };
            let ya = sy.device_ptr_mut(stream).0;
            let (nn, kk) = (u(n)?, u(k)?);
            let mut t = 0usize;
            while t < m {
                let ((func, per), take) = match m - t {
                    16.. => (pick(2, 16), 16),
                    8..=15 => (pick(1, 8), 8),
                    4..=7 => (pick(0, 4), 4),
                    _ => ((one, 4), 1),
                };
                // Token `t`'s rows of `x` and `y` (two bytes an element).
                let (xt, yt) = (xa + (t * k * 2) as u64, ya + (t * n * 2) as u64);
                timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, func);
                    l.arg(&wa).arg(&xt).arg(&yt).arg(&nn).arg(&kk);
                    go(l, nn.div_ceil(u(per)?), 128)
                })?;
                t += take;
            }
            return Ok(true);
        }
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true, Store::Vulkan(codes), Store::Vulkan(sx), Store::Vulkan(sy)) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &raw.store, &x.store, &y.store)
        {
            if x.len() < m * k || y.len() < m * n || raw.len() < n * k / 256 * if six { 56 } else { 36 } {
                return Err(Error::ShapeMismatch);
            }
            let mut run = || dev.gemv_kq_few(six, (m, n, k), codes, (sx, sy));
            if coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, n, k), &mut run)? {
                return Ok(true);
            }
        }
        // The row entry (the CPU, Vulkan): groups of `kquant::GROUP` tokens a launch, each code
        // word decoded once for its group, each token's sum the one-token product's bits.
        if matches!(self.lowering(), Lowering::Nvptx | Lowering::Nvvm) {
            return Ok(false);
        }
        let (values, words) = if six {
            (mylodon_core::kernel::kquant::VALUES, mylodon_core::kernel::kquant::KQ6_WORDS)
        } else {
            (mylodon_core::kernel::kquant::VALUES, mylodon_core::kernel::kquant::KQ4_WORDS)
        };
        if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(values) {
            return Ok(false);
        }
        if x.len() < m * k || y.len() < m * n || raw.len() < n * k / values * words {
            return Err(Error::ShapeMismatch);
        }
        let op =
            if six { mylodon_core::kernel::row::GEMV_KQ6_M } else { mylodon_core::kernel::row::GEMV_KQ4_M };
        let groups = m.div_ceil(mylodon_core::kernel::kquant::GROUP);
        let args = RowArgs { a: Some(x), ia: Some(raw), d: Some(y), ..RowArgs::default() };
        self.launch(
            n * groups,
            RowOp { p0: u32::try_from(m).map_err(|_| Error::Geometry)?, ..RowOp::new(op, n, k) },
            args,
        )?;
        Ok(true)
    }

    /// [`Backend::try_gemm_tc_kq`] for a served `Q5_K` or `Q8_0` `[n, k]` (`raw` as
    /// [`crate::kqmore::upload`] lays it: `Q5_K`'s 44-word file blocks, `Q8_0`'s re-laid on nine
    /// words), read in place, each weight expanded inside the product to the `bf16` `dq_kq5_bf16` /
    /// `dq_kq8_bf16` write. `Ok(false)`, having done nothing, unless CUDA with the entries, `bf16`,
    /// `n % 32 == 0` and `k` a multiple of 256 (`Q5_K`) or 64 (`Q8_0`).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_kq_more<T: Word + Element>(
        &self,
        kind: KqMore,
        (m, n, k): (usize, usize, usize),
        raw: &Buffer<i32>,
        a: &Buffer<T>,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let Some(entries) = dev.tc_kq_more_gemm(kind == KqMore::Q5) else { return Ok(false) };
            let (step, words) = match kind {
                KqMore::Q5 => (256, n * k / 256 * 44),
                KqMore::Q8 => (64, n * k / 32 * 9),
            };
            if <T as Element>::NAME != "bf16"
                || m == 0
                || n == 0
                || !n.is_multiple_of(32)
                || k == 0
                || !k.is_multiple_of(step)
                || raw.len() != words
            {
                return Ok(false);
            }
            if a.len() < m * k || c.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            let Store::Cuda(sc) = &mut c.store else { return Err(Error::LoweringUnavailable) };
            let (aa, wa, ca) = (cuda_addr(dev, a)?, cuda_addr(dev, raw)?, sc.device_ptr_mut(dev.stream()).0);
            let (nu, ku) = (u(n)?, u(k)?);
            let mut at = 0usize;
            for (rows, take) in kq_prompt_plan(kq_route(if kind == KqMore::Q5 { TcKind::Q5 } else { TcKind::Q8 }), m) {
                let Some((func, _)) = entries.iter().find(|(_, r)| *r == rows) else { return Err(Error::Geometry) };
                let (at_a, at_c) = (aa + (at * k * 2) as u64, ca + (at * n * 2) as u64);
                let (grid, mu) = (u(take.div_ceil(rows) * (n / 32))?, u(take)?);
                timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(dev.stream(), func);
                    l.arg(&at_a).arg(&wa).arg(&at_c).arg(&mu).arg(&nu).arg(&ku);
                    go(l, grid, 128)
                })?;
                KQ_PROMPT_LAUNCHES[usize::from(rows > 64)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                at += take;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// `c = a · Wᵀ` on tensor cores for `m` tokens, `W` a served `Q4_K` or `Q6_K` `[n, k]` given as
    /// its device words `raw` (`six`: `Q6_K`), read in place: each weight expanded inside the
    /// product to the `bf16` the expansion writes, with no `bf16` copy written or read. The entry
    /// whose rows pad `m` least is taken. `Ok(false)`, having done nothing, unless CUDA with the
    /// entries, `bf16`, `n % 32 == 0` and `k % 256 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_kq<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        (raw, six): (&Buffer<i32>, bool),
        a: &Buffer<T>,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let Some(entries) = dev.tc_kq_gemm(six) else { return Ok(false) };
            if <T as Element>::NAME != "bf16"
                || m == 0
                || n == 0
                || !n.is_multiple_of(32)
                || k == 0
                || !k.is_multiple_of(256)
                || raw.len() != n * k / 256 * if six { 56 } else { 36 }
            {
                return Ok(false);
            }
            if a.len() < m * k || c.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            let Store::Cuda(sc) = &mut c.store else { return Err(Error::LoweringUnavailable) };
            let (aa, wa, ca) = (cuda_addr(dev, a)?, cuda_addr(dev, raw)?, sc.device_ptr_mut(dev.stream()).0);
            let (nu, ku) = (u(n)?, u(k)?);
            let mut at = 0usize;
            for (rows, take) in kq_prompt_plan(kq_route(if six { TcKind::Q6 } else { TcKind::Q4 }), m) {
                let Some((func, _)) = entries.iter().find(|(_, r)| *r == rows) else { return Err(Error::Geometry) };
                let (at_a, at_c) = (aa + (at * k * 2) as u64, ca + (at * n * 2) as u64);
                let (grid, mu) = (u(take.div_ceil(rows) * (n / 32))?, u(take)?);
                timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(dev.stream(), func);
                    l.arg(&at_a).arg(&wa).arg(&at_c).arg(&mu).arg(&nu).arg(&ku);
                    go(l, grid, 128)
                })?;
                KQ_PROMPT_LAUNCHES[usize::from(rows > 64)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                at += take;
            }
            return Ok(true);
        }
        // Vulkan, by default: the weight expanded to `f16` (`dq_kq*_h`: the `bf16`-rounded values,
        // exact in `f16`), the activations converted to `f16` with their rows padded to 256
        // (`to_h`), then the `f16` tensor-core GEMM loading both straight from storage (`gemm_h`:
        // every weight crosses DRAM once for m <= 256). Opt-in instead: `gemm_coop`'s loader
        // decoding the blocks itself, which re-decodes each weight per 64-row block, with each lane
        // redoing its row's scales (Qwen3-4B's 200-token prefill: 2.8-3.6 s against 1.7 s for
        // expand-then-`gemm_coop`).
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            let half = dev.has_gemm_h()
                && n.is_multiple_of(64);
            if !half {
                return Ok(false);
            }
            if <T as Element>::NAME != "bf16"
                || !dev.has_coop()
                || m == 0
                || n == 0
                || !n.is_multiple_of(2)
                || k == 0
                || !k.is_multiple_of(256)
                || raw.len() != n * k / 256 * if six { 56 } else { 36 }
            {
                return Ok(false);
            }
            if a.len() < m * k || c.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Vulkan(sa), Store::Vulkan(sw), Store::Vulkan(sc)) = (&a.store, &raw.store, &c.store) else {
                return Ok(false);
            };
            // A few tokens ([`crate::vulkan::few_route`]): the product that reads each weight once.
            let few = &mut || dev.gemv_kq_few(six, (m, n, k), sw, (sa, sc));
            if crate::vulkan::few_route(six, m, n) && coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, n, k), few)? {
                return Ok(true);
            }
            let mp = m.div_ceil(256) * 256;
            // Decoded inside the GEMM (`gemm_hq4` / `gemm_hq6`, the same bits), no `f16` copy of it.
            if dev.has_gemm_hq(six) {
                let xh = self.scratch::<mylodon_core::F16>(mp * crate::vulkan::Device::half_stride(k))?;
                let Store::Vulkan(sxh) = &xh.store else { return Ok(false) };
                let layout = crate::vulkan::Device::half_layout(m, k, n);
                dev.note_fed(k, n);
                return coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, n, k), &mut || {
                    let Some(ah) = dev.half_rows((m, mp, k), sa, sxh, layout)? else { return Ok(false) };
                    dev.gemm_hq(six, (m, n, k), (&ah, layout), sw, sc)
                });
            }
            // Both written whole (the expansion every weight, `to_h` every padded word), so pooled
            // scratch is safe to hand them.
            let wh = self.scratch::<mylodon_core::F16>(n * k)?;
            let xh = self.scratch::<mylodon_core::F16>(mp * crate::vulkan::Device::half_stride(k))?;
            let (Store::Vulkan(swh), Store::Vulkan(sxh)) = (&wh.store, &xh.store) else {
                return Ok(false);
            };
            return coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, n, k), &mut || {
                if !dev.dq_kq_as(six, true, n * k / 256, sw, swh)? {
                    return Ok(false);
                }
                let Some(ah) = dev.half_rows((m, mp, k), sa, sxh, crate::vulkan::HalfLayout::Rows)? else {
                    return Ok(false);
                };
                dev.gemm_h((m, n, k), &ah, swh, sc)
            });
        }
        Ok(false)
    }

    /// [`Backend::try_gemm_tc_kq`] for up to three served `Q4_K` weights of one `a` (a layer's
    /// q / k / v) in one launch: `a` converted to `f16` once and the products in one
    /// `gemm_hq4_g` (Vulkan), each output the bits of its own [`Backend::try_gemm_tc_kq`].
    /// `groups` are `(codes, n, c)`. `Ok(false)`, having done nothing, off Vulkan, without the
    /// entry, or outside its shapes (`bf16`, every `n % 64 == 0`, `k % 256 == 0`, 2-3 groups).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "only Vulkan has the grouped launch")]
    pub fn try_gemm_hq4_group<T: Word + Element>(
        &self,
        (m, k): (usize, usize),
        a: &Buffer<T>,
        groups: &mut [(&Buffer<i32>, usize, &mut Buffer<T>)],
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            if !dev.has_gemm_hq4_group()
                || <T as Element>::NAME != "bf16"
                || m == 0
                || k == 0
                || !k.is_multiple_of(256)
                || !(2..=3).contains(&groups.len())
                || groups.iter().any(|(raw, n, _)| *n == 0 || !n.is_multiple_of(64) || raw.len() != n * k / 256 * 36)
            {
                return Ok(false);
            }
            if a.len() < m * k || groups.iter().any(|(_, n, c)| c.len() < m * n) {
                return Err(Error::ShapeMismatch);
            }
            let Store::Vulkan(sa) = &a.store else { return Ok(false) };
            let mut parts = Vec::with_capacity(3);
            for (raw, n, c) in groups.iter() {
                let (Store::Vulkan(sw), Store::Vulkan(sc)) = (&raw.store, &c.store) else { return Ok(false) };
                parts.push((*n, sw, sc));
            }
            // A few tokens ([`crate::vulkan::few_route`]): a few-token product each, `x`'s copy made once.
            if parts.iter().all(|(n, _, _)| crate::vulkan::few_route(false, m, *n)) {
                let mut all = true;
                for (n, sw, sc) in &parts {
                    all &= dev.gemv_kq_few(false, (m, *n, k), sw, (sa, sc))?;
                }
                if all {
                    return Ok(true);
                }
            }
            let cols = parts.iter().map(|(n, _, _)| n).sum();
            let mp = m.div_ceil(256) * 256;
            let xh = self.scratch::<mylodon_core::F16>(mp * crate::vulkan::Device::half_stride(k))?;
            let Store::Vulkan(sxh) = &xh.store else { return Ok(false) };
            let layout = crate::vulkan::Device::half_layout(m, k, cols);
            return coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, cols, k), &mut || {
                let Some(ah) = dev.half_rows((m, mp, k), sa, sxh, layout)? else { return Ok(false) };
                dev.gemm_hq4_group((m, k), (&ah, layout), &parts)
            });
        }
        Ok(false)
    }

    /// [`Backend::try_gemm_tc_kq`] for two or three served `Q4_K` / `Q6_K` weights of one `a`
    /// (a layer's gate and up), each its own launch, with `a` converted to `f16` once: each
    /// output the bits of its own [`Backend::try_gemm_tc_kq`] (the same `to_h`, then
    /// `gemm_hq4` / `gemm_hq6`). `groups` are `(codes, six, n, c)`. `Ok(false)`, having done
    /// nothing, off Vulkan, without the entries, or outside their shapes (`bf16`, every
    /// `n % 64 == 0`, `k % 256 == 0`).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if a launch is
    /// refused.
    #[allow(unused_variables, reason = "only Vulkan converts the activations apart")]
    pub fn try_gemm_hq_apart<T: Word + Element>(
        &self,
        (m, k): (usize, usize),
        a: &Buffer<T>,
        groups: &mut [(&Buffer<i32>, bool, usize, &mut Buffer<T>)],
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            if !dev.has_gemm_h()
                || !dev.has_coop()
                || <T as Element>::NAME != "bf16"
                || m == 0
                || k == 0
                || !k.is_multiple_of(256)
                || !(2..=3).contains(&groups.len())
                || groups.iter().any(|(raw, six, n, _)| {
                    !dev.has_gemm_hq(*six)
                        || *n == 0
                        || !n.is_multiple_of(64)
                        || raw.len() != n * k / 256 * if *six { 56 } else { 36 }
                })
            {
                return Ok(false);
            }
            if a.len() < m * k || groups.iter().any(|(_, _, n, c)| c.len() < m * n) {
                return Err(Error::ShapeMismatch);
            }
            let Store::Vulkan(sa) = &a.store else { return Ok(false) };
            // A few tokens ([`crate::vulkan::few_route`]): a few-token product each.
            if groups.iter().all(|(_, six, n, _)| crate::vulkan::few_route(*six, m, *n)) {
                let mut all = true;
                for (raw, six, n, c) in groups.iter() {
                    let (Store::Vulkan(sw), Store::Vulkan(sc)) = (&raw.store, &c.store) else { return Ok(false) };
                    all &= dev.gemv_kq_few(*six, (m, *n, k), sw, (sa, sc))?;
                }
                if all {
                    return Ok(true);
                }
            }
            let mp = m.div_ceil(256) * 256;
            let xh = self.scratch::<mylodon_core::F16>(mp * crate::vulkan::Device::half_stride(k))?;
            let Store::Vulkan(sxh) = &xh.store else { return Ok(false) };
            // The producer's `f16` twin where it wrote one ([`crate::vulkan::TWIN_ON`]), else `to_h`.
            let narrowest = groups.iter().map(|(_, _, n, _)| *n).min().unwrap_or(0);
            let layout = crate::vulkan::Device::half_layout(m, k, narrowest);
            let mut ah = None;
            let half = &mut || {
                ah = dev.half_rows((m, mp, k), sa, sxh, layout)?;
                Ok(ah.is_some())
            };
            if !coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, 0, k), half)? {
                return Ok(false);
            }
            let Some(ah) = ah else { return Ok(false) };
            for (raw, six, n, c) in groups.iter_mut() {
                let (Store::Vulkan(sw), Store::Vulkan(sc)) = (&raw.store, &c.store) else {
                    return Err(Error::LoweringUnavailable);
                };
                let (six, n) = (*six, *n);
                if !coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, n, k), &mut || {
                    dev.gemm_hq(six, (m, n, k), (&ah, layout), sw, sc)
                })? {
                    return Err(Error::LoweringUnavailable);
                }
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// The most tokens [`Self::try_gemv_kq_many`] takes ahead of the tensor-core tiles off CUDA
    /// ([`crate::vulkan::FEW_TOKENS`]); 1 elsewhere.
    #[must_use]
    #[allow(clippy::unused_self, clippy::trivially_copy_pass_by_ref, reason = "one body for every compiled lowering")]
    pub fn few_tokens(&self) -> usize {
        #[cfg(feature = "vulkan")]
        if matches!(self, Backend::Vulkan(_)) && crate::ops::tensor_cores() {
            return crate::vulkan::FEW_TOKENS.load(std::sync::atomic::Ordering::Relaxed).clamp(1, 8) as usize;
        }
        1
    }

    #[must_use]
    #[allow(
        clippy::unused_self,
        clippy::trivially_copy_pass_by_ref,
        reason = "one body for every compiled lowering; without Vulkan it is `false`"
    )]
    pub fn has_tensor_core_prefill(&self) -> bool {
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(dev) = self {
            return dev.has_gemm_h();
        }
        false
    }

    /// A `Q6_K` tensor expanded into `out`. `Ok(false)`, having done nothing, unless CUDA with the
    /// entry and `bf16`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `out` is too short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_dq_kq6<T: Word + Element>(
        &self,
        q: &crate::kq6::Kq6Buffers,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some([func, _]) = dev.tc_kq6() else { return Ok(false) };
            let half = <T as Element>::NAME == "f16";
            if !half && <T as Element>::NAME != "bf16" {
                return Ok(false);
            }
            if out.len() < q.numel() {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sr), Store::Cuda(so)) = (&q.raw.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let n = u(q.numel())?;
            let stored = n | if half { 1 << 31 } else { 0 };
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sr).arg(&mut *so).arg(&stored);
                go(l, (n / 16).div_ceil(256), 256)
            })?;
            return Ok(true);
        }
        self.kq_dq_rows(mylodon_core::kernel::row::DQ_KQ6, &q.raw, q.numel(), out)
    }

    /// A K-quant expansion on the row entry.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn kq_dq_rows<T: Word + Element>(
        &self,
        op: u32,
        raw: &Buffer<i32>,
        numel: usize,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        if matches!(self.lowering(), Lowering::Nvptx | Lowering::Nvvm) {
            return Ok(false);
        }
        if out.len() < numel {
            return Err(Error::ShapeMismatch);
        }
        // Vulkan, `bf16`: the WGSL expansion (a workgroup a block, whole words), the row body's
        // values bit for bit.
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", Store::Vulkan(codes), Store::Vulkan(dst)) =
            (self, <T as Element>::NAME, &raw.store, &out.store)
            && dev.has_dq()
            && numel.is_multiple_of(mylodon_core::kernel::kquant::VALUES)
        {
            let six = op == mylodon_core::kernel::row::DQ_KQ6;
            let blocks = numel / mylodon_core::kernel::kquant::VALUES;
            let run = || dev.dq_kq(six, blocks, codes, dst);
            let done = if crate::profile::enabled() {
                dev.wait()?;
                let t0 = std::time::Instant::now();
                let r = run()?;
                dev.wait()?;
                crate::profile::record(op, t0.elapsed());
                crate::profile::record_shape(op, numel, 0, 0, t0.elapsed());
                r
            } else {
                run()?
            };
            if done {
                return Ok(true);
            }
        }
        let tile = mylodon_core::kernel::quant4::TILE;
        let args = RowArgs { ia: Some(raw), d: Some(out), ..RowArgs::default() };
        self.launch(numel.div_ceil(tile), RowOp::new(op, numel, 0), args)?;
        Ok(true)
    }

    /// A K-quant one-token product on the row entry (`GEMV_KQ4` / `GEMV_KQ6`: the CPU and
    /// Vulkan), `k` whole blocks a row.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn kq_gemv_rows<T: Word + Element>(
        &self,
        op: u32,
        (n, k): (usize, usize),
        (raw, numel): (&Buffer<i32>, usize),
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        let values = mylodon_core::kernel::kquant::VALUES;
        if matches!(self.lowering(), Lowering::Nvptx | Lowering::Nvvm)
            || n == 0
            || k == 0
            || !k.is_multiple_of(values)
            || numel != n * k
        {
            return Ok(false);
        }
        if x.len() < k || y.len() < n {
            return Err(Error::ShapeMismatch);
        }
        // Vulkan, `bf16`, fast mode: the WGSL product (a block across a subgroup, whole code
        // words a lane). Its sums run in another order than the row body's, so exact mode keeps
        // the row body (the CPU's bits).
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true, Store::Vulkan(codes), Store::Vulkan(sx), Store::Vulkan(sy)) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &raw.store, &x.store, &y.store)
        {
            let six = op == mylodon_core::kernel::row::GEMV_KQ6;
            let run = || dev.gemv_kq(six, (n, k), codes, sx, (sy, 0));
            let done = if crate::profile::enabled() {
                dev.wait()?;
                let t0 = std::time::Instant::now();
                let r = run()?;
                dev.wait()?;
                crate::profile::record(op, t0.elapsed());
                r
            } else {
                run()?
            };
            if done {
                return Ok(true);
            }
        }
        let args = RowArgs { a: Some(x), ia: Some(raw), d: Some(y), ..RowArgs::default() };
        self.launch(n, RowOp::new(op, n, k), args)?;
        Ok(true)
    }

    /// Vulkan, fast mode: one token's product with a served tensor's codes (`raw`: `Q4_K`, or
    /// re-laid `Q6_K` when `six`), `y` written from element `at` (a decode step's value into its
    /// cache row, where it was written to a buffer of its own and copied in). `Ok(false)`, having
    /// done nothing, elsewhere or where the WGSL product does not take the shape.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "builds without Vulkan have no such product")]
    pub fn try_gemv_kq_at<T: Word + Element>(
        &self,
        six: bool,
        (n, k): (usize, usize),
        raw: &Buffer<i32>,
        x: &Buffer<T>,
        (y, at): (&mut Buffer<T>, usize),
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true, Store::Vulkan(codes), Store::Vulkan(sx), Store::Vulkan(sy)) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &raw.store, &x.store, &y.store)
        {
            if x.len() < k || at.checked_add(n).is_none_or(|end| end > y.len()) {
                return Err(Error::ShapeMismatch);
            }
            let op =
                if six { mylodon_core::kernel::row::GEMV_KQ6 } else { mylodon_core::kernel::row::GEMV_KQ4 };
            let mut run = || dev.gemv_kq(six, (n, k), codes, sx, (sy, at));
            return coop_timed(dev, op, (1, n, k), &mut run);
        }
        Ok(false)
    }

    /// `y = W · x` for one token, `W` the `Q6_K` `[n, k]` `q`, read in place. `Ok(false)`, having
    /// done nothing, unless CUDA with the entry, `bf16` and `k % 128 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq6<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        q: &crate::kq6::Kq6Buffers,
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some([_, func]) = dev.tc_kq6() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || n == 0 || k == 0 || !k.is_multiple_of(128) || q.numel() != n * k {
                return Ok(false);
            }
            if x.len() < k || y.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sr), Store::Cuda(sx), Store::Cuda(sy)) = (&q.raw.store, &x.store, &mut y.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (nn, kk) = (u(n)?, u(k)?);
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sr).arg(sx).arg(&mut *sy).arg(&nn).arg(&kk);
                go(l, nn.div_ceil(4), 128)
            })?;
            return Ok(true);
        }
        self.kq_gemv_rows(mylodon_core::kernel::row::GEMV_KQ6, (n, k), (&q.raw, q.numel()), x, y)
    }

    /// [`Self::try_gemv_kq6`] with `y` the `f32` sums it rounds: a served head's scores, one token.
    /// `Ok(false)`, having done nothing, unless CUDA or Vulkan in fast mode with the entry, `bf16`
    /// `x`, and the product's shapes.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "a build without a GPU has no such product")]
    pub fn try_gemv_kq6_f32<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        q: &crate::kq6::Kq6Buffers,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if matches!(self, Backend::Cuda(_)) {
            return self.try_gemv_kq6_rows_f32((1, n, k), q, x, y);
        }
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true, Store::Vulkan(codes), Store::Vulkan(sx), Store::Vulkan(sy)) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &q.raw.store, &x.store, &y.store)
        {
            if q.numel() != n * k {
                return Ok(false);
            }
            if x.len() < k || y.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let mut run = || dev.gemv_kq6_f32((n, k), codes, sx, sy);
            return coop_timed(dev, mylodon_core::kernel::row::GEMV_KQ6, (1, n, k), &mut run);
        }
        Ok(false)
    }

    /// [`Self::try_gemv_kq6_f32`] for `m` tokens (`x` `[m, k]`, `y` `[m, n]`), each row's bits that
    /// product's alone. `Ok(false)`, having done nothing, unless CUDA in fast mode with the entries.
    ///
    /// # Errors
    /// As [`Self::try_gemv_kq6_f32`].
    #[allow(unused_variables, reason = "a build without CUDA has no such product")]
    pub fn try_gemv_kq6_rows_f32<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        q: &crate::kq6::Kq6Buffers,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if q.numel() == n * k {
            return self.cuda_scores_q6((m, n, k), &q.raw, x, y);
        }
        Ok(false)
    }

    /// A dense head's scores of `m` tokens as `f32` (`y` `[m, n]` of `x` `[m, k]` and `w` `[n, k]`):
    /// the sums [`Self::try_gemv`] and [`Self::try_gemv_rows`] round, each row's bits the same for
    /// any `m`. `Ok(false)`, having done nothing, unless CUDA in fast mode with the entries, `bf16`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if a launch is refused.
    #[allow(unused_variables, reason = "a build without CUDA has no such product")]
    pub fn try_gemv_rows_f32<T: Word + Element>(
        &self,
        dims: (usize, usize, usize),
        w: &Buffer<T>,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        return self.cuda_scores_dense(dims, w, x, y);
        #[cfg(not(feature = "cuda"))]
        Ok(false)
    }

    /// [`Self::try_gemv_rows_f32`]'s scores, bit for bit, from the `Q6_K` blocks `raw` its dense head
    /// was expanded from. `Ok(false)`, having done nothing, where the product does not run.
    ///
    /// # Errors
    /// As [`Self::try_gemv_rows_f32`].
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_table_rows_f32<T: Word + Element>(
        &self,
        dims: (usize, usize, usize),
        raw: &Buffer<i32>,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        return self.cuda_scores_table(dims, raw, x, y);
        #[cfg(not(feature = "cuda"))]
        Ok(false)
    }

    /// Whether a tied word table held as its `Q6_K` blocks serves lookups, the greedy screen and the
    /// scores at width `hidden` with no dense copy.
    #[must_use]
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn table_kq6_ready(&self, hidden: usize) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return hidden > 0 && hidden <= 4096 && hidden.is_multiple_of(256) && dev.tc_table_kq6().is_some();
        }
        false
    }

    /// A `Q8_0` or `Q5_K` tensor (`raw`, `numel` weights) expanded into `out`. `Ok(false)`, having
    /// done nothing, elsewhere, without the entry, or not `bf16`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `out` is too short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_dq_kq_more<T: Word + Element>(
        &self,
        kind: KqMore,
        raw: &Buffer<i32>,
        numel: usize,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let entries = match kind {
                KqMore::Q8 => dev.tc_kq8(),
                KqMore::Q5 => dev.tc_kq5(),
            };
            let Some([func, _]) = entries else { return Ok(false) };
            let half = <T as Element>::NAME == "f16";
            if !half && <T as Element>::NAME != "bf16" || !numel.is_multiple_of(kind.values()) {
                return Ok(false);
            }
            if out.len() < numel {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sr), Store::Cuda(so)) = (&raw.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let n = u(numel)?;
            let stored = n | if half { 1 << 31 } else { 0 };
            let per = match kind {
                KqMore::Q8 => 4,
                KqMore::Q5 => 8,
            };
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sr).arg(&mut *so).arg(&stored);
                go(l, (n / per).div_ceil(256), 256)
            })?;
            return Ok(true);
        }
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", Store::Vulkan(codes), Store::Vulkan(dst)) =
            (self, <T as Element>::NAME, &raw.store, &out.store)
        {
            if out.len() < numel || raw.len() < numel / kind.values() * kind.words() {
                return Err(Error::ShapeMismatch);
            }
            let mut run = || dev.dq_more(kind, numel, codes, dst);
            return coop_timed(dev, crate::profile::GEMV_Q4_TC, (1, 1, numel), &mut run);
        }
        Ok(false)
    }

    /// Vulkan, fast mode: `wgsl/gemv_kqmore.wgsl`, a launch a token, `n` even. `Ok(false)`, having
    /// done nothing, elsewhere, without the entries, or unless `bf16` and whole blocks to a row.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq_more<T: Word + Element>(
        &self,
        kind: KqMore,
        (m, n, k): (usize, usize, usize),
        (raw, numel): (&Buffer<i32>, usize),
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let entries = match kind {
                KqMore::Q8 => dev.tc_kq8(),
                KqMore::Q5 => dev.tc_kq5(),
            };
            let Some([_, one]) = entries else { return Ok(false) };
            let many = dev.tc_kq_more_m(kind == KqMore::Q5);
            if m > 1 && many.is_none() {
                return Ok(false);
            }
            if <T as Element>::NAME != "bf16"
                || m == 0
                || n == 0
                || !k.is_multiple_of(kind.values())
                || k == 0
                || numel != n * k
            {
                return Ok(false);
            }
            if x.len() < m * k || y.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            let (wa, xa) = (cuda_addr(dev, raw)?, cuda_addr(dev, x)?);
            let Store::Cuda(sy) = &mut y.store else { return Err(Error::LoweringUnavailable) };
            let ya = sy.device_ptr_mut(stream).0;
            let (nn, kk) = (u(n)?, u(k)?);
            let mut t = 0usize;
            while t < m {
                let (func, take) = match (m - t, many) {
                    (16.., Some(f)) => (f[2], 16),
                    (8..=15, Some(f)) => (f[1], 8),
                    (4..=7, Some(f)) => (f[0], 4),
                    _ => (one, 1),
                };
                // Token `t`'s rows of `x` and `y` (two bytes an element).
                let (xt, yt) = (xa + (t * k * 2) as u64, ya + (t * n * 2) as u64);
                timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, func);
                    l.arg(&wa).arg(&xt).arg(&yt).arg(&nn).arg(&kk);
                    go(l, nn.div_ceil(4), 128)
                })?;
                t += take;
            }
            return Ok(true);
        }
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true, Store::Vulkan(codes), Store::Vulkan(sx), Store::Vulkan(sy)) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &raw.store, &x.store, &y.store)
        {
            if numel != n * k
                || x.len() < m * k
                || y.len() < m * n
                || raw.len() < numel / kind.values() * kind.words()
            {
                return Err(Error::ShapeMismatch);
            }
            let mut run = || dev.gemv_more(kind, (m, n, k), codes, (sx, sy));
            return coop_timed(dev, crate::profile::GEMV_Q4_TC, (m, n, k), &mut run);
        }
        Ok(false)
    }

    /// A `Q4_K` tensor expanded into `out`. `Ok(false)`, having done nothing, unless CUDA with the
    /// entry and `bf16`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `out` is too short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_dq_kq4<T: Word + Element>(
        &self,
        q: &crate::kq4::Kq4Buffers,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some([func, ..]) = dev.tc_kq4() else { return Ok(false) };
            let half = <T as Element>::NAME == "f16";
            if !half && <T as Element>::NAME != "bf16" {
                return Ok(false);
            }
            if out.len() < q.numel() {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sr), Store::Cuda(so)) = (&q.raw.store, &mut out.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let n = u(q.numel())?;
            let stored = n | if half { 1 << 31 } else { 0 };
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sr).arg(&mut *so).arg(&stored);
                go(l, (n / 8).div_ceil(256), 256)
            })?;
            return Ok(true);
        }
        self.kq_dq_rows(mylodon_core::kernel::row::DQ_KQ4, &q.raw, q.numel(), out)
    }

    /// `y = W · x` for one token, `W` the `Q4_K` `[n, k]` `q`: the file's codes read once, no
    /// expanded weight. `Ok(false)`, having done nothing, unless CUDA with the entry, `bf16` and `k
    /// % 64 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq4<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        q: &crate::kq4::Kq4Buffers,
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some([_, func, ..]) = dev.tc_kq4() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || n == 0 || k == 0 || !k.is_multiple_of(64) || q.numel() != n * k {
                return Ok(false);
            }
            if x.len() < k || y.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sr), Store::Cuda(sx), Store::Cuda(sy)) = (&q.raw.store, &x.store, &mut y.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (nn, kk) = (u(n)?, u(k)?);
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sr).arg(sx).arg(&mut *sy).arg(&nn).arg(&kk);
                go(l, nn.div_ceil(4), 128)
            })?;
            return Ok(true);
        }
        self.kq_gemv_rows(mylodon_core::kernel::row::GEMV_KQ4, (n, k), (&q.raw, q.numel()), x, y)
    }

    /// [`Self::try_gemv_kq4`] for up to three `Q4_K` projections of one input `x` (`k` wide), each
    /// `(weight, output, rows)`, in one launch. `Ok(false)`, having done nothing, unless CUDA with
    /// the entry, `bf16`, one to three groups and `k % 64 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq4_group<T: Word + Element>(
        &self,
        k: usize,
        x: &Buffer<T>,
        groups: &mut [(&crate::kq4::Kq4Buffers, &mut Buffer<T>, usize)],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let Some([_, _, func, _]) = dev.tc_kq4() else { return Ok(false) };
            if <T as Element>::NAME != "bf16"
                || groups.is_empty()
                || groups.len() > 3
                || k == 0
                || !k.is_multiple_of(64)
                || groups.iter().any(|(q, _, n)| *n == 0 || q.numel() != n * k)
            {
                return Ok(false);
            }
            if x.len() < k || groups.iter().any(|(_, y, n)| y.len() < *n) {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            let count = groups.len();
            let mut rows = [crate::cuda::Kq4Rows::default(); 3];
            let mut widest = 0u32;
            for (i, (q, y, n)) in groups.iter_mut().enumerate() {
                let Store::Cuda(c) = &mut y.store else { return Err(Error::LoweringUnavailable) };
                rows[i] =
                    crate::cuda::Kq4Rows { raw: cuda_addr(dev, &q.raw)?, y: c.device_ptr_mut(stream).0, n: u(*n)? };
                widest = widest.max(rows[i].n);
            }
            // An unused slot repeats the last group: its grid row is never launched.
            for i in count..3 {
                rows[i] = rows[count - 1];
            }
            let Store::Cuda(sx) = &x.store else { return Err(Error::LoweringUnavailable) };
            let (kk, groups_y) = (u(k)?, u(count)?);
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(stream, func);
                l.arg(&rows[0]).arg(&rows[1]).arg(&rows[2]).arg(sx).arg(&kk);
                go_xy(l, (widest.div_ceil(4), groups_y), 128)
            })?;
            return Ok(true);
        }
        // Vulkan, fast mode: `wgsl/gemv_kq4_x3.wgsl`, the groups in one launch (each from element 0).
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(_) = self {
            return match groups {
                [(q0, y0, n0)] => self.try_gemv_kq4_group_at(k, x, &mut [Some((*q0, &mut **y0, *n0, 0))]),
                [(q0, y0, n0), (q1, y1, n1)] => self.try_gemv_kq4_group_at(
                    k,
                    x,
                    &mut [Some((*q0, &mut **y0, *n0, 0)), Some((*q1, &mut **y1, *n1, 0))],
                ),
                [(q0, y0, n0), (q1, y1, n1), (q2, y2, n2)] => self.try_gemv_kq4_group_at(
                    k,
                    x,
                    &mut [
                        Some((*q0, &mut **y0, *n0, 0)),
                        Some((*q1, &mut **y1, *n1, 0)),
                        Some((*q2, &mut **y2, *n2, 0)),
                    ],
                ),
                _ => Ok(false),
            };
        }
        Ok(false)
    }

    /// Vulkan, fast mode: up to three `Q4_K` one-token products of one `x` (`k` wide) in one launch,
    /// each `(weight, output, rows, at)` written into its output from element `at` (a decode step's
    /// value at its cache row). `Ok(false)`, having done nothing, elsewhere or outside the
    /// launch's shapes.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "builds without Vulkan have no such launch")]
    pub fn try_gemv_kq4_group_at<T: Word + Element>(
        &self,
        k: usize,
        x: &Buffer<T>,
        groups: &mut [Kq4GroupAt<'_, T>],
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true, Store::Vulkan(sx)) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &x.store)
        {
            if groups.is_empty() || groups.len() > 3 || x.len() < k {
                return Ok(false);
            }
            // The groups' buffers in an array of three (no allocation a step).
            let mut views: [Option<(&wgpu::Buffer, &wgpu::Buffer, usize, usize)>; 3] = [None; 3];
            for (slot, g) in views.iter_mut().zip(groups.iter()) {
                let Some((q, y, n, at)) = g else { return Ok(false) };
                if q.numel() != *n * k {
                    return Ok(false);
                }
                if at.checked_add(*n).is_none_or(|end| end > y.len()) {
                    return Err(Error::ShapeMismatch);
                }
                let (Store::Vulkan(c), Store::Vulkan(sy)) = (&q.raw.store, &y.store) else {
                    return Err(Error::LoweringUnavailable);
                };
                *slot = Some((c, sy, *n, *at));
            }
            let count = groups.len();
            let mut run = || match views {
                [Some(a), None, None] => dev.gemv_kq4_group(k, sx, &[a]),
                [Some(a), Some(b), None] => dev.gemv_kq4_group(k, sx, &[a, b]),
                [Some(a), Some(b), Some(c)] => dev.gemv_kq4_group(k, sx, &[a, b, c]),
                _ => Ok(false),
            };
            return coop_timed(dev, mylodon_core::kernel::row::GEMV_KQ4, (1, count, k), &mut run);
        }
        Ok(false)
    }

    /// A decode step's gate and up projections on `Q4_K` weights and their `SwiGLU`, `h` (`n`) from
    /// `x` (`k`), in one launch. `Ok(false)`, having done nothing, unless CUDA with the entry,
    /// `bf16` and `k % 64 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_kq4_swiglu<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        x: &Buffer<T>,
        (gate, up): (&crate::kq4::Kq4Buffers, &crate::kq4::Kq4Buffers),
        h: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        // Vulkan: `wgsl/gemv_kq4_swiglu.wgsl` (fast mode): one launch, where two products and the
        // row entry's `ACT_FWD` wrote both rows out and read them back.
        #[cfg(feature = "vulkan")]
        if let (
            Backend::Vulkan(dev),
            "bf16",
            true,
            Store::Vulkan(sx),
            Store::Vulkan(sg),
            Store::Vulkan(su),
            Store::Vulkan(sh),
        ) =
            (self, <T as Element>::NAME, crate::ops::tensor_cores(), &x.store, &gate.raw.store, &up.raw.store, &h.store)
        {
            if gate.numel() != n * k || up.numel() != n * k {
                return Ok(false);
            }
            if x.len() < k || h.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let mut run = || dev.gemv_swiglu((n, k), sx, (sg, su), sh);
            return coop_timed(dev, mylodon_core::kernel::row::GEMV_KQ4, (1, n, k), &mut run);
        }
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some([_, _, _, func]) = dev.tc_kq4() else { return Ok(false) };
            if <T as Element>::NAME != "bf16"
                || n == 0
                || k == 0
                || !k.is_multiple_of(64)
                || gate.numel() != n * k
                || up.numel() != n * k
            {
                return Ok(false);
            }
            if x.len() < k || h.len() < n {
                return Err(Error::ShapeMismatch);
            }
            let (nn, kk) = (u(n)?, u(k)?);
            let rows = |q: &crate::kq4::Kq4Buffers| -> Result<crate::cuda::Kq4Rows, Error> {
                Ok(crate::cuda::Kq4Rows { raw: cuda_addr(dev, &q.raw)?, y: 0, n: nn })
            };
            let (rg, ru) = (rows(gate)?, rows(up)?);
            let (Store::Cuda(sx), Store::Cuda(sh)) = (&x.store, &mut h.store) else {
                return Err(Error::LoweringUnavailable);
            };
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(&rg).arg(&ru).arg(sx).arg(&kk).arg(&mut *sh);
                go(l, nn.div_ceil(4), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = W · x + s · B · xa` for one token, `W` a `BitNet` ternary `[n, k]` and the adapter's
    /// `(xa, B, s)` when given: the codes read once, no expanded weight. Tolerance-gated (the
    /// expanded product's sum in another order). `Ok(false)`, having done nothing, unless CUDA with
    /// the entry, `bf16`, `k % 128 == 0` and a rank of at most 32.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_t2<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        w: &crate::ternary::TernaryBuffers,
        x: &Buffer<T>,
        lora: Option<(&Buffer<T>, &Buffer<T>, f32)>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_gemv_t2() else { return Ok(false) };
            let rank = lora.map_or(0, |(xa, _, _)| xa.len());
            if <T as Element>::NAME != "bf16"
                || n == 0
                || !k.is_multiple_of(128)
                || rank > 32
                || w.shape() != (n, k)
            {
                return Ok(false);
            }
            if x.len() < k || y.len() < n || lora.is_some_and(|(_, b, _)| b.len() < n * rank) {
                return Err(Error::ShapeMismatch);
            }
            // With no adapter the `xa` and `B` slots are bound to `x` and never read (`rank = 0`).
            let (xa, b, s) = lora.unwrap_or((x, x, 0.0));
            let codes = w.codes();
            let (Store::Cuda(sw), Store::Cuda(sx), Store::Cuda(sxa), Store::Cuda(sb), Store::Cuda(sy)) =
                (&codes.store, &x.store, &xa.store, &b.store, &mut y.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (nn, kk, r, scale) = (u(n)?, u(k)?, u(rank)?, w.scale());
            timed(dev, crate::profile::GEMV_T2, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sw).arg(&scale).arg(sx).arg(sxa).arg(sb).arg(&s).arg(&mut *sy).arg(&nn).arg(&kk).arg(&r);
                go(l, nn.div_ceil(Self::GEMV_T2_ROWS), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_gemv_t2`], then `norm` on its one row in the same launch. `Ok(false)`, having
    /// done nothing, where either would decline, or the row is not a width the fused norm holds (`n
    /// % 256 == 0`, at most 4,096).
    ///
    /// # Errors
    /// As [`Self::try_gemv_t2`].
    #[allow(
        unused_variables,
        clippy::needless_pass_by_value,
        reason = "the CPU-only build has no tensor cores (`norm` is consumed on CUDA)"
    )]
    pub fn try_gemv_t2_norm<T: Word + Element>(
        &self,
        (n, k): (usize, usize),
        w: &crate::ternary::TernaryBuffers,
        x: &Buffer<T>,
        lora: Option<(&Buffer<T>, &Buffer<T>, f32)>,
        y: &mut Buffer<T>,
        norm: NormAfter<'_, T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::{DevicePtr as _, DevicePtrMut as _};
            let Some(func) = dev.tc_gemv_t2_norm() else { return Ok(false) };
            let rank = lora.map_or(0, |(xa, _, _)| xa.len());
            if <T as Element>::NAME != "bf16"
                || n == 0
                || !k.is_multiple_of(128)
                || !n.is_multiple_of(256)
                || n > Self::RMS_TC_COLS
                || rank > 32
                || w.shape() != (n, k)
                // Inside a captured step the GEMV and the norm's own launch, not the epilogue: the
                // fusion saved a launch's gap (~2 us), which the graph already took away, and its
                // last-block chain (arrival, then one block's norm) costs more than the standalone
                // norm's four warps. 1.0095x at 64/128 and 1.0091x at 512/64, 8/8 each; the same
                // bits.
                || dev.capturing()
            {
                return Ok(false);
            }
            if x.len() < k
                || y.len() < n
                || lora.is_some_and(|(_, b, _)| b.len() < n * rank)
                || norm.w.len() < n
                || norm.y.len() < n
                || norm.rstd.is_empty()
                || norm.add.as_ref().is_some_and(|(r, o)| r.len() < n || o.len() < n)
                || norm.q.as_ref().is_some_and(|q| q.len() < n)
            {
                return Err(Error::ShapeMismatch);
            }
            let (xa, b, s) = lora.unwrap_or((x, x, 0.0));
            let codes = w.codes();
            let (Store::Cuda(sw), Store::Cuda(sx), Store::Cuda(sxa), Store::Cuda(sb), Store::Cuda(sy)) =
                (&codes.store, &x.store, &xa.store, &b.store, &mut y.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let stream = dev.stream();
            let NormAfter { eps, alpha, add, w: nw, y: ny, rstd, q } = norm;
            let addr_mut = |b: &mut Buffer<T>| match &mut b.store {
                Store::Cuda(c) => Ok(c.device_ptr_mut(stream).0),
                _ => Err(Error::LoweringUnavailable),
            };
            let (res, x_out, plus) = match add {
                Some((r, o)) => (cuda_addr(dev, r)?, addr_mut(o)?, 1),
                None => (0, 0, 0),
            };
            let qa = match q {
                Some(q) => addr_mut(q)?,
                None => 0,
            };
            let h = addr_mut(ny)?;
            let Store::Cuda(sr) = &mut rstd.store else { return Err(Error::LoweringUnavailable) };
            let then = crate::cuda::T2Norm {
                counter: { dev.arrivals().device_ptr(stream).0 },
                res,
                w: cuda_addr(dev, nw)?,
                x_out,
                h,
                rstd: sr.device_ptr_mut(stream).0,
                q: qa,
                eps,
                alpha,
                add: plus,
            };
            let (nn, kk, r, scale) = (u(n)?, u(k)?, u(rank)?, w.scale());
            timed(dev, crate::profile::GEMV_T2, &mut || {
                let mut l = crate::cuda::Launch::new(stream, func);
                l.arg(sw)
                    .arg(&scale)
                    .arg(sx)
                    .arg(sxa)
                    .arg(sb)
                    .arg(&s)
                    .arg(&mut *sy)
                    .arg(&nn)
                    .arg(&kk)
                    .arg(&r)
                    .arg(&then);
                go(l, nn.div_ceil(Self::GEMV_T2_ROWS), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `y = x · Wᵀ` for `m <= 16` rows of `x` (`[m, k]`; `W` `[n, k]` `bf16`, `y` `[m, n]`) in one
    /// launch: each weight row read once for every row, each row's sum the bits [`Self::try_gemv`]
    /// gives it alone. A batched decode step's dense head. `Ok(false)`, having done nothing, unless
    /// CUDA with the entry, `bf16`, `k % 8 == 0`, `1 <= m <= 16`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_rows<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        w: &Buffer<T>,
        x: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some((f, _)) = dev.tc_gemv_x3m(m) else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || !(1..=16).contains(&m) || n == 0 || k == 0 || !k.is_multiple_of(8) {
                return Ok(false);
            }
            if w.len() < n * k || x.len() < m * k || y.len() < m * n {
                return Err(Error::ShapeMismatch);
            }
            // `R` rows a warp where `crate::lora::head_rows` picks it (the same bits).
            if let Some(g) = dev.tc_gemv_mr(crate::lora::head_rows()) {
                let (wa, xa, ya) = (cuda_addr(dev, w)?, cuda_addr(dev, x)?, cuda_addr(dev, y)?);
                let (nu, ku, mu) = (u(n)?, u(k)?, u(m)?);
                let per = u(4 * crate::lora::head_rows())?;
                timed(dev, crate::profile::GEMV_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(dev.stream(), g);
                    l.arg(&wa).arg(&xa).arg(&ya).arg(&nu).arg(&ku).arg(&mu);
                    go(l, nu.div_ceil(per), 128)
                })?;
                return Ok(true);
            }
            // The output by address: the one group's, repeated for the two never reached.
            let ya = cuda_addr(dev, y)?;
            let (Store::Cuda(sw), Store::Cuda(sx)) = (&w.store, &x.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (nu, ku, mu, zero) = (u(n)?, u(k)?, u(m)?, 0u32);
            timed(dev, crate::profile::GEMV_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), f);
                l.arg(sw)
                    .arg(sw)
                    .arg(sw)
                    .arg(sx)
                    .arg(&ya)
                    .arg(&ya)
                    .arg(&ya)
                    .arg(&nu)
                    .arg(&zero)
                    .arg(&zero)
                    .arg(&ku)
                    .arg(&mu);
                go_xy(l, (nu.div_ceil(4), 1), 128)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// A decode step's projections of one input `x` (`[m, k]`, `m <= 16` tokens), one to three of
    /// them (`q`, `k`, `v`; gate and up; one), each a 4-bit weight with its rank-`r` adapter: every
    /// `xa_g = x · A_gᵀ` in one launch, then every `y_g = W_g · x + s_g · B_g · xa_g` (`[m, n_g]`
    /// at `y_g[at..]`) in one more, where each projection took two. `Ok(false)`, having done
    /// nothing, unless CUDA with the entries, `bf16`, `k % 8 == 0`, one blocksize (a multiple of
    /// 8), 16-entry tables and one rank of at most 32.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if a launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_q4_group<T: Word + Element>(
        &self,
        (k, m): (usize, usize),
        x: &Buffer<T>,
        groups: &mut [Q4Gemv<'_, T>],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            // One token takes the one-row entries; up to 16 the many-token ones (the same bits).
            // A few tokens: the narrowest many-token entry that holds them (fewer registers).
            let entries = if m == 1 { dev.tc_gemv_x3() } else { dev.tc_gemv_x3m(m) };
            let Some((fa, fq)) = entries.filter(|_| (1..=16).contains(&m)) else { return Ok(false) };
            let Some(first) = groups.first() else { return Ok(false) };
            let (rank, blocksize) = (first.a.len() / k.max(1), first.q.parts().3);
            if <T as Element>::NAME != "bf16"
                || !(1..=3).contains(&groups.len())
                || k == 0
                || !k.is_multiple_of(8)
                || rank == 0
                || rank > 32
                || blocksize == 0
                || !blocksize.is_multiple_of(8)
                || groups.iter().any(|g| {
                    let (_, _, lut, bs, _) = g.q.parts();
                    bs != blocksize || lut.len() != 16 || g.a.len() != rank * k || g.q.numel() != g.n * k
                })
            {
                return Ok(false);
            }
            if x.len() < m * k || groups.iter().any(|g| g.y.len() < g.at + m * g.n || g.b.len() < g.n * rank) {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            // Each group's `x · Aᵀ`, in a fixed array (a vector a call before); where every `B` is
            // zero, none formed: each reads zeros (`zeros_kept`), and the launch below is skipped.
            let zero = groups.iter().all(|g| g.zero);
            let zeros = if zero { Some(cuda_addr(dev, self.zeros_kept::<T>(m * rank)?)?) } else { None };
            let mut xa: [Option<Buffer<T>>; 3] = [None, None, None];
            let mut w = [0u64; 3];
            let mut ya = [0u64; 3];
            for (i, g) in groups.iter().enumerate() {
                w[i] = cuda_addr(dev, g.a)?;
                if let Some(z) = zeros {
                    ya[i] = z;
                    continue;
                }
                let Store::Cuda(c) = &mut xa[i].insert(self.scratch::<T>(m * rank)?).store else {
                    return Err(Error::LoweringUnavailable);
                };
                ya[i] = c.device_ptr_mut(stream).0;
            }
            // A missing group repeats the last; grid `y` never reaches it.
            let last = groups.len() - 1;
            let (w, ya) = ([w[0], w[1.min(last)], w[last]], [ya[0], ya[1.min(last)], ya[last]]);
            let gy = u(groups.len())?;
            let Store::Cuda(sx) = &x.store else { return Err(Error::LoweringUnavailable) };
            let (kk, r, mm) = (u(k)?, u(rank)?, u(m)?);
            if !zero {
                timed(dev, crate::profile::GEMV_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, fa);
                    l.arg(&w[0])
                        .arg(&w[1])
                        .arg(&w[2])
                        .arg(sx)
                        .arg(&ya[0])
                        .arg(&ya[1])
                        .arg(&ya[2])
                        .arg(&r)
                        .arg(&r)
                        .arg(&r)
                        .arg(&kk);
                    if m > 1 {
                        l.arg(&mm);
                    }
                    go_xy(l, (r.div_ceil(4), gy), 128)
                })?;
            }
            let mut rows = [crate::cuda::Q4Rows::default(); 3];
            let mut most = 0usize;
            for (i, g) in groups.iter_mut().enumerate() {
                let (packed, absmax, lut, _, _) = g.q.parts();
                let Store::Cuda(cy) = &mut g.y.store else { return Err(Error::LoweringUnavailable) };
                rows[i] = crate::cuda::Q4Rows {
                    packed: cuda_addr(dev, packed)?,
                    absmax: cuda_addr(dev, absmax)?,
                    lut: cuda_addr(dev, lut)?,
                    xa: ya[i],
                    b: cuda_addr(dev, g.b)?,
                    s: g.s,
                    y: cy.device_ptr_mut(stream).0 + (g.at * <T as Word>::BYTES) as u64,
                    n: u(g.n)?,
                };
                most = most.max(g.n);
            }
            rows[1] = rows[1.min(last)];
            rows[2] = rows[last];
            let (bs, gx) = (u(blocksize)?, u(most)?.div_ceil(4));
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(stream, fq);
                l.arg(&rows[0]).arg(&rows[1]).arg(&rows[2]).arg(&bs).arg(sx).arg(&kk).arg(&r);
                if m > 1 {
                    l.arg(&mm);
                }
                go_xy(l, (gx, gy), 128)
            })?;
            drop(xa);
            return Ok(true);
        }
        Ok(false)
    }

    /// A decode step's ternary projections of one token, one to three of them (`q`, `k`, `v`; gate
    /// and up), in one launch: each `y_g = r(r(scale_g) Σ trit · xq + s_g · B_g · xa_g)`, every row
    /// the bits of [`Self::try_gemv_t2`]'s; with adapters, every `xa_g = x · A_gᵀ` (the raw `x`) in
    /// one launch before (`gemv_bf16_x3`, the bits of [`Self::try_gemv`]'s). `Ok(false)`, having
    /// done nothing, unless CUDA with the entries, `bf16`, `k % 128 == 0`, and every projection
    /// without an adapter or every one with one of the same rank, at most 32.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if a launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_t2_group<T: Word + Element>(
        &self,
        k: usize,
        (x, xq): (&Buffer<T>, &Buffer<T>),
        groups: &mut [T2Gemv<'_, T>],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let (Some(ft), Some((fa, _))) = (dev.tc_gemv_t2_x3(), dev.tc_gemv_x3()) else { return Ok(false) };
            let rank = groups.first().and_then(|g| g.lora).map_or(0, |(a, _, _)| a.len() / k.max(1));
            if <T as Element>::NAME != "bf16"
                || !(1..=3).contains(&groups.len())
                || k == 0
                || !k.is_multiple_of(128)
                || rank > 32
                || groups.iter().any(|g| {
                    g.w.shape().1 != k
                        || g.lora.is_some() != (rank > 0)
                        || g.lora.is_some_and(|(a, _, _)| a.len() != rank * k)
                })
            {
                return Ok(false);
            }
            if x.len() < k
                || xq.len() < k
                || groups.iter().any(|g| {
                    g.y.len() < g.w.shape().0 || g.lora.is_some_and(|(_, b, _)| b.len() < g.w.shape().0 * rank)
                })
            {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            let last = groups.len() - 1;
            let (gy, kk, r) = (u(groups.len())?, u(k)?, u(rank)?);
            // Each adapter's `x · Aᵀ`, in one launch; a missing group repeats the last (grid `y`
            // never reaches it).
            let mut xa: [Option<Buffer<T>>; 3] = [None, None, None];
            let mut ya = [cuda_addr(dev, xq)?; 3];
            if rank > 0 {
                let mut wa = [0u64; 3];
                for (i, g) in groups.iter().enumerate() {
                    let Some((a, _, _)) = g.lora else { return Ok(false) };
                    wa[i] = cuda_addr(dev, a)?;
                    let Store::Cuda(c) = &mut xa[i].insert(self.scratch::<T>(rank)?).store else {
                        return Err(Error::LoweringUnavailable);
                    };
                    ya[i] = c.device_ptr_mut(stream).0;
                }
                let (wa, yb) = ([wa[0], wa[1.min(last)], wa[last]], [ya[0], ya[1.min(last)], ya[last]]);
                let Store::Cuda(sx) = &x.store else { return Err(Error::LoweringUnavailable) };
                timed(dev, crate::profile::GEMV_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, fa);
                    l.arg(&wa[0])
                        .arg(&wa[1])
                        .arg(&wa[2])
                        .arg(sx)
                        .arg(&yb[0])
                        .arg(&yb[1])
                        .arg(&yb[2])
                        .arg(&r)
                        .arg(&r)
                        .arg(&r)
                        .arg(&kk);
                    go_xy(l, (r.div_ceil(4), gy), 128)
                })?;
            }
            let mut rows = [crate::cuda::T2Rows::default(); 3];
            let mut most = 0usize;
            for (i, g) in groups.iter_mut().enumerate() {
                let n = g.w.shape().0;
                let (b, s) = match g.lora {
                    Some((_, b, s)) => (cuda_addr(dev, b)?, s),
                    None => (ya[i], 0.0),
                };
                let Store::Cuda(cy) = &mut g.y.store else { return Err(Error::LoweringUnavailable) };
                rows[i] = crate::cuda::T2Rows {
                    codes: cuda_addr(dev, g.w.codes())?,
                    scale: g.w.scale(),
                    xa: ya[i],
                    b,
                    s,
                    y: cy.device_ptr_mut(stream).0,
                    n: u(n)?,
                };
                most = most.max(n);
            }
            rows[1] = rows[1.min(last)];
            rows[2] = rows[last];
            let (Store::Cuda(sq), gx) = (&xq.store, u(most)?.div_ceil(Self::GEMV_T2_ROWS)) else {
                return Err(Error::LoweringUnavailable);
            };
            timed(dev, crate::profile::GEMV_T2, &mut || {
                let mut l = crate::cuda::Launch::new(stream, ft);
                l.arg(&rows[0]).arg(&rows[1]).arg(&rows[2]).arg(sq).arg(&kk).arg(&r);
                go_xy(l, (gx, gy), 128)
            })?;
            drop(xa);
            return Ok(true);
        }
        Ok(false)
    }

    /// A decode step's gate and up projections (one token `x`, `[k]`) and their `SwiGLU` into `h`
    /// (`[n]`): both adapters' `x · Aᵀ` in one launch (`gemv_bf16_x3`), then the two projections
    /// and the activation in one more (`gemv_q4_swiglu`), the bits of the projections then
    /// `swiglu_fwd_tc`. `Ok(false)`, having done nothing, unless CUDA with the entries and the
    /// conditions of [`Self::try_gemv_q4_group`].
    ///
    /// # Errors
    /// As [`Self::try_gemv_q4_group`].
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemv_q4_swiglu<T: Word + Element>(
        &self,
        k: usize,
        x: &Buffer<T>,
        (gate, up): (Q4Proj<'_, T>, Q4Proj<'_, T>),
        h: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtrMut as _;
            let (Some((fa, _)), Some(fs)) = (dev.tc_gemv_x3(), dev.tc_gemv_swiglu()) else { return Ok(false) };
            let n = gate.n;
            let (rank, blocksize) = (gate.a.len() / k.max(1), gate.q.parts().3);
            if <T as Element>::NAME != "bf16"
                || up.n != n
                || k == 0
                || !k.is_multiple_of(8)
                || rank == 0
                || rank > 32
                || blocksize == 0
                || !blocksize.is_multiple_of(8)
                || [&gate, &up].iter().any(|g| {
                    let (_, _, lut, bs, _) = g.q.parts();
                    bs != blocksize || lut.len() != 16 || g.a.len() != rank * k || g.q.numel() != n * k
                })
            {
                return Ok(false);
            }
            if x.len() < k || h.len() < n || gate.b.len() < n * rank || up.b.len() < n * rank {
                return Err(Error::ShapeMismatch);
            }
            let stream = dev.stream();
            // Both `B` zero: neither `x · Aᵀ` formed, each reads zeros (`zeros_kept`) and the
            // launch below is skipped.
            let zero = gate.zero && up.zero;
            let (mut xg, mut xu) = (self.scratch::<T>(rank)?, self.scratch::<T>(rank)?);
            let mut ya = [0u64; 3];
            for (i, b) in [&mut xg, &mut xu].into_iter().enumerate() {
                let Store::Cuda(c) = &mut b.store else { return Err(Error::LoweringUnavailable) };
                ya[i] = c.device_ptr_mut(stream).0;
            }
            if zero {
                let z = cuda_addr(dev, self.zeros_kept::<T>(rank)?)?;
                ya = [z, z, z];
            }
            ya[2] = ya[1];
            let w = [cuda_addr(dev, gate.a)?, cuda_addr(dev, up.a)?, cuda_addr(dev, up.a)?];
            let Store::Cuda(sx) = &x.store else { return Err(Error::LoweringUnavailable) };
            let (kk, r) = (u(k)?, u(rank)?);
            if !zero {
                timed(dev, crate::profile::GEMV_TC, &mut || {
                    let mut l = crate::cuda::Launch::new(stream, fa);
                    l.arg(&w[0])
                        .arg(&w[1])
                        .arg(&w[2])
                        .arg(sx)
                        .arg(&ya[0])
                        .arg(&ya[1])
                        .arg(&ya[2])
                        .arg(&r)
                        .arg(&r)
                        .arg(&r)
                        .arg(&kk);
                    go_xy(l, (r.div_ceil(4), 2), 128)
                })?;
            }
            let rows = |g: &Q4Proj<'_, T>, xa: u64| -> Result<crate::cuda::Q4Rows, Error> {
                let (packed, absmax, lut, _, _) = g.q.parts();
                Ok(crate::cuda::Q4Rows {
                    packed: cuda_addr(dev, packed)?,
                    absmax: cuda_addr(dev, absmax)?,
                    lut: cuda_addr(dev, lut)?,
                    xa,
                    b: cuda_addr(dev, g.b)?,
                    s: g.s,
                    y: 0,
                    n: u(g.n)?,
                })
            };
            let (rg, ru) = (rows(&gate, ya[0])?, rows(&up, ya[1])?);
            let Store::Cuda(sh) = &mut h.store else { return Err(Error::LoweringUnavailable) };
            let (bs, nn) = (u(blocksize)?, u(n)?);
            timed(dev, crate::profile::GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(stream, fs);
                l.arg(&rg).arg(&ru).arg(&bs).arg(sx).arg(&kk).arg(&r).arg(&mut *sh);
                go(l, nn.div_ceil(4), 128)
            })?;
            drop((xg, xu));
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether [`Self::try_nested_batch`] runs (CUDA with the entry).
    #[must_use]
    pub fn nested_batch_ready(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return dev.tc_nested_batch().is_some();
        }
        false
    }

    /// Several tensors' double-quant scales expanded in one launch: for each job, `out[i] =
    /// code2[codes[i]] · absmax2[at + i / blocksize] + offset` (the product rounded before the
    /// add), the codes read as bytes from word `codes_at` of `codes` and the scales from
    /// `absmax2_at` of `absmax2`. `Ok(false)`, having done nothing, unless CUDA with the entry.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a range falls outside its buffer, [`Error::Device`] if the
    /// launch is refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_nested_batch(
        &self,
        codes: &Buffer<i32>,
        absmax2: &Buffer<f32>,
        jobs: &[NestedJob<'_>],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_nested_batch() else { return Ok(false) };
            if jobs.is_empty() {
                return Ok(true);
            }
            let (c0, a0) = (cuda_addr(dev, codes)?, cuda_addr(dev, absmax2)?);
            let mut table: Vec<i32> = Vec::with_capacity(10 * jobs.len());
            let mut most = 0usize;
            for j in jobs {
                if j.blocksize == 0
                    || j.codes_at + j.n.div_ceil(4) > codes.len()
                    || j.absmax2_at + j.n.div_ceil(j.blocksize) > absmax2.len()
                    || j.code2.len() < 256
                    || j.out.len() < j.n
                {
                    return Err(Error::ShapeMismatch);
                }
                let addrs = [
                    cuda_addr(dev, j.out)?,
                    c0 + 4 * j.codes_at as u64,
                    a0 + 4 * j.absmax2_at as u64,
                    cuda_addr(dev, j.code2)?,
                ];
                for a in addrs {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "an address split into two words, bit for bit"
                    )]
                    table.extend([a as u32, (a >> 32) as u32].map(u32::cast_signed));
                }
                table.extend([u(j.n)?, u(j.blocksize)?, j.offset.to_bits(), 0].map(u32::cast_signed));
                most = most.max(j.n);
            }
            let tb = self.upload_scratch(&table)?;
            let Store::Cuda(st) = &tb.store else { return Err(Error::LoweringUnavailable) };
            let n = u(jobs.len())?;
            let mut l = crate::cuda::Launch::new(dev.stream(), func);
            l.arg(st).arg(&n);
            go_xy(l, (u(most.div_ceil(256))?, n), 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether [`Self::try_attn_decode`] runs for head size `d` (CUDA with the entry; Vulkan, on
    /// the row entry's `ATTN_FWD_AT`).
    #[must_use]
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn attn_decode_ready(&self, d: usize) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return dev.decode_entry(d).is_some();
        }
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(_) = self {
            return d > 0;
        }
        false
    }

    /// Whether a batched decode step runs for head size `d`: [`Self::try_attn_decode_multi`] and
    /// [`Self::try_rope_rows`] both do.
    #[must_use]
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn decode_multi_ready(&self, d: usize) -> bool {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            return d.is_multiple_of(16) && dev.decode_multi_entry(d).is_some();
        }
        false
    }

    /// One decode step's attention on the device: each of `heads` single queries in `q` against the
    /// first `keys` rows of the caches `k`, `v` (`[_, kv_heads, d]`), into `out` (`[heads, d]`).
    /// `Ok(false)`, having done nothing, unless CUDA with the entry, `bf16`, `d` a multiple of 8
    /// with `d / 8` dividing 32, and `kv_heads` dividing `heads`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_attn_decode<T: Word + Element>(
        &self,
        (heads, kv_heads, d, keys, queries): (usize, usize, usize, usize, usize),
        scale: f32,
        q: &Buffer<T>,
        k: &Buffer<T>,
        v: &Buffer<T>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.decode_entry(d) else { return Ok(false) };
            if <T as Element>::NAME != "bf16"
                || kv_heads == 0
                || !heads.is_multiple_of(kv_heads)
                || keys == 0
                || queries == 0
            {
                return Ok(false);
            }
            let kv = (keys + queries - 1) * kv_heads * d;
            if q.len() < queries * heads * d || out.len() < queries * heads * d || k.len() < kv || v.len() < kv {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sq), Store::Cuda(sk), Store::Cuda(sv), Store::Cuda(so)) =
                (&q.store, &k.store, &v.store, &mut out.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (n, h, hk, dd, qn) = (u(keys)?, u(heads)?, u(kv_heads)?, u(d)?, u(queries)?);
            // Warps a head: one under 128 keys (the one-warp kernel's bits), then one more each 64
            // keys, at most 8.
            let warps = u32::try_from(keys / 64).unwrap_or(8)
                .clamp(1, 8);
            timed(dev, mylodon_core::kernel::row::ATTN_FWD_AT, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sq).arg(sk).arg(sv).arg(&mut *so).arg(&n).arg(&h).arg(&hk).arg(&dd).arg(&scale);
                go_xy(l, (h, qn), 32 * warps)
            })?;
            return Ok(true);
        }
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(_) = self {
            return self.attn_decode_rows((heads, kv_heads, d, keys, queries), (scale, 0), q, k, v, out);
        }
        Ok(false)
    }

    /// [`Self::try_attn_decode`] with each query over its own last `window` keys, itself included
    /// (Gemma 3's local layers): one launch for all of them. `Ok(false)`, having done nothing, off
    /// Vulkan, where the caller gives each query a [`View`] of its window instead.
    ///
    /// # Errors
    /// As [`Self::try_attn_decode`].
    #[allow(unused_variables, reason = "only the Vulkan build has the windowed kernel")]
    pub fn try_attn_decode_window<T: Word + Element>(
        &self,
        shape: (usize, usize, usize, usize, usize),
        (scale, window): (f32, usize),
        q: &Buffer<T>,
        k: &Buffer<T>,
        v: &Buffer<T>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan(_) = self {
            return self.attn_decode_rows(shape, (scale, window), q, k, v, out);
        }
        Ok(false)
    }

    /// The device table [`Self::try_attn_decode_multi`] reads for `caches` (each session's `K` and
    /// `V` cache of one layer): their base addresses, `K`'s then `V`'s, two words each. Built once
    /// while a batch's sessions stay the same; `None` off CUDA.
    ///
    /// # Errors
    /// [`Error::Device`] if the upload fails.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn decode_table<T: Word>(&self, caches: &[(&Buffer<T>, &Buffer<T>)]) -> Result<Option<Buffer<i32>>, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtr as _;
            let mut words = Vec::with_capacity(4 * caches.len());
            for pick in [0, 1] {
                for (k, v) in caches {
                    let Store::Cuda(c) = &(if pick == 0 { k } else { v }).store else {
                        return Err(Error::LoweringUnavailable);
                    };
                    let (addr, _sync) = c.device_ptr(dev.stream());
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "an address split into two words, bit for bit"
                    )]
                    words.extend([addr as u32 as i32, (addr >> 32) as u32 as i32]);
                }
            }
            return self.upload(&words).map(Some);
        }
        Ok(None)
    }

    /// One decode step's attention for `b` sessions at once: session `i`'s query heads (`q`, `out`
    /// `[b, heads, d]`, row `i`) against the `keys[i]` keys and values of its own cache (`table`,
    /// [`Self::decode_table`]), each row the bits [`Self::try_attn_decode`] gives that session's
    /// step alone. `Ok(false)`, having done nothing, unless CUDA with the entry, `bf16`, and heads
    /// `d <= 128` a multiple of 8.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_attn_decode_multi<T: Word + Element>(
        &self,
        (heads, kv_heads, d, b): (usize, usize, usize, usize),
        scale: f32,
        q: &Buffer<T>,
        table: &Buffer<i32>,
        keys: &Buffer<i32>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtr as _;
            let Some(func) = dev.decode_multi_entry(d) else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || b == 0 {
                return Ok(false);
            }
            if q.len() < b * heads * d || out.len() < b * heads * d || table.len() < 4 * b || keys.len() < b {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sq), Store::Cuda(st), Store::Cuda(sk), Store::Cuda(so)) =
                (&q.store, &table.store, &keys.store, &mut out.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (base, _sync) = st.device_ptr(dev.stream());
            let (kp, _sync_k) = sk.device_ptr(dev.stream());
            // `Multi { k, v, keys }`: the table's two halves and the lengths, by address.
            let multi = crate::cuda::DecodeMulti { k: base, v: base + 8 * b as u64, keys: kp };
            let (h, hk, dd, bu) = (u(heads)?, u(kv_heads)?, u(d)?, u(b)?);
            timed(dev, mylodon_core::kernel::row::ATTN_FWD_AT, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sq).arg(&multi).arg(&mut *so).arg(&h).arg(&hk).arg(&dd).arg(&scale);
                go_xy(l, (h, bu), 256)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_rope_tc_at`] for one decode step of `b` sessions: row `r` of `q` (`[b, heads,
    /// d]`) and `k` (`[b, heads_k, d]`) rotated at position `keys[r] - 1` (its session's new token)
    /// into `out_q` / `out_k`, each element the bits of that row's own rope. `Ok(false)`, having
    /// done nothing, unless CUDA with the entry, `bf16`, `d % 16 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_rope_rows<T: Word + Element>(
        &self,
        (b, heads, heads_k, d): (usize, usize, usize, usize),
        q: &Buffer<T>,
        k: &Buffer<T>,
        (cos, sin): (&Buffer<f32>, &Buffer<f32>),
        keys: &Buffer<i32>,
        out_q: &mut Buffer<T>,
        out_k: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_rope_rows() else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || !d.is_multiple_of(16) || heads_k == 0 || b == 0 {
                return Ok(false);
            }
            if q.len() < b * heads * d
                || out_q.len() < b * heads * d
                || k.len() < b * heads_k * d
                || out_k.len() < b * heads_k * d
                || keys.len() < b
                || cos.len() < d
                || sin.len() < d
            {
                return Err(Error::ShapeMismatch);
            }
            let (
                Store::Cuda(sq),
                Store::Cuda(sk),
                Store::Cuda(sc),
                Store::Cuda(ss),
                Store::Cuda(sn),
                Store::Cuda(soq),
                Store::Cuda(sok),
            ) = (&q.store, &k.store, &cos.store, &sin.store, &keys.store, &mut out_q.store, &mut out_k.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (bu, hu, hku, du) = (u(b)?, u(heads)?, u(heads_k)?, u(d)?);
            let grid = u((b * (heads + heads_k) * d / 16).div_ceil(256))?;
            timed(dev, mylodon_core::kernel::row::ROPE, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sq)
                    .arg(sk)
                    .arg(sc)
                    .arg(ss)
                    .arg(&mut *soq)
                    .arg(&mut *sok)
                    .arg(&bu)
                    .arg(&hu)
                    .arg(&hku)
                    .arg(&du)
                    .arg(sn);
                go(l, grid, 256)
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// A prompt's keys and values (`[tokens, kv_heads, d]`) into the cache's buffers from element
    /// `dst_at` and, for the prompt attention that follows, as its `f16` operand, in one launch
    /// (Vulkan, `wgsl/kv_store_h.wgsl`; the copies and the attention's conversion it replaces, the
    /// same bytes). Call it just before that attention with the same `k` and `v`. `Ok(false)`,
    /// having done nothing, elsewhere or where that attention will not take it (then copy).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "only Vulkan has the launch")]
    pub fn try_kv_store_half<T: Word + Element>(
        &self,
        (tokens, heads, kv_heads, d): (usize, usize, usize, usize),
        (k, v): (&Buffer<T>, &Buffer<T>),
        (ck, cv): (&mut Buffer<T>, &mut Buffer<T>),
        dst_at: usize,
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16") = (self, <T as Element>::NAME) {
            let n = tokens * kv_heads * d;
            if k.len < n || v.len < n || dst_at.checked_add(n).is_none_or(|e| e > ck.len || e > cv.len) {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Vulkan(sk), Store::Vulkan(sv), Store::Vulkan(sck), Store::Vulkan(scv)) =
                (&k.store, &v.store, &ck.store, &cv.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            return dev.kv_store_half((tokens, heads, kv_heads, d), (sk, sv), (sck, scv), dst_at);
        }
        Ok(false)
    }

    /// One decode step's new keys and values into their `b` sessions' caches: row `i` of `k_rows` /
    /// `v_rows` (`[b, width]`) to row `keys[i] - 1` of session `i`'s caches (`table`,
    /// [`Self::decode_table`]). A copy. `Ok(false)`, having done nothing, unless CUDA with the
    /// entry, 2-byte elements and `width % 8 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    pub fn try_kv_store_rows<T: Word + Element>(
        &self,
        (b, width): (usize, usize),
        (k_rows, v_rows): (&Buffer<T>, &Buffer<T>),
        table: &Buffer<i32>,
        keys: &Buffer<i32>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            use cudarc::driver::DevicePtr as _;
            let Some(func) = dev.tc_kv_store_rows() else { return Ok(false) };
            if <T as Element>::BYTES != 2 || b == 0 || width == 0 || !width.is_multiple_of(8) {
                return Ok(false);
            }
            if k_rows.len() < b * width || v_rows.len() < b * width || table.len() < 4 * b || keys.len() < b {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sk), Store::Cuda(sv), Store::Cuda(st), Store::Cuda(sn)) =
                (&k_rows.store, &v_rows.store, &table.store, &keys.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (base, _sync) = st.device_ptr(dev.stream());
            let (kp, _sync_k) = sn.device_ptr(dev.stream());
            let multi = crate::cuda::DecodeMulti { k: base, v: base + 8 * b as u64, keys: kp };
            let wu = u(width)?;
            let mut l = crate::cuda::Launch::new(dev.stream(), func);
            l.arg(sk).arg(sv).arg(&multi).arg(&wu);
            go_xy(l, (u(width.div_ceil(8 * 256))?, u(b)?), 256)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `Ok(false)`, having done nothing, outside fast mode, `bf16` or the kernel's shapes. The
    /// caller checked the buffers' lengths.
    #[cfg(feature = "vulkan")]
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn attn_decode_wgsl<T: Word + Element>(
        &self,
        (heads, kv_heads, d, keys, queries): (usize, usize, usize, usize, usize),
        (scale, window): (f32, usize),
        q: &Buffer<T>,
        k: &Buffer<T>,
        v: &Buffer<T>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        if !crate::ops::tensor_cores() || <T as Element>::NAME != "bf16" {
            return Ok(false);
        }
        let (Backend::Vulkan(dev), Store::Vulkan(sq), Store::Vulkan(sk), Store::Vulkan(sv), Store::Vulkan(so)) =
            (self, &q.store, &k.store, &v.store, &out.store)
        else {
            return Ok(false);
        };
        let past = keys - 1;
        // (With a window, the most keys a query sees: the parts cut those.)
        let total = crate::vulkan::in_window(past + queries, window);
        let part_keys = 32usize.clamp(1, crate::vulkan::Device::ATTN_PART_KEYS);
        // (Past 8,192 keys the parts grow, not their number.)
        let parts = total
            .div_ceil(part_keys)
            .min(ATTN_WGSL_PARTS_MAX)
            .max(total.div_ceil(crate::vulkan::Device::ATTN_PART_KEYS))
            .max(1);
        let per = total.div_ceil(parts);
        if parts <= ATTN_WGSL_PARTS_MAX {
            let (shape, at) = ((heads, kv_heads, d), (scale, window));
            let done = if parts == 1 {
                let mut run = || dev.attn_dec(shape, (past, queries), (1, per), at, (sq, sk, sv), (so, 0), None);
                coop_timed(dev, mylodon_core::kernel::row::ATTN_DEC_PART, (total, heads, d), &mut run)?
            } else {
                let run_of = attn_run(dev, (heads, d), (queries, parts));
                if run_of < queries {
                    return self.attn_decode_runs((shape, (past, queries), (parts, per), at), run_of, q, k, v, out);
                }
                let rows = queries * heads;
                let (acc, ml) = (self.scratch::<f32>(rows * parts * d)?, self.scratch::<f32>(rows * parts * 2)?);
                let (Store::Vulkan(sa), Store::Vulkan(sm)) = (&acc.store, &ml.store) else {
                    return Err(Error::LoweringUnavailable);
                };
                let mut run =
                    || dev.attn_dec(shape, (past, queries), (parts, per), at, (sq, sk, sv), (so, 0), Some((sa, sm)));
                let done = coop_timed(dev, mylodon_core::kernel::row::ATTN_DEC_PART, (total, heads, d), &mut run)?;
                // The partials met by `wgsl/attn_combine.wgsl` where it runs, else the row entry.
                if done && !dev.attn_combine((rows, parts, d), sa, sm, (so, 0))? {
                    use mylodon_core::kernel::row::ATTN_DEC_COMBINE;
                    let combine = RowOp { p0: u(parts)?, ..RowOp::new(ATTN_DEC_COMBINE, rows, d) };
                    let args = RowArgs { fa: Some(&acc), fb: Some(&ml), d: Some(out), ..RowArgs::default() };
                    self.launch(rows, combine, args)?;
                }
                done
            };
            if done {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// [`Self::attn_decode_wgsl`]'s split attention `run_of` queries at a time, over the same parts and so to the same
    /// bits: a query's sums are its own. The partials are `queries · heads · parts` rows, 1.7 GB for a pass of 512
    /// tokens after 6,144 (Qwen3-4B; an 8 GB card had no room), and from 4,096 keys on too many workgroups for one
    /// launch. Every run uses the same two buffers, of one length whatever the pass, so the pool keeps one pair.
    #[cfg(feature = "vulkan")]
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    #[allow(clippy::type_complexity, reason = "the attention problem and its split")]
    fn attn_decode_runs<T: Word + Element>(
        &self,
        ((heads, kv_heads, d), (past, queries), (parts, per), at): (
            (usize, usize, usize),
            (usize, usize),
            (usize, usize),
            (f32, usize),
        ),
        run_of: usize,
        q: &Buffer<T>,
        k: &Buffer<T>,
        v: &Buffer<T>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        use mylodon_core::kernel::row::{ATTN_DEC_COMBINE, ATTN_DEC_PART};
        let Backend::Vulkan(dev) = self else { return Ok(false) };
        let floats = attn_partials_most().max(run_of * heads * parts * d);
        let (acc, ml) = (self.scratch::<f32>(floats)?, self.scratch::<f32>(floats.div_ceil(d) * 2)?);
        // Heads over 128 wide are met by the row entry, which writes from a buffer's start: a run's rows, then a copy.
        let mut own = None;
        let mut first = 0;
        while first < queries {
            let n = run_of.min(queries - first);
            let (rows, start) = (n * heads, first * heads * d);
            let from = (start * <T as Word>::BYTES) as u64;
            let (Store::Vulkan(sq), Store::Vulkan(sk), Store::Vulkan(sv), Store::Vulkan(so)) =
                (&q.store, &k.store, &v.store, &out.store)
            else {
                return Ok(false);
            };
            let (Store::Vulkan(sa), Store::Vulkan(sm)) = (&acc.store, &ml.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let shape = (heads, kv_heads, d);
            let mut run =
                || dev.attn_dec(shape, (past + first, n), (parts, per), at, (sq, sk, sv), (so, from), Some((sa, sm)));
            if !coop_timed(dev, ATTN_DEC_PART, (past + first + n, heads, d), &mut run)? {
                // The shape is the same for every run: refused at the first, nothing was written.
                return if first == 0 { Ok(false) } else { Err(Error::LoweringUnavailable) };
            }
            if !dev.attn_combine((rows, parts, d), sa, sm, (so, from))? {
                let piece = match &mut own {
                    Some(b) => b,
                    None => own.insert(self.scratch::<T>(run_of * heads * d)?),
                };
                let combine = RowOp { p0: u(parts)?, ..RowOp::new(ATTN_DEC_COMBINE, rows, d) };
                let args = RowArgs { fa: Some(&acc), fb: Some(&ml), d: Some(&mut *piece), ..RowArgs::default() };
                self.launch(rows, combine, args)?;
                self.copy(piece, 0, out, start, rows * d)?;
            }
            first += n;
        }
        Ok(true)
    }

    /// [`Self::try_attn_decode`] on the row entry: `ATTN_FWD_AT`, the shared attention body with
    /// the queries following `keys - 1` keys already in the cache (the CPU `Llama`'s cached
    /// decode, and what the uncached forward's last rows compute). Its `ia` is `[past, 0, past +
    /// queries]`: `past` for the body, then one sequence's offsets, which the body reads the same
    /// however long the bound buffer is (a pooled buffer may be longer than the three words).
    #[cfg(feature = "vulkan")]
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn attn_decode_rows<T: Word + Element>(
        &self,
        (heads, kv_heads, d, keys, queries): (usize, usize, usize, usize, usize),
        (scale, window): (f32, usize),
        q: &Buffer<T>,
        k: &Buffer<T>,
        v: &Buffer<T>,
        out: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        use mylodon_core::kernel::attention::Params;
        if d == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || heads > 0xFFFF
            || kv_heads > 0xFFFF
            || keys == 0
            || queries == 0
        {
            return Ok(false);
        }
        let kv = (keys + queries - 1) * kv_heads * d;
        if q.len() < queries * heads * d || out.len() < queries * heads * d || k.len() < kv || v.len() < kv {
            return Err(Error::ShapeMismatch);
        }
        let past = keys - 1;
        let word = |n: usize| i32::try_from(n).map_err(|_| Error::Geometry);
        if self.attn_decode_wgsl((heads, kv_heads, d, keys, queries), (scale, window), q, k, v, out)? {
            return Ok(true);
        }
        // Past `DECODE_SPLIT_MIN` keys, flash-decoding: each row's keys cut into parts of about
        // `DECODE_PART_KEYS`, a lane group each (`ATTN_DEC_PART`), then met (`ATTN_DEC_COMBINE`).
        // One lane group walked every key in turn (the 0.6B's decode 32 -> 22 tok/s from 16 to 64
        // keys).
        let parts = if keys >= DECODE_SPLIT_MIN { keys / DECODE_PART_KEYS } else { 1 }
            .clamp(1, DECODE_PARTS_MAX);
        // (The parts' entry has no window; the single pass below does.)
        if parts > 1 && window == 0 {
            use mylodon_core::kernel::row::{ATTN_DEC_COMBINE, ATTN_DEC_PART};
            let rows = queries * heads;
            let ia = self.upload_scratch(&[word(past)?, word(parts)?])?;
            let (mut acc, mut ml) = (self.scratch::<f32>(rows * parts * d)?, self.scratch::<f32>(rows * parts * 2)?);
            let op = RowOp {
                p0: Params::heads_word(u(heads)?, u(kv_heads)?),
                p1: Params::mask_word(0, true),
                p2: scale,
                p3: 0.0,
                ..RowOp::new(ATTN_DEC_PART, queries, d)
            };
            let part_args = RowArgs {
                a: Some(q),
                b: Some(k),
                c: Some(v),
                ia: Some(&ia),
                fc: Some(&mut acc),
                fd: Some(&mut ml),
                ..RowArgs::default()
            };
            self.launch(rows * parts, op, part_args)?;
            let combine = RowOp { p0: u(parts)?, ..RowOp::new(ATTN_DEC_COMBINE, rows, d) };
            let args = RowArgs { fa: Some(&acc), fb: Some(&ml), d: Some(out), ..RowArgs::default() };
            self.launch(rows, combine, args)?;
            return Ok(true);
        }
        let ia = self.upload_scratch(&[word(past)?, 0, word(past + queries)?])?;
        let mut lse = self.scratch::<f32>(queries * heads)?;
        let op = RowOp {
            p0: Params::heads_word(u(heads)?, u(kv_heads)?),
            p1: Params::mask_word(u(window)?, true),
            p2: scale,
            p3: 0.0,
            ..RowOp::new(mylodon_core::kernel::row::ATTN_FWD_AT, queries, d)
        };
        let args = RowArgs {
            a: Some(q),
            b: Some(k),
            c: Some(v),
            d: Some(out),
            fc: Some(&mut lse),
            ia: Some(&ia),
            e: None,
            f: None,
            fa: None,
            fb: None,
            fd: None,
        };
        self.launch(queries * heads, op, args)?;
        Ok(true)
    }

    /// [`Self::try_gemm_tc_q4`] for three products of the same `a` in one launch: each group `(W,
    /// ta, tb, scale, c)` with `W` `[n, k]` 4-bit, `ta` `[m, 16]`, `tb` `[n, 16]`, written `c = r(a
    /// W^T + scale ta tb^T)`. `Ok(false)`, having done nothing, unless CUDA with the entry and
    /// every group as [`Self::try_gemm_tc_q4`] would take it (bar its block count: the groups'
    /// together must fill the SMs).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is short, [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::needless_pass_by_value, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_q4_group<T: Word + Element>(
        &self,
        (m, k): (usize, usize),
        a: &Buffer<T>,
        groups: [Q4Group<'_, T>; 3],
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_q4_group() else { return Ok(false) };
            let mut blocks = 0;
            for g in &groups {
                let (packed, absmax, lut, blocksize, finite) = g.w.parts();
                let n = g.n;
                if <T as Element>::NAME != "bf16"
                    || m <= 16
                    || n <= 16
                    || !n.is_multiple_of(8)
                    || !k.is_multiple_of(64)
                    || blocksize != 64
                    || lut.len() != 16
                    || !finite
                    || g.w.numel() != n * k
                {
                    return Ok(false);
                }
                if packed.len() < n * k / 8
                    || absmax.len() < n * k / 64
                    || g.ta.len() < m * 16
                    || g.tb.len() < n * 16
                    || g.c.len() < m * n
                {
                    return Err(Error::ShapeMismatch);
                }
                blocks += m.div_ceil(256) * n.div_ceil(32);
            }
            if blocks < dev.sms() || a.len() < m * k {
                return Ok(false);
            }
            let (cu, ct) = (cuda_slice::<f32>, cuda_slice::<T>);
            let [g0, g1, g2] = groups;
            let (c0, c1, c2) = (g0.c, g1.c, g2.c);
            let (p0, s0, l0, _, _) = g0.w.parts();
            let (p1, s1, l1, _, _) = g1.w.parts();
            let (p2, s2, l2, _, _) = g2.w.parts();
            let (Store::Cuda(sp0), Store::Cuda(sp1), Store::Cuda(sp2)) = (&p0.store, &p1.store, &p2.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let (ss0, ss1, ss2, sl0, sl1, sl2) = (cu(s0)?, cu(s1)?, cu(s2)?, cu(l0)?, cu(l1)?, cu(l2)?);
            let (sa, ta0, ta1, ta2, tb0, tb1, tb2) =
                (ct(a)?, ct(g0.ta)?, ct(g1.ta)?, ct(g2.ta)?, ct(g0.tb)?, ct(g1.tb)?, ct(g2.tb)?);
            let (Store::Cuda(sc0), Store::Cuda(sc1), Store::Cuda(sc2)) = (&mut c0.store, &mut c1.store, &mut c2.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (mu, ku, nu0, nu1, nu2, grid) = (u(m)?, u(k)?, u(g0.n)?, u(g1.n)?, u(g2.n)?, u(blocks)?);
            let (alpha, acc, mode) = (1.0f32, 0u32, 1u32);
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa).arg(&mu).arg(&ku).arg(&alpha).arg(&acc).arg(&mode);
                l.arg(sp0).arg(ss0).arg(sl0).arg(&mut *sc0).arg(&nu0).arg(ta0).arg(tb0).arg(&g0.scale);
                l.arg(sp1).arg(ss1).arg(sl1).arg(&mut *sc1).arg(&nu1).arg(ta1).arg(tb1).arg(&g1.scale);
                l.arg(sp2).arg(ss2).arg(sl2).arg(&mut *sc2).arg(&nu2).arg(ta2).arg(tb2).arg(&g2.scale);
                go(l, grid, 128)
            };
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(&mut run)?;
                r?;
                crate::profile::record(crate::profile::GEMM_TC, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::try_gemm_tc`] with `LoRA`'s rank-16 term in the same product: `c = r(a · bᵀ + scale
    /// · ta · tbᵀ [+ c])`, `ta` `[m, 16]`, `tb` `[n, 16]`, or with `tb_kn` `[16, n]` (the adapter's
    /// `A`, for `dx`). The output is written once, where the separate rank-16 product read and
    /// rewrote it. `Ok(false)`, having done nothing, unless CUDA with the `sm_80` module, `bf16`,
    /// `m > 16`, `n > 16`, `n % 8 == 0`, `k % 16 == 0`.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_gemm_tc_tail<T: Word + Element>(
        &self,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
        a: &Buffer<T>,
        b: &Buffer<T>,
        ta: &Buffer<T>,
        tb: &Buffer<T>,
        tb_kn: bool,
        scale: f32,
        c: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16" || m <= 16 || n <= 16 || !n.is_multiple_of(8) || !k.is_multiple_of(16) {
                return Ok(false);
            }
            let Some((func, (bm, bn))) = dev.tc_tail() else { return Ok(false) };
            if a.len() < m * k || b.len() < n * k || c.len() < m * n || ta.len() < m * 16 || tb.len() < n * 16 {
                return Err(Error::ShapeMismatch);
            }
            let (Store::Cuda(sa), Store::Cuda(sb), Store::Cuda(sc), Store::Cuda(sta), Store::Cuda(stb)) =
                (&a.store, &b.store, &c.store, &ta.store, &tb.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let grid = u(m.div_ceil(bm) * n.div_ceil(bn))?;
            let (mu, nu, ku, acc, mode, alpha) =
                (u(m)?, u(n)?, u(k)?, u32::from(accumulate), if tb_kn { 2u32 } else { 1 }, 1.0f32);
            let run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa)
                    .arg(sb)
                    .arg(sc)
                    .arg(&mu)
                    .arg(&nu)
                    .arg(&ku)
                    .arg(&alpha)
                    .arg(&acc)
                    .arg(sta)
                    .arg(stb)
                    .arg(&mode)
                    .arg(&scale);
                go(l, grid, crate::cuda::LANES)
            };
            if crate::profile::enabled() {
                let (r, t) = dev.gpu_time(run)?;
                r?;
                crate::profile::record(crate::profile::GEMM_TC, t);
                crate::profile::record_shape(crate::profile::GEMM_TC, m, n, ku, t);
            } else {
                run()?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// The widest row fast mode's `RMSNorm` kernels take: wider rows (`BitNet`'s 6,912-wide MLP
    /// sub-norm) take the row kernels. The kernel itself cannot tell: it reads only the first 4,096
    /// and leaves the rest of `y` unwritten.
    #[cfg(feature = "cuda")]
    const RMS_TC_COLS: usize = 4096;

    /// `head_q8_screen`'s blocks (of eight warps) a streaming multiprocessor: its rows are strided
    /// over the grid's warps.
    #[cfg(feature = "cuda")]
    const HEAD_SCREEN_BLOCKS_PER_SM: usize = 4;
    /// `argmax_bf16_wide`'s blocks (of eight warps), and the fewest values it is taken for.
    #[cfg(feature = "cuda")]
    const ARGMAX_BLOCKS: u32 = 32;
    #[cfg(feature = "cuda")]
    const GEMV_T2_ROWS: u32 = 16;
    #[cfg(feature = "cuda")]
    const ARGMAX_WIDE_MIN: usize = 4096;

    /// Below this many rows `rms_fwd_tc` takes a row a block (`spread`): four rows a block left a
    /// decode step's one row to one warp, three idle beside it.
    #[cfg(feature = "cuda")]
    const RMS_SPREAD_ROWS: usize = 96;

    /// Fast mode's `RMSNorm` forward: `y`, `rstd` of `x = a`, or with `add = Some((res, x_out))` of
    /// `x = r(res + alpha · a)`, also written to `x_out`. With `q`, `BitNet`'s activation quantiser
    /// of `y` too (the `ACT_QUANT` row opcode's bits, in the same launch). `Ok(false)`, having done
    /// nothing, unless CUDA with the `sm_80` module, `bf16`, `cols % 256 == 0` and `cols <= 4096`.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(
        unused_variables,
        clippy::too_many_arguments,
        clippy::needless_pass_by_value,
        reason = "the CPU-only build has no tensor cores"
    )]
    pub fn try_rms_fwd_tc<T: Word + Element>(
        &self,
        rows: usize,
        cols: usize,
        eps: f32,
        alpha: f32,
        a: &Buffer<T>,
        add: Option<(&Buffer<T>, &mut Buffer<T>)>,
        w: &Buffer<T>,
        y: &mut Buffer<T>,
        rstd: &mut Buffer<f32>,
        q: Option<&mut Buffer<T>>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_elem(0) else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || rows == 0 || !cols.is_multiple_of(256) || cols > Self::RMS_TC_COLS {
                return Ok(false);
            }
            let (Store::Cuda(sa), Store::Cuda(sw), Store::Cuda(sy), Store::Cuda(sr)) =
                (&a.store, &w.store, &y.store, &rstd.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (sres, sx, flag) = match add {
                Some((res, x)) => {
                    let (Store::Cuda(r), Store::Cuda(x)) = (&res.store, &x.store) else {
                        return Err(Error::LoweringUnavailable);
                    };
                    (r, x, 1u32)
                }
                None => (sa, sy, 0),
            };
            let sq = match q {
                Some(q) => {
                    let Store::Cuda(q) = &q.store else { return Err(Error::LoweringUnavailable) };
                    Some(q)
                }
                None => None,
            };
            let (ru, cu, null) = (u(rows)?, u(cols)?, 0u64);
            // A few rows (a decode step's one): a row a block, its stores and quantiser four warps
            // wide (the same bits); else four rows a block, one a warp.
            let spread = u32::from(rows < Self::RMS_SPREAD_ROWS);
            let grid = if spread != 0 { u(rows)? } else { u(rows.div_ceil(4))? };
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sa).arg(sres).arg(sw).arg(sx).arg(sy).arg(sr).arg(&ru).arg(&cu).arg(&eps).arg(&alpha).arg(&flag);
                match sq {
                    Some(q) => l.arg(q),
                    None => l.arg(&null),
                };
                l.arg(&spread);
                go(l, grid, 128)
            };
            timed(dev, mylodon_core::kernel::row::RMS_FWD, &mut run)?;
            return Ok(true);
        }
        // Vulkan: `wgsl/rms.wgsl`, a row a 256-lane workgroup with the row opcode's bits (its sum
        // order and exact root), where the row body held a decode step's row in one 32-lane
        // workgroup. No quantiser: with `q` the row launches stay.
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", None) = (self, <T as Element>::NAME, &q) {
            let (Store::Vulkan(sa), Store::Vulkan(sw), Store::Vulkan(sy), Store::Vulkan(sr)) =
                (&a.store, &w.store, &y.store, &rstd.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let add = match &add {
                Some((res, x)) => {
                    let (Store::Vulkan(r), Store::Vulkan(x)) = (&res.store, &x.store) else {
                        return Err(Error::LoweringUnavailable);
                    };
                    Some((r, x))
                }
                None => None,
            };
            let mut run = || dev.rms_fwd((rows, cols), eps, alpha, sa, add, sw, sy, sr);
            return coop_timed(dev, mylodon_core::kernel::row::RMS_FWD, (rows, cols, 1), &mut run);
        }
        Ok(false)
    }

    /// The most columns `relu2_rms_quant_tc` holds (its shared row buffer, `bf16`).
    #[cfg(feature = "cuda")]
    const TAIL_COLS: usize = 16384;

    /// Fast mode's `BitNet` MLP tail in one launch: `h = r(r(relu(e)²) · g)`, `hn` and `rstd` its
    /// Llama `RMSNorm` (weight `w`), and with `q` its activation quantiser -- the bits of the
    /// `ACT_FWD`, `RMS_FWD` and `ACT_QUANT` row launches, the norm's sum in the row kernel's order.
    /// `Ok(false)`, having done nothing, unless CUDA with the `sm_80` module, `bf16`, `cols % 32 ==
    /// 0` and `cols <= 16384`, and the norm is one fast mode gives the row kernel (not `cols % 256
    /// == 0` and `cols <= 4096`).
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(
        unused_variables,
        clippy::too_many_arguments,
        clippy::needless_pass_by_value,
        reason = "the CPU-only build has no tensor cores"
    )]
    pub fn try_relu2_rms_quant_tc<T: Word + Element>(
        &self,
        (rows, cols, eps): (usize, usize, f32),
        e: &Buffer<T>,
        g: &Buffer<T>,
        w: &Buffer<T>,
        h: &mut Buffer<T>,
        hn: &mut Buffer<T>,
        rstd: &mut Buffer<f32>,
        q: Option<&mut Buffer<T>>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_elem(8) else { return Ok(false) };
            // Only where the norm it replaces is the row kernel's: a width fast mode's `rms_fwd_tc`
            // takes has that kernel's sum order, not this one's.
            let rms_tc_width = cols.is_multiple_of(256) && cols <= Self::RMS_TC_COLS;
            if <T as Element>::NAME != "bf16"
                || rows == 0
                || !cols.is_multiple_of(32)
                || cols > Self::TAIL_COLS
                || rms_tc_width
            {
                return Ok(false);
            }
            let (Store::Cuda(se), Store::Cuda(sg), Store::Cuda(sw), Store::Cuda(sh), Store::Cuda(shn), Store::Cuda(sr)) =
                (&e.store, &g.store, &w.store, &h.store, &hn.store, &rstd.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let sq = match q {
                Some(q) => {
                    let Store::Cuda(q) = &q.store else { return Err(Error::LoweringUnavailable) };
                    Some(q)
                }
                None => None,
            };
            let (cu, null) = (u(cols)?, 0u64);
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(se).arg(sg).arg(sw).arg(sh).arg(shn).arg(sr);
                match sq {
                    Some(q) => l.arg(q),
                    None => l.arg(&null),
                };
                l.arg(&cu).arg(&eps);
                go(l, u(rows)?, 256)
            };
            timed(dev, mylodon_core::kernel::row::ACT_FWD, &mut run)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `Ok(false)` unless CUDA with the `sm_80` module, `bf16` and `n % 8 == 0`, `n = rows · cols`
    /// (Vulkan reads the shape: the forward's output also as the `f16` rows of the product it
    /// feeds).
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(
        unused_variables,
        clippy::type_complexity,
        clippy::needless_pass_by_value,
        reason = "the CPU-only build has no tensor cores"
    )]
    pub fn try_swiglu_tc<T: Word + Element>(
        &self,
        (rows, cols): (usize, usize),
        e: &Buffer<T>,
        g: &Buffer<T>,
        h: &mut Buffer<T>,
        backward: Option<(&Buffer<T>, &mut Buffer<T>, &mut Buffer<T>)>,
    ) -> Result<bool, Error> {
        let n = rows * cols;
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            if <T as Element>::NAME != "bf16" || n == 0 || !n.is_multiple_of(8) {
                return Ok(false);
            }
            let Some(func) = dev.tc_elem(if backward.is_some() { 3 } else { 2 }) else { return Ok(false) };
            let (Store::Cuda(se), Store::Cuda(sg), Store::Cuda(sh)) = (&e.store, &g.store, &h.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let nu = u(n)?;
            let grid = u(n.div_ceil(8 * 256))?;
            match backward {
                None => {
                    let mut run = || {
                        let mut l = crate::cuda::Launch::new(dev.stream(), func);
                        l.arg(se).arg(sg).arg(sh).arg(&nu);
                        go(l, grid, 256)
                    };
                    timed(dev, mylodon_core::kernel::row::ACT_FWD, &mut run)?;
                }
                Some((dw, dup, dgate)) => {
                    let (Store::Cuda(sdw), Store::Cuda(sdu), Store::Cuda(sdg)) = (&dw.store, &dup.store, &dgate.store)
                    else {
                        return Err(Error::LoweringUnavailable);
                    };
                    let mut run = || {
                        let mut l = crate::cuda::Launch::new(dev.stream(), func);
                        l.arg(se).arg(sg).arg(sdw).arg(sh).arg(sdu).arg(sdg).arg(&nu);
                        go(l, grid, 256)
                    };
                    timed(dev, mylodon_core::kernel::row::ACT_BWD, &mut run)?;
                }
            }
            return Ok(true);
        }
        // Vulkan: the forward on `wgsl/swiglu.wgsl` (the same arithmetic); the backward stays on the
        // row entries.
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", None) = (self, <T as Element>::NAME, &backward) {
            let (Store::Vulkan(se), Store::Vulkan(sg), Store::Vulkan(sh)) = (&e.store, &g.store, &h.store) else {
                return Err(Error::LoweringUnavailable);
            };
            let mut run = || dev.swiglu((rows, cols), se, sg, sh);
            return coop_timed(dev, mylodon_core::kernel::row::ACT_FWD, (n, 1, 1), &mut run);
        }
        Ok(false)
    }

    /// Fast mode's rotary embedding of `q` `[seq, heads, d]` and `k` `[seq, heads_k, d]`.
    /// `Ok(false)` unless CUDA with the `sm_80` module, `bf16` and `d % 16 == 0`.
    ///
    /// # Errors
    /// [`Error::Device`] if the launch is refused.
    #[allow(unused_variables, clippy::too_many_arguments, reason = "the CPU-only build has no tensor cores")]
    pub fn try_rope_tc<T: Word + Element>(
        &self,
        seq: usize,
        period: usize,
        heads: usize,
        heads_k: usize,
        d: usize,
        backward: bool,
        q: &Buffer<T>,
        k: &Buffer<T>,
        cos: &Buffer<f32>,
        sin: &Buffer<f32>,
        out_q: &mut Buffer<T>,
        out_k: &mut Buffer<T>,
    ) -> Result<bool, Error> {
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_elem(4) else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || seq == 0 || period == 0 || !d.is_multiple_of(16) {
                return Ok(false);
            }
            let (
                Store::Cuda(sq),
                Store::Cuda(sk),
                Store::Cuda(sc),
                Store::Cuda(ss),
                Store::Cuda(soq),
                Store::Cuda(sok),
            ) = (&q.store, &k.store, &cos.store, &sin.store, &out_q.store, &out_k.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (su, hu, hku, du, bu, pu) = (u(seq)?, u(heads)?, u(heads_k)?, u(d)?, u32::from(backward), u(period)?);
            let grid = u((seq * (heads + heads_k) * d / 16).div_ceil(256))?;
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sq)
                    .arg(sk)
                    .arg(sc)
                    .arg(ss)
                    .arg(soq)
                    .arg(sok)
                    .arg(&su)
                    .arg(&hu)
                    .arg(&hku)
                    .arg(&du)
                    .arg(&bu)
                    .arg(&pu);
                go(l, grid, 256)
            };
            timed(dev, mylodon_core::kernel::row::ROPE, &mut run)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Vulkan, fast mode: a decode step's per-head `RMSNorm` (Llama variant: `qn`, `kn` the norms'
    /// weights, `eps`) then [`Self::try_rope_tc_at`]'s rope, in one launch: `q` normed and rotated
    /// into `out_q`, `k` into `out_k[at..]`, the norms the row opcode `RMS_FWD`'s bits. `Ok(false)`,
    /// having done nothing, elsewhere (the caller runs the two norms and the rope).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is
    /// refused.
    #[allow(unused_variables, reason = "builds without Vulkan have no such launch")]
    #[expect(clippy::too_many_arguments, reason = "the norm and rope problem and its outputs")]
    pub fn try_rope_norm_at<T: Word + Element>(
        &self,
        (pos, rows): (usize, usize),
        (heads, heads_k, d): (usize, usize, usize),
        (q, k): (&Buffer<T>, &Buffer<T>),
        (qn, kn, eps): (&Buffer<T>, &Buffer<T>, f32),
        (cos, sin): (&Buffer<f32>, &Buffer<f32>),
        out_q: &mut Buffer<T>,
        (out_k, at): (&mut Buffer<T>, usize),
    ) -> Result<bool, Error> {
        #[cfg(feature = "vulkan")]
        if let (Backend::Vulkan(dev), "bf16", true) = (self, <T as Element>::NAME, crate::ops::tensor_cores()) {
            if heads_k == 0 || heads_k > heads || rows == 0 {
                return Ok(false);
            }
            let (row, span) = (pos * d, rows * d);
            if cos.len() < row + span
                || sin.len() < row + span
                || out_k.len() < at + rows * heads_k * d
                || q.len() < rows * heads * d
                || k.len() < rows * heads_k * d
                || out_q.len() < rows * heads * d
                || qn.len() < d
                || kn.len() < d
            {
                return Err(Error::ShapeMismatch);
            }
            let (
                Store::Vulkan(sq),
                Store::Vulkan(sk),
                Store::Vulkan(sqn),
                Store::Vulkan(skn),
                Store::Vulkan(sc),
                Store::Vulkan(ss),
                Store::Vulkan(soq),
                Store::Vulkan(sok),
            ) = (&q.store, &k.store, &qn.store, &kn.store, &cos.store, &sin.store, &out_q.store, &out_k.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let mut run = || {
                dev.rope_norm_at((rows, heads, heads_k, d), (pos, at, eps), (sq, sk), (sqn, skn), (sc, ss), soq, sok)
            };
            return coop_timed(dev, mylodon_core::kernel::row::ROPE, (rows, heads, d), &mut run);
        }
        Ok(false)
    }

    /// [`Self::try_rope_tc`] for `rows` tokens at positions `pos..pos + rows`: the tables' rows
    /// read where they lie, and the rotated keys written at `out_k[at..]` (their cache rows), where
    /// the rows were copied out and the keys copied in. `Ok(false)`, having done nothing, as
    /// [`Self::try_rope_tc`].
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a table holds no row `pos` or `out_k` no room at `at`, as
    /// [`Self::try_rope_tc`] otherwise.
    #[allow(unused_variables, reason = "the CPU-only build has no tensor cores")]
    #[expect(clippy::too_many_arguments, reason = "the rope problem and its outputs")]
    pub fn try_rope_tc_at<T: Word + Element>(
        &self,
        (pos, rows): (usize, usize),
        (heads, heads_k, d): (usize, usize, usize),
        q: &Buffer<T>,
        k: &Buffer<T>,
        (cos, sin): (&Buffer<f32>, &Buffer<f32>),
        out_q: &mut Buffer<T>,
        (out_k, at): (&mut Buffer<T>, usize),
    ) -> Result<bool, Error> {
        // Vulkan: `wgsl/rope_at.wgsl`, the row opcode's arithmetic with the table row and the cache
        // offset as launch words (a launch binds whole buffers, so the row path copied both).
        #[cfg(feature = "vulkan")]
        if let (
            Backend::Vulkan(dev),
            "bf16",
            Store::Vulkan(sq),
            Store::Vulkan(sk),
            Store::Vulkan(sc),
            Store::Vulkan(ss),
            Store::Vulkan(soq),
            Store::Vulkan(sok),
        ) = (self, <T as Element>::NAME, &q.store, &k.store, &cos.store, &sin.store, &out_q.store, &out_k.store)
        {
            if heads_k == 0 || heads_k > heads || rows == 0 {
                return Ok(false);
            }
            let (row, span) = (pos * d, rows * d);
            if cos.len() < row + span
                || sin.len() < row + span
                || out_k.len() < at + rows * heads_k * d
                || q.len() < rows * heads * d
                || k.len() < rows * heads_k * d
                || out_q.len() < rows * heads * d
            {
                return Err(Error::ShapeMismatch);
            }
            let mut run = || dev.rope_at((rows, heads, heads_k, d), (pos, at), (sq, sk), (sc, ss), soq, sok);
            return coop_timed(dev, mylodon_core::kernel::row::ROPE, (rows, heads, d), &mut run);
        }
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(dev) = self {
            let Some(func) = dev.tc_elem(4) else { return Ok(false) };
            if <T as Element>::NAME != "bf16" || !d.is_multiple_of(16) || heads_k == 0 || rows == 0 {
                return Ok(false);
            }
            let (row, span) = (pos * d, rows * d);
            if cos.len() < row + span
                || sin.len() < row + span
                || out_k.len() < at + rows * heads_k * d
                || q.len() < rows * heads * d
                || k.len() < rows * heads_k * d
                || out_q.len() < rows * heads * d
            {
                return Err(Error::ShapeMismatch);
            }
            let (
                Store::Cuda(sq),
                Store::Cuda(sk),
                Store::Cuda(sc),
                Store::Cuda(ss),
                Store::Cuda(soq),
                Store::Cuda(sok),
            ) = (&q.store, &k.store, &cos.store, &sin.store, &mut out_q.store, &mut out_k.store)
            else {
                return Err(Error::LoweringUnavailable);
            };
            let (vc, vs) = (sc.slice(row..row + span), ss.slice(row..row + span));
            let mut vk = sok.slice_mut(at..at + rows * heads_k * d);
            // `rows` rows, period `rows`: the kernel reads row `r` of the views, position `pos + r`.
            let (one, hu, hku, du, bu) = (u(rows)?, u(heads)?, u(heads_k)?, u(d)?, 0u32);
            let grid = u((rows * (heads + heads_k) * d / 16).div_ceil(256))?;
            let mut run = || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(sq)
                    .arg(sk)
                    .arg(&vc)
                    .arg(&vs)
                    .arg(&mut *soq)
                    .arg(&mut vk)
                    .arg(&one)
                    .arg(&hu)
                    .arg(&hku)
                    .arg(&du)
                    .arg(&bu)
                    .arg(&one);
                go(l, grid, 256)
            };
            timed(dev, mylodon_core::kernel::row::ROPE, &mut run)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Launch the row entry for `grid` blocks.
    ///
    /// # Errors
    /// [`Error::Geometry`] if a word does not fit the ABI, [`Error::LoweringUnavailable`] if
    /// this backend does not store `T`, [`Error::Device`] if the launch is refused.
    pub fn launch<T: Word + Element>(&self, grid: usize, op: RowOp, args: RowArgs<'_, T>) -> Result<(), Error> {
        if grid == 0 {
            return Ok(());
        }
        if !self.stores::<T>() {
            return Err(Error::LoweringUnavailable);
        }
        if crate::profile::enabled() {
            // CUDA: GPU time between timing events (the kernel alone, comparable with a GPU
            // profiler's); elsewhere wall time around a synchronised launch.
            #[cfg(feature = "cuda")]
            if let Backend::Cuda(d) = self {
                let (r, t) = d.gpu_time(|| self.dispatch(grid, op, args))?;
                crate::profile::record(op.op, t);
                crate::profile::record_shape(op.op, op.rows, op.cols, op.p0, t);
                return r;
            }
            self.sync()?;
            let t0 = std::time::Instant::now();
            let r = self.dispatch(grid, op, args);
            self.sync()?;
            crate::profile::record(op.op, t0.elapsed());
            return r;
        }
        self.dispatch(grid, op, args)
    }

    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn dispatch<T: Word + Element>(&self, grid: usize, op: RowOp, args: RowArgs<'_, T>) -> Result<(), Error> {
        match self {
            Backend::Cpu => Err(Error::LoweringUnavailable),
            #[cfg(feature = "cuda")]
            Backend::Cuda(dev) => launch_cuda(dev, grid, op, args),
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(dev) => launch_vulkan(dev, grid, op, &args),
        }
    }
}

/// The fewest keys a Vulkan decode step's attention splits ([`Backend::try_attn_decode`]):
/// below, the single pass and its bits.
#[cfg(feature = "vulkan")]
const DECODE_SPLIT_MIN: usize = 64;
/// Keys a part of a split decode attention walks, about.
#[cfg(feature = "vulkan")]
const DECODE_PART_KEYS: usize = 32;
/// The most parts a split decode attention takes.
#[cfg(feature = "vulkan")]
const DECODE_PARTS_MAX: usize = 32;
/// The most parts the WGSL decode attention takes (past them, at 512 keys a part, the row entry).
#[cfg(feature = "vulkan")]
const ATTN_WGSL_PARTS_MAX: usize = 256;

/// The `f32`s of partial sums a Vulkan attention over many queries holds at once ([`Backend::try_attn_decode`]): 64 MiB.
/// No pass's bits depend on it.
#[cfg(feature = "vulkan")]
const ATTN_PARTIALS: usize = 16 << 20;

#[cfg(feature = "vulkan")]
fn attn_partials_most() -> usize {
    ATTN_PARTIALS
}

/// How many of `queries` one launch of the split attention takes: all of them where their partials are within
/// [`ATTN_PARTIALS`] and their workgroups within the device's grid, else as many as are, in runs whose rows start where
/// a buffer may be bound.
#[cfg(feature = "vulkan")]
fn attn_run(dev: &crate::vulkan::Device, (heads, d): (usize, usize), (queries, parts): (usize, usize)) -> usize {
    let most = attn_partials_most();
    let (grid, align) = dev.grid_and_alignment();
    let room = if most == 0 { usize::MAX } else { most / (heads * parts * d).max(1) };
    let fits = room.min(grid / parts.max(1)).max(1);
    if fits >= queries {
        return queries;
    }
    // Rows of `bf16`: the fewest queries whose bytes are a whole number of alignments.
    let row = heads * d * 2;
    let step = (1..=align).find(|s| (s * row).is_multiple_of(align)).unwrap_or(1);
    (fits / step * step).max(step)
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
fn u(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::Geometry)
}

/// A Vulkan tensor-core GEMM launch, timed under opcode `op` while profiling (wall time around a
/// synchronised launch, as `launch` times the rows).
#[cfg(feature = "vulkan")]
fn coop_timed(
    dev: &crate::vulkan::Device,
    op: u32,
    (m, n, k): (usize, usize, usize),
    run: &mut dyn FnMut() -> Result<bool, Error>,
) -> Result<bool, Error> {
    if !crate::profile::enabled() {
        return run();
    }
    dev.wait()?;
    let t0 = std::time::Instant::now();
    let r = run();
    dev.wait()?;
    let t = t0.elapsed();
    crate::profile::record(op, t);
    crate::profile::record_shape(op, m, n, u(k)?, t);
    r
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
fn launch_cuda<T: Word + Element>(
    dev: &crate::cuda::Device,
    grid: usize,
    op: RowOp,
    mut args: RowArgs<'_, T>,
) -> Result<(), Error> {
    use cudarc::driver::LaunchConfig;

    let lens = [
        u(len(args.a))?,
        u(len(args.b))?,
        u(len(args.c))?,
        u(args.d.as_deref().map_or(0, Buffer::len))?,
        u(args.e.as_deref().map_or(0, Buffer::len))?,
        u(args.f.as_deref().map_or(0, Buffer::len))?,
        u(len(args.fa))?,
        u(len(args.fb))?,
        u(args.fc.as_deref().map_or(0, Buffer::len))?,
        u(args.fd.as_deref().map_or(0, Buffer::len))?,
        u(len(args.ia))?,
    ];
    let words = [u(op.rows)?, u(op.cols)?];
    let grid = u(grid)?;
    if grid > 0x7FFF_FFFF {
        return Err(Error::Geometry);
    }
    let dummies = dev.dummies();
    let func = dev.row_function(<T as Element>::NAME, op.op, op.cols);
    let mut launch = crate::cuda::Launch::new(dev.stream(), func);
    macro_rules! input {
        ($slot:expr, $w:ty) => {
            match $slot {
                Some(Buffer { store: Store::Cuda(s), .. }) => launch.arg(s),
                None => launch.arg(<$w as Word>::dummy(dummies)),
                #[allow(unreachable_patterns)]
                Some(_) => return Err(Error::LoweringUnavailable),
            }
        };
    }
    macro_rules! output {
        ($slot:expr, $w:ty) => {
            match $slot {
                Some(Buffer { store: Store::Cuda(s), .. }) => launch.arg(s),
                None => launch.arg(<$w as Word>::dummy(dummies)),
                #[allow(unreachable_patterns)]
                Some(_) => return Err(Error::LoweringUnavailable),
            }
        };
    }
    input!(args.a, T);
    input!(args.b, T);
    input!(args.c, T);
    output!(args.d.as_deref_mut(), T);
    output!(args.e.as_deref_mut(), T);
    output!(args.f.as_deref_mut(), T);
    input!(args.fa, f32);
    input!(args.fb, f32);
    output!(args.fc.as_deref_mut(), f32);
    output!(args.fd.as_deref_mut(), f32);
    input!(args.ia, i32);
    for n in &lens {
        launch.arg(n);
    }
    launch.arg(&op.op).arg(&words[0]).arg(&words[1]).arg(&op.p0).arg(&op.p1).arg(&op.p2).arg(&op.p3);
    let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (crate::cuda::LANES, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: `row_*`, `gemm_*` and `attn_*` (per storage type) take exactly these 29 arguments in
    // this order and these types (ptx/src/lib.rs and nvvm/kernel/src/lib.rs declare the same list):
    // eleven device pointers, their eleven lengths, then `op rows cols p0 p1` as u32 and `p2 p3` as
    // f32. Each length is the element count of the buffer bound in its slot (0 for an unused slot,
    // which the body does not index). Every op documents which slots it writes, and the ops in
    // `wave1` validate their shapes before launching. Under an instrument run the entry is the
    // `instrument_ptx` build of the same one, with the same arguments (its counter is a module
    // global).
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
#[expect(clippy::too_many_arguments, reason = "the kernel's argument list")]
fn launch_tc<S: cudarc::driver::DeviceRepr, D: cudarc::driver::DeviceRepr>(
    dev: &crate::cuda::Device,
    func: &crate::cuda::Kernel,
    grid: u32,
    a: &cudarc::driver::CudaSlice<S>,
    b: &cudarc::driver::CudaSlice<S>,
    c: &mut cudarc::driver::CudaSlice<D>,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    accumulate: u32,
) -> Result<(), Error> {
    use cudarc::driver::LaunchConfig;
    let mut launch = crate::cuda::Launch::new(dev.stream(), func);
    launch.arg(a).arg(b).arg(c).arg(&m).arg(&n).arg(&k).arg(&alpha).arg(&accumulate);
    let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (crate::cuda::LANES, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: `gemm_tc_bf16` takes (a, b, c: device pointers; m, n, k: u32; alpha: f32; accumulate:
    // u32), exactly as pushed. The caller checked `a` = m·k, `b` = n·k and `c` = m·n `bf16`
    // elements, `n % 8 == 0` and `k % 16 == 0`, and the grid covers ceil(m/16)·n/8 tiles of 32
    // lanes. Buffers are whole allocations, so the 32-bit fragment loads are aligned.
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

/// The loss head's `dX` (32 tiles) on the three-stage kernel: 6.78 / 5.74 / 4.96 / 4.96 / 5.16 /
/// 5.05 / 5.20 / 5.25 ms at 1 / 2 / 3 / 4 / 6 / 8 / 12 / 16 (3 splits: two full waves of two blocks
/// an SM).
#[cfg(feature = "cuda")]
fn blk_target() -> usize {
    4
}

#[doc(hidden)]
pub static BLK_INNER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// A block product's `(blocks a tile, the entry's `splits` argument)` for `splits` slices of `K`:
/// one block summing the slices in turn (the argument's high half), the same bits as a block a
/// slice without writing and gathering each one's sums.
#[cfg(feature = "cuda")]
fn blk_slices((m, k): (usize, usize), splits: usize) -> (usize, usize) {
    // A long `K` with a partial last row block stays split (`down` at 464 tokens: 1.12 in one).
    let split = k >= 8192 && !m.is_multiple_of(128);
    if splits > 1 && !split && BLK_INNER.load(std::sync::atomic::Ordering::Relaxed) {
        (1, (splits << 16) | 1)
    } else {
        (splits, splits)
    }
}

#[doc(hidden)]
pub static BLK_CUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Launches with cut tiles, for the tests to see that they ran.
#[doc(hidden)]
pub static BLK_CUT_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many of a block product's `tiles` to cut into quarters: those left over from whole rounds of
/// the `sms`, when that takes work off the busiest SM (80 tiles on 24: 4 tiles -> 3.5; `o` 0.94,
/// `down` 0.95 at 512 tokens) and the tiles do not all run at once, two an SM (40 tiles: 1.09).
/// The same bits; 0: none.
#[cfg(feature = "cuda")]
fn blk_cut(tiles: usize, sms: usize) -> usize {
    let left = tiles % sms.max(1);
    let gains = left > 0 && tiles > 2 * sms && (4 * left).div_ceil(sms) < 4;
    if gains && BLK_CUT.load(std::sync::atomic::Ordering::Relaxed) { left } else { 0 }
}

/// Whether `threads` fit one block of `f` (its register-limited maximum).
#[cfg(feature = "cuda")]
fn fits(f: &crate::cuda::Kernel, threads: usize) -> bool {
    f.max_threads_per_block().is_ok_and(|m| usize::try_from(m).is_ok_and(|m| threads <= m))
}

/// A CUDA buffer's slice, else [`Error::LoweringUnavailable`].
#[cfg(feature = "cuda")]
fn cuda_slice<W: Word>(b: &Buffer<W>) -> Result<&cudarc::driver::CudaSlice<W::Dev>, Error> {
    match &b.store {
        Store::Cuda(s) => Ok(s),
        _ => Err(Error::LoweringUnavailable),
    }
}

/// One product of [`Backend::try_gemm_tc_q4_group`]: the 4-bit weight `[n, k]`, `LoRA`'s
/// `x · Aᵀ` (`ta`, `[m, 16]`) and `B` (`tb`, `[n, 16]`) with its scale, and the output.
pub struct Q4Group<'a, T: Word> {
    /// The 4-bit weight.
    pub w: &'a crate::quant4::Quant4Buffers,
    /// Its output features.
    pub n: usize,
    /// `x · Aᵀ`.
    pub ta: &'a Buffer<T>,
    /// `B`.
    pub tb: &'a Buffer<T>,
    /// `LoRA`'s scale.
    pub scale: f32,
    /// The output, `[m, n]`.
    pub c: &'a mut Buffer<T>,
}

/// Which block-tiled entries [`Backend::try_gemm_tc_blk`] runs: the `bf16` ones, or the `f16` loss
/// head's (with the `dX`'s per-row scale, else the logits).
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
enum Blk<'a> {
    Bf16,
    #[allow(dead_code, reason = "the loss head's (the `train` feature)")]
    H16(Option<&'a Buffer<f32>>),
}

/// The loss head's `dX` measured 7.36 ms whole, 6.55 / 6.61 / 6.67 / 6.82 / 7.53 ms at 2 / 4 / 8 /
/// 16 / 32 slices.
#[cfg(feature = "cuda")]
fn tc_splitk(k: usize) -> usize {
    let s = 4;
    if k >= 16384 { s.min(k / 64).max(1) } else { 1 }
}

#[cfg(feature = "cuda")]
fn tc_splits(tiles: usize, k: usize) -> usize {
    let (target, steps) = (192usize, 16);
    target.div_ceil(tiles.max(1)).clamp(1, (k / (16 * steps)).max(1))
}

/// An attention launch's sequences: `(count, longest, offsets' address)`. Varlen
/// (`(cu_seqlens, longest)`): `cu`'s `n + 1` offsets; else `seqs` equal ones of `tokens / seqs`,
/// address 0. `None` where neither is a launchable shape.
#[cfg(feature = "cuda")]
fn attn_spans(
    dev: &crate::cuda::Device,
    tokens: usize,
    seqs: usize,
    varlen: Option<(&Buffer<i32>, usize)>,
) -> Result<Option<(usize, usize, u64)>, Error> {
    Ok(match varlen {
        Some((cu, longest)) if cu.len() >= 2 && longest > 0 && longest <= tokens => {
            Some((cu.len() - 1, longest, cuda_addr(dev, cu)?))
        }
        Some(_) => None,
        None if tokens == 0 || seqs == 0 || !tokens.is_multiple_of(seqs) => None,
        None => Some((seqs, tokens / seqs, 0)),
    })
}

/// The greedy screen's second pass for `w`: `dense`, or the entry reading `Q6_K` blocks (which takes
/// one token or many).
#[cfg(feature = "cuda")]
fn verify_entry<'d, T: Word>(
    dev: &'d crate::cuda::Device,
    w: &HeadWeight<'_, T>,
    dense: &'d crate::cuda::Kernel,
) -> Option<&'d crate::cuda::Kernel> {
    match w {
        HeadWeight::Dense(_) => Some(dense),
        HeadWeight::Kq6(_) => dev.tc_table_kq6().map(|[_, f, ..]| f),
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code, reason = "the kernel's argument list")]
fn launch_attn_tc_ext<S: cudarc::driver::DeviceRepr>(
    dev: &crate::cuda::Device,
    func: &crate::cuda::Kernel,
    (grid, block): ((u32, u32, u32), u32),
    [q, k, v]: [&cudarc::driver::CudaSlice<S>; 3],
    out: &mut cudarc::driver::CudaSlice<S>,
    lse: &mut cudarc::driver::CudaSlice<f32>,
    (tokens, heads, kv_heads, scale, past): (u32, u32, u32, f32, u32),
) -> Result<(), Error> {
    use cudarc::driver::LaunchConfig;
    let mut launch = crate::cuda::Launch::new(dev.stream(), func);
    launch.arg(q).arg(k).arg(v).arg(out).arg(lse);
    launch.arg(&tokens).arg(&heads).arg(&kv_heads).arg(&scale).arg(&past);
    let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: the `attn_tc_fwdx_*` entries take (q, k, v, o, lse: device pointers; tokens, heads,
    // kv_heads: u32; scale: f32; past: u32), exactly as pushed. The caller checked `q`, `out`
    // against tokens * heads * d, `k`, `v` against (past + tokens) * kv_heads * d and `lse` against
    // tokens * heads; the grid is (ceil(tokens / (16 qt)), kv_heads), the block 32 * qt * heads /
    // kv_heads threads, which the function fits.
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

/// One tensor of [`Backend::try_nested_batch`]: its output, element count, nested blocksize and
/// offset, its code map, and where its codes (words) and scales start in the batch's buffers.
pub struct NestedJob<'a> {
    /// The expanded scales (written through its device address: the batch holds it alive).
    pub out: &'a Buffer<f32>,
    /// Elements (first-level blocks).
    pub n: usize,
    /// The nested blocksize.
    pub blocksize: usize,
    /// The offset added.
    pub offset: f32,
    /// The 256-entry code map.
    pub code2: &'a Buffer<f32>,
    /// Its codes' first word in the batch's codes.
    pub codes_at: usize,
    /// Its scales' first element in the batch's scales.
    pub absmax2_at: usize,
}

/// A `scatter_u16` table kept between [`Backend::try_scatter_kept`] calls: its words on the host
/// (compared each call) and on the device.
#[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "read by the CUDA backend only"))]
pub struct ScatterTable {
    words: Vec<i32>,
    buffer: Buffer<i32>,
}

/// One projection of [`Backend::try_gemv_q4_swiglu`]: the 4-bit weight `q` (`[n, k]`), its
/// adapter's `A`, `B` and scale; its output never stored.
#[derive(Clone, Copy)]
pub struct Q4Proj<'a, T: Word> {
    /// The weight.
    pub q: &'a crate::quant4::Quant4Buffers,
    /// The adapter's `A`.
    pub a: &'a Buffer<T>,
    /// The adapter's `B`.
    pub b: &'a Buffer<T>,
    /// `B` is zero: `x · Aᵀ` is not formed, a zero one read in its place (the same sums).
    pub zero: bool,
    /// The adapter's scale.
    pub s: f32,
    /// Output rows.
    pub n: usize,
}

/// Greedy decoding's head screen ([`Backend::try_head_screen`]): the head's `int8` codes (four a
/// word), each row's scale and bound coefficient.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "made and read by the CUDA lowering alone"))]
pub struct HeadScreen {
    q: Buffer<i32>,
    sc: Buffer<f32>,
    bc: Buffer<f32>,
    rows: usize,
    cols: usize,
}

/// One (token, routed expert) pair of [`Backend::try_moe_q4`]: the expert's 4-bit gate, up and
/// down weights, and the token (a row of the input).
pub struct MoePair<'a> {
    /// The gate projection (`[inter, k]`).
    pub gate: &'a crate::quant4::Quant4Buffers,
    /// The up projection (`[inter, k]`).
    pub up: &'a crate::quant4::Quant4Buffers,
    /// The down projection (`[hidden, inter]`).
    pub down: &'a crate::quant4::Quant4Buffers,
    /// The token.
    pub token: usize,
}

/// One projection of [`Backend::try_gemv_q4_group`]: the 4-bit weight `q` (`[n, k]`), its
/// adapter's `A` (`[rank, k]`), `B` (`[n, rank]`) and scale, and the output `y` (`[n]`).
pub struct Q4Gemv<'a, T: Word> {
    /// The weight.
    pub q: &'a crate::quant4::Quant4Buffers,
    /// The adapter's `A`.
    pub a: &'a Buffer<T>,
    /// The adapter's `B`.
    pub b: &'a Buffer<T>,
    /// `B` is zero: `x · Aᵀ` is not formed, a zero one read in its place (the same sums).
    pub zero: bool,
    /// The adapter's scale.
    pub s: f32,
    /// The output.
    pub y: &'a mut Buffer<T>,
    /// Where in `y` the `n` outputs go (a decode step's value written into its cache row).
    pub at: usize,
    /// Output rows.
    pub n: usize,
}

/// One ternary projection of [`Backend::try_gemv_t2_group`].
pub struct T2Gemv<'a, T: Word> {
    /// The weight.
    pub w: &'a crate::ternary::TernaryBuffers,
    /// The adapter's `A`, `B` and scale, where it has one whose `B` is not zero.
    pub lora: Option<(&'a Buffer<T>, &'a Buffer<T>, f32)>,
    /// The output.
    pub y: &'a mut Buffer<T>,
}

/// How a served weight's prompt product covers its tokens with blocks of rows: the routes of
/// [`kq_prompt_plan`]. Every one gives the same bits (a token's row depends on that token alone).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KqRoute {
    /// 64-row blocks throughout.
    Narrow,
    /// 128-row blocks where they pad no more than 64-row ones would, else 64-row throughout.
    Wide,
    /// 128-row blocks, and a last one of 64 rows where that holds the rest.
    Mixed,
}

/// The launches of a prompt product of `m` tokens, in token order: `(rows a block, tokens)`.
pub fn kq_prompt_plan(route: KqRoute, m: usize) -> impl Iterator<Item = (usize, usize)> {
    let (whole, rest) = (m / 128 * 128, m % 128);
    let parts = match route {
        KqRoute::Wide | KqRoute::Mixed if rest == 0 || rest > 64 => [(128, m), (64, 0)],
        KqRoute::Mixed => [(128, whole), (64, rest)],
        KqRoute::Narrow | KqRoute::Wide => [(64, m), (64, 0)],
    };
    parts.into_iter().filter(|(_, tokens)| *tokens != 0)
}

/// How many prompt products' launches ran on 64-row and on 128-row blocks: the tests' witness.
#[doc(hidden)]
pub static KQ_PROMPT_LAUNCHES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The route a weight type's prompt products take. `Q8_0` 0.91-1.11, no clear side, so left.
#[cfg(feature = "cuda")]
fn kq_route(kind: TcKind) -> KqRoute {
    static FIXED: std::sync::OnceLock<Option<KqRoute>> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| None);
    fixed.unwrap_or(match kind {
        TcKind::Q5 | TcKind::Q6 => KqRoute::Mixed,
        TcKind::Q4 | TcKind::Q8 => KqRoute::Narrow,
    })
}

/// A CUDA buffer's device address (for a launch table or a by-value argument).
#[cfg(feature = "cuda")]
fn cuda_addr<E: Word>(dev: &crate::cuda::Device, b: &Buffer<E>) -> Result<u64, Error> {
    use cudarc::driver::DevicePtr as _;
    match &b.store {
        Store::Cuda(c) => Ok(c.device_ptr(dev.stream()).0),
        _ => Err(Error::LoweringUnavailable),
    }
}

/// [`go`] on a two-dimensional grid.
#[cfg(feature = "cuda")]
#[allow(unsafe_code, reason = "a kernel launch")]
fn go_xy(mut launch: crate::cuda::Launch<'_>, grid: (u32, u32), block: u32) -> Result<(), Error> {
    let cfg =
        cudarc::driver::LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: the callers (`try_gemv_q4_group`) push exactly their entry's argument list: device
    // addresses of buffers they checked against each group's `n`, `k` and rank, with the grid those
    // entries document.
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

/// Run `run` (a launch), timed into profile slot `op` when the profiler is on.
#[cfg(feature = "cuda")]
fn timed(dev: &crate::cuda::Device, op: u32, run: &mut dyn FnMut() -> Result<(), Error>) -> Result<(), Error> {
    if crate::profile::enabled() {
        let (r, t) = dev.gpu_time(run)?;
        r?;
        crate::profile::record(op, t);
        Ok(())
    } else {
        run()
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
fn go(mut launch: crate::cuda::Launch<'_>, grid: u32, block: u32) -> Result<(), Error> {
    let cfg = cudarc::driver::LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: each caller (`try_rms_fwd_tc`, `try_rms_bwd_tc`, `try_swiglu_tc`, `try_rope_tc`,
    // `try_ce_fwd_tc`, `try_ce_bwd_tc`, `try_ce_fused_tc`, `try_gemm_tc_tail`, `try_gemm_tc_q4`,
    // `try_gemm_tc_q4t`, `try_gemm_tc`'s `gemm_tc_bf16_blk`, `try_gemm_tc_blk3`) pushes exactly its
    // entry's argument list, device pointers to buffers the `wave1` callers sized (`same` / the
    // shape checks) and the 16-byte multiples it checked, with the grid and block that entry
    // documents.
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code, clippy::too_many_arguments, reason = "the kernel's argument list")]
fn launch_attn_tc<S: cudarc::driver::DeviceRepr>(
    dev: &crate::cuda::Device,
    func: &crate::cuda::Kernel,
    grid: (u32, u32, u32),
    block: u32,
    q: &cudarc::driver::CudaSlice<S>,
    k: &cudarc::driver::CudaSlice<S>,
    v: &cudarc::driver::CudaSlice<S>,
    out: &mut cudarc::driver::CudaSlice<S>,
    lse: &mut cudarc::driver::CudaSlice<f32>,
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    scale: f32,
    causal: u32,
    cu: u64,
) -> Result<(), Error> {
    use cudarc::driver::LaunchConfig;
    let mut launch = crate::cuda::Launch::new(dev.stream(), func);
    launch
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(out)
        .arg(lse)
        .arg(&tokens)
        .arg(&heads)
        .arg(&kv_heads)
        .arg(&scale)
        .arg(&causal)
        .arg(&cu);
    let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: the `attn_tc_fwd_*` entries take (q, k, v, o, lse: device pointers; tokens, heads,
    // kv_heads: u32; scale: f32; causal: u32; cu: a device address, 0 or `gridDim.z + 1` ascending
    // offsets inside the operands), exactly as pushed. The caller checked `q`, `out` >=
    // tokens*heads*d and `k`, `v` >= tokens*kv_heads*d `bf16`, `lse` >= tokens*heads, d the
    // entry's, `heads % kv_heads == 0`; the grid is (ceil(tokens / 16), kv_heads) and the block 32
    // * heads / kv_heads threads, one warp per head of the group.
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code, clippy::too_many_arguments, reason = "the kernel's argument list")]
fn launch_tc_lay<S: cudarc::driver::DeviceRepr, D: cudarc::driver::DeviceRepr>(
    dev: &crate::cuda::Device,
    func: &crate::cuda::Kernel,
    grid: u32,
    a: &cudarc::driver::CudaSlice<S>,
    b: &cudarc::driver::CudaSlice<S>,
    c: &mut cudarc::driver::CudaSlice<D>,
    part: &cudarc::driver::CudaSlice<f32>,
    counts: &cudarc::driver::CudaSlice<u32>,
    m: u32,
    n: u32,
    k: u32,
    splits: u32,
    alpha: f32,
    accumulate: u32,
) -> Result<(), Error> {
    launch_tc_lay_with(
        dev,
        func,
        (grid, crate::cuda::LANES),
        a,
        b,
        c,
        part,
        counts,
        m,
        n,
        k,
        splits,
        alpha,
        accumulate,
        None,
    )
}

/// [`launch_tc_lay`] with the block size: `gemm_tc_bf16_blk` takes the same argument list.
#[cfg(feature = "cuda")]
#[allow(unsafe_code, clippy::too_many_arguments, reason = "the kernel's argument list")]
fn launch_tc_lay_with<S: cudarc::driver::DeviceRepr, D: cudarc::driver::DeviceRepr>(
    dev: &crate::cuda::Device,
    func: &crate::cuda::Kernel,
    (grid, block): (u32, u32),
    a: &cudarc::driver::CudaSlice<S>,
    b: &cudarc::driver::CudaSlice<S>,
    c: &mut cudarc::driver::CudaSlice<D>,
    part: &cudarc::driver::CudaSlice<f32>,
    counts: &cudarc::driver::CudaSlice<u32>,
    m: u32,
    n: u32,
    k: u32,
    splits: u32,
    alpha: f32,
    accumulate: u32,
    rs: Option<&cudarc::driver::CudaSlice<f32>>,
) -> Result<(), Error> {
    use cudarc::driver::LaunchConfig;
    let mut launch = crate::cuda::Launch::new(dev.stream(), func);
    launch.arg(a).arg(b).arg(c).arg(part).arg(counts).arg(&m).arg(&n).arg(&k).arg(&splits).arg(&alpha).arg(&accumulate);
    // `gemm_tc_f16_blk_nn_w64_ab_rs`'s row scale, its one extra argument.
    if let Some(rs) = rs {
        launch.arg(rs);
    }
    let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: the `gemm_lay` entries take (a, b, c, part, counts: device pointers; m, n, k, splits:
    // u32; alpha: f32; accumulate: u32), exactly as pushed. The caller checked `a` >= m*k, `b` >=
    // n*k and `c` >= m*n `bf16` elements and `k % 16 == 0`; `gemm_tc_bf16_split` takes the same
    // list (`try_gemm_tc` checked `k % 64 == 0` for it); `part` holds splits*tiles*bm*bn words
    // (whole tiles) when `splits > 1` (else neither it nor `counts` is touched), and then the tiles
    // are at most `counts`' `TC_SPLIT_TILES` words, all zero (each launch's last blocks reset
    // theirs; one stream orders the launches); the grid is the tiles times the splits; `rs`, pushed
    // only for `gemm_tc_f16_blk_nn_w64_ab_rs`, holds `m` words (`try_gemm_tc_h16` checked).
    unsafe { launch.launch(cfg) }.map_err(crate::cuda::dev_err)
}

#[cfg(feature = "vulkan")]
fn launch_vulkan<T: Word + Element>(
    dev: &crate::vulkan::Device,
    grid: usize,
    op: RowOp,
    args: &RowArgs<'_, T>,
) -> Result<(), Error> {
    fn vk<E: Word>(b: Option<&Buffer<E>>) -> Result<Option<&wgpu::Buffer>, Error> {
        match b {
            Some(Buffer { store: Store::Vulkan(v), .. }) => Ok(Some(v)),
            None => Ok(None),
            #[allow(unreachable_patterns)]
            Some(_) => Err(Error::LoweringUnavailable),
        }
    }
    let bindings = [
        vk(args.a)?,
        vk(args.b)?,
        vk(args.c)?,
        vk(args.d.as_deref())?,
        vk(args.e.as_deref())?,
        vk(args.f.as_deref())?,
        vk(args.fa)?,
        vk(args.fb)?,
        vk(args.fc.as_deref())?,
        vk(args.fd.as_deref())?,
        vk(args.ia)?,
    ];
    let mut params = [0u8; 32];
    params[0..4].copy_from_slice(&op.op.to_le_bytes());
    params[4..8].copy_from_slice(&u(op.rows)?.to_le_bytes());
    params[8..12].copy_from_slice(&u(op.cols)?.to_le_bytes());
    params[12..16].copy_from_slice(&op.p0.to_le_bytes());
    params[16..20].copy_from_slice(&op.p1.to_le_bytes());
    params[20..24].copy_from_slice(&op.p2.to_le_bytes());
    params[24..28].copy_from_slice(&op.p3.to_le_bytes());
    dev.row_dispatch(<T as Element>::NAME, u(grid)?, &params, bindings)
}

/// The fewest blocks a fused ternary product launches with (fewer: the caller expands the weight
/// and takes the `bf16` product). One: unlike the 4-bit products, whose dequant is cheap, a grid
/// smaller than the device still beats expanding (`ternary_clock`, `k` / `v` at 32-170 tokens, 20
/// blocks on 24 SMs: 56-71 us against 69-77).
#[cfg(feature = "cuda")]
fn t2_grid_floor(_sms: usize) -> usize {
    1
}

/// The same bits either way.
#[cfg(feature = "cuda")]
fn tc_split(blocks: usize) -> bool {
    blocks <= 1024
}

