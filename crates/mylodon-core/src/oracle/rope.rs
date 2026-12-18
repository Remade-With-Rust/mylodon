
use crate::Error;

/// The shape of a rotary launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeShape {
    /// Batch size.
    pub batch: usize,
    /// Sequence length.
    pub seq: usize,
    /// Query heads (and the heads of the single-tensor kernel).
    pub heads: usize,
    /// Key heads for `apply_qk` (grouped-query attention: `heads_k ≤ heads`).
    pub heads_k: usize,
    /// Head dimension (even).
    pub head_dim: usize,
}

impl RopeShape {
    /// Validate the shape and the table length (`table_rows * head_dim` entries).
    ///
    /// # Errors
    /// [`Error::Empty`] on a zero dimension, [`Error::Geometry`] on an odd head dimension or
    /// more key heads than query heads, [`Error::ShapeMismatch`] on a short table.
    pub fn check(&self, table_len: usize, table_rows: usize) -> Result<(), Error> {
        if self.batch == 0 || self.seq == 0 || self.heads == 0 || self.head_dim == 0 {
            return Err(Error::Empty);
        }
        if self.head_dim % 2 != 0 || self.heads_k > self.heads {
            return Err(Error::Geometry);
        }
        let need = table_rows.checked_mul(self.head_dim).ok_or(Error::Geometry)?;
        if table_len < need {
            return Err(Error::ShapeMismatch);
        }
        Ok(())
    }

    /// Elements of the single-tensor / Q tensor.
    #[must_use]
    pub fn q_len(&self) -> usize {
        self.batch * self.seq * self.heads * self.head_dim
    }

    /// Elements of the K tensor.
    #[must_use]
    pub fn k_len(&self) -> usize {
        self.batch * self.seq * self.heads_k * self.head_dim
    }
}

