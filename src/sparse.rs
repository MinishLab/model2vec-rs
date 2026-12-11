use std::sync::Arc;

use anyhow::{Result, bail};

use crate::model::{FlatOutput, SharedSlice, StaticTokenizer, concat_slices};

/// Sparse vectors as the rows of a CSR matrix: row `i` has the columns
/// `indices[indptr[i]..indptr[i + 1]]`, in increasing order, and the values
/// `data[indptr[i]..indptr[i + 1]]`. `indptr` has one entry more than there are rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseRows {
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    pub data: Vec<f32>,
}

/// Sparse static model for Model2Vec, which encodes queries and documents into
/// sparse vectors over the tokens of its vocabulary.
///
/// Each token has a sparse code over the tokens of the vocabulary, a row of a
/// square CSR matrix. A document is the summed codes of its tokens to the power
/// `pool_exponent`, divided by its length to the power `length_exponent`, and
/// saturated as BM25 does with b = 0. Its length is the sum of its tokens' own
/// code values. A query token only activates itself: a query is the square root
/// of its token counts, multiplied by the query weight of each token, which is
/// its own code value to the power `norm_coefficient`, or 0 if that value is 0.
///
/// Clones share the tokenizer and codes instead of copying them.
#[derive(Debug, Clone)]
pub struct SparseStaticModel {
    inner: Arc<SparseStaticModelInner>,
}

struct SparseStaticModelInner {
    tokenizer: StaticTokenizer,
    indptr: Vec<usize>,
    indices: SharedSlice<u32>,
    data: SharedSlice<f32>,
    diagonal: Vec<f32>,
}

impl std::fmt::Debug for SparseStaticModelInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseStaticModelInner")
            .field("tokenizer", &self.tokenizer)
            .field("dim", &self.diagonal.len())
            .field("nnz", &(*self.data).as_ref().len())
            .finish_non_exhaustive()
    }
}

/// The columns and values of encoded rows, appended to as each row is encoded.
#[derive(Default)]
struct Columns {
    indices: Vec<u32>,
    data: Vec<f32>,
}

impl Columns {
    fn push(&mut self, column: u32, value: f32) {
        self.indices.push(column);
        self.data.push(value);
    }
}

impl FlatOutput for Columns {
    fn len(&self) -> usize {
        self.indices.len()
    }

    fn concat(mut parts: Vec<Self>) -> Self {
        if parts.len() == 1 {
            return parts.pop().unwrap_or_default();
        }
        Self {
            indices: concat_slices(&parts.iter().map(|part| part.indices.as_slice()).collect::<Vec<_>>()),
            data: concat_slices(&parts.iter().map(|part| part.data.as_slice()).collect::<Vec<_>>()),
        }
    }
}

/// Sums of values per column, which hands out its columns in increasing order
/// and is empty again afterwards. `words` has a bit per column that was added
/// to, and `blocks` a bit per nonzero word of `words`.
#[derive(Default)]
struct ColumnSums {
    sums: Vec<f32>,
    words: Vec<u64>,
    blocks: Vec<u64>,
}

impl ColumnSums {
    fn new(dim: usize) -> Self {
        let words = dim.div_ceil(64);
        Self {
            sums: vec![0.0; dim],
            words: vec![0; words],
            blocks: vec![0; words.div_ceil(64)],
        }
    }

    #[inline]
    fn add(&mut self, column: usize, value: f32) {
        self.sums[column] += value;
        self.words[column >> 6] |= 1 << (column & 63);
        self.blocks[column >> 12] |= 1 << ((column >> 6) & 63);
    }

    /// Call `f` with each column that was added to and its sum, in increasing
    /// order of column, and reset them.
    fn drain(&mut self, mut f: impl FnMut(u32, f32)) {
        for (b, block) in self.blocks.iter_mut().enumerate() {
            let mut block_bits = std::mem::take(block);
            while block_bits != 0 {
                let w = (b << 6) | block_bits.trailing_zeros() as usize;
                block_bits &= block_bits - 1;
                let mut bits = std::mem::take(&mut self.words[w]);
                while bits != 0 {
                    let column = (w << 6) | bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    f(column as u32, std::mem::take(&mut self.sums[column]));
                }
            }
        }
    }
}

#[derive(Default)]
struct Scratch {
    tokens: Vec<u32>,
    counts: Vec<(u32, u32)>,
    sums: ColumnSums,
}

impl SparseStaticModel {
    /// Build a model from a tokenizer and the CSR arrays of its codes, a square
    /// matrix with a row for every token ID the tokenizer can produce.
    pub fn from_csr(tokenizer: StaticTokenizer, indptr: Vec<usize>, indices: Vec<u32>, data: Vec<f32>) -> Result<Self> {
        Self::from_shared_csr(tokenizer, indptr, Arc::new(indices), Arc::new(data))
    }

    /// Build a model as [`SparseStaticModel::from_csr`] does, from shared
    /// indices and values without copying them. The model keeps their owners
    /// alive for as long as it, or any clone of it, exists.
    pub fn from_shared_csr(
        tokenizer: StaticTokenizer,
        indptr: Vec<usize>,
        shared_indices: SharedSlice<u32>,
        shared_data: SharedSlice<f32>,
    ) -> Result<Self> {
        let indices = (*shared_indices).as_ref();
        let data = (*shared_data).as_ref();
        let Some(rows) = indptr.len().checked_sub(1) else {
            bail!("indptr must have at least one entry");
        };
        if indptr[0] != 0 || indptr.windows(2).any(|w| w[0] > w[1]) {
            bail!("indptr must start at 0 and be non-decreasing");
        }
        if indptr[rows] != indices.len() || indices.len() != data.len() {
            bail!(
                "indptr ends at {}, but there are {} indices and {} values",
                indptr[rows],
                indices.len(),
                data.len()
            );
        }
        if let Some(&index) = indices.iter().find(|&&index| index as usize >= rows) {
            bail!("the codes must be square, but column {index} is out of range for {rows} rows");
        }
        if tokenizer.vocab_size() > rows {
            bail!(
                "the tokenizer can produce {} token IDs, but the codes have {rows} rows",
                tokenizer.vocab_size()
            );
        }
        if data.iter().any(|value| !value.is_finite() || *value < 0.0) {
            bail!("the codes must be finite and non-negative");
        }
        let diagonal = (0..rows)
            .map(|row| {
                (indptr[row]..indptr[row + 1])
                    .filter(|&k| indices[k] as usize == row)
                    .map(|k| data[k])
                    .sum()
            })
            .collect();
        Ok(Self {
            inner: Arc::new(SparseStaticModelInner {
                tokenizer,
                indptr,
                indices: shared_indices,
                data: shared_data,
                diagonal,
            }),
        })
    }

    /// Encode queries: the square root of each distinct token's count times its
    /// query weight. Tokens with a query weight of 0 are left out. Fails if
    /// `norm_coefficient` is not finite.
    pub fn encode_query<S: AsRef<str> + Sync>(
        &self,
        sentences: &[S],
        max_length: Option<usize>,
        norm_coefficient: f64,
    ) -> Result<SparseRows> {
        let inner = &*self.inner;
        let norm_coefficient = finite("norm_coefficient", norm_coefficient)?;
        let (columns, offsets) = inner.tokenizer.flat_map(
            sentences,
            Scratch::default,
            |text, out: &mut Columns, scratch: &mut Scratch| {
                scratch.counts.clear();
                inner
                    .tokenizer
                    .count_into(text, max_length, &mut scratch.tokens, &mut scratch.counts);
                for &(id, count) in &scratch.counts {
                    let own = inner.diagonal[id as usize];
                    let weight = if own > 0.0 { own.powf(norm_coefficient) } else { 0.0 };
                    let value = (count as f32).sqrt() * weight;
                    if value > 0.0 {
                        out.push(id, value);
                    }
                }
            },
        );
        Ok(to_rows(columns, offsets))
    }

    /// Encode documents: the summed codes of their tokens to the power
    /// `pool_exponent`, divided by their length to the power `length_exponent`,
    /// and saturated with `k1`. Fails if a parameter is not finite or `k1` is
    /// negative.
    pub fn encode_document<S: AsRef<str> + Sync>(
        &self,
        sentences: &[S],
        max_length: Option<usize>,
        k1: f64,
        length_exponent: f64,
        pool_exponent: f64,
    ) -> Result<SparseRows> {
        let inner = &*self.inner;
        let indices = (*inner.indices).as_ref();
        let data = (*inner.data).as_ref();
        let k1 = finite("k1", k1)?;
        if k1 < 0.0 {
            bail!("k1 must be non-negative, got {k1}");
        }
        let saturation = finite("k1", f64::from(k1) + 1.0)?;
        let neg_length_exponent = -finite("length_exponent", length_exponent)?;
        let pool_exponent = finite("pool_exponent", pool_exponent)?;
        let dim = self.dim();
        let (columns, offsets) = inner.tokenizer.flat_map(
            sentences,
            || Scratch {
                sums: ColumnSums::new(dim),
                ..Scratch::default()
            },
            |text, out: &mut Columns, scratch: &mut Scratch| {
                scratch.counts.clear();
                inner
                    .tokenizer
                    .count_into(text, max_length, &mut scratch.tokens, &mut scratch.counts);
                let mut length = 0.0f32;
                for &(id, count) in &scratch.counts {
                    let count = count as f32;
                    let id = id as usize;
                    length += count * inner.diagonal[id];
                    for k in inner.indptr[id]..inner.indptr[id + 1] {
                        scratch.sums.add(indices[k] as usize, count * data[k]);
                    }
                }
                let length_norm = length.max(1.0).powf(neg_length_exponent);
                scratch.sums.drain(|column, sum| {
                    if sum <= 0.0 {
                        return;
                    }
                    let weight = sum.powf(pool_exponent) * length_norm;
                    if weight > 0.0 {
                        let value = saturation / (1.0 + k1 / weight);
                        if value > 0.0 {
                            out.push(column, value);
                        }
                    }
                });
            },
        );
        Ok(to_rows(columns, offsets))
    }

    /// The tokenizer the model encodes with.
    pub fn tokenizer(&self) -> StaticTokenizer {
        self.inner.tokenizer.clone()
    }

    /// The number of rows and columns of the codes.
    pub fn dim(&self) -> usize {
        self.inner.diagonal.len()
    }
}

fn finite(name: &str, value: f64) -> Result<f32> {
    let value32 = value as f32;
    if !value32.is_finite() {
        bail!("{name} must be finite as a 32-bit float, got {value}");
    }
    Ok(value32)
}

fn to_rows(columns: Columns, indptr: Vec<usize>) -> SparseRows {
    SparseRows {
        indptr,
        indices: columns.indices,
        data: columns.data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drained(sums: &mut ColumnSums) -> Vec<(u32, f32)> {
        let mut out = Vec::new();
        sums.drain(|column, sum| out.push((column, sum)));
        out
    }

    #[test]
    fn column_sums_drain_in_order_and_reset() {
        let dim = 3 * 4096 + 70;
        let mut sums = ColumnSums::new(dim);
        let columns = [dim - 1, 8192, 4095, 4096, 64, 63, 0, 4096, 63];
        for (i, &column) in columns.iter().enumerate() {
            sums.add(column, i as f32 + 1.0);
        }
        assert_eq!(
            drained(&mut sums),
            vec![
                (0, 7.0),
                (63, 6.0 + 9.0),
                (64, 5.0),
                (4095, 3.0),
                (4096, 4.0 + 8.0),
                (8192, 2.0),
                ((dim - 1) as u32, 1.0)
            ]
        );
        assert!(drained(&mut sums).is_empty());
        assert!(sums.sums.iter().all(|&sum| sum == 0.0));

        sums.add(5, 0.0);
        sums.add(6, 2.5);
        assert_eq!(drained(&mut sums), vec![(5, 0.0), (6, 2.5)]);
    }
}
