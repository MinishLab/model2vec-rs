use std::sync::Arc;

use anyhow::{Result, bail};

use crate::model::{SharedSlice, StaticTokenizer};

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

#[derive(Default)]
struct Scratch {
    tokens: Vec<u32>,
    counts: Vec<(u32, u32)>,
    pairs: Vec<(u32, f32)>,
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
        let (pairs, offsets) =
            inner
                .tokenizer
                .flat_map(sentences, |text, out: &mut Vec<(u32, f32)>, scratch: &mut Scratch| {
                    scratch.counts.clear();
                    inner
                        .tokenizer
                        .count_into(text, max_length, &mut scratch.tokens, &mut scratch.counts);
                    for &(id, count) in &scratch.counts {
                        let own = inner.diagonal[id as usize];
                        let weight = if own > 0.0 { own.powf(norm_coefficient) } else { 0.0 };
                        let value = (count as f32).sqrt() * weight;
                        if value > 0.0 {
                            out.push((id, value));
                        }
                    }
                });
        Ok(to_rows(pairs, offsets))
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
        let (pairs, offsets) =
            inner
                .tokenizer
                .flat_map(sentences, |text, out: &mut Vec<(u32, f32)>, scratch: &mut Scratch| {
                    scratch.counts.clear();
                    scratch.pairs.clear();
                    inner
                        .tokenizer
                        .count_into(text, max_length, &mut scratch.tokens, &mut scratch.counts);
                    let mut length = 0.0f32;
                    for &(id, count) in &scratch.counts {
                        let count = count as f32;
                        let id = id as usize;
                        length += count * inner.diagonal[id];
                        for k in inner.indptr[id]..inner.indptr[id + 1] {
                            scratch.pairs.push((indices[k], count * data[k]));
                        }
                    }
                    let length_norm = length.max(1.0).powf(neg_length_exponent);
                    scratch.pairs.sort_unstable_by_key(|&(column, _)| column);
                    for run in scratch.pairs.chunk_by(|a, b| a.0 == b.0) {
                        let sum = run.iter().fold(0.0f32, |acc, &(_, value)| acc + value);
                        if sum <= 0.0 {
                            continue;
                        }
                        let weight = sum.powf(pool_exponent) * length_norm;
                        if weight > 0.0 {
                            let value = saturation / (1.0 + k1 / weight);
                            if value > 0.0 {
                                out.push((run[0].0, value));
                            }
                        }
                    }
                });
        Ok(to_rows(pairs, offsets))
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

fn to_rows(pairs: Vec<(u32, f32)>, indptr: Vec<usize>) -> SparseRows {
    let (indices, data) = pairs.into_iter().unzip();
    SparseRows { indptr, indices, data }
}
