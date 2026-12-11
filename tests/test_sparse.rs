use std::sync::Arc;

use model2vec_rs::model::{SharedSlice, StaticTokenizer};
use model2vec_rs::sparse::{SparseRows, SparseStaticModel};

const TOKENIZER: &str = "tests/fixtures/test-model-float32/tokenizer.json";

fn tokenizer() -> StaticTokenizer {
    StaticTokenizer::from_file(TOKENIZER).unwrap()
}

/// Codes where token `i` has its own value `(i % 5) * 0.5`, which is 0 for every fifth token, and a value of
/// 0.25 on token `(i + 1) % n`.
fn codes(n: usize) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..n {
        let mut row = vec![(i as u32, (i % 5) as f32 * 0.5), (((i + 1) % n) as u32, 0.25)];
        row.sort_by_key(|&(column, _)| column);
        for (column, value) in row {
            indices.push(column);
            data.push(value);
        }
        indptr.push(indices.len());
    }
    (indptr, indices, data)
}

fn model() -> (SparseStaticModel, Vec<Vec<(u32, f32)>>) {
    let tokenizer = tokenizer();
    let n = tokenizer.vocab_size();
    let (indptr, indices, data) = codes(n);
    let rows = (0..n)
        .map(|i| (indptr[i]..indptr[i + 1]).map(|k| (indices[k], data[k])).collect())
        .collect();
    (
        SparseStaticModel::from_csr(tokenizer, indptr, indices, data).unwrap(),
        rows,
    )
}

fn texts() -> Vec<String> {
    vec![
        "hello world hello".to_string(),
        String::new(),
        "a longer sentence with some more words ".repeat(5),
        "hello".to_string(),
    ]
}

fn dense(rows: &SparseRows, i: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; n];
    for k in rows.indptr[i]..rows.indptr[i + 1] {
        out[rows.indices[k] as usize] = rows.data[k];
    }
    out
}

fn check_layout(rows: &SparseRows, n_texts: usize) {
    assert_eq!(rows.indptr.len(), n_texts + 1);
    assert_eq!(rows.indptr[0], 0);
    assert_eq!(*rows.indptr.last().unwrap(), rows.indices.len());
    assert_eq!(rows.indices.len(), rows.data.len());
    for i in 0..n_texts {
        let row = &rows.indices[rows.indptr[i]..rows.indptr[i + 1]];
        assert!(row.windows(2).all(|w| w[0] < w[1]));
    }
    assert!(rows.data.iter().all(|&value| value > 0.0));
}

#[test]
fn encode_query_matches_formula() {
    let (model, rows) = model();
    let n = model.dim();
    let texts = texts();
    let norm_coefficient = 0.5;
    let encoded = model.encode_query(&texts, Some(512), norm_coefficient).unwrap();
    check_layout(&encoded, texts.len());
    for (i, text) in texts.iter().enumerate() {
        let mut expected = vec![0.0f32; n];
        let mut counts = std::collections::BTreeMap::new();
        for id in model.tokenizer().tokenize(text, Some(512)) {
            *counts.entry(id).or_insert(0u32) += 1;
        }
        for (id, count) in counts {
            let own = rows[id as usize]
                .iter()
                .find(|&&(column, _)| column == id)
                .map_or(0.0, |&(_, value)| value);
            let weight = if own > 0.0 {
                own.powf(norm_coefficient as f32)
            } else {
                0.0
            };
            expected[id as usize] = (count as f32).sqrt() * weight;
        }
        assert_eq!(dense(&encoded, i, n), expected);
    }
}

#[test]
fn encode_document_matches_formula() {
    let (model, rows) = model();
    let n = model.dim();
    let texts = texts();
    let (k1, length_exponent, pool_exponent) = (1.2, 0.3, 0.7);
    let encoded = model
        .encode_document(&texts, Some(512), k1, length_exponent, pool_exponent)
        .unwrap();
    check_layout(&encoded, texts.len());
    for (i, text) in texts.iter().enumerate() {
        let mut pooled = vec![0.0f64; n];
        let mut length = 0.0f64;
        for id in model.tokenizer().tokenize(text, Some(512)) {
            for &(column, value) in &rows[id as usize] {
                pooled[column as usize] += value as f64;
                if column == id {
                    length += value as f64;
                }
            }
        }
        let norm = length.max(1.0).powf(-length_exponent);
        let got = dense(&encoded, i, n);
        for (column, &sum) in pooled.iter().enumerate() {
            let weight = sum.powf(pool_exponent) * norm;
            let expected = weight * (k1 + 1.0) / (weight + k1);
            assert!((got[column] as f64 - expected).abs() <= 1e-6 * expected.max(1.0));
        }
    }
}

#[test]
fn encode_handles_no_sentences() {
    let (model, _) = model();
    let empty = SparseRows {
        indptr: vec![0],
        indices: vec![],
        data: vec![],
    };
    assert_eq!(model.encode_query::<&str>(&[], None, 0.5).unwrap(), empty);
    assert_eq!(model.encode_document::<&str>(&[], None, 1.2, 0.3, 0.7).unwrap(), empty);
}

#[test]
fn encode_many_sentences_matches_encoding_each() {
    let (model, _) = model();
    let texts: Vec<String> = (0..200)
        .map(|i| match i % 3 {
            0 => texts()[i % 4].clone(),
            1 => format!("sentence number {i} with words "),
            _ => String::new(),
        })
        .collect();
    let queries = model.encode_query(&texts, None, 0.5).unwrap();
    let documents = model.encode_document(&texts, None, 1.2, 0.3, 0.7).unwrap();
    check_layout(&queries, texts.len());
    check_layout(&documents, texts.len());
    for (i, text) in texts.iter().enumerate() {
        let query = model.encode_query(&[text], None, 0.5).unwrap();
        let document = model.encode_document(&[text], None, 1.2, 0.3, 0.7).unwrap();
        for (rows, one) in [(&queries, query), (&documents, document)] {
            let range = rows.indptr[i]..rows.indptr[i + 1];
            assert_eq!(rows.indices[range.clone()], one.indices[..]);
            assert_eq!(rows.data[range], one.data[..]);
        }
    }
}

#[test]
fn from_csr_rejects_invalid_codes() {
    let n = tokenizer().vocab_size();
    let (indptr, indices, data) = codes(n);
    let build = |indptr: Vec<usize>, indices: Vec<u32>, data: Vec<f32>| {
        SparseStaticModel::from_csr(tokenizer(), indptr, indices, data)
    };
    assert!(build(indptr.clone(), indices.clone(), data.clone()).is_ok());
    assert!(build(vec![], vec![], vec![]).is_err());
    assert!(build(indptr.clone(), indices.clone(), data[1..].to_vec()).is_err());
    let mut out_of_range = indices.clone();
    out_of_range[0] = n as u32;
    assert!(build(indptr.clone(), out_of_range, data.clone()).is_err());
    let mut negative = data.clone();
    negative[0] = -1.0;
    assert!(build(indptr.clone(), indices.clone(), negative).is_err());
    let mut decreasing = indptr.clone();
    decreasing[1] = decreasing[2] + 1;
    assert!(build(decreasing, indices.clone(), data.clone()).is_err());
    let (small_indptr, small_indices, small_data) = codes(n - 1);
    assert!(build(small_indptr, small_indices, small_data).is_err());
}

#[test]
fn shared_codes_are_not_copied() {
    let tokenizer = tokenizer();
    let (indptr, indices, data) = codes(tokenizer.vocab_size());
    let indices = Arc::new(indices);
    let data = Arc::new(data);
    let owned =
        SparseStaticModel::from_csr(tokenizer.clone(), indptr.clone(), indices.to_vec(), data.to_vec()).unwrap();
    let model = SparseStaticModel::from_shared_csr(
        tokenizer,
        indptr,
        Arc::clone(&indices) as SharedSlice<u32>,
        Arc::clone(&data) as SharedSlice<f32>,
    )
    .unwrap();
    assert_eq!(Arc::strong_count(&indices), 2);
    assert_eq!(Arc::strong_count(&data), 2);
    let clone = model.clone();
    assert_eq!(Arc::strong_count(&data), 2);
    let texts = texts();
    assert_eq!(
        clone.encode_document(&texts, None, 1.2, 0.3, 0.7).unwrap(),
        owned.encode_document(&texts, None, 1.2, 0.3, 0.7).unwrap()
    );
    drop(model);
    drop(clone);
    assert_eq!(Arc::strong_count(&indices), 1);
    assert_eq!(Arc::strong_count(&data), 1);
}

#[test]
fn encode_rejects_invalid_parameters() {
    let (model, _) = model();
    let texts = texts();
    assert!(model.encode_query(&texts, None, f64::NAN).is_err());
    assert!(model.encode_query(&texts, None, 1e300).is_err());
    for (k1, length_exponent, pool_exponent) in [
        (-0.1, 0.3, 0.7),
        (f64::NAN, 0.3, 0.7),
        (1e300, 0.3, 0.7),
        (1.2, f64::INFINITY, 0.7),
        (1.2, 0.3, f64::NAN),
    ] {
        assert!(
            model
                .encode_document(&texts, None, k1, length_exponent, pool_exponent)
                .is_err()
        );
    }
}

#[test]
fn encode_document_extreme_parameters_stay_positive_and_finite() {
    let (model, _) = model();
    let texts = texts();
    for (k1, length_exponent, pool_exponent) in
        [(0.0, 0.3, 0.7), (0.0, 0.0, 500.0), (1.2, 0.0, -500.0), (0.0, 0.0, 0.0)]
    {
        let encoded = model
            .encode_document(&texts, None, k1, length_exponent, pool_exponent)
            .unwrap();
        check_layout(&encoded, texts.len());
        assert!(encoded.data.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn encode_document_skips_tokens_without_codes() {
    let tokenizer = tokenizer();
    let n = tokenizer.vocab_size();
    let model = SparseStaticModel::from_csr(tokenizer, vec![0; n + 1], vec![], vec![]).unwrap();
    let encoded = model.encode_document(&texts(), None, 1.2, 0.3, 0.0).unwrap();
    assert!(encoded.data.is_empty());
}

#[test]
fn debug_does_not_print_codes() {
    let (model, _) = model();
    let debug = format!("{model:?}");
    assert!(debug.contains(&format!("dim: {}", model.dim())));
    assert!(!debug.contains("0.25"));
}
