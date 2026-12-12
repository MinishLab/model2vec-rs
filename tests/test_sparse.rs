use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use model2vec_rs::model::{DEFAULT_MAX_LENGTH, SharedSlice, StaticTokenizer};
use model2vec_rs::sparse::{DEFAULT_POOL_EXPONENT, SparseConfig, SparseRows, SparseStaticModel};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{Value, json};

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

fn le_bytes<T, const N: usize>(values: impl IntoIterator<Item = T>, to_bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    values.into_iter().flat_map(to_bytes).collect()
}

struct Tensors {
    indptr: (Dtype, Vec<u8>),
    indices: (Dtype, Vec<u8>),
    data: (Dtype, Vec<u8>),
    shape: Option<String>,
}

impl Tensors {
    fn new(indptr: &[usize], indices: &[u32], data: &[f32]) -> Self {
        Self {
            indptr: (Dtype::I64, le_bytes(indptr.iter().map(|&v| v as i64), i64::to_le_bytes)),
            indices: (
                Dtype::I32,
                le_bytes(indices.iter().map(|&v| v as i32), i32::to_le_bytes),
            ),
            data: (Dtype::F32, le_bytes(data.iter().copied(), f32::to_le_bytes)),
            shape: Some(format!("[{0}, {0}]", indptr.len() - 1)),
        }
    }
}

fn view((dtype, bytes): &(Dtype, Vec<u8>)) -> TensorView<'_> {
    let width = match dtype {
        Dtype::I64 | Dtype::F64 => 8,
        Dtype::F16 => 2,
        _ => 4,
    };
    TensorView::new(*dtype, vec![bytes.len() / width], bytes).unwrap()
}

fn write_model(dir: &Path, tensors: &Tensors, config: &Value) {
    std::fs::copy(TOKENIZER, dir.join("tokenizer.json")).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let metadata = tensors
        .shape
        .clone()
        .map(|shape| HashMap::from([("embeddings.shape".to_string(), shape)]));
    let bytes = safetensors::serialize(
        [
            ("embeddings.indptr", view(&tensors.indptr)),
            ("embeddings.indices", view(&tensors.indices)),
            ("embeddings.data", view(&tensors.data)),
        ],
        &metadata,
    )
    .unwrap();
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

fn full_config() -> Value {
    json!({"max_length": 16, "k1": 1.2, "norm_coefficient": 0.5, "length_exponent": 0.3, "pool_exponent": 0.6})
}

#[test]
fn from_pretrained_matches_from_csr() {
    let n = tokenizer().vocab_size();
    let (indptr, indices, data) = codes(n);
    let expected = SparseStaticModel::from_csr(tokenizer(), indptr.clone(), indices.clone(), data.clone()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path(), &Tensors::new(&indptr, &indices, &data), &full_config());

    let model = SparseStaticModel::from_pretrained(dir.path(), None, None).unwrap();

    assert_eq!(
        model.config(),
        Some(&SparseConfig {
            max_length: Some(16),
            k1: 1.2,
            norm_coefficient: 0.5,
            length_exponent: 0.3,
            pool_exponent: 0.6,
        })
    );
    assert_eq!(expected.config(), None);
    assert_eq!(
        (model.indptr(), model.indices(), model.data()),
        (&indptr[..], &indices[..], &data[..])
    );
    let texts = texts();
    assert_eq!(
        model.encode_query(&texts, Some(16), 0.5).unwrap(),
        expected.encode_query(&texts, Some(16), 0.5).unwrap()
    );
    assert_eq!(
        model.encode_document(&texts, Some(16), 1.2, 0.3, 0.6).unwrap(),
        expected.encode_document(&texts, Some(16), 1.2, 0.3, 0.6).unwrap()
    );
}

#[test]
fn from_pretrained_reads_other_dtypes() {
    let n = tokenizer().vocab_size();
    let (indptr, indices, data) = codes(n);
    let mut tensors = Tensors::new(&indptr, &indices, &data);
    tensors.indptr = (Dtype::I32, le_bytes(indptr.iter().map(|&v| v as i32), i32::to_le_bytes));
    tensors.indices = (
        Dtype::I64,
        le_bytes(indices.iter().map(|&v| v as i64), i64::to_le_bytes),
    );
    tensors.shape = None;
    for (dtype, bytes) in [
        (
            Dtype::F16,
            le_bytes(data.iter().map(|&v| half::f16::from_f32(v)), half::f16::to_le_bytes),
        ),
        (
            Dtype::F64,
            le_bytes(data.iter().map(|&v| f64::from(v)), f64::to_le_bytes),
        ),
    ] {
        tensors.data = (dtype, bytes);
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path(), &tensors, &full_config());
        let model = SparseStaticModel::from_pretrained(dir.path(), None, None).unwrap();
        assert_eq!(
            (model.indptr(), model.indices(), model.data()),
            (&indptr[..], &indices[..], &data[..])
        );
    }
}

#[test]
fn from_pretrained_config_defaults() {
    let (indptr, indices, data) = codes(tokenizer().vocab_size());
    let tensors = Tensors::new(&indptr, &indices, &data);
    let base = json!({"k1": 1.2, "norm_coefficient": 0.5, "length_exponent": 0.3});
    let mut no_limit = base.clone();
    no_limit["max_length"] = Value::Null;
    for (config, max_length) in [(base, Some(DEFAULT_MAX_LENGTH)), (no_limit, None)] {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path(), &tensors, &config);
        let model = SparseStaticModel::from_pretrained(dir.path(), None, None).unwrap();
        let config = model.config().unwrap();
        assert_eq!(config.max_length, max_length);
        assert_eq!(config.pool_exponent, DEFAULT_POOL_EXPONENT);
    }
}

#[test]
fn from_pretrained_rejects_invalid_models() {
    let (indptr, indices, data) = codes(tokenizer().vocab_size());
    let load = |tensors: &Tensors, config: &Value| {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path(), tensors, config);
        SparseStaticModel::from_pretrained(dir.path(), None, None)
    };
    let tensors = Tensors::new(&indptr, &indices, &data);
    assert!(load(&tensors, &full_config()).is_ok());
    for key in ["k1", "norm_coefficient", "length_exponent"] {
        let mut config = full_config();
        config.as_object_mut().unwrap().remove(key);
        let err = load(&tensors, &config).unwrap_err();
        assert!(err.to_string().contains(key), "{err}");
    }
    for (key, value) in [("k1", json!(-1.0)), ("k1", json!("1.2")), ("max_length", json!(-1))] {
        let mut config = full_config();
        config[key] = value;
        assert!(load(&tensors, &config).is_err());
    }

    let mut wrong_shape = Tensors::new(&indptr, &indices, &data);
    wrong_shape.shape = Some(format!("[{}, {}]", indptr.len() - 1, indptr.len()));
    assert!(load(&wrong_shape, &full_config()).is_err());

    let mut wide = Tensors::new(&indptr, &indices, &data);
    let mut wide_indices: Vec<i64> = indices.iter().map(|&v| i64::from(v)).collect();
    wide_indices[0] = 1 << 32;
    wide.indices = (Dtype::I64, le_bytes(wide_indices, i64::to_le_bytes));
    assert!(load(&wide, &full_config()).is_err());

    let dense = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/test-model-float32");
    let err = SparseStaticModel::from_pretrained(dense, None, None).unwrap_err();
    assert!(format!("{err:#}").contains("dense"), "{err:#}");
}

#[test]
fn from_pretrained_matches_python_model2vec() {
    let model = SparseStaticModel::from_pretrained("tests/fixtures/test-model-sparse", None, None).unwrap();
    let config = *model.config().unwrap();
    assert_eq!(
        config,
        SparseConfig {
            max_length: Some(24),
            k1: 1.2,
            norm_coefficient: 1.5,
            length_exponent: 0.4,
            pool_exponent: DEFAULT_POOL_EXPONENT,
        }
    );
    let expected: Value =
        serde_json::from_str(&std::fs::read_to_string("tests/fixtures/sparse_outputs.json").unwrap()).unwrap();
    let texts: Vec<String> = serde_json::from_value(expected["texts"].clone()).unwrap();
    let queries = model
        .encode_query(&texts, config.max_length, config.norm_coefficient)
        .unwrap();
    let documents = model
        .encode_document(
            &texts,
            config.max_length,
            config.k1,
            config.length_exponent,
            config.pool_exponent,
        )
        .unwrap();
    for (name, rows) in [("queries", queries), ("documents", documents)] {
        let want = &expected[name];
        let indptr: Vec<usize> = serde_json::from_value(want["indptr"].clone()).unwrap();
        let indices: Vec<u32> = serde_json::from_value(want["indices"].clone()).unwrap();
        let data: Vec<f32> = serde_json::from_value(want["data"].clone()).unwrap();
        assert_eq!(rows.indptr, indptr, "{name} indptr");
        assert_eq!(rows.indices, indices, "{name} indices");
        for (got, want) in rows.data.iter().zip(&data) {
            approx::assert_relative_eq!(got, want, max_relative = 1e-5);
        }
    }
}
