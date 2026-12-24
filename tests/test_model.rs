mod common;
use common::{assert_loads, embedding_norm, load_test_model, temp_layout_dir};
use model2vec_rs::model::StaticModel;
use std::fs;

const ST_CONFIG: &str = r#"{"normalize": true}"#;
const NON_NORMALIZED_NATIVE_CONFIG: &str = r#"{"model_type":"model2vec","normalize":false}"#;
const STATIC_EMBEDDING_SUBFOLDER: &str = "0_StaticEmbedding";
const NESTED_STATIC_EMBEDDING_SUBFOLDER: &str = "some/path/0_StaticEmbedding";

/// Test that encoding an empty input slice yields an empty output
#[test]
fn test_encode_empty_input() {
    let model = load_test_model();
    let embs: Vec<Vec<f32>> = model.encode(&[]);
    assert!(embs.is_empty(), "Expected no embeddings for empty input");
}

/// Test that encoding a single empty sentence produces a zero vector
#[test]
fn test_encode_empty_sentence() {
    let model = load_test_model();
    let embs = model.encode(&["".to_string()]);
    assert_eq!(embs.len(), 1);
    assert!(embs[0].iter().all(|&x| x == 0.0), "All entries should be zero");
}

/// Test that encoding a single sentence returns the correct shape
#[test]
fn test_encode_single() {
    let model = load_test_model();
    let sentence = "hello world";
    let one_d = model.encode_single(sentence);
    let two_d = model.encode(&[sentence.to_string()]);
    assert!(!one_d.is_empty(), "encode_single must return a non-empty 1-D vector");
    assert_eq!(two_d.len(), 1);
    assert_eq!(two_d[0].len(), one_d.len());
}

/// All supported model layouts should load and produce non-empty embeddings
#[test]
fn test_all_layouts_load() {
    let both = temp_layout_dir(
        "tests/fixtures/test-model-float32",
        None,
        &[
            ("config_sentence_transformers.json", ST_CONFIG),
            ("config.json", NON_NORMALIZED_NATIVE_CONFIG),
        ],
    );
    let generated_static = temp_layout_dir(
        "tests/fixtures/test-model-sentence-transformers",
        Some(STATIC_EMBEDDING_SUBFOLDER),
        &[("config_sentence_transformers.json", ST_CONFIG)],
    );
    let nested = temp_layout_dir(
        "tests/fixtures/test-model-sentence-transformers",
        Some(NESTED_STATIC_EMBEDDING_SUBFOLDER),
        &[("some/path/config_sentence_transformers.json", ST_CONFIG)],
    );

    let generated_static_root = generated_static.path().display().to_string();
    let nested_root = nested.path().display().to_string();
    let cases = vec![
        ("tests/fixtures/test-model-float32".to_string(), None),
        ("tests/fixtures/test-model-sentence-transformers".to_string(), None),
        (generated_static_root.clone(), None),
        (
            generated_static_root.clone(),
            Some(STATIC_EMBEDDING_SUBFOLDER.to_string()),
        ),
        (format!("{generated_static_root}/{STATIC_EMBEDDING_SUBFOLDER}"), None),
        (both.path().display().to_string(), None),
        (nested_root.clone(), Some(NESTED_STATIC_EMBEDDING_SUBFOLDER.to_string())),
        (format!("{nested_root}/{NESTED_STATIC_EMBEDDING_SUBFOLDER}"), None),
    ];

    for (path, subfolder) in &cases {
        let model = assert_loads(path, subfolder.as_deref());
        let emb = model.encode(&["hello".to_string()]);
        assert!(
            !emb[0].is_empty(),
            "empty embedding for path={path:?} subfolder={subfolder:?}"
        );
    }
}

/// When both config.json and config_sentence_transformers.json are present, native wins
/// (config.json), matching Python model2vec layout resolution order.
/// config.json has normalize=false so embeddings should not be unit-normalized.
#[test]
fn test_both_configs_prefers_native() {
    let dir = temp_layout_dir(
        "tests/fixtures/test-model-float32",
        None,
        &[
            ("config_sentence_transformers.json", ST_CONFIG),
            ("config.json", NON_NORMALIZED_NATIVE_CONFIG),
        ],
    );
    let model = assert_loads(dir.path().to_str().unwrap(), None);
    let norm = embedding_norm(&model, "hello world");
    assert!(
        (norm - 1.0).abs() > 1e-3,
        "expected non-unit norm (native config.json wins with normalize=false), got {norm}"
    );
}

/// ST and native model2vec layouts with the same weights should give identical embeddings
#[test]
fn test_sentence_transformers_matches_model2vec() {
    let model_m2v = StaticModel::from_pretrained("tests/fixtures/test-model-float32", None, None, None).unwrap();
    let model_st =
        StaticModel::from_pretrained("tests/fixtures/test-model-sentence-transformers", None, None, None).unwrap();
    let sentences = vec!["hello".to_string(), "world test sentence".to_string()];
    for (a, b) in model_m2v
        .encode(&sentences)
        .iter()
        .zip(model_st.encode(&sentences).iter())
    {
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-5, "embeddings should match: {x} vs {y}");
        }
    }
}

/// Override of the `normalize` flag in from_pretrained works correctly
#[test]
fn test_normalization_flag_override() {
    let model_norm = StaticModel::from_pretrained("tests/fixtures/test-model-float32", None, None, None).unwrap();
    let model_no_norm =
        StaticModel::from_pretrained("tests/fixtures/test-model-float32", None, Some(false), None).unwrap();

    let norm_norm = embedding_norm(&model_norm, "test sentence");
    let norm_no = embedding_norm(&model_no_norm, "test sentence");

    assert!(
        (norm_norm - 1.0).abs() < 1e-5,
        "normalized vector should have unit norm"
    );
    assert!(
        norm_no > norm_norm,
        "without normalization override, norm should be larger"
    );
}

/// A per-call `normalize` override matches a model loaded with that setting
#[test]
fn test_encode_normalize_override() {
    let model_norm = StaticModel::from_pretrained("tests/fixtures/test-model-float32", None, Some(true), None).unwrap();
    let model_no_norm =
        StaticModel::from_pretrained("tests/fixtures/test-model-float32", None, Some(false), None).unwrap();
    let sentences = ["test sentence".to_string(), "hello world".to_string(), String::new()];

    assert!(model_norm.normalize());
    assert!(!model_no_norm.normalize());
    for (model, other) in [(&model_norm, &model_no_norm), (&model_no_norm, &model_norm)] {
        assert_eq!(
            model.encode_flat_with_args(&sentences, Some(512), None),
            model.encode_flat(&sentences)
        );
        assert_eq!(
            model.encode_flat_with_args(&sentences, Some(512), Some(other.normalize())),
            other.encode_flat(&sentences)
        );
        assert_eq!(
            model.encode_with_args(&sentences, Some(512), 2, None),
            model.encode(&sentences)
        );
        assert_eq!(
            model.encode_with_args(&sentences, Some(512), 2, Some(other.normalize())),
            other.encode(&sentences)
        );
    }
}

fn load_with_config(config: &str) -> anyhow::Result<StaticModel> {
    let path = "tests/fixtures/test-model-float32";
    StaticModel::from_bytes(
        fs::read(format!("{path}/tokenizer.json")).unwrap(),
        fs::read(format!("{path}/model.safetensors")).unwrap(),
        config,
        None,
    )
}

/// `max_length` is read from the config, defaults to 512, and can be overridden
#[test]
fn test_max_length_from_config() {
    let cases = [
        (r#"{"normalize": true}"#, None, Some(512)),
        (r#"{"normalize": true, "max_length": null}"#, None, None),
        (r#"{"normalize": true, "max_length": 7}"#, None, Some(7)),
        (r#"{"normalize": true, "max_length": 7}"#, Some(Some(3)), Some(3)),
        (r#"{"normalize": true, "max_length": 7}"#, Some(None), None),
        (r#"{"normalize": true, "max_length": null}"#, Some(Some(3)), Some(3)),
    ];
    let sentences = [vec!["hello"; 1000].join(" "), "hello world".to_string(), String::new()];
    for (config, override_, want) in cases {
        let model = load_with_config(config).unwrap();
        let model = match override_ {
            Some(max_length) => model.with_max_length(max_length),
            None => model,
        };
        assert_eq!(model.max_length(), want, "{config} with {override_:?}");
        assert_eq!(
            model.encode(&sentences),
            model.encode_with_args(&sentences, want, 3, None)
        );
        assert_eq!(
            model.encode_flat(&sentences),
            model.encode_flat_with_args(&sentences, want, None)
        );
        assert_eq!(
            model.encode_single(&sentences[0]),
            model.encode_flat_with_args(&sentences[..1], want, None)
        );
        assert_eq!(model.clone().quantize_int8().max_length(), want);
    }
    let truncated = load_with_config(r#"{"max_length": 7}"#).unwrap();
    let unlimited = load_with_config(r#"{"max_length": null}"#).unwrap();
    let long = vec!["hello world"; 400].join(" ") + " foo bar baz";
    assert_ne!(truncated.encode_single(&long), unlimited.encode_single(&long));
}

#[test]
fn test_invalid_max_length_in_config_is_rejected() {
    for config in [
        r#"{"max_length": -1}"#,
        r#"{"max_length": "512"}"#,
        r#"{"max_length": 1.5}"#,
    ] {
        let err = load_with_config(config).unwrap_err();
        assert!(err.to_string().contains("max_length"), "{config}: {err}");
    }
}

/// Models built from arrays default to 512 tokens, and `with_max_length` changes the default
#[test]
fn test_with_max_length() {
    let tokenizer = tokenizers::from_file("tests/fixtures/test-model-float32/tokenizer.json").unwrap();
    let rows = tokenizer.get_vocab_size(true);
    let embeddings: Vec<f32> = (0..rows * 2).map(|i| (i % 97) as f32).collect();
    let model = StaticModel::from_owned(tokenizer, embeddings, rows, 2, false, None, None).unwrap();
    assert_eq!(model.max_length(), Some(512));
    let long = vec!["hello world"; 400].join(" ") + " foo bar baz";
    for max_length in [None, Some(7)] {
        let configured = model.clone().with_max_length(max_length);
        assert_eq!(configured.max_length(), max_length);
        assert_eq!(configured.clone().max_length(), max_length);
        assert_eq!(
            configured.encode_single(&long),
            model.encode_flat_with_args(std::slice::from_ref(&long), max_length, None)
        );
    }
    assert_eq!(model.max_length(), Some(512));
}

/// A path that matches no known layout returns a helpful error
#[test]
fn test_load_invalid_path_error() {
    let result = StaticModel::from_pretrained("tests/fixtures", None, None, None);
    assert!(result.is_err());
    let msg = result.unwrap_err().to_string();
    assert!(
        msg.contains("no valid model layout"),
        "error should mention layout: {msg}"
    );
}

/// Test from_borrowed constructor (zero-copy path)
#[test]
fn test_from_borrowed() {
    use safetensors::SafeTensors;
    let path = "tests/fixtures/test-model-float32";
    let tokenizer = tokenizers::from_file(format!("{path}/tokenizer.json")).unwrap();
    let bytes = fs::read(format!("{path}/model.safetensors")).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let tensor = tensors.tensor("embeddings").unwrap();
    let [rows, cols]: [usize; 2] = tensor.shape().try_into().unwrap();
    let floats: Vec<f32> = tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();

    // Leak to get 'static lifetime (fine for tests)
    let floats: &'static [f32] = Box::leak(floats.into_boxed_slice());

    let model = StaticModel::from_borrowed(tokenizer, floats, rows, cols, true, None, None).unwrap();
    let emb = model.encode_single("hello");
    assert!(!emb.is_empty());
}

#[test]
fn test_from_bytes_matches_from_pretrained_for_local_model() {
    let path = "tests/fixtures/test-model-float32";
    let from_path = StaticModel::from_pretrained(path, None, None, None).unwrap();
    let from_bytes = StaticModel::from_bytes(
        fs::read(format!("{path}/tokenizer.json")).unwrap(),
        fs::read(format!("{path}/model.safetensors")).unwrap(),
        fs::read(format!("{path}/config.json")).unwrap(),
        None,
    )
    .unwrap();

    let query = "hello world";
    let path_embedding = from_path.encode_single(query);
    let bytes_embedding = from_bytes.encode_single(query);

    assert_eq!(path_embedding.len(), bytes_embedding.len());
    for (left, right) in path_embedding.iter().zip(bytes_embedding.iter()) {
        assert!(
            (left - right).abs() < 1e-6,
            "expected byte-loaded model to match path-loaded model"
        );
    }
}

#[cfg(all(not(feature = "hf-hub"), not(feature = "local-only")))]
#[test]
fn test_from_pretrained_remote_requires_hf_hub_feature() {
    let err = StaticModel::from_pretrained("minishlab/potion-base-2M", None, None, None).unwrap_err();
    assert!(
        err.to_string().contains("hf-hub"),
        "expected remote loading without hf-hub to mention the missing feature"
    );
}

#[cfg(feature = "local-only")]
#[test]
fn test_from_pretrained_remote_disallowed_by_local_only_feature() {
    let err = StaticModel::from_pretrained("minishlab/potion-base-2M", None, None, None).unwrap_err();
    assert!(
        err.to_string().contains("local-only"),
        "expected remote loading with local-only to mention the local-only restriction"
    );
}

/// Unigram tokenizers store `unk_id` instead of `unk_token`; the unknown token must still be dropped.
#[test]
fn test_unigram_unknown_token_is_not_pooled() {
    let json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": false,
                  "vocab": [["<unk>", 0.0], ["a", -1.0], ["b", -1.0]]},
    });
    let unigram = tokenizers::from_str(&json.to_string()).unwrap();
    let embeddings = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let model = StaticModel::from_owned(unigram, embeddings, 3, 2, false, None, None).unwrap();

    assert_eq!(model.encode_single("axb"), model.encode_single("ab"));
}

#[test]
fn test_zero_dim_model_is_rejected() {
    let tokenizer = tokenizers::from_file("tests/fixtures/test-model-float32/tokenizer.json").unwrap();
    let rows = tokenizer.get_vocab_size(true);
    let result = StaticModel::from_owned(tokenizer, Vec::new(), rows, 0, true, None, None);
    let msg = result.err().unwrap().to_string();
    assert!(msg.contains("dimension"), "error should mention dimension: {msg}");
}
