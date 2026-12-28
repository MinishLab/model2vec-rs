mod common;
use common::load_test_model;
use model2vec_rs::model::{StaticModel, StaticTokenizer, TokenizerBackend};
use tokenizers::{EncodeOptions, Override};

const TOKENIZER: &str = "tests/fixtures/test-model-float32/tokenizer.json";

fn unigram_tokenizer(pieces: &[(&str, f64)]) -> tokenizers::Tokenizer {
    let vocab: Vec<serde_json::Value> = pieces.iter().map(|&(t, s)| serde_json::json!([t, s])).collect();
    let json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": false},
    });
    tokenizers::from_str(&json.to_string()).unwrap()
}

fn crate_ids(tokenizer: &tokenizers::Tokenizer, text: &str) -> Vec<u32> {
    let mut options = EncodeOptions::no_specials();
    options.truncation = Override::Off;
    options.padding = Override::Off;
    let mut tokens = Vec::new();
    tokenizer.encode_into(text, &options, &mut tokens).unwrap();
    tokens.iter().map(|t| t.id()).collect()
}

fn texts() -> Vec<String> {
    let mut texts: Vec<String> = (0..200)
        .map(|i| format!("sentence number {i} with some words, and {}", "more ".repeat(i % 7)))
        .collect();
    texts.insert(3, String::new());
    texts.insert(70, "hello \u{2603}\u{2603} world".to_string());
    texts.push("héllo wörld 日本語".to_string());
    texts
}

#[test]
fn tokenize_flat_matches_tokenize() {
    let tokenizer = StaticTokenizer::from_file(TOKENIZER).unwrap();
    let texts = texts();
    for max_length in [None, Some(512), Some(3), Some(0)] {
        let (ids, offsets) = tokenizer.tokenize_flat(&texts, max_length);
        assert_eq!(offsets.len(), texts.len() + 1);
        assert_eq!(offsets[0], 0);
        assert_eq!(*offsets.last().unwrap(), ids.len());
        for (i, text) in texts.iter().enumerate() {
            assert_eq!(ids[offsets[i]..offsets[i + 1]], tokenizer.tokenize(text, max_length));
        }
    }
}

#[test]
fn tokenize_flat_handles_no_sentences() {
    let tokenizer = StaticTokenizer::from_file(TOKENIZER).unwrap();
    let (ids, offsets) = tokenizer.tokenize_flat::<&str>(&[], None);
    assert!(ids.is_empty());
    assert_eq!(offsets, vec![0]);
}

#[test]
fn tokenize_truncates_and_drops_unk() {
    let tokenizer = StaticTokenizer::from_file(TOKENIZER).unwrap();
    let text = "hello world ".repeat(50);
    let full = tokenizer.tokenize(&text, None);
    assert_eq!(tokenizer.tokenize(&text, Some(5)), full[..5]);
    assert!(tokenizer.tokenize("", None).is_empty());

    let unk = tokenizer.unk_token_id().unwrap() as u32;
    let crate_tokenizer = tokenizers::from_file(TOKENIZER).unwrap();
    let with_unk = "hello \u{2603} world";
    let raw = crate_ids(&crate_tokenizer, with_unk);
    assert!(raw.contains(&unk));
    let expected: Vec<u32> = raw.into_iter().filter(|&id| id != unk).collect();
    assert_eq!(tokenizer.tokenize(with_unk, None), expected);
}

#[test]
fn loaders_agree() {
    let from_file = StaticTokenizer::from_file(TOKENIZER).unwrap();
    let from_crate = StaticTokenizer::from_tokenizer(tokenizers::from_file(TOKENIZER).unwrap()).unwrap();
    let from_model = load_test_model().tokenizer();
    let texts = texts();
    let expected = from_file.tokenize_flat(&texts, Some(16));
    for tokenizer in [&from_crate, &from_model] {
        assert_eq!(tokenizer.tokenize_flat(&texts, Some(16)), expected);
        assert_eq!(tokenizer.median_token_length(), from_file.median_token_length());
        assert_eq!(tokenizer.unk_token_id(), from_file.unk_token_id());
        assert_eq!(tokenizer.vocab_size(), from_file.vocab_size());
        assert_eq!(tokenizer.backend(), from_file.backend());
    }
}

#[test]
fn model_pools_the_tokenized_ids() {
    let tokenizer = tokenizers::from_file(TOKENIZER).unwrap();
    let rows = tokenizer.get_vocab_size(true);
    let dim = 3;
    let table: Vec<f32> = (0..rows * dim).map(|i| (i % 97) as f32).collect();
    let model = StaticModel::from_owned(tokenizer, table.clone(), rows, dim, false, None, None).unwrap();
    let texts = texts();
    let (ids, offsets) = model.tokenizer().tokenize_flat(&texts, Some(8));
    let encoded = model.encode_with_args(&texts, Some(8), texts.len(), None);
    for (i, embedding) in encoded.iter().enumerate() {
        let ids = &ids[offsets[i]..offsets[i + 1]];
        let mut expected = vec![0.0_f32; dim];
        for &id in ids {
            for (e, &x) in expected
                .iter_mut()
                .zip(&table[id as usize * dim..(id as usize + 1) * dim])
            {
                *e += x;
            }
        }
        for e in &mut expected {
            *e /= ids.len().max(1) as f32;
        }
        for (a, b) in embedding.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-4, "sentence {i}: {embedding:?} != {expected:?}");
        }
    }
}

#[test]
fn backend_reports_the_implementation() {
    let wordpiece = StaticTokenizer::from_file(TOKENIZER).unwrap();
    assert_eq!(wordpiece.backend(), TokenizerBackend::WordPiece);
    assert_eq!(wordpiece.backend().as_str(), "wordpiece");

    let unigram = unigram_tokenizer(&[("<unk>", 0.0), ("a", -1.0), ("b", -2.0)]);
    let unigram = StaticTokenizer::from_tokenizer(unigram).unwrap();
    assert_eq!(unigram.backend(), TokenizerBackend::Tokenizers);
    assert_eq!(unigram.tokenize("ab", None), vec![1, 2]);

    let bpe = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "ignore_merges": false, "vocab": {}, "merges": []},
    });
    let bpe = StaticTokenizer::from_tokenizer(tokenizers::from_str(&bpe.to_string()).unwrap()).unwrap();
    assert_eq!(bpe.backend(), TokenizerBackend::Tokenizers);
    assert_eq!(bpe.backend().as_str(), "tokenizers");
}

#[test]
fn bpe_unk_token_is_read_and_filtered() {
    for (unk_token, expected) in [(Some("<unk>"), Some(3)), (None, None)] {
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": unk_token, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                      "ignore_merges": false, "vocab": {"a": 0, "b": 1, "ab": 2, "<unk>": 3},
                      "merges": [["a", "b"]]},
        });
        let crate_tokenizer = tokenizers::from_str(&json.to_string()).unwrap();
        assert_eq!(crate_ids(&crate_tokenizer, "abzab").contains(&3), expected.is_some());
        let tokenizer = StaticTokenizer::from_tokenizer(crate_tokenizer).unwrap();
        assert_eq!(tokenizer.unk_token_id(), expected);
        assert_eq!(tokenizer.tokenize("abzab", None), vec![2, 2]);
    }
}

#[test]
fn char_cut_can_leave_no_ids() {
    let tokenizer = StaticTokenizer::from_file(TOKENIZER).unwrap();
    let text = format!("{}hello world", " ".repeat(2 * tokenizer.median_token_length()));
    assert!(tokenizer.tokenize(&text, Some(2)).is_empty());
    assert_eq!(tokenizer.tokenize(&text, None).len(), 2);
}

#[test]
fn special_tokens_in_the_text_are_kept() {
    let tokenizer = StaticTokenizer::from_file(TOKENIZER).unwrap();
    let crate_tokenizer = tokenizers::from_file(TOKENIZER).unwrap();
    let cls = crate_tokenizer.token_to_id("[CLS]").unwrap();
    let sep = crate_tokenizer.token_to_id("[SEP]").unwrap();
    let ids = tokenizer.tokenize("[CLS] hello [SEP]", None);
    assert_eq!(ids.first(), Some(&cls));
    assert_eq!(ids.last(), Some(&sep));
    assert!(!tokenizer.tokenize("hello", None).contains(&cls));
}

#[test]
fn wordpiece_unk_token_outside_vocab_is_rejected() {
    let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(TOKENIZER).unwrap()).unwrap();
    json["model"]["unk_token"] = "[NOPE]".into();
    for pre_tokenizer in ["BertPreTokenizer", "Whitespace"] {
        json["pre_tokenizer"] = serde_json::json!({"type": pre_tokenizer});
        let json = json.to_string();
        let from_bytes = StaticTokenizer::from_bytes(&json);
        let from_crate = StaticTokenizer::from_tokenizer(tokenizers::from_str(&json).unwrap());
        for result in [from_bytes, from_crate] {
            let msg = result
                .expect_err("unk_token outside the vocab must be rejected")
                .to_string();
            assert!(msg.contains("unk_token not found in vocabulary"), "{msg}");
        }
    }
}
