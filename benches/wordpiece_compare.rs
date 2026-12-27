// Tokenization throughput of the custom WordPiece tokenizer against the
// `tokenizers` crate on the same `tokenizer.json`.
//
//   cargo bench --bench wordpiece_compare -- tokenizer=<tokenizer.json> corpus=<file> [reps=N] [lines=N]
//
// Prints one line per mode: median MB/s of each side and their ratio.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use model2vec_rs::model::{StaticTokenizer, TokenizerBackend};
use tokenizers::{EncodeOptions, Override};

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn main() {
    let args: HashMap<String, String> = env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let path = &args["tokenizer"];
    let corpus = &args["corpus"];
    let reps: usize = args.get("reps").map_or(7, |r| r.parse().unwrap());
    let max_lines: usize = args.get("lines").map_or(usize::MAX, |r| r.parse().unwrap());

    let text = fs::read_to_string(corpus).unwrap();
    let lines: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(max_lines)
        .map(String::from)
        .collect();
    let mb = lines.iter().map(String::len).sum::<usize>() as f64 / 1e6;

    let fast = StaticTokenizer::from_file(path).unwrap();
    assert_eq!(
        fast.backend(),
        TokenizerBackend::WordPiece,
        "{path} is not a WordPiece pipeline"
    );
    let unk = fast.unk_token_id().map(|id| id as u32);
    let crate_tok = tokenizers::from_file(path).unwrap();
    let mut options = EncodeOptions::no_specials();
    options.truncation = Override::Off;
    options.padding = Override::Off;

    let mut tokens = Vec::new();
    for line in &lines {
        tokens.clear();
        crate_tok.encode_into(line, &options, &mut tokens).unwrap();
        let want: Vec<u32> = tokens.iter().map(|t| t.id()).filter(|&id| Some(id) != unk).collect();
        assert_eq!(fast.tokenize(line, None), want, "outputs differ on {line:?}");
    }

    let single_fast = || {
        for line in &lines {
            black_box(fast.tokenize(line, None));
        }
    };
    let mut tokens = Vec::new();
    let mut single_crate = || {
        for line in &lines {
            tokens.clear();
            crate_tok.encode_into(line, &options, &mut tokens).unwrap();
            black_box(&tokens);
        }
    };
    let batch_fast = || {
        black_box(fast.tokenize_flat(&lines, None));
    };
    let mut inputs: Vec<Vec<String>> = (0..=reps).map(|_| lines.clone()).collect();
    let batch_crate = || {
        let input = inputs.pop().expect("one input per timed run");
        black_box(crate_tok.encode(input, &options).wait().unwrap());
    };

    let time = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        f();
        mb / start.elapsed().as_secs_f64()
    };
    let report = |mode: &str, a: &mut dyn FnMut(), b: &mut dyn FnMut()| {
        time(a);
        time(b);
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for i in 0..reps {
            if i % 2 == 0 {
                xs.push(time(a));
                ys.push(time(b));
            } else {
                ys.push(time(b));
                xs.push(time(a));
            }
        }
        let ratios: Vec<f64> = xs.iter().zip(&ys).map(|(x, y)| x / y).collect();
        println!(
            "{mode:<7} fast {:8.1} MB/s  tokenizers {:8.1} MB/s  fast/tokenizers {:.2}x (min {:.2} max {:.2})",
            median(xs.clone()),
            median(ys.clone()),
            median(ratios.clone()),
            ratios.iter().copied().fold(f64::INFINITY, f64::min),
            ratios.iter().copied().fold(0.0, f64::max),
        );
    };
    println!("{} lines, {mb:.1} MB, {path}, {corpus}", lines.len());
    report("single", &mut { single_fast }, &mut single_crate);
    report("batch", &mut { batch_fast }, &mut { batch_crate });
}
