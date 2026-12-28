<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MinishLab/model2vec-rs/main/assets/images/model2vec_rs_logo_dark.png">
    <img width="45%" alt="Model2Vec Rust logo" src="https://raw.githubusercontent.com/MinishLab/model2vec-rs/main/assets/images/model2vec_rs_logo_light.png">
  </picture>
</div>

<div align="center">
  <h2>Fast State-of-the-Art Static Embeddings in Rust</h2>
</div>

<div align="center">
  <a href="https://crates.io/crates/model2vec-rs"><img src="https://img.shields.io/crates/v/model2vec-rs.svg" alt="Crates.io"></a>
  <a href="https://crates.io/crates/model2vec-rs"><img src="https://img.shields.io/crates/d/model2vec-rs.svg" alt="Downloads"></a>
  <a href="https://docs.rs/model2vec-rs"><img src="https://docs.rs/model2vec-rs/badge.svg" alt="Docs.rs"></a>
  <a href="https://discord.gg/4BDPR5nmtK"><img src="https://img.shields.io/badge/Join-Discord-5865F2?logo=discord&logoColor=white" alt="Join Discord"></a>
  <a href="https://github.com/MinishLab/model2vec-rs/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</div>

`model2vec-rs` is a Rust implementation for [Model2Vec](https://github.com/MinishLab/model2vec) inference. It loads any Model2Vec model and encodes text up to 50 times faster than the Python package. It also comes with a CLI and Python bindings, so you can use it directly from Python as well.

## Quickstart

Add the crate with:

```bash
cargo add model2vec-rs
```

Load a model from the HuggingFace hub or a local folder and make embeddings:

```rust
use model2vec_rs::model::StaticModel;

let model = StaticModel::from_pretrained("minishlab/blink-8M", None, None, None)?;

let embeddings = model.encode(&["It's dangerous to go alone!".to_string()]);
```

The `None`s are an optional HuggingFace token, a normalization override and a subfolder. `encode_with_args` sets the max length and batch size, and `encode_flat` returns one contiguous `Vec<f32>`. See the [docs](https://docs.rs/model2vec-rs) for the full API.

### Python

The [Python bindings](python/README.md) expose the same encoder to Python:

```bash
pip install model2vec-rs
```

```python
from model2vec_rs import StaticModel

model = StaticModel.from_pretrained("minishlab/blink-8M")

embeddings = model.encode(["It's dangerous to go alone!"])  # np.ndarray, shape (1, dim)
```

### CLI

```bash
cargo install model2vec-rs --features cli

model2vec-rs encode-single "It's dangerous to go alone!" "minishlab/blink-8M"
model2vec-rs encode texts.txt "minishlab/blink-8M" --output embeddings.json
```

`encode` reads one text per line and writes the embeddings as JSON.

## Features

- **Fast**: tokenization and pooling run in parallel with Rayon, and a model loads in about 30 ms.
- **Int8 models**: supports f32, f16 and int8 weights, and `quantize_int8()` turns an f32 model into a 4× smaller, faster one.
- **Load from anywhere**: from the hub or a path with `from_pretrained`, from in-memory bytes with `from_bytes` (for WASM or embedded models), or without copying from data you already own with `from_owned`, `from_borrowed` and `from_shared`.
- **Sparse models**: `SparseStaticModel` encodes queries and documents into sparse vectors over the vocabulary for lexical retrieval, as with [shimmer](https://huggingface.co/minishlab/shimmer).

<details>
<summary>Loading from bytes and quantizing</summary>

When there is no filesystem (WASM, embedded), load the model files from memory:

```rust
let model = StaticModel::from_bytes(
    include_bytes!("path/to/tokenizer.json").as_ref(),
    include_bytes!("path/to/model.safetensors").as_ref(),
    include_bytes!("path/to/config.json").as_ref(),
    None, // normalize: None reads the value from config.json
)?;
```

Quantize an f32 model to int8 at load time:

```rust
let model = StaticModel::from_pretrained("minishlab/blink-8M", None, None, None)?.quantize_int8();
```

The int8 model keeps one scale per column and a power-of-two scale per row, and its outputs stay above 0.9997 cosine similarity to the f32 model.

</details>

### Sparse models

Sparse models such as [shimmer](https://huggingface.co/minishlab/shimmer) give every token a sparse code over the vocabulary. A document is the pooled codes of its tokens, normalized by its length and saturated as in BM25. A query only activates its own tokens. Both come out as the rows of a CSR matrix, and the score of a document for a query is the dot product of their rows.

`from_pretrained` loads a sparse model, and its encoding parameters from its `config.json`:

```rust
use model2vec_rs::sparse::SparseStaticModel;

let model = SparseStaticModel::from_pretrained("minishlab/shimmer", None, None)?;
let config = model.config().unwrap();

let queries = model.encode_query(&["how fast are static embeddings?"], config.max_length, config.norm_coefficient)?;
let documents = model.encode_document(
    &["Static embeddings encode text without a neural network.", "It's dangerous to go alone!"],
    config.max_length,
    config.k1,
    config.length_exponent,
    config.pool_exponent,
)?;
```

`queries` and `documents` are `SparseRows`, with the `indptr`, `indices` and `data` of a CSR matrix. In Python, the parameters default to the ones in the config, and the encoders return `(data, indices, indptr)` tuples that SciPy reads without copying:

```python
from scipy.sparse import csr_matrix
from model2vec_rs import SparseStaticModel

model = SparseStaticModel.from_pretrained("minishlab/shimmer")

query = model.encode_query("how fast are static embeddings?")
documents = model.encode_document(
    ["Static embeddings encode text without a neural network.", "It's dangerous to go alone!"]
)
scores = csr_matrix(documents, shape=(2, model.dim)) @ csr_matrix(query, shape=(1, model.dim)).T
```

`from_csr` (Rust) and `from_arrays` (Python) build a model from CSR arrays you have already loaded; their encoders then need the parameters passed explicitly.

### Feature flags

- `default`: native build with `fancy-regex` tokenization and HuggingFace hub downloads
- `cli`: the command-line tool
- `fancy-regex`: the tokenizer regex backend for native builds
- `local-only`: no hub downloads, only local paths or `from_bytes`
- `wasm`: a minimal WebAssembly build that loads models with `from_bytes`

```bash
# native local-only build
cargo build --no-default-features --features fancy-regex,local-only

# wasm (requires the getrandom backend config)
RUSTFLAGS='--cfg getrandom_backend="wasm_js"' \
cargo check --no-default-features --features wasm --target wasm32-unknown-unknown
```

## Models

Any Model2Vec model works. These are our best ones, all on the HuggingFace hub ([dense](https://huggingface.co/collections/minishlab/blink) and [sparse](https://huggingface.co/collections/minishlab/shimmer)):

| Model                                                                             | Language     | Base model                                                                        | Params | Task             |
|-----------------------------------------------------------------------------------|--------------|-----------------------------------------------------------------------------------|--------|------------------|
| [blink-8M](https://huggingface.co/minishlab/blink-8M)                             | English      | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)                  | 7.7M   | General          |
| [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | Multilingual | [bge-m3](https://huggingface.co/BAAI/bge-m3)                                      | 64M    | General          |
| [blink-code-16M](https://huggingface.co/minishlab/blink-code-16M)                 | Code         | [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed)                    | 16M    | Code             |
| [shimmer](https://huggingface.co/minishlab/shimmer)                               | English      | [blink-8M](https://huggingface.co/minishlab/blink-8M)                             | 76k    | Sparse retrieval |
| [shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual)     | Multilingual | [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | 3.0M   | Sparse retrieval |

## Performance

We encoded the same 666,808 Wikipedia paragraphs with [blink-8M](https://huggingface.co/minishlab/blink-8M) in Rust and in Python `model2vec`, on an Apple M3 Pro:

| Implementation | Single thread      | All cores          | Model load |
| -------------- | ------------------ | ------------------ | ---------- |
| **Rust**       | 1.13M texts/second | 4.93M texts/second | 30 ms      |
| **Python**     | 45K texts/second   | 134K texts/second  | 464 ms     |
| **Speedup**    | **25.4×**          | **36.9×**          | **15.5×**  |

With int8 models the speedup is larger:

<div align="center">
  <img width="85%" alt="model2vec-rs speedup over Python model2vec" src="assets/images/speedup.png">
</div>

See the [benchmarks README](benches/README.md#comparing-with-python-model2vec) for the setup and how to reproduce these numbers.

## License

MIT

## Citing

If you use Model2Vec in your research, please cite the following:

```bibtex
@software{minishlab2024model2vec,
  author       = {Stephan Tulkens and {van Dongen}, Thomas},
  title        = {Model2Vec: Fast State-of-the-Art Static Embeddings},
  year         = {2024},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.17270888},
  url          = {https://github.com/MinishLab/model2vec},
  license      = {MIT}
}
```
