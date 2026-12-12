"""Save a small sparse model with Python model2vec, and its query and document outputs, as test fixtures.

Run from the repository root with:

    uv run --no-project --with "model2vec[sparse]" python scripts/make_sparse_fixture.py
"""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from model2vec.sparse import SparseStaticModel

FIXTURES = Path("tests/fixtures")
SOURCE_TOKENIZER = FIXTURES / "test-model-float32" / "tokenizer.json"
MODEL_DIR = FIXTURES / "test-model-sparse"
OUTPUTS = FIXTURES / "sparse_outputs.json"
VOCAB_SIZE = 2000

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "the the the of of and",
    "",
    "Crème brûlée, naïve café!",
    "zyxwvut qqq unknownword",
    "?",
    " ".join(["there were many people in the city during the war"] * 8),
]


def small_tokenizer() -> Tokenizer:
    tokenizer = json.loads(SOURCE_TOKENIZER.read_text(encoding="utf-8"))
    vocab = tokenizer["model"]["vocab"]
    tokenizer["model"]["vocab"] = {token: index for token, index in vocab.items() if index < VOCAB_SIZE}
    return Tokenizer.from_str(json.dumps(tokenizer))


def random_codes(rng: np.random.Generator) -> csr_matrix:
    rows, cols, values = [], [], []
    for row in range(VOCAB_SIZE):
        if rng.random() < 0.9:
            rows.append(row)
            cols.append(row)
            values.append(rng.uniform(0.05, 3.0))
        for col in rng.choice(VOCAB_SIZE, size=rng.integers(0, 4), replace=False):
            if col != row:
                rows.append(row)
                cols.append(int(col))
                values.append(rng.uniform(0.01, 2.0))
    return csr_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)), shape=(VOCAB_SIZE, VOCAB_SIZE), dtype=np.float32
    )


def csr_json(matrix: csr_matrix) -> dict:
    matrix = csr_matrix(matrix)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return {
        "indptr": matrix.indptr.tolist(),
        "indices": matrix.indices.tolist(),
        "data": matrix.data.astype(np.float32).tolist(),
    }


def main() -> None:
    model = SparseStaticModel(
        random_codes(np.random.default_rng(0)),
        small_tokenizer(),
        max_length=24,
        k1=1.2,
        norm_coefficient=1.5,
        length_exponent=0.4,
    )
    model.save_pretrained(MODEL_DIR)
    model = SparseStaticModel.from_pretrained(MODEL_DIR, force_download=False)
    outputs = {
        "texts": TEXTS,
        "queries": csr_json(model.encode_query(TEXTS)),
        "documents": csr_json(model.encode_document(TEXTS)),
    }
    OUTPUTS.write_text(json.dumps(outputs) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
