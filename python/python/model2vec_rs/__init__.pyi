import os
from collections.abc import Sequence
from typing import Literal, overload

import numpy as np
import numpy.typing as npt

__version__: str

class StaticModel:
    @staticmethod
    def from_pretrained(
        path: str | os.PathLike[str],
        token: str | None = None,
        normalize: bool | None = None,
        subfolder: str | None = None,
        max_length: int | None = ...,
    ) -> StaticModel: ...
    @staticmethod
    def from_arrays(
        tokenizer: str,
        embeddings: npt.NDArray[np.float32] | npt.NDArray[np.int8],
        normalize: bool = False,
        weights: npt.NDArray[np.float32] | None = None,
        token_mapping: npt.NDArray[np.int64] | None = None,
        max_length: int | None = 512,
    ) -> StaticModel:
        """Build a model from in-memory data.

        `embeddings` and `weights` are copied, unless they are C-contiguous arrays over memory that cannot be
        written to, such as `np.frombuffer(bytes)`, `np.load(..., mmap_mode="r")`, or the `embeddings` and
        `weights` of another model: those are shared with the model instead. `token_mapping` is always copied.
        """
    @overload
    def encode(
        self,
        sentences: str,
        max_length: int | None = ...,
        batch_size: int | None = None,
        normalize: bool | None = None,
    ) -> npt.NDArray[np.float32]: ...
    @overload
    def encode(
        self,
        sentences: Sequence[str],
        max_length: int | None = ...,
        batch_size: int | None = None,
        normalize: bool | None = None,
    ) -> npt.NDArray[np.float32]: ...
    @property
    def tokenizer(self) -> Tokenizer:
        """The model's tokenizer, which shares its state with the model."""
    @property
    def dim(self) -> int: ...
    @property
    def normalize(self) -> bool: ...
    @property
    def max_length(self) -> int | None: ...
    @property
    def embeddings(self) -> npt.NDArray[np.float32] | npt.NDArray[np.int8] | None:
        """The embedding table of a model built with `from_arrays`, as a read-only array over the model's memory.

        None for a model loaded with `from_pretrained`.
        """
    @property
    def weights(self) -> npt.NDArray[np.float32] | None:
        """The token weights of a model built with `from_arrays`, as a read-only array over the model's memory.

        None if the model has no weights or was loaded with `from_pretrained`.
        """

class Tokenizer:
    @staticmethod
    def from_str(tokenizer: str) -> Tokenizer:
        """Load a tokenizer from a `tokenizer.json` string."""
    @staticmethod
    def from_file(path: str | os.PathLike[str]) -> Tokenizer:
        """Load a tokenizer from a `tokenizer.json` file."""
    def tokenize(
        self, sentences: str | Sequence[str], max_length: int | None = None
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
        """Tokenize one or more sentences into flat token IDs and offsets.

        With a `max_length`, each sentence is first cut to its first `max_length * median_token_length`
        characters, whitespace included, and its token IDs are then cut to the first `max_length`. The character
        cut can leave fewer than `max_length` IDs, or none: a sentence that starts with that many spaces gives no
        IDs, even if words follow. With `max_length=None`, neither cut is made.

        Special tokens such as `[CLS]` and `[SEP]` are not added around the sentence, but special tokens written
        in the sentence itself are kept as their IDs. Only the unk token is removed.

        The IDs of sentence `i` are `ids[offsets[i]:offsets[i + 1]]`, and `offsets` has `len(sentences) + 1` entries.
        """
    @property
    def median_token_length(self) -> int:
        """Median char length of the vocabulary's tokens.

        With a `max_length`, sentences are cut to `max_length` times this many characters before tokenizing.
        """
    @property
    def unk_token_id(self) -> int | None:
        """The ID of the unk token, which is left out of the token IDs, or None if there is none."""
    @property
    def vocab_size(self) -> int:
        """One past the largest token ID the tokenizer can produce."""
    @property
    def backend(self) -> Literal["wordpiece", "unigram", "tokenizers"]:
        """Which implementation the tokenizer uses.

        "wordpiece" or "unigram" for the custom WordPiece tokenizer or Unigram model, or "tokenizers" for the
        `tokenizers` crate.
        """
