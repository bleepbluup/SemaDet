"""
Opcode N-gram Encoder (Section III.B, "Opcode N-gram Encoder").

    "We extract 2-gram and 3-gram sequences of P-Code mnemonics from each
    basic block and represent them as TF-IDF weighted bag-of-n-grams
    vectors of dimension 512, fitted on the training corpus. This captures
    local sequential structure of computation while remaining invariant to
    operand-level changes."

Implementation notes
---------------------
* We treat each basic block's opcode list as a "document" and fit a
  `sklearn.feature_extraction.text.TfidfVectorizer` with
  `ngram_range=(2, 3)` and `max_features=512` on the *training* corpus
  only (fit_transform on train, transform on val/test) -- this mirrors the
  paper's explicit "fitted on the training corpus" statement and avoids
  test-set leakage into the vectorizer vocabulary.
* Because opcode mnemonics are whitespace-free tokens (`INT_ADD`,
  `CBRANCH`, ...), we join them with spaces so TfidfVectorizer's default
  whitespace tokenizer produces exactly one token per opcode, and n-grams
  are computed over the resulting token sequence.
"""
from __future__ import annotations

import pickle
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from semadet import config
from semadet.data.graph_schema import CFGNode, GraphSample


def _block_to_document(node: CFGNode) -> str:
    """Join a basic block's opcode mnemonics into a whitespace-delimited
    string so TfidfVectorizer's tokenizer treats each opcode as one token."""
    return " ".join(node.opcodes) if node.opcodes else "NOP"


class OpcodeNgramEncoder:
    """TF-IDF bag-of-n-grams encoder over P-Code opcode sequences."""

    def __init__(self, dim: int = config.OPCODE_NGRAM_DIM,
                 ngram_range=config.OPCODE_NGRAM_RANGE):
        self.dim = dim
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=dim,
            token_pattern=r"[A-Za-z0-9_]+",
            lowercase=False,
        )
        self._fitted = False

    def fit(self, samples: List[GraphSample]) -> "OpcodeNgramEncoder":
        docs = [_block_to_document(n) for s in samples for n in s.nodes]
        if not docs:
            docs = ["NOP"]
        self.vectorizer.fit(docs)
        self._fitted = True
        return self

    def transform_node(self, node: CFGNode) -> np.ndarray:
        assert self._fitted, "Call .fit() before .transform_node()"
        doc = _block_to_document(node)
        vec = self.vectorizer.transform([doc]).toarray()[0]
        # Pad to fixed `dim` in case the fitted vocabulary is smaller than
        # `max_features` (e.g. tiny synthetic corpora).
        if vec.shape[0] < self.dim:
            vec = np.pad(vec, (0, self.dim - vec.shape[0]))
        return vec.astype(np.float32)

    def transform_graph(self, sample: GraphSample) -> np.ndarray:
        """Returns an (num_nodes, dim) matrix of opcode n-gram features."""
        if not sample.nodes:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.transform_node(n) for n in sample.nodes])

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "OpcodeNgramEncoder":
        with open(path, "rb") as fh:
            return pickle.load(fh)
