"""
API Embedding Encoder (Section III.B, "API Embedding Encoder").

    "System calls within each block are embedded using a Word2Vec model
    trained on a corpus of 50,000 benign and malicious PE files. Each
    block's API set is represented as the mean of its member API
    embeddings (dimension 128). This captures the semantic role of the
    block in terms of OS-level capability."

Implementation notes
---------------------
* We train a `gensim.models.Word2Vec` (skip-gram) model directly on the
  training corpus available to this project: the sequence of API calls
  made by each *sample* (concatenated across its basic blocks, in CFG node
  order) is treated as one Word2Vec "sentence" -- API calls that tend to
  co-occur within the same malware/benign sample's control flow end up
  with similar embeddings, which is the intended semantic signal (this
  substitutes for the paper's 50,000-file external corpus, unavailable
  here).
* A block with no API calls is embedded as a zero vector (no OS-level
  capability signal for that block).
* Unknown APIs (not seen during Word2Vec training) fall back to a zero
  vector as well, so encoding never raises at inference time.
"""
from __future__ import annotations

import pickle
from typing import List

import numpy as np
from gensim.models import Word2Vec

from semadet import config
from semadet.data.graph_schema import CFGNode, GraphSample


class ApiEmbeddingEncoder:
    """Word2Vec-based mean-pooled API embedding encoder."""

    def __init__(self, dim: int = config.API_EMBEDDING_DIM, window: int = 5,
                 min_count: int = 1, seed: int = config.DEFAULT_SEED):
        self.dim = dim
        self.window = window
        self.min_count = min_count
        self.seed = seed
        self.model: Word2Vec = None
        self._fitted = False

    def fit(self, samples: List[GraphSample]) -> "ApiEmbeddingEncoder":
        sentences = []
        for s in samples:
            seq = [api for n in s.nodes for api in n.api_calls]
            if seq:
                sentences.append(seq)
        if not sentences:
            sentences = [["__PAD__"]]

        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.dim,
            window=self.window,
            min_count=self.min_count,
            sg=1,  # skip-gram, as is standard for small API vocabularies
            seed=self.seed,
            workers=1,
            epochs=20,
        )
        self._fitted = True
        return self

    def _api_vector(self, api: str) -> np.ndarray:
        if self.model is not None and api in self.model.wv:
            return self.model.wv[api].astype(np.float32)
        return np.zeros(self.dim, dtype=np.float32)

    def transform_node(self, node: CFGNode) -> np.ndarray:
        assert self._fitted, "Call .fit() before .transform_node()"
        if not node.api_calls:
            return np.zeros(self.dim, dtype=np.float32)
        vecs = [self._api_vector(api) for api in node.api_calls]
        return np.mean(vecs, axis=0).astype(np.float32)

    def transform_graph(self, sample: GraphSample) -> np.ndarray:
        if not sample.nodes:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.transform_node(n) for n in sample.nodes])

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "ApiEmbeddingEncoder":
        with open(path, "rb") as fh:
            return pickle.load(fh)
