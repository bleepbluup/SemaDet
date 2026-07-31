"""
Opcode Frequency + SVM baseline (Section IV.B, second bullet):

    "opcode frequency histogram with RBF-kernel SVM [Santos et al., 14]"

Santos et al. [14] represent an executable as a histogram over the opcode
vocabulary (a simple bag-of-opcodes, no n-grams, no control-flow
structure, no API semantics) and classify with an RBF-kernel SVM. This is
a strictly weaker representation than SemaDet's opcode n-gram + API
embedding + graph topology features, which is precisely the point of
including it as a baseline -- it should be beaten substantially by
SemaDet but should still comfortably beat pure byte-signature matching
(YARA), consistent with Table I (63.7% DR vs 51.2% for YARA).
"""
from __future__ import annotations

from typing import List

import numpy as np
from sklearn.svm import SVC

from semadet.data.graph_schema import GraphSample
from semadet.data.opcode_vocab import PCODE_OPCODES


_OPCODE_INDEX = {op: i for i, op in enumerate(sorted(set(PCODE_OPCODES)))}


def sample_to_opcode_histogram(sample: GraphSample) -> np.ndarray:
    hist = np.zeros(len(_OPCODE_INDEX), dtype=np.float32)
    total = 0
    for node in sample.nodes:
        for op in node.opcodes:
            idx = _OPCODE_INDEX.get(op)
            if idx is not None:
                hist[idx] += 1
                total += 1
    if total > 0:
        hist /= total  # normalized frequency histogram
    return hist


class OpcodeFreqSVMBaseline:
    def __init__(self, C: float = 4.0, gamma: str = "scale"):
        self.model = SVC(C=C, kernel="rbf", gamma=gamma, probability=True,
                          class_weight="balanced")

    def _featurize(self, samples: List[GraphSample]) -> np.ndarray:
        return np.stack([sample_to_opcode_histogram(s) for s in samples])

    def fit(self, samples: List[GraphSample], labels: List[str]) -> "OpcodeFreqSVMBaseline":
        X = self._featurize(samples)
        self.model.fit(X, labels)
        return self

    def predict(self, samples: List[GraphSample]) -> List[str]:
        X = self._featurize(samples)
        return list(self.model.predict(X))
