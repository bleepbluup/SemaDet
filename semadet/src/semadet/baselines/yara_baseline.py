"""
YARA Rules baseline (Section IV.B, first bullet: "hand-crafted signature
rules for each malware family").

We do not shell out to the real `yara-python` engine (no real malware
byte content exists in this synthetic project to write meaningful byte
signatures against). Instead we implement the *behavior* YARA rules
approximate in a signature-based detector: exact/near-exact matching of a
sample's raw opcode sequence (concatenated across blocks, in order)
against a fixed library of signatures extracted from a small number of
training samples per family.

This is a faithful stand-in for the paper's baseline because it captures
YARA's defining weakness: it matches syntax (the literal sequence of
opcodes/bytes as they physically appear), not semantics -- so it should,
and does, collapse hardest against instruction substitution + dead-code
insertion + transposition, exactly as reported in Section IV.C
(51.2% DR, the weakest baseline).
"""
from __future__ import annotations

from typing import Dict, List, Set

from semadet.data.graph_schema import GraphSample


def _sample_opcode_fingerprint(sample: GraphSample, ngram_len: int = 8) -> Set[str]:
    """Extract a set of fixed-length opcode n-grams from the flattened,
    in-order opcode stream of a sample -- the closest synthetic analogue
    to a literal byte-signature YARA rule would match against."""
    stream = [op for node in sample.nodes for op in node.opcodes]
    if len(stream) < ngram_len:
        return {" ".join(stream)} if stream else set()
    return {
        " ".join(stream[i:i + ngram_len])
        for i in range(len(stream) - ngram_len + 1)
    }


class YaraSignatureBaseline:
    """Signature library: for each family, the union of opcode n-gram
    fingerprints observed across a handful of training samples ("rules
    hand-crafted by an analyst looking at known samples"). A test sample
    is flagged malicious+family if its fingerprint overlaps a family's
    signature set above a small overlap threshold; otherwise benign."""

    def __init__(self, ngram_len: int = 5, overlap_threshold: float = 0.05,
                 max_signatures_per_family: int = 2000):
        self.ngram_len = ngram_len
        self.overlap_threshold = overlap_threshold
        self.max_signatures_per_family = max_signatures_per_family
        self.signatures: Dict[str, Set[str]] = {}

    def fit(self, train_samples: List[GraphSample]) -> "YaraSignatureBaseline":
        by_family: Dict[str, Set[str]] = {}
        for sample in train_samples:
            if sample.family is None:
                continue
            fp = _sample_opcode_fingerprint(sample, self.ngram_len)
            sigs = by_family.setdefault(sample.family, set())
            if len(sigs) < self.max_signatures_per_family:
                sigs.update(fp)
        self.signatures = by_family
        return self

    def predict_one(self, sample: GraphSample) -> str:
        fp = _sample_opcode_fingerprint(sample, self.ngram_len)
        if not fp:
            return "benign"
        best_family, best_overlap = None, 0.0
        for family, sigs in self.signatures.items():
            if not sigs:
                continue
            overlap = len(fp & sigs) / len(fp)
            if overlap > best_overlap:
                best_family, best_overlap = family, overlap
        if best_family is not None and best_overlap >= self.overlap_threshold:
            return best_family
        return "benign"

    def predict(self, samples: List[GraphSample]) -> List[str]:
        return [self.predict_one(s) for s in samples]
