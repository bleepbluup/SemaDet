"""
Similarity-Based Variant Attribution (Section III.D).

    "Beyond binary classification, SemaDet supports variant attribution:
    given an unknown sample, it computes the cosine similarity between the
    sample's graph embedding h_G and the centroid embeddings of all known
    malware family clusters in the training set. Samples exceeding a
    similarity threshold tau = 0.82 are attributed to the nearest family."

This module operates purely on the pooled graph embeddings h_G produced by
`SemaDetGNN.encode(...)` (or `.forward(..., return_embedding=True)`) -- it
has no knowledge of the GNN's internals, matching the paper's description
of attribution as a downstream, post-hoc step layered on top of the
classifier's learned representation space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from semadet import config


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class AttributionResult:
    predicted_family: Optional[str]
    best_similarity: float
    similarities: Dict[str, float]
    attributed: bool  # True iff best_similarity >= threshold


class VariantAttributor:
    """Computes family centroid embeddings from labeled training
    embeddings, then attributes unknown-sample embeddings to the nearest
    family centroid if the cosine similarity exceeds `threshold`."""

    def __init__(self, threshold: float = config.ATTRIBUTION_SIMILARITY_THRESHOLD):
        self.threshold = threshold
        self.centroids: Dict[str, np.ndarray] = {}

    def fit(self, embeddings: np.ndarray, labels: List[str]) -> "VariantAttributor":
        """embeddings: [N, D] graph embeddings h_G for training samples.
        labels: family name per sample (only malware families are used to
        build centroids; benign samples are excluded, matching the
        paper's "malware family clusters" framing in Sec III.D)."""
        by_family: Dict[str, List[np.ndarray]] = {}
        for emb, label in zip(embeddings, labels):
            if label == config.BENIGN_LABEL:
                continue
            by_family.setdefault(label, []).append(emb)

        self.centroids = {
            family: np.mean(np.stack(embs), axis=0)
            for family, embs in by_family.items()
        }
        return self

    def attribute(self, embedding: np.ndarray) -> AttributionResult:
        sims = {
            family: cosine_similarity(embedding, centroid)
            for family, centroid in self.centroids.items()
        }
        if not sims:
            return AttributionResult(None, 0.0, {}, False)

        best_family = max(sims, key=sims.get)
        best_sim = sims[best_family]
        attributed = best_sim >= self.threshold
        return AttributionResult(
            predicted_family=best_family if attributed else None,
            best_similarity=best_sim,
            similarities=sims,
            attributed=attributed,
        )

    def attribute_batch(self, embeddings: np.ndarray) -> List[AttributionResult]:
        return [self.attribute(e) for e in embeddings]
