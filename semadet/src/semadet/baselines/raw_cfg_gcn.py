"""
Raw CFG + GCN baseline (Section IV.B, fourth bullet):

    "CFG with Graph Convolutional Network, no semantic node features"

This is the most important baseline for validating SemaDet's central
thesis (Sec III.B/V.A): that *semantic* node features (opcode n-grams +
API embeddings) -- not just graph topology -- drive detection
performance. It is also exactly the configuration the ablation study
(Section IV.D) converges to when both feature types are removed:

    "Removing both and relying solely on graph structure reduces DR to
    81.9% -- equivalent to Raw CFG+GCN"

We implement it by reusing the exact same `SemaDetGNN` architecture
(4-layer GIN message passing + mean pooling + linear classifier -- GIN
and GCN are both message-passing GNNs differing mainly in their
aggregation function, and the paper's ablation explicitly treats "GIN vs
GCN vs GraphSAGE" as a minor architectural variation on the same
underlying idea, Sec IV.D) but with node features reduced to a single
constant scalar (`[1.0]`) per node, i.e. *no* semantic content
whatsoever -- only graph structure (node count, edges, topology)
influences the prediction. This directly operationalizes "no semantic
node features."
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from semadet.data.graph_schema import GraphSample

STRUCTURE_ONLY_FEATURE_DIM = 1


def structural_only_features(sample: GraphSample) -> Tuple[np.ndarray, np.ndarray]:
    """Node features: constant [1.0] per node (structure only, no
    opcode/API semantics). Edge index: same CFG topology as SemaDet."""
    n = sample.num_nodes()
    x = np.ones((max(n, 1), STRUCTURE_ONLY_FEATURE_DIM), dtype=np.float32)
    if sample.edges:
        edge_index = np.array(sample.edges, dtype=np.int64).T
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    return x, edge_index


def build_structural_dataset(samples: List[GraphSample]):
    xs, edges = [], []
    for sample in samples:
        x, e = structural_only_features(sample)
        xs.append(x)
        edges.append(e)
    return xs, edges
