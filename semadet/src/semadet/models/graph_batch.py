"""
Lightweight graph batching utility (disjoint union of graphs), replacing
the batching functionality `torch_geometric.data.Batch` would otherwise
provide.

Batching by disjoint union is the standard trick for running GNNs over a
mini-batch of variable-sized graphs on GPU/CPU tensors: node feature
matrices are stacked, edge indices are offset by each graph's cumulative
node count, and a `batch_index` vector records which graph each node
belongs to (used by `global_mean_pool` for per-graph pooling).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch


@dataclass
class BatchedGraph:
    x: torch.Tensor            # [N_total, D] node features
    edge_index: torch.Tensor   # [2, E_total] edges (global indices)
    batch_index: torch.Tensor  # [N_total] graph id per node
    num_graphs: int
    y: torch.Tensor = None     # [num_graphs] labels (optional, for training)

    def to(self, device: str) -> "BatchedGraph":
        return BatchedGraph(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            batch_index=self.batch_index.to(device),
            num_graphs=self.num_graphs,
            y=self.y.to(device) if self.y is not None else None,
        )


def collate_graphs(
    node_features_list: Sequence[np.ndarray],
    edge_index_list: Sequence[np.ndarray],
    labels: Sequence[int] = None,
) -> BatchedGraph:
    """Disjoint-union batching of a list of (node_features, edge_index)
    pairs, as produced by `NodeFeatureBuilder.transform_graph`.

    Empty graphs (0 nodes) are given a single zero-vector placeholder node
    with no edges, so pooling/batching never divides by zero -- this can
    happen for degenerate/edge-case synthetic samples.
    """
    xs, edges, batch_ids = [], [], []
    offset = 0
    for gid, (feats, eidx) in enumerate(zip(node_features_list, edge_index_list)):
        n = feats.shape[0]
        if n == 0:
            dim = feats.shape[1] if feats.ndim == 2 else 1
            feats = np.zeros((1, dim), dtype=np.float32)
            eidx = np.zeros((2, 0), dtype=np.int64)
            n = 1
        xs.append(feats)
        if eidx.shape[1] > 0:
            edges.append(eidx + offset)
        batch_ids.append(np.full(n, gid, dtype=np.int64))
        offset += n

    x = torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float32)
    if edges:
        edge_index = torch.tensor(np.concatenate(edges, axis=1), dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    batch_index = torch.tensor(np.concatenate(batch_ids), dtype=torch.long)

    y = None
    if labels is not None:
        y = torch.tensor(list(labels), dtype=torch.long)

    return BatchedGraph(
        x=x, edge_index=edge_index, batch_index=batch_index,
        num_graphs=len(node_features_list), y=y,
    )
