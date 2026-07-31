"""
SemaDetGNN: the full 4-layer GIN classifier from Section III.C /
Algorithm 1.

    Input: CFG G = (V, E), node features X
    For each layer l = 1..4:
      h_v^(l) = MLP^(l)( (1+eps)*h_v^(l-1) + SUM_{u in N(v)} h_u^(l-1) )
    h_G = MEAN_POOL( { h_v^(4) : v in V } )
    y_hat = Softmax( Linear(h_G) )

The output layer produces a probability distribution over K malware
family classes plus one benign class (Sec III.C, final paragraph) --
`num_classes = len(semadet.config.ALL_CLASSES) = 4` (benign + 3 families).

`forward(..., return_embedding=True)` additionally exposes h_G, the
pooled graph embedding consumed by the variant-attribution module
(Section III.D) and by the ablation study (Section IV.D) for computing
family centroids / cosine similarity.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from semadet import config
from semadet.models.gin_layers import GINLayer, global_mean_pool
from semadet.models.graph_batch import BatchedGraph


class SemaDetGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = config.GNN_HIDDEN_DIM,
        num_layers: int = config.GNN_NUM_LAYERS,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = config.GNN_DROPOUT,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        self.layers = nn.ModuleList([
            GINLayer(hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def encode(self, batch: BatchedGraph) -> torch.Tensor:
        """Runs the 4-layer GIN message passing + mean pooling and
        returns the graph-level embedding h_G [num_graphs, hidden_dim]."""
        h = self.input_proj(batch.x)
        for layer in self.layers:
            h = layer(h, batch.edge_index)
        h_g = global_mean_pool(h, batch.batch_index, batch.num_graphs)
        return h_g

    def forward(
        self, batch: BatchedGraph, return_embedding: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_g = self.encode(batch)
        logits = self.classifier(h_g)
        if return_embedding:
            return logits, h_g
        return logits, None

    def predict_proba(self, batch: BatchedGraph) -> torch.Tensor:
        logits, _ = self.forward(batch)
        return F.softmax(logits, dim=-1)
