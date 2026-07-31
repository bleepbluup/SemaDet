"""
Pure-PyTorch Graph Isomorphism Network (GIN) building blocks.

This module intentionally avoids a dependency on `torch_geometric` (whose
binary wheels are version/CUDA-pinned and frequently fail to install in
constrained environments) and instead implements GIN message passing
directly using sparse `index_add_` scatter operations, batched via the
lightweight `BatchedGraph` container defined in `graph_batch.py`.

The math implemented here follows Algorithm 1 in the paper exactly:

    For each layer l = 1..4:
      h_v^(l) = MLP^(l)( (1+eps)*h_v^(l-1) + SUM_{u in N(v)} h_u^(l-1) )
    h_G = MEAN_POOL( { h_v^(4) : v in V } )
    y_hat = Softmax( Linear(h_G) )

which is precisely the GIN aggregation rule from Xu et al. [12]
("How Powerful are Graph Neural Networks?", ICLR 2019), the architecture
choice justified in Section III.C for its theoretical expressiveness in
distinguishing non-isomorphic graphs -- exactly the property needed to
tell apart metamorphic variants whose CFGs are structurally similar but
semantically distinct (per the ablation discussion in Sec V.A).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Sum rows of `src` [E, D] into `dim_size` output rows according to
    `index` [E], i.e. `out[i] = sum(src[j] for j where index[j] == i)`.

    This is the "SUM_{u in N(v)}" neighborhood aggregation in Algorithm 1,
    implemented without torch_geometric/torch_scatter as a plain
    `index_add_` (a standard, dependency-free scatter-sum pattern)."""
    out = torch.zeros((dim_size, src.shape[1]), dtype=src.dtype, device=src.device)
    out.index_add_(0, index, src)
    return out


class GINLayer(nn.Module):
    """One GIN message-passing layer.

    h_v' = MLP( (1+eps)*h_v + sum_{u in N(v)} h_u )

    followed by BatchNorm + ReLU + Dropout, as specified in Section III.C:
    "Each MLP layer uses ReLU activation with batch normalization. Dropout
    (p=0.3) is applied after each message-passing layer."
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3, eps_init: float = 0.0):
        super().__init__()
        hidden = max(out_dim, in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.eps = nn.Parameter(torch.tensor(eps_init, dtype=torch.float32))
        self.bn = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        h: [N, in_dim] node features (batched across graphs; graphs are
           disjoint-unioned so message passing never crosses a graph
           boundary -- see `graph_batch.BatchedGraph`).
        edge_index: [2, E] directed edges (src -> dst) in the disjoint
           union's global node indexing.
        """
        num_nodes = h.shape[0]
        if edge_index.shape[1] == 0:
            neighbor_sum = torch.zeros_like(h)
        else:
            src, dst = edge_index[0], edge_index[1]
            # Message passing per Algorithm 1 sums over N(v) = in-neighbors
            # of v along directed control-transfer edges.
            neighbor_sum = scatter_sum(h[src], dst, num_nodes)

        agg = (1.0 + self.eps) * h + neighbor_sum
        out = self.mlp(agg)
        if out.shape[0] > 1:
            out = self.bn(out)
        out = F.relu(out)
        out = self.dropout(out)
        return out


def global_mean_pool(h: torch.Tensor, batch_index: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """MEAN_POOL over each graph's node embeddings.

    h: [N_total, D] node embeddings from the disjoint union of a batch of
       graphs.
    batch_index: [N_total] graph id (0..num_graphs-1) each node belongs to.
    Returns: [num_graphs, D] graph-level embeddings h_G.
    """
    sums = scatter_sum(h, batch_index, num_graphs)
    counts = scatter_sum(torch.ones((h.shape[0], 1), device=h.device), batch_index, num_graphs)
    counts = counts.clamp(min=1.0)
    return sums / counts
