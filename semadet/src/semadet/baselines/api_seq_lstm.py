"""
API Sequence + LSTM baseline (Section IV.B, third bullet):

    "dynamic API call sequence with LSTM classifier [Maniriho et al., 7]"

The referenced MalSPM work performs *dynamic* sandbox tracing to obtain
the API call sequence. Since this project only has statically extracted
CFGs available (no execution/sandbox component), we approximate a
"linearized" API call sequence by walking the CFG in a fixed traversal
order (breadth-first from the entry block) and concatenating each
visited block's API calls -- a static approximation of the trace a
dynamic analyzer would observe along the most likely execution path.
This is documented explicitly here and in the accompanying Word
documentation as a modeling simplification.

Architecture: an embedding layer over the API vocabulary + a
single-layer LSTM + a linear classification head, trained end-to-end,
which mirrors the paper's baseline description ("LSTM classifier") at
a level of architectural fidelity appropriate for a course-project-scale
reproduction.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from semadet import config
from semadet.data.graph_schema import GraphSample
from semadet.training.engine import compute_class_weights

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
# NOTE: kept deliberately close to the observed API-sequence length
# distribution of this dataset (typically 0-20 tokens per sample after
# BFS linearization). A much larger MAX_SEQ_LEN would pad most sequences
# with many trailing zero-embedding timesteps, which empirically drove the
# vanilla LSTM's final hidden state toward a content-independent fixed
# point and collapsed the classifier to majority-class prediction.
MAX_SEQ_LEN = 24


def linearize_api_sequence(sample: GraphSample) -> List[str]:
    """BFS traversal of the CFG from block 0, concatenating each visited
    block's API calls -- a static stand-in for a dynamic execution trace
    (see module docstring)."""
    if not sample.nodes:
        return []
    adjacency: Dict[int, List[int]] = {n.id: [] for n in sample.nodes}
    for a, b in sample.edges:
        if a in adjacency:
            adjacency[a].append(b)

    visited = set()
    order = []
    queue = deque([sample.nodes[0].id])
    node_by_id = {n.id: n for n in sample.nodes}
    while queue:
        nid = queue.popleft()
        if nid in visited or nid not in node_by_id:
            continue
        visited.add(nid)
        order.append(nid)
        for nxt in adjacency.get(nid, []):
            if nxt not in visited:
                queue.append(nxt)

    seq = []
    for nid in order:
        seq.extend(node_by_id[nid].api_calls)
    return seq[:MAX_SEQ_LEN]


def build_vocab(samples: List[GraphSample]) -> Dict[str, int]:
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for sample in samples:
        for api in linearize_api_sequence(sample):
            if api not in vocab:
                vocab[api] = len(vocab)
    return vocab


def encode_sequence(seq: List[str], vocab: Dict[str, int], max_len: int = MAX_SEQ_LEN) -> np.ndarray:
    ids = [vocab.get(api, vocab[UNK_TOKEN]) for api in seq[:max_len]]
    ids += [vocab[PAD_TOKEN]] * (max_len - len(ids))
    return np.array(ids, dtype=np.int64)


class ApiSeqLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 128,
                 num_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        h_last = h_n[-1]
        return self.classifier(h_last)


class ApiSeqLSTMBaseline:
    """Thin sklearn-style wrapper around `ApiSeqLSTM` for consistency
    with the other baseline classes' `.fit()` / `.predict()` interface."""

    def __init__(self, epochs: int = 40, lr: float = 3e-3, batch_size: int = 32, device: str = "cpu"):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device
        self.vocab: Dict[str, int] = {}
        self.model: ApiSeqLSTM = None

    def fit(self, samples: List[GraphSample], labels: List[int]) -> "ApiSeqLSTMBaseline":
        self.vocab = build_vocab(samples)
        self.model = ApiSeqLSTM(vocab_size=len(self.vocab)).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        X = np.stack([encode_sequence(linearize_api_sequence(s), self.vocab) for s in samples])
        y = np.array(labels, dtype=np.int64)
        class_weights = compute_class_weights(list(y), config.NUM_CLASSES, device=self.device)

        n = len(X)
        for epoch in range(self.epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb = torch.tensor(X[idx], dtype=torch.long, device=self.device)
                yb = torch.tensor(y[idx], dtype=torch.long, device=self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = F.cross_entropy(logits, yb, weight=class_weights)
                loss.backward()
                optimizer.step()
        return self

    @torch.no_grad()
    def predict(self, samples: List[GraphSample]) -> np.ndarray:
        self.model.eval()
        X = np.stack([encode_sequence(linearize_api_sequence(s), self.vocab) for s in samples])
        xb = torch.tensor(X, dtype=torch.long, device=self.device)
        logits = self.model(xb)
        return logits.argmax(dim=-1).cpu().numpy()
