"""
Combines the opcode n-gram encoder and API embedding encoder into the
640-dimensional node feature vector described in Section III.B:

    "The concatenated node feature vector (dimension 640) is passed to the
    GNN as node input."

Also appends the scalar `block_size` feature mentioned in Section III.A
node attributes list ("Block size: instruction count as a scalar
feature"). NOTE: the paper states the concatenated *encoder output*
dimension is 640 (512 opcode n-gram + 128 API embedding); to stay
faithful to the reported architecture, `block_size` is folded in as a
640+1 = 641-dim vector consumed by the GNN's input projection layer,
documented explicitly here and in the accompanying Word documentation.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from semadet import config
from semadet.data.graph_schema import GraphSample
from semadet.features.api_embedding_encoder import ApiEmbeddingEncoder
from semadet.features.opcode_ngram_encoder import OpcodeNgramEncoder

# 512 (opcode n-gram) + 128 (API embedding) + 1 (block size scalar)
FULL_NODE_FEATURE_DIM = config.NODE_FEATURE_DIM + 1


class NodeFeatureBuilder:
    def __init__(self, opcode_encoder: OpcodeNgramEncoder, api_encoder: ApiEmbeddingEncoder):
        self.opcode_encoder = opcode_encoder
        self.api_encoder = api_encoder

    @classmethod
    def fit(cls, samples: List[GraphSample]) -> "NodeFeatureBuilder":
        opcode_encoder = OpcodeNgramEncoder().fit(samples)
        api_encoder = ApiEmbeddingEncoder().fit(samples)
        return cls(opcode_encoder, api_encoder)

    def transform_graph(self, sample: GraphSample) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (node_features [N, 641], edge_index [2, E])."""
        opcode_feats = self.opcode_encoder.transform_graph(sample)  # [N, 512]
        api_feats = self.api_encoder.transform_graph(sample)        # [N, 128]
        sizes = np.array([[n.block_size] for n in sample.nodes], dtype=np.float32)  # [N, 1]

        if sample.num_nodes() == 0:
            node_features = np.zeros((0, FULL_NODE_FEATURE_DIM), dtype=np.float32)
        else:
            node_features = np.concatenate([opcode_feats, api_feats, sizes], axis=1)

        if sample.edges:
            edge_index = np.array(sample.edges, dtype=np.int64).T  # [2, E]
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)

        return node_features.astype(np.float32), edge_index

    def save(self, opcode_path: str, api_path: str) -> None:
        self.opcode_encoder.save(opcode_path)
        self.api_encoder.save(api_path)

    @classmethod
    def load(cls, opcode_path: str, api_path: str) -> "NodeFeatureBuilder":
        return cls(
            OpcodeNgramEncoder.load(opcode_path),
            ApiEmbeddingEncoder.load(api_path),
        )
