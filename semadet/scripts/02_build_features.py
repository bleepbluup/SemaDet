#!/usr/bin/env python3
"""
Stage 2: Fit the semantic feature encoders (opcode n-gram TF-IDF + API
Word2Vec, Section III.B) on the TRAINING split only, then transform every
sample (train/val/test) into cached node-feature / edge-index `.npz`
files for fast reuse during GNN training and evaluation.

Usage:
    python scripts/02_build_features.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from semadet import config
from semadet.data.feature_cache import build_and_cache_features
from semadet.data.graph_schema import GraphSample
from semadet.features.node_feature_builder import NodeFeatureBuilder


def load_split(splits_dir, raw_dir, split_name):
    import json
    with open(os.path.join(splits_dir, f"{split_name}.json")) as fh:
        sample_ids = json.load(fh)
    return [GraphSample.load(os.path.join(raw_dir, f"{sid}.json")) for sid in sample_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=os.path.join(config.DATA_DIR, "raw_graphs"))
    parser.add_argument("--splits-dir", default=os.path.join(config.DATA_DIR, "splits"))
    parser.add_argument("--cache-dir", default=os.path.join(config.DATA_DIR, "features"))
    parser.add_argument("--encoders-dir", default=os.path.join(config.ARTIFACTS_DIR, "encoders"))
    args = parser.parse_args()

    print("=== Stage 2: Semantic feature construction ===")
    train_samples = load_split(args.splits_dir, args.raw_dir, "train")
    val_samples = load_split(args.splits_dir, args.raw_dir, "val")
    test_samples = load_split(args.splits_dir, args.raw_dir, "test")

    print(f"Fitting OpcodeNgramEncoder (TF-IDF, dim={config.OPCODE_NGRAM_DIM}) "
          f"and ApiEmbeddingEncoder (Word2Vec, dim={config.API_EMBEDDING_DIM}) "
          f"on {len(train_samples)} training samples only...")
    builder = NodeFeatureBuilder.fit(train_samples)

    os.makedirs(args.encoders_dir, exist_ok=True)
    builder.save(
        os.path.join(args.encoders_dir, "opcode_ngram_encoder.pkl"),
        os.path.join(args.encoders_dir, "api_embedding_encoder.pkl"),
    )
    print(f"  saved encoders -> {args.encoders_dir}")

    for split_name, split_samples in [("train", train_samples), ("val", val_samples),
                                        ("test", test_samples)]:
        out_dir = os.path.join(args.cache_dir, split_name)
        build_and_cache_features(split_samples, builder, out_dir)
        print(f"  cached {len(split_samples)} feature tensors -> {out_dir}")

    print("\nStage 2 complete.")


if __name__ == "__main__":
    main()
