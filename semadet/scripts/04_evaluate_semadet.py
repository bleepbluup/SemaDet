#!/usr/bin/env python3
"""
Stage 4: Evaluate the trained SemaDet GNN on the held-out test split,
reproducing Table I ("SemaDet (Ours)" row) and Table II (per-family DR)
from Section IV.C, and run variant attribution (Section III.D) on the
test set's malware samples.

Usage:
    python scripts/04_evaluate_semadet.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from semadet import config
from semadet.attribution.variant_attribution import VariantAttributor
from semadet.data.feature_cache import load_cached_features
from semadet.data.graph_schema import GraphSample
from semadet.features.node_feature_builder import FULL_NODE_FEATURE_DIM
from semadet.models.gin_classifier import SemaDetGNN
from semadet.training.engine import predict_all
from semadet.training.metrics import (
    compute_dr_fpr_f1,
    per_family_detection_rate,
    per_family_exact_accuracy,
)


def load_split(splits_dir, raw_dir, split_name):
    with open(os.path.join(splits_dir, f"{split_name}.json")) as fh:
        sample_ids = json.load(fh)
    return [GraphSample.load(os.path.join(raw_dir, f"{sid}.json")) for sid in sample_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=os.path.join(config.DATA_DIR, "raw_graphs"))
    parser.add_argument("--splits-dir", default=os.path.join(config.DATA_DIR, "splits"))
    parser.add_argument("--cache-dir", default=os.path.join(config.DATA_DIR, "features"))
    parser.add_argument("--model-path", default=os.path.join(config.ARTIFACTS_DIR, "semadet_gnn.pt"))
    parser.add_argument("--output", default=os.path.join(config.RESULTS_DIR, "semadet_test_results.json"))
    args = parser.parse_args()

    print("=== Stage 4: SemaDet evaluation on held-out test set ===")
    train_samples = load_split(args.splits_dir, args.raw_dir, "train")
    test_samples = load_split(args.splits_dir, args.raw_dir, "test")

    train_x, train_edges, train_y = load_cached_features(train_samples, os.path.join(args.cache_dir, "train"))
    test_x, test_edges, test_y = load_cached_features(test_samples, os.path.join(args.cache_dir, "test"))

    checkpoint = torch.load(args.model_path, map_location="cpu")
    model = SemaDetGNN(in_dim=checkpoint["in_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Loaded model from {args.model_path}. Running inference on {len(test_x)} test samples...")
    preds, probs, _ = predict_all(model, test_x, test_edges)
    y_true = np.array(test_y)

    metrics = compute_dr_fpr_f1(y_true, preds)
    per_family_dr = per_family_detection_rate(y_true, preds)
    per_family_exact = per_family_exact_accuracy(y_true, preds)

    print("\n--- Table I row: SemaDet (Ours) ---")
    print(f"  DR  = {metrics['DR']:.1f}%")
    print(f"  FPR = {metrics['FPR']:.1f}%")
    print(f"  F1  = {metrics['F1']:.3f}")

    print("\n--- Table II: per-family detection rate ---")
    for family, dr in per_family_dr.items():
        print(f"  {family:20s} binary-DR={dr:.1f}%   exact-class-acc={per_family_exact[family]:.1f}%")

    # --- Variant attribution (Section III.D) ---
    print("\n--- Variant attribution (test malware samples) ---")
    _, _, train_embs = predict_all(model, train_x, train_edges, return_embeddings=True)
    _, _, test_embs = predict_all(model, test_x, test_edges, return_embeddings=True)

    train_labels = [config.INDEX_TO_LABEL[y] for y in train_y]
    attributor = VariantAttributor().fit(train_embs, train_labels)

    malware_mask = y_true != config.LABEL_TO_INDEX[config.BENIGN_LABEL]
    n_correct_attr, n_attempted = 0, 0
    for emb, true_idx in zip(test_embs[malware_mask], y_true[malware_mask]):
        result = attributor.attribute(emb)
        n_attempted += 1
        if result.attributed and result.predicted_family == config.INDEX_TO_LABEL[true_idx]:
            n_correct_attr += 1
    attribution_accuracy = 100.0 * n_correct_attr / max(1, n_attempted)
    print(f"  Attribution accuracy on malware test samples "
          f"(similarity >= {config.ATTRIBUTION_SIMILARITY_THRESHOLD}): "
          f"{attribution_accuracy:.1f}% ({n_correct_attr}/{n_attempted})")

    results = {
        "table_I_row": {"method": "SemaDet (Ours)", **metrics},
        "table_II_per_family_binary_dr": per_family_dr,
        "table_II_per_family_exact_accuracy": per_family_exact,
        "variant_attribution_accuracy": attribution_accuracy,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved results -> {args.output}")
    print("\nStage 4 complete.")


if __name__ == "__main__":
    main()
