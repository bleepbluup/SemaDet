#!/usr/bin/env python3
"""
Stage 6: Ablation study (Section IV.D).

    "Removing API embeddings reduces overall DR by 6.2 points (to 88.1%),
    while removing opcode n-grams reduces DR by 4.8 points (to 89.5%).
    Removing both and relying solely on graph structure reduces DR to
    81.9% -- equivalent to Raw CFG+GCN."

We reproduce this by re-training the SemaDetGNN four times, each time on a
different node-feature configuration built from the SAME cached opcode
n-gram / API embedding tensors (Stage 2 output), simply zeroing out the
component(s) being ablated:

    full            : [opcode_ngram (512) | api_embedding (128) | size (1)]
    no_api          : [opcode_ngram (512) | zeros (128)         | size (1)]
    no_opcode_ngram : [zeros (512)        | api_embedding (128) | size (1)]
    structure_only  : [zeros (512)        | zeros (128)         | size (1)]
                       (block-size scalar retained; this differs slightly
                       from the "Raw CFG + GCN" baseline in Stage 5, which
                       uses a constant [1.0] feature with NO block-size
                       information at all -- both are reported so the
                       reader can see the marginal contribution of even
                       the single block-size scalar.)

Usage:
    python scripts/06_ablation_study.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from semadet import config
from semadet.data.feature_cache import load_cached_features
from semadet.data.graph_schema import GraphSample
from semadet.models.gin_classifier import SemaDetGNN
from semadet.training.engine import predict_all, train_model
from semadet.training.metrics import compute_dr_fpr_f1
from semadet.utils.seed import set_global_seed

OPCODE_DIM = config.OPCODE_NGRAM_DIM
API_DIM = config.API_EMBEDDING_DIM


def load_split(splits_dir, raw_dir, split_name):
    with open(os.path.join(splits_dir, f"{split_name}.json")) as fh:
        sample_ids = json.load(fh)
    return [GraphSample.load(os.path.join(raw_dir, f"{sid}.json")) for sid in sample_ids]


def ablate(xs, mode):
    """xs: list of [N, 641] arrays (opcode[:512] | api[512:640] | size[640:641])."""
    out = []
    for x in xs:
        x = x.copy()
        if mode in ("no_opcode_ngram", "structure_only"):
            x[:, :OPCODE_DIM] = 0.0
        if mode in ("no_api", "structure_only"):
            x[:, OPCODE_DIM:OPCODE_DIM + API_DIM] = 0.0
        out.append(x)
    return out


def run_config(name, train_x, train_e, train_y, val_x, val_e, val_y,
               test_x, test_e, test_y, epochs, in_dim):
    print(f"\n--- Ablation config: {name} ---")
    model = SemaDetGNN(in_dim=in_dim)
    train_model(model, train_x, train_e, train_y, val_x, val_e, val_y,
                epochs=epochs, verbose=False)
    preds, _, _ = predict_all(model, test_x, test_e)
    metrics = compute_dr_fpr_f1(np.array(test_y), preds)
    print(f"  DR={metrics['DR']:.1f}%  FPR={metrics['FPR']:.1f}%  F1={metrics['F1']:.3f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=os.path.join(config.DATA_DIR, "raw_graphs"))
    parser.add_argument("--splits-dir", default=os.path.join(config.DATA_DIR, "splits"))
    parser.add_argument("--cache-dir", default=os.path.join(config.DATA_DIR, "features"))
    parser.add_argument("--output", default=os.path.join(config.RESULTS_DIR, "ablation_results.json"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    print("=== Stage 6: Ablation study (Section IV.D) ===")
    train_samples = load_split(args.splits_dir, args.raw_dir, "train")
    val_samples = load_split(args.splits_dir, args.raw_dir, "val")
    test_samples = load_split(args.splits_dir, args.raw_dir, "test")

    train_x, train_e, train_y = load_cached_features(train_samples, os.path.join(args.cache_dir, "train"))
    val_x, val_e, val_y = load_cached_features(val_samples, os.path.join(args.cache_dir, "val"))
    test_x, test_e, test_y = load_cached_features(test_samples, os.path.join(args.cache_dir, "test"))

    in_dim = train_x[0].shape[1]
    results = {}
    for mode in ["full", "no_api", "no_opcode_ngram", "structure_only"]:
        set_global_seed(args.seed)
        tx = ablate(train_x, mode)
        vx = ablate(val_x, mode)
        ex = ablate(test_x, mode)
        results[mode] = run_config(mode, tx, train_e, train_y, vx, val_e, val_y,
                                     ex, test_e, test_y, args.epochs, in_dim)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(results, fh, indent=2)

    print("\n--- Ablation summary ---")
    full_dr = results["full"]["DR"]
    for mode, m in results.items():
        delta = m["DR"] - full_dr
        print(f"  {mode:18s} DR={m['DR']:.1f}%  (delta vs full: {delta:+.1f} pts)")

    print(f"\nSaved ablation results -> {args.output}")
    print("\nStage 6 complete.")


if __name__ == "__main__":
    main()
