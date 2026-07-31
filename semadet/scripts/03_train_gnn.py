#!/usr/bin/env python3
"""
Stage 3: Train the full SemaDet GIN classifier (Section III.C) on the
cached semantic node features produced by Stage 2, with early stopping on
validation loss. Saves the trained model checkpoint and training curves.

Usage:
    python scripts/03_train_gnn.py [--epochs 40] [--seed 42]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from semadet import config
from semadet.data.feature_cache import load_cached_features
from semadet.data.graph_schema import GraphSample
from semadet.features.node_feature_builder import FULL_NODE_FEATURE_DIM
from semadet.models.gin_classifier import SemaDetGNN
from semadet.training.engine import train_model
from semadet.utils.seed import set_global_seed


def load_split(splits_dir, raw_dir, split_name):
    with open(os.path.join(splits_dir, f"{split_name}.json")) as fh:
        sample_ids = json.load(fh)
    return [GraphSample.load(os.path.join(raw_dir, f"{sid}.json")) for sid in sample_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=os.path.join(config.DATA_DIR, "raw_graphs"))
    parser.add_argument("--splits-dir", default=os.path.join(config.DATA_DIR, "splits"))
    parser.add_argument("--cache-dir", default=os.path.join(config.DATA_DIR, "features"))
    parser.add_argument("--model-out", default=os.path.join(config.ARTIFACTS_DIR, "semadet_gnn.pt"))
    parser.add_argument("--history-out", default=os.path.join(config.RESULTS_DIR, "training_history.json"))
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    set_global_seed(args.seed)

    print("=== Stage 3: SemaDet GIN training ===")
    train_samples = load_split(args.splits_dir, args.raw_dir, "train")
    val_samples = load_split(args.splits_dir, args.raw_dir, "val")

    train_x, train_edges, train_y = load_cached_features(train_samples, os.path.join(args.cache_dir, "train"))
    val_x, val_edges, val_y = load_cached_features(val_samples, os.path.join(args.cache_dir, "val"))

    print(f"Training on {len(train_x)} samples, validating on {len(val_x)} samples.")
    print(f"Node feature dim = {FULL_NODE_FEATURE_DIM} "
          f"(512 opcode n-gram + 128 API embedding + 1 block size)")

    model = SemaDetGNN(in_dim=FULL_NODE_FEATURE_DIM)
    print(model)

    history = train_model(
        model, train_x, train_edges, train_y, val_x, val_edges, val_y,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
    )

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_dim": FULL_NODE_FEATURE_DIM,
    }, args.model_out)
    print(f"\nSaved trained model -> {args.model_out}")

    os.makedirs(os.path.dirname(args.history_out), exist_ok=True)
    with open(args.history_out, "w") as fh:
        json.dump({
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
            "val_acc": history.val_acc,
        }, fh, indent=2)
    print(f"Saved training history -> {args.history_out}")

    print("\nStage 3 complete.")


if __name__ == "__main__":
    main()
