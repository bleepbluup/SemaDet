#!/usr/bin/env python3
"""
Stage 5: Train and evaluate the four Table I / Section IV.B baselines on
the exact same lineage-aware splits used for SemaDet:

    1. YARA Rules            (signature-based opcode n-gram matching)
    2. Opcode Freq. + SVM    (Santos et al. [14])
    3. API Sequence + LSTM   (Maniriho et al. [7])
    4. Raw CFG + GCN         (structure-only GNN, no semantic node features)

Writes a combined results table (results/baselines_results.json) that,
together with results/semadet_test_results.json from Stage 4, reproduces
the full Table I comparison.

Usage:
    python scripts/05_run_baselines.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from semadet import config
from semadet.baselines.api_seq_lstm import ApiSeqLSTMBaseline
from semadet.baselines.opcode_freq_svm import OpcodeFreqSVMBaseline
from semadet.baselines.raw_cfg_gcn import build_structural_dataset
from semadet.baselines.yara_baseline import YaraSignatureBaseline
from semadet.data.graph_schema import GraphSample
from semadet.models.gin_classifier import SemaDetGNN
from semadet.training.engine import predict_all, train_model
from semadet.training.metrics import compute_dr_fpr_f1, per_family_detection_rate
from semadet.utils.seed import set_global_seed


def load_split(splits_dir, raw_dir, split_name):
    with open(os.path.join(splits_dir, f"{split_name}.json")) as fh:
        sample_ids = json.load(fh)
    return [GraphSample.load(os.path.join(raw_dir, f"{sid}.json")) for sid in sample_ids]


def labels_to_indices(labels):
    return np.array([config.LABEL_TO_INDEX[l] for l in labels])


def run_yara(train_samples, test_samples):
    print("\n--- Baseline 1: YARA Rules (signature-based) ---")
    model = YaraSignatureBaseline().fit(train_samples)
    preds_labels = model.predict(test_samples)
    y_true = labels_to_indices([s.label for s in test_samples])
    y_pred = labels_to_indices(preds_labels)
    metrics = compute_dr_fpr_f1(y_true, y_pred)
    per_family = per_family_detection_rate(y_true, y_pred)
    print(f"  DR={metrics['DR']:.1f}%  FPR={metrics['FPR']:.1f}%  F1={metrics['F1']:.3f}")
    return {"method": "YARA Rules", **metrics, "per_family_dr": per_family}


def run_opcode_svm(train_samples, test_samples):
    print("\n--- Baseline 2: Opcode Freq. + SVM ---")
    model = OpcodeFreqSVMBaseline().fit(train_samples, [s.label for s in train_samples])
    preds_labels = model.predict(test_samples)
    y_true = labels_to_indices([s.label for s in test_samples])
    y_pred = labels_to_indices(preds_labels)
    metrics = compute_dr_fpr_f1(y_true, y_pred)
    per_family = per_family_detection_rate(y_true, y_pred)
    print(f"  DR={metrics['DR']:.1f}%  FPR={metrics['FPR']:.1f}%  F1={metrics['F1']:.3f}")
    return {"method": "Opcode Freq. + SVM", **metrics, "per_family_dr": per_family}


def run_api_lstm(train_samples, test_samples, epochs, seed):
    print("\n--- Baseline 3: API Sequence + LSTM ---")
    set_global_seed(seed)
    y_train = labels_to_indices([s.label for s in train_samples])
    model = ApiSeqLSTMBaseline(epochs=epochs).fit(train_samples, list(y_train))
    y_pred = model.predict(test_samples)
    y_true = labels_to_indices([s.label for s in test_samples])
    metrics = compute_dr_fpr_f1(y_true, y_pred)
    per_family = per_family_detection_rate(y_true, y_pred)
    print(f"  DR={metrics['DR']:.1f}%  FPR={metrics['FPR']:.1f}%  F1={metrics['F1']:.3f}")
    return {"method": "API Seq. + LSTM", **metrics, "per_family_dr": per_family}


def run_raw_cfg_gcn(train_samples, val_samples, test_samples, epochs, seed):
    print("\n--- Baseline 4: Raw CFG + GCN (structure only, no semantic features) ---")
    set_global_seed(seed)
    train_x, train_e = build_structural_dataset(train_samples)
    val_x, val_e = build_structural_dataset(val_samples)
    test_x, test_e = build_structural_dataset(test_samples)

    train_y = list(labels_to_indices([s.label for s in train_samples]))
    val_y = list(labels_to_indices([s.label for s in val_samples]))
    test_y = labels_to_indices([s.label for s in test_samples])

    model = SemaDetGNN(in_dim=1)
    train_model(model, train_x, train_e, train_y, val_x, val_e, val_y,
                epochs=epochs, verbose=False)
    preds, _, _ = predict_all(model, test_x, test_e)

    metrics = compute_dr_fpr_f1(test_y, preds)
    per_family = per_family_detection_rate(test_y, preds)
    print(f"  DR={metrics['DR']:.1f}%  FPR={metrics['FPR']:.1f}%  F1={metrics['F1']:.3f}")
    return {"method": "Raw CFG + GCN", **metrics, "per_family_dr": per_family}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=os.path.join(config.DATA_DIR, "raw_graphs"))
    parser.add_argument("--splits-dir", default=os.path.join(config.DATA_DIR, "splits"))
    parser.add_argument("--output", default=os.path.join(config.RESULTS_DIR, "baselines_results.json"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    print("=== Stage 5: Baseline methods (Section IV.B) ===")
    train_samples = load_split(args.splits_dir, args.raw_dir, "train")
    val_samples = load_split(args.splits_dir, args.raw_dir, "val")
    test_samples = load_split(args.splits_dir, args.raw_dir, "test")

    results = [
        run_yara(train_samples, test_samples),
        run_opcode_svm(train_samples, test_samples),
        run_api_lstm(train_samples, test_samples, args.epochs, args.seed),
        run_raw_cfg_gcn(train_samples, val_samples, test_samples, args.epochs, args.seed),
    ]

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved baseline results -> {args.output}")
    print("\nStage 5 complete.")


if __name__ == "__main__":
    main()
