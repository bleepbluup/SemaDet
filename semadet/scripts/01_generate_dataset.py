#!/usr/bin/env python3
"""
Stage 1: Generate the synthetic CFG dataset and split it into
lineage-aware train/val/test sets (Section IV.A).

Usage:
    python scripts/01_generate_dataset.py [--seed 42]

Outputs:
    data/raw_graphs/*.json              (all generated samples)
    data/splits/{train,val,test}.json   (lists of sample_ids per split)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from semadet import config
from semadet.data.splitter import assert_no_lineage_leakage, lineage_stratified_split
from semadet.data.synthetic_generator import generate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--output-dir", default=os.path.join(config.DATA_DIR, "raw_graphs"))
    parser.add_argument("--splits-dir", default=os.path.join(config.DATA_DIR, "splits"))
    args = parser.parse_args()

    print("=== Stage 1: Synthetic CFG dataset generation ===")
    samples = generate_dataset(args.output_dir, seed=args.seed)

    by_label = {}
    for s in samples:
        by_label[s.label] = by_label.get(s.label, 0) + 1
    print(f"Generated {len(samples)} samples:")
    for label, count in sorted(by_label.items()):
        print(f"  {label:20s} {count}")

    print("\nSplitting by metamorphic lineage (base_id), stratified by label...")
    train, val, test = lineage_stratified_split(samples, seed=args.seed)
    assert_no_lineage_leakage(train, val, test)
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}  "
          f"(no lineage leakage confirmed)")

    os.makedirs(args.splits_dir, exist_ok=True)
    for split_name, split_samples in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(args.splits_dir, f"{split_name}.json")
        with open(path, "w") as fh:
            json.dump([s.sample_id for s in split_samples], fh, indent=2)
        print(f"  wrote {path}")

    print("\nStage 1 complete.")


if __name__ == "__main__":
    main()
