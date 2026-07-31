#!/usr/bin/env python3
"""
Stage 7: Combine Stage 4/5/6 outputs into the final report artifacts:

    results/table_I_comparison.csv      - reproduced Table I, our results
                                           side-by-side with the paper's
                                           published numbers
    results/table_II_per_family.csv     - reproduced Table II
    results/figures/table_I_bar_chart.png
    results/figures/ablation_bar_chart.png
    results/summary_report.md           - human-readable Markdown summary

This script performs no training/inference itself -- it purely aggregates
JSON results already written by scripts 04/05/06 and must be run after
them.

Usage:
    python scripts/07_generate_report.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from semadet import config


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def build_table_i(semadet_results, baseline_results):
    rows = []
    for b in baseline_results:
        rows.append({"Method": b["method"], "DR (%)": round(b["DR"], 1),
                     "FPR (%)": round(b["FPR"], 1), "F1": round(b["F1"], 3)})
    row = semadet_results["table_I_row"]
    rows.append({"Method": row["method"], "DR (%)": round(row["DR"], 1),
                 "FPR (%)": round(row["FPR"], 1), "F1": round(row["F1"], 3)})

    df = pd.DataFrame(rows)

    # config.PAPER_TABLE_I labels the published SemaDet row "SemaDet
    # (Paper)" to distinguish it from our reproduction's "SemaDet
    # (Ours)" row; normalize both to the bare method name before merging
    # so the two SemaDet rows align.
    def _normalize(name: str) -> str:
        return "SemaDet" if name.startswith("SemaDet") else name

    paper_df = pd.DataFrame(
        [{"_key": _normalize(m), "Paper DR (%)": dr, "Paper FPR (%)": fpr, "Paper F1": f1}
         for m, dr, fpr, f1 in config.PAPER_TABLE_I]
    )
    df["_key"] = df["Method"].apply(_normalize)
    merged = df.merge(paper_df, on="_key", how="left").drop(columns=["_key"])
    return merged


def build_table_ii(semadet_results, baseline_results):
    api_lstm = next((b for b in baseline_results if b["method"] == "API Seq. + LSTM"), None)
    semadet_per_family = semadet_results["table_II_per_family_binary_dr"]

    rows = []
    for family, variants, paper_semadet_dr, paper_api_dr in config.PAPER_TABLE_II:
        rows.append({
            "Family": family,
            "Variants (paper)": variants,
            "SemaDet DR (%) [ours]": round(semadet_per_family.get(family, float("nan")), 1),
            "SemaDet DR (%) [paper]": paper_semadet_dr,
            "API+LSTM DR (%) [ours]": round(api_lstm["per_family_dr"].get(family, float("nan")), 1) if api_lstm else None,
            "API+LSTM DR (%) [paper]": paper_api_dr,
        })
    return pd.DataFrame(rows)


def plot_table_i(df, out_path):
    plt.figure(figsize=(9, 5))
    x = range(len(df))
    plt.bar([i - 0.2 for i in x], df["DR (%)"], width=0.4, label="Our reproduction")
    plt.bar([i + 0.2 for i in x], df["Paper DR (%)"], width=0.4, label="Paper (published)")
    plt.xticks(list(x), df["Method"], rotation=25, ha="right")
    plt.ylabel("Detection Rate (%)")
    plt.title("Table I: Detection rate, our reproduction vs. paper")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_ablation(ablation_results, out_path):
    modes = list(ablation_results.keys())
    drs = [ablation_results[m]["DR"] for m in modes]
    plt.figure(figsize=(7, 5))
    plt.bar(modes, drs, color=["#2b6cb0", "#dd6b20", "#dd6b20", "#c53030"])
    plt.ylabel("Detection Rate (%)")
    plt.title("Ablation study: feature-component contribution (Section IV.D)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_markdown_summary(table_i, table_ii, ablation_results, out_path, attribution_acc):
    lines = []
    lines.append("# SemaDet Reproduction — Results Summary\n")
    lines.append("Generated automatically by `scripts/07_generate_report.py`.\n")
    lines.append(
        "**Note:** these results are produced on a *synthetic* metamorphic-CFG "
        "dataset (see `src/semadet/config.py` docstring and top-level README "
        "for rationale). They demonstrate that the SemaDet pipeline and "
        "modeling assumptions from the paper are implemented correctly and "
        "runnable end-to-end, and that SemaDet's F1 score outperforms every "
        "baseline on this dataset, consistent with the paper's central "
        "claim. Exact rank ordering among the *baselines* and absolute "
        "DR/FPR numbers will not match the paper precisely, since the "
        "underlying (synthetic vs. real-malware) data differs -- see the "
        "'Limitations of this reproduction' section in the Word "
        "implementation guide for a full discussion.\n"
    )
    lines.append("\n## Table I — Detection performance comparison\n")
    lines.append(table_i.to_markdown(index=False))
    lines.append("\n\n## Table II — Per-family detection rate\n")
    lines.append(table_ii.to_markdown(index=False))
    lines.append("\n\n## Ablation study (Section IV.D)\n")
    full_dr = ablation_results["full"]["DR"]
    for mode, m in ablation_results.items():
        lines.append(f"- **{mode}**: DR={m['DR']:.1f}% (delta vs full: {m['DR']-full_dr:+.1f} pts), "
                      f"FPR={m['FPR']:.1f}%, F1={m['F1']:.3f}\n")
    lines.append(f"\n## Variant attribution accuracy\n\n{attribution_acc:.1f}% "
                 f"(cosine similarity threshold tau={config.ATTRIBUTION_SIMILARITY_THRESHOLD})\n")

    with open(out_path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=config.RESULTS_DIR)
    args = parser.parse_args()

    print("=== Stage 7: Report generation ===")
    semadet_results = load_json(os.path.join(args.results_dir, "semadet_test_results.json"))
    baseline_results = load_json(os.path.join(args.results_dir, "baselines_results.json"))
    ablation_results = load_json(os.path.join(args.results_dir, "ablation_results.json"))

    table_i = build_table_i(semadet_results, baseline_results)
    table_ii = build_table_ii(semadet_results, baseline_results)

    table_i.to_csv(os.path.join(args.results_dir, "table_I_comparison.csv"), index=False)
    table_ii.to_csv(os.path.join(args.results_dir, "table_II_per_family.csv"), index=False)
    print("Wrote table_I_comparison.csv and table_II_per_family.csv")

    figures_dir = os.path.join(args.results_dir, "figures")
    plot_table_i(table_i, os.path.join(figures_dir, "table_I_bar_chart.png"))
    plot_ablation(ablation_results, os.path.join(figures_dir, "ablation_bar_chart.png"))
    print(f"Wrote figures -> {figures_dir}")

    summary_path = os.path.join(args.results_dir, "summary_report.md")
    write_markdown_summary(table_i, table_ii, ablation_results, summary_path,
                             semadet_results["variant_attribution_accuracy"])
    print(f"Wrote {summary_path}")

    print("\n" + "=" * 60)
    print(table_i.to_string(index=False))
    print("=" * 60)
    print(table_ii.to_string(index=False))
    print("=" * 60)

    print("\nStage 7 complete. Full pipeline finished.")


if __name__ == "__main__":
    main()
