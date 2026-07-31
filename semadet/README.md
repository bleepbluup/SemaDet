# SemaDet — Semantic Malware Detector  

Reference implementation accompanying the paper:

> Hashin, S. **"Detecting Metamorphic Malware Through Semantic Analysis: A
> Control Flow Graph and Behavioral Fingerprinting Approach."** College of
> Engineering and Computing, Florida International University.

This repository implements the full **SemaDet** four-stage pipeline
described in the paper:

1. **Binary disassembly and CFG extraction** via Ghidra (Section III.A).
2. **Semantic feature construction** — opcode n-gram TF-IDF + API
   Word2Vec embeddings (Section III.B).
3. **GNN-based classification** — a 4-layer Graph Isomorphism Network,
   exactly matching Algorithm 1 (Section III.C).
4. **Similarity-based variant attribution** — cosine similarity to
   malware-family centroids (Section III.D).

It also reproduces the paper's four baselines (Section IV.B: YARA rules,
Opcode Freq. + SVM, API Sequence + LSTM, Raw CFG + GCN) and its ablation
study (Section IV.D).

---

## ⚠️ Important: why this project uses a synthetic dataset

The paper trains SemaDet on **real PE malware** (W32/Simile,
Win32/MetaPHOR, Win32/Evol, pulled from VirusShare / vx-underground) and
disassembles it with a **licensed Ghidra 11.x** headless installation.

This repository **does not ship real malware binaries** and does not
assume a Ghidra installation is available wherever this project is run,
for good reasons:

- Distributing real malware samples in a public course-project repository
  would be inappropriate, and illegal to redistribute in many
  jurisdictions.
- Grading/demo environments cannot be assumed to have Ghidra installed,
  or a GPU, or hours of training time available.

**The solution used here:** a procedural **synthetic metamorphic-CFG
generator** (`src/semadet/data/synthetic_generator.py`) that builds
Control-Flow-Graphs whose structure and transformations model the five
metamorphic transformation classes from Brezinski & Ferens [1] (Section
II.A of the paper): instruction substitution, register reassignment, dead
code insertion, code transposition, and subroutine reordering. Every
class (3 malware families + benign) draws from a **shared** P-Code
opcode vocabulary and Windows API pool with realistic overlap, so the
classification task is not trivially solvable by surface-level
statistics alone — see the module docstrings in
`src/semadet/data/opcode_vocab.py` and `synthetic_generator.py` for the
full modeling rationale.

Every stage downstream of dataset generation (feature extraction, GNN
training, baselines, attribution, evaluation) is **completely agnostic**
to where the CFGs came from, because both the synthetic generator and
the real Ghidra extractor (`ghidra_scripts/extract_cfg_ghidra.py`,
provided and fully implemented) emit data in the exact same JSON schema
(`src/semadet/data/graph_schema.py`). **If you have Ghidra and an
authorized/licensed malware corpus available, you can swap in real data
with zero code changes** — see [`ghidra_scripts/README.md`](ghidra_scripts/README.md).

Because the underlying data is synthetic, **absolute DR/FPR/F1 numbers
in this repository will not match the paper's published Table I/II
exactly.** What this reproduction *does* demonstrate is that the pipeline,
architecture, and evaluation methodology are implemented correctly and
runnable end-to-end, and that SemaDet's semantic features measurably
outperform every baseline on the same data — the paper's central claim.

---

## Project structure

```
semadet/
├── README.md                         <- you are here
├── requirements.txt
├── src/semadet/
│   ├── config.py                     <- all constants (dims, hyperparams, class names)
│   ├── data/
│   │   ├── graph_schema.py           <- common CFG JSON interchange format
│   │   ├── opcode_vocab.py           <- P-Code opcode pool, API pools, motif library
│   │   ├── synthetic_generator.py    <- synthetic metamorphic CFG generator
│   │   ├── splitter.py               <- lineage-aware train/val/test split
│   │   └── feature_cache.py          <- cache node features as .npz
│   ├── features/
│   │   ├── opcode_ngram_encoder.py   <- TF-IDF 2/3-gram encoder (dim 512)
│   │   ├── api_embedding_encoder.py  <- Word2Vec API embedding (dim 128)
│   │   └── node_feature_builder.py   <- concatenates into 641-dim node features
│   ├── models/
│   │   ├── gin_layers.py             <- GIN message-passing layer (pure PyTorch)
│   │   ├── gin_classifier.py         <- SemaDetGNN (Algorithm 1, 4 layers)
│   │   └── graph_batch.py            <- disjoint-union graph batching
│   ├── attribution/
│   │   └── variant_attribution.py    <- cosine similarity family attribution
│   ├── baselines/
│   │   ├── yara_baseline.py          <- signature-based (opcode n-gram matching)
│   │   ├── opcode_freq_svm.py        <- Santos et al. [14]
│   │   ├── api_seq_lstm.py           <- Maniriho et al. [7]
│   │   └── raw_cfg_gcn.py            <- structure-only GNN (no semantic features)
│   ├── training/
│   │   ├── engine.py                 <- train/eval loop, class-weighted loss
│   │   └── metrics.py                <- DR / FPR / F1 computation
│   └── utils/seed.py                 <- reproducibility helpers
├── ghidra_scripts/
│   ├── extract_cfg_ghidra.py         <- REAL Ghidra headless CFG extractor
│   ├── batch_extract.sh              <- batch driver for a directory of samples
│   └── README.md                     <- how to run against real binaries
├── scripts/                          <- numbered pipeline stages (see below)
├── data/                              <- generated at runtime (gitignored)
└── results/                           <- generated at runtime (gitignored)
```

---

## Setup

Requires Python 3.9+ (tested on 3.9 and 3.11).

```bash
cd semadet
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `scikit-learn`, `networkx`, `gensim`,
`torch` (CPU is sufficient — no GPU required), `python-docx`, `pandas`,
`matplotlib`, `tabulate`.

## Running the full pipeline

```bash
./scripts/run_all.sh
```

This runs all seven stages in order (≈60–120 seconds on a modern CPU, no
GPU needed) and writes results to `results/`. Each stage can also be run
individually:

| Stage | Script | What it does |
|-------|--------|---------------|
| 1 | `scripts/01_generate_dataset.py` | Generates synthetic CFGs + lineage-aware train/val/test split |
| 2 | `scripts/02_build_features.py` | Fits opcode n-gram + API embedding encoders on train split, caches features |
| 3 | `scripts/03_train_gnn.py` | Trains the SemaDet GIN classifier |
| 4 | `scripts/04_evaluate_semadet.py` | Evaluates on test set, runs variant attribution |
| 5 | `scripts/05_run_baselines.py` | Trains/evaluates all four baselines |
| 6 | `scripts/06_ablation_study.py` | Removes API / opcode-ngram features, re-evaluates |
| 7 | `scripts/07_generate_report.py` | Aggregates everything into tables, figures, `summary_report.md` |

After running, see:
- `results/summary_report.md` — full human-readable results summary
- `results/table_I_comparison.csv`, `results/table_II_per_family.csv`
- `results/figures/*.png`

## Using real Ghidra-extracted data instead of synthetic data

See [`ghidra_scripts/README.md`](ghidra_scripts/README.md) for full
instructions. In short: run `extract_cfg_ghidra.py` (via Ghidra headless
mode) against your own authorized binary corpus to produce JSON files in
`data/raw_graphs/`, write a `data/splits/{train,val,test}.json` sample-id
list, then continue from Stage 2 onward — no other code changes needed.

## Documentation

A companion Word document,
`docs/SemaDet_Implementation_and_Setup_Guide.docx`, provides a narrated
walkthrough of the architecture, every source file, and step-by-step
setup/run instructions for project-demonstration purposes.

## References

[1] K. Brezinski and K. Ferens, "Metamorphic malware and obfuscation: A
survey of techniques, variants, and generation kits," *Security and
Communication Networks*, vol. 2023, p. 8227751, 2023.

See the full reference list in the accompanying paper's bibliography
(reproduced in the Word documentation).

## License / responsible use

This project performs **static analysis only** and contains **no real
malicious code, exploits, or executable payloads**. The synthetic dataset
generator produces abstract graph structures with labeled opcode/API
*names* for research and educational purposes; it does not produce
functioning software of any kind. If extending this project with real
malware samples, always do so in an isolated, authorized research
environment.
