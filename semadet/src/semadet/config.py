"""
Global configuration for the SemaDet reference implementation.

This module centralizes every constant referenced across the pipeline
(malware family names, dataset sizes, feature dimensions, GNN
hyperparameters) so that the values quoted in the paper are defined in
exactly one place and can be audited easily.

IMPORTANT - Synthetic reproduction disclaimer
----------------------------------------------
The original paper trains SemaDet on real PE malware pulled from VirusShare
and vx-underground and processes it with a licensed Ghidra 11.x headless
install. Neither real malware binaries nor a Ghidra installation are
available in this development/demo environment (and shipping real malware
samples in a public course-project GitHub repository would be inappropriate
and, for several files, illegal in many jurisdictions).

To keep the full pipeline runnable end-to-end for grading/demo purposes,
this project ships a *synthetic CFG generator*
(`semadet.data.synthetic_generator`) that procedurally creates
Control-Flow-Graphs whose node attributes and structural properties model
the five metamorphic transformation classes described in
Brezinski & Ferens [1]: instruction substitution, register reassignment,
dead-code insertion, code transposition and subroutine reordering.

The real Ghidra headless extraction script
(`ghidra_scripts/extract_cfg_ghidra.py`) is fully implemented and produces
output in *exactly* the same JSON schema as the synthetic generator, so
when real Ghidra + real (properly licensed/authorized) binary samples are
available, the rest of the pipeline (feature extraction, GNN training,
evaluation, attribution) requires zero code changes.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
ARTIFACTS_DIR = os.path.join(RESULTS_DIR, "artifacts")

# ---------------------------------------------------------------------------
# Malware families (Section IV.A of the paper)
# ---------------------------------------------------------------------------
BENIGN_LABEL = "benign"
MALWARE_FAMILIES = ["W32_Simile", "Win32_MetaPHOR", "Win32_Evol"]
ALL_CLASSES = [BENIGN_LABEL] + MALWARE_FAMILIES
LABEL_TO_INDEX = {name: idx for idx, name in enumerate(ALL_CLASSES)}
INDEX_TO_LABEL = {idx: name for name, idx in LABEL_TO_INDEX.items()}
NUM_CLASSES = len(ALL_CLASSES)

# Paper Table I / Section IV.A: dataset composition.
FAMILY_VARIANT_COUNTS = {
    "W32_Simile": 149,
    "Win32_MetaPHOR": 87,
    "Win32_Evol": 112,
}
BENIGN_SAMPLE_COUNT = 800

# Number of distinct "base" malware samples per family whose metamorphic
# engine is exercised to produce the variant counts above. All variants
# sharing a base are kept in the same train/val/test split to avoid
# metamorphic-lineage leakage (Section IV.A).
BASE_SAMPLES_PER_FAMILY = 6

# ---------------------------------------------------------------------------
# Dataset split ratios (Section IV.A)
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------------------------------------------------------------------------
# Semantic feature dimensions (Section III.B)
# ---------------------------------------------------------------------------
OPCODE_NGRAM_DIM = 512
OPCODE_NGRAM_RANGE = (2, 3)
API_EMBEDDING_DIM = 128
NODE_FEATURE_DIM = OPCODE_NGRAM_DIM + API_EMBEDDING_DIM  # 640

# ---------------------------------------------------------------------------
# GNN architecture (Section III.C, Algorithm 1)
# ---------------------------------------------------------------------------
GNN_HIDDEN_DIM = 128
GNN_NUM_LAYERS = 4
GNN_DROPOUT = 0.3

# ---------------------------------------------------------------------------
# Variant attribution (Section III.D)
# ---------------------------------------------------------------------------
ATTRIBUTION_SIMILARITY_THRESHOLD = 0.82

# ---------------------------------------------------------------------------
# Training defaults
# ---------------------------------------------------------------------------
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 1e-3
EARLY_STOP_PATIENCE = 8

# ---------------------------------------------------------------------------
# Reference numbers reported in the source paper (for side-by-side
# comparison only -- these are NOT computed by this codebase, they are the
# published results being reproduced/compared against).
# ---------------------------------------------------------------------------
PAPER_TABLE_I = [
    # (method, DR%, FPR%, F1)
    ("YARA Rules", 51.2, 0.4, 0.671),
    ("Opcode Freq. + SVM", 63.7, 3.1, 0.748),
    ("API Seq. + LSTM", 79.4, 2.8, 0.861),
    ("Raw CFG + GCN", 81.9, 3.4, 0.878),
    ("SemaDet (Paper)", 94.3, 2.1, 0.960),
]

PAPER_TABLE_II = [
    # (family, variants, SemaDet_DR%, API_LSTM_DR%)
    ("W32_Simile", 149, 96.8, 83.2),
    ("Win32_MetaPHOR", 87, 91.1, 74.8),
    ("Win32_Evol", 112, 94.9, 80.1),
]
