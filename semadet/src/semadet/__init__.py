"""
SemaDet - Semantic Malware Detector
====================================

Reference implementation accompanying the paper:

    Hashin, S. "Detecting Metamorphic Malware Through Semantic Analysis:
    A Control Flow Graph and Behavioral Fingerprinting Approach."
    Florida International University.

This package implements the four-stage SemaDet pipeline described in the
paper:

    1. Binary disassembly and Control-Flow-Graph (CFG) extraction (Ghidra).
    2. Semantic feature construction (opcode n-gram TF-IDF + API Word2Vec).
    3. GNN-based classification (4-layer Graph Isomorphism Network).
    4. Similarity-based variant attribution (cosine similarity to family
       centroids).

See the top-level README.md and docs/SemaDet_Implementation_and_Setup_Guide.docx
for full setup and usage instructions.
"""

__version__ = "1.0.0"
