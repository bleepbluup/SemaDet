"""
Detection-rate / false-positive-rate / F1 metrics matching how the paper
defines them in Section IV.C, cast into the standard binary
malicious-vs-benign framing used for Table I:

    Detection Rate (DR)   = recall over all MALICIOUS samples
                             (true positive rate for the "is malware" task)
    False Positive Rate    = fraction of BENIGN samples misclassified as
                             any malware family
    F1 Score               = binary F1 treating "any malware family" as
                             the positive class

Per-family DR (Table II) is recall restricted to samples of that single
family (regardless of which specific malware class they were predicted
as, as long as it's *a* malware class) -- reported both as strict
per-class recall (`per_family_exact_recall`) and as the paper's
"detected as malicious at all" framing (`per_family_binary_recall`); both
are surfaced by `evaluate.py` for transparency since the paper's exact
Table II counting convention is not fully specified.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import f1_score

from semadet import config


def binary_malware_labels(label_indices: np.ndarray) -> np.ndarray:
    """1 if malicious (any family), 0 if benign."""
    benign_idx = config.LABEL_TO_INDEX[config.BENIGN_LABEL]
    return (label_indices != benign_idx).astype(int)


def compute_dr_fpr_f1(y_true_idx: np.ndarray, y_pred_idx: np.ndarray) -> Dict[str, float]:
    y_true_bin = binary_malware_labels(y_true_idx)
    y_pred_bin = binary_malware_labels(y_pred_idx)

    positives = y_true_bin == 1
    negatives = y_true_bin == 0

    dr = float(np.mean(y_pred_bin[positives] == 1)) if positives.sum() > 0 else 0.0
    fpr = float(np.mean(y_pred_bin[negatives] == 1)) if negatives.sum() > 0 else 0.0
    f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))

    return {"DR": dr * 100.0, "FPR": fpr * 100.0, "F1": f1}


def per_family_detection_rate(
    y_true_idx: np.ndarray, y_pred_idx: np.ndarray, families: List[str] = None
) -> Dict[str, float]:
    """Table II style per-family DR: fraction of that family's samples
    predicted as malicious (any non-benign class)."""
    families = families or config.MALWARE_FAMILIES
    y_pred_bin = binary_malware_labels(y_pred_idx)
    result = {}
    for family in families:
        family_idx = config.LABEL_TO_INDEX[family]
        mask = y_true_idx == family_idx
        if mask.sum() == 0:
            result[family] = float("nan")
        else:
            result[family] = float(np.mean(y_pred_bin[mask] == 1)) * 100.0
    return result


def per_family_exact_accuracy(
    y_true_idx: np.ndarray, y_pred_idx: np.ndarray, families: List[str] = None
) -> Dict[str, float]:
    """Stricter variant: fraction of that family's samples predicted as
    *exactly* that family (multi-class exact match, not just 'malicious')."""
    families = families or config.MALWARE_FAMILIES
    result = {}
    for family in families:
        family_idx = config.LABEL_TO_INDEX[family]
        mask = y_true_idx == family_idx
        if mask.sum() == 0:
            result[family] = float("nan")
        else:
            result[family] = float(np.mean(y_pred_idx[mask] == family_idx)) * 100.0
    return result
