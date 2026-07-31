"""
Generic training/evaluation loop for `SemaDetGNN` (and structurally
identical ablation variants), shared by `scripts/03_train_gnn.py`,
`scripts/05_ablation_study.py` and the "Raw CFG + GCN" baseline.

Implements standard supervised training with early stopping on validation
loss (Sec III.C does not specify an explicit training-schedule algorithm
beyond the architecture, so we use conventional cross-entropy + Adam +
early stopping, documented here and in the Word implementation guide).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from semadet import config
from semadet.models.graph_batch import BatchedGraph, collate_graphs


@dataclass
class EpochHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)


def _batches(n: int, batch_size: int, shuffle: bool = True):
    idx = np.arange(n)
    if shuffle:
        np.random.shuffle(idx)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]


def compute_class_weights(labels: List[int], num_classes: int, device: str = "cpu") -> torch.Tensor:
    """Inverse-frequency class weights for `F.cross_entropy(weight=...)`.

    The synthetic dataset is class-imbalanced (Section IV.A: 800 benign
    vs. 149/87/112 per malware family), matching the paper's real-world
    dataset composition. Without weighting, a classifier can achieve
    deceptively high raw accuracy by defaulting toward the majority
    (benign) class while still failing to detect malware -- exactly the
    failure mode DR/FPR metrics are designed to expose. Class-weighted
    cross-entropy discourages this collapse during training.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.clip(counts, 1.0, None)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_model(
    model: nn.Module,
    train_x: List[np.ndarray],
    train_edges: List[np.ndarray],
    train_y: List[int],
    val_x: List[np.ndarray],
    val_edges: List[np.ndarray],
    val_y: List[int],
    epochs: int = config.DEFAULT_EPOCHS,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    lr: float = config.DEFAULT_LR,
    patience: int = config.EARLY_STOP_PATIENCE,
    device: str = "cpu",
    verbose: bool = True,
    use_class_weights: bool = True,
) -> EpochHistory:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    history = EpochHistory()

    num_classes = config.NUM_CLASSES
    class_weights = (
        compute_class_weights(train_y, num_classes, device=device)
        if use_class_weights else None
    )

    best_val_loss = float("inf")
    best_state = None
    patience_left = patience

    n_train = len(train_x)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for batch_idx in _batches(n_train, batch_size, shuffle=True):
            xb = [train_x[i] for i in batch_idx]
            eb = [train_edges[i] for i in batch_idx]
            yb = [train_y[i] for i in batch_idx]
            batch = collate_graphs(xb, eb, yb).to(device)

            optimizer.zero_grad()
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, batch.y, weight=class_weights)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        val_loss, val_acc = evaluate_loss_acc(model, val_x, val_edges, val_y, device=device,
                                                class_weights=class_weights)

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        if verbose:
            print(f"  epoch {epoch:3d}/{epochs}  train_loss={train_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                if verbose:
                    print(f"  early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module,
    xs: List[np.ndarray],
    edges: List[np.ndarray],
    ys: List[int],
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    device: str = "cpu",
    class_weights: torch.Tensor = None,
) -> Tuple[float, float]:
    model.eval()
    if not xs:
        return 0.0, 0.0
    losses, correct, total = [], 0, 0
    for batch_idx in _batches(len(xs), batch_size, shuffle=False):
        xb = [xs[i] for i in batch_idx]
        eb = [edges[i] for i in batch_idx]
        yb = [ys[i] for i in batch_idx]
        batch = collate_graphs(xb, eb, yb).to(device)
        logits, _ = model(batch)
        loss = F.cross_entropy(logits, batch.y, weight=class_weights)
        losses.append(loss.item())
        preds = logits.argmax(dim=-1)
        correct += (preds == batch.y).sum().item()
        total += len(yb)
    return float(np.mean(losses)), correct / max(1, total)


@torch.no_grad()
def predict_all(
    model: nn.Module,
    xs: List[np.ndarray],
    edges: List[np.ndarray],
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    device: str = "cpu",
    return_embeddings: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Returns (predicted_class_indices, predicted_probabilities[, graph_embeddings])."""
    model.eval()
    all_preds, all_probs, all_embs = [], [], []
    for batch_idx in _batches(len(xs), batch_size, shuffle=False):
        xb = [xs[i] for i in batch_idx]
        eb = [edges[i] for i in batch_idx]
        batch = collate_graphs(xb, eb).to(device)
        logits, emb = model(batch, return_embedding=return_embeddings)
        probs = F.softmax(logits, dim=-1)
        all_preds.append(probs.argmax(dim=-1).cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        if return_embeddings:
            all_embs.append(emb.cpu().numpy())

    preds = np.concatenate(all_preds) if all_preds else np.array([])
    probs = np.concatenate(all_probs) if all_probs else np.array([])
    embs = np.concatenate(all_embs) if return_embeddings and all_embs else None
    return preds, probs, embs
