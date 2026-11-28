"""Evaluation metrics (no scikit-learn dependency)."""
from __future__ import annotations

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney U) formula; handles ties."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    pos, neg = labels.sum(), len(labels) - labels.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Equal error rate: where false-positive rate equals false-negative rate."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    best = 1.0
    for t in np.unique(scores):
        pred = scores >= t
        fpr = np.mean(pred[labels == 0]) if (labels == 0).any() else 0.0
        fnr = np.mean(~pred[labels == 1]) if (labels == 1).any() else 0.0
        best = min(best, max(fpr, fnr))
    return float(best)


def classification_report(labels, scores, threshold: float = 0.5) -> dict:
    """Accuracy, precision, recall, F1, AUC, EER and confusion matrix. Label 1 = FAKE."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": int(len(labels)),
        "accuracy": (tp + tn) / len(labels) if len(labels) else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": roc_auc(labels, scores),
        "eer": eer(labels, scores),
        "threshold": threshold,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def aggregate(frame_probs, method: str = "mean") -> float:
    """Turn per-frame fake probabilities into one video score."""
    p = np.asarray(frame_probs, dtype=float)
    if p.size == 0:
        return float("nan")
    if method == "mean":
        return float(p.mean())
    if method == "median":
        return float(np.median(p))
    if method == "top25":  # mean of the most suspicious quarter of frames
        k = max(1, int(np.ceil(p.size * 0.25)))
        return float(np.sort(p)[-k:].mean())
    raise ValueError(f"Unknown aggregation: {method}")


def best_threshold(labels, scores) -> float:
    """Threshold maximising Youden's J (TPR - FPR); tuned on validation, never on test."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5
    best_t, best_j = 0.5, -1.0
    for t in np.unique(s):
        pred = s >= t
        tpr = (pred & (y == 1)).sum() / (y == 1).sum()
        fpr = (pred & (y == 0)).sum() / (y == 0).sum()
        if tpr - fpr > best_j:
            best_j, best_t = tpr - fpr, float(t)
    return best_t
