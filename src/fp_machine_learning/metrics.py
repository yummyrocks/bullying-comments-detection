"""Pure-NumPy evaluation metrics and stratified splitting (matching src/train_one_model.ipynb)."""

from __future__ import annotations

import numpy as np


def stratified_train_test_split(X, y, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split using NumPy only (identical to src/train_one_model.ipynb)."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    train_idx = []
    test_idx = []

    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_test = int(round(len(cls_idx) * test_size))
        test_idx.append(cls_idx[:n_test])
        train_idx.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def stratified_split_indices(y, test_size: float = 0.2, random_state: int = 42):
    """Return stratified (train_indices, test_indices) using the exact same RNG sequence."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    train_idx = []
    test_idx = []

    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_test = int(round(len(cls_idx) * test_size))
        test_idx.append(cls_idx[:n_test])
        train_idx.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    n = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def accuracy_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision_recall_fscore_support(y_true, y_pred, average=None, labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1).astype(int)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0,
    )

    if average == "binary":
        pos_idx = list(labels).index(1) if 1 in labels else -1
        return float(precision[pos_idx]), float(recall[pos_idx]), float(f1[pos_idx]), None
    if average == "macro":
        return float(precision.mean()), float(recall.mean()), float(f1.mean()), None
    if average == "weighted":
        total = support.sum()
        if total == 0:
            return 0.0, 0.0, 0.0, None
        weights = support / total
        return (
            float(np.sum(precision * weights)),
            float(np.sum(recall * weights)),
            float(np.sum(f1 * weights)),
            None,
        )
    return precision, recall, f1, support


def classification_report(y_true, y_pred, target_names=None, labels=None, digits: int = 4) -> str:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        if target_names is not None:
            labels = list(range(len(target_names)))
        else:
            labels = np.unique(np.concatenate([y_true, y_pred]))
    if target_names is None:
        target_names = [str(lbl) for lbl in labels]

    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)
    total_support = int(sup.sum())

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=labels
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", labels=labels
    )

    name_width = max(max(len(name) for name in target_names), len("weighted avg"))
    width = max(name_width, digits)
    headers = ["precision", "recall", "f1-score", "support"]

    lines = []
    lines.append(
        f"{'':>{width}}  {headers[0]:>9}  {headers[1]:>9}  {headers[2]:>9}  {headers[3]:>9}"
    )
    lines.append("")
    for name, p, r, f, s in zip(target_names, prec, rec, f1, sup):
        lines.append(
            f"{name:>{width}}  {p:>9.{digits}f}  {r:>9.{digits}f}  {f:>9.{digits}f}  {s:>9d}"
        )
    lines.append("")
    lines.append(f"{'accuracy':>{width}}  {'':>9}  {'':>9}  {acc:>9.{digits}f}  {total_support:>9d}")
    lines.append(
        f"{'macro avg':>{width}}  {macro_p:>9.{digits}f}  {macro_r:>9.{digits}f}  {macro_f1:>9.{digits}f}  {total_support:>9d}"
    )
    lines.append(
        f"{'weighted avg':>{width}}  {weighted_p:>9.{digits}f}  {weighted_r:>9.{digits}f}  {weighted_f1:>9.{digits}f}  {total_support:>9d}"
    )
    return "\n".join(lines)


def compute_metrics(pred) -> dict[str, float]:
    """HuggingFace Trainer compute_metrics callback (binary F1 on Bullying=1)."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", labels=[0, 1]
    )
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
