import os
from pathlib import Path

# Set ROCm environment variables BEFORE importing torch (AMD ROCm Linux hosts only)
if not os.environ.get("COLAB_RELEASE_TAG") and Path("/dev/kfd").exists():
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    os.environ.setdefault(
        "PYTORCH_HIP_ALLOC_CONF",
        "garbage_collection_threshold:0.6,max_split_size_mb:512,expandable_segments:True",
    )

import argparse
import csv
import gc
import json
import shutil
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

SRC_DIR = Path(__file__).resolve().parent
CLEANED_DATA_PATH = SRC_DIR / "ig_comments_cleaned_2.csv"
CHECKPOINT_DIR = SRC_DIR / "hasil_indobert"
MODEL_DIR = SRC_DIR / "model_indobert_final"
LOG_FILE = SRC_DIR / "grid_search_logs" / "training_log.txt"
RESULTS_CSV = SRC_DIR / "grid_search_results.csv"
GRAPHS_DIR = SRC_DIR / "grid_search_graphs"
MODEL_NAME = "indolem/indobert-base-uncased"

CSV_FIELDNAMES = [
    "timestamp",
    "num_of_epochs",
    "batch_size",
    "learning_rate",
    "warmup_steps",
    "best_epoch",
    "best_eval_loss",
    "best_accuracy",
    "best_precision",
    "best_recall",
    "best_f1",
    "final_eval_loss",
    "final_accuracy",
    "final_precision",
    "final_recall",
    "final_f1",
    "runtime_sec",
    "is_new_best_model",
]


def stratified_train_test_split(X, y, test_size=0.2, random_state=42):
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


def confusion_matrix(y_true, y_pred, labels=None):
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


def accuracy_score(y_true, y_pred):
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


def build_dataset(encodings, labels):
    return Dataset.from_dict({**dict(encodings), "labels": labels})


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", labels=[0, 1]
    )
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def log_training_results(
    log_history,
    num_of_epochs,
    batch_size,
    learning_rate,
    warmup_steps,
    log_file=LOG_FILE,
):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    eval_logs = [entry for entry in log_history if "eval_loss" in entry]

    train_loss_by_epoch = {}
    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            ep = int(np.ceil(entry["epoch"]))
            train_loss_by_epoch.setdefault(ep, []).append(entry["loss"])

    lines = [
        "=" * 78,
        f"Timestamp     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"num_of_epochs : {num_of_epochs}",
        f"batch_size    : {batch_size}",
        f"learning_rate : {learning_rate}",
        f"warmup_steps  : {warmup_steps}",
        "-" * 78,
        f"{'Epoch':>5} | {'Training Loss':>13} | {'Validation Loss':>15} | {'Accuracy':>8} | {'Precision':>9} | {'Recall':>8} | {'F1':>8}",
        "-" * 78,
    ]

    for entry in eval_logs:
        ep = int(round(entry["epoch"]))
        tr_losses = train_loss_by_epoch.get(ep, [])
        tr_loss_str = f"{float(np.mean(tr_losses)):.6f}" if tr_losses else "N/A"
        val_loss = entry.get("eval_loss", float("nan"))
        acc = entry.get("eval_accuracy", float("nan"))
        prec = entry.get("eval_precision", float("nan"))
        rec = entry.get("eval_recall", float("nan"))
        f1 = entry.get("eval_f1", float("nan"))
        lines.append(
            f"{ep:>5} | {tr_loss_str:>13} | {val_loss:>15.6f} | {acc:>8.6f} | {prec:>9.6f} | {rec:>8.6f} | {f1:>8.6f}"
        )

    lines.append("=" * 78)
    lines.append("")

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()


def save_eval_graph(
    log_history,
    cm,
    num_of_epochs,
    batch_size,
    learning_rate,
    warmup_steps,
    graphs_dir=GRAPHS_DIR,
):
    graphs_dir = Path(graphs_dir)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    eval_logs = [entry for entry in log_history if "eval_loss" in entry]
    epochs = [int(round(entry["epoch"])) for entry in eval_logs]
    val_loss = [entry["eval_loss"] for entry in eval_logs]
    val_acc = [entry["eval_accuracy"] for entry in eval_logs]

    train_loss_by_epoch = {}
    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            ep = int(np.ceil(entry["epoch"]))
            train_loss_by_epoch.setdefault(ep, []).append(entry["loss"])
    train_loss = [
        float(np.mean(train_loss_by_epoch[ep])) if train_loss_by_epoch.get(ep) else float("nan")
        for ep in epochs
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Grafik Training vs Validation Loss
    axes[0].plot(epochs, train_loss, marker="o", label="Training Loss", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, marker="s", label="Validation Loss", color="#ff7f0e", linewidth=2)
    axes[0].set_title("Training & Validation Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. Grafik Validation Accuracy
    axes[1].plot(epochs, [a * 100 for a in val_acc], marker="o", color="#2ca02c", linewidth=2)
    axes[1].set_title("Validation Accuracy Curve (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(75, 95)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3. Heatmap Confusion Matrix (Murni Matplotlib)
    axes[2].imshow(cm, interpolation="nearest", cmap="Blues")
    labels_text = ["Non-Bullying (0)", "Bullying (1)"]
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(labels_text)
    axes[2].set_yticklabels(labels_text)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[2].text(
                j,
                i,
                f"{cm[i, j]:d}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
                fontweight="bold",
            )
    axes[2].set_title("Confusion Matrix (IndoBERT)")
    axes[2].set_xlabel("Predicted Label")
    axes[2].set_ylabel("Actual Label")

    image_path = graphs_dir / f"graph-E{num_of_epochs}-WS{warmup_steps}-BS{batch_size}-LR{learning_rate}.png"
    plt.tight_layout()
    plt.savefig(image_path, dpi=300)
    plt.close(fig)
    return image_path


def append_result_csv(row, csv_path=RESULTS_CSV):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def get_current_best_f1(csv_path=RESULTS_CSV):
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return -1.0
    best = -1.0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                val = float(row["best_f1"])
                if val > best:
                    best = val
            except (KeyError, ValueError, TypeError):
                continue
    return best


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def cleanup_checkpoints():
    if CHECKPOINT_DIR.exists():
        shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)


def load_datasets():
    df = pd.read_csv(CLEANED_DATA_PATH).dropna(subset=["clean_text", "label"]).reset_index(drop=True)
    df["clean_text"] = df["clean_text"].astype(str)
    df["label"] = df["label"].astype(int)

    if "is_augmented" in df.columns:
        df_orig = df[~df["is_augmented"].astype(bool)]
        df_aug_csv = df[df["is_augmented"].astype(bool)]
        X_train, X_test, y_train, y_test = stratified_train_test_split(
            df_orig["clean_text"].tolist(),
            df_orig["label"].tolist(),
            test_size=0.2,
            random_state=42,
        )
        X_train = X_train + df_aug_csv["clean_text"].tolist()
        y_train = y_train + df_aug_csv["label"].tolist()
        rng_aug = np.random.default_rng(42)
        perm = rng_aug.permutation(len(X_train))
        X_train = [X_train[i] for i in perm]
        y_train = [y_train[i] for i in perm]
    else:
        X_train, X_test, y_train, y_test = stratified_train_test_split(
            df["clean_text"].tolist(),
            df["label"].tolist(),
            test_size=0.2,
            random_state=42,
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
    test_encodings = tokenizer(X_test, truncation=True, padding=True, max_length=128)
    train_dataset = build_dataset(train_encodings, y_train)
    test_dataset = build_dataset(test_encodings, y_test)
    return tokenizer, train_dataset, test_dataset, y_test


def run_single_config(cfg, tokenizer, train_dataset, test_dataset, y_test, current_best_f1):
    num_of_epochs = int(cfg["num_of_epochs"])
    batch_size = int(cfg["batch_size"])
    learning_rate = float(cfg["learning_rate"])
    warmup_steps = float(cfg["warmup_steps"])

    cleanup_checkpoints()
    cleanup_gpu()
    set_seed(42)

    t0 = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, use_kernels=False
    )

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=num_of_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        label_smoothing_factor=0.05,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=25,
        seed=42,
        report_to="none",
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    runtime_sec = time.perf_counter() - t0

    log_history = list(trainer.state.log_history)
    log_training_results(
        log_history,
        num_of_epochs=num_of_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
    )

    predictions = trainer.predict(test_dataset)
    y_pred = predictions.predictions.argmax(-1)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    save_eval_graph(
        log_history,
        cm,
        num_of_epochs=num_of_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
    )

    eval_logs = [entry for entry in log_history if "eval_loss" in entry]
    best_entry = max(eval_logs, key=lambda e: e.get("eval_f1", -1.0))
    final_entry = eval_logs[-1]

    best_f1 = float(best_entry["eval_f1"])
    is_new_best = best_f1 > current_best_f1
    if is_new_best:
        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR, ignore_errors=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(MODEL_DIR))
        tokenizer.save_pretrained(str(MODEL_DIR))
        current_best_f1 = best_f1

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_of_epochs": num_of_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "best_epoch": int(round(best_entry["epoch"])),
        "best_eval_loss": f"{float(best_entry['eval_loss']):.6f}",
        "best_accuracy": f"{float(best_entry['eval_accuracy']):.6f}",
        "best_precision": f"{float(best_entry['eval_precision']):.6f}",
        "best_recall": f"{float(best_entry['eval_recall']):.6f}",
        "best_f1": f"{best_f1:.6f}",
        "final_eval_loss": f"{float(final_entry['eval_loss']):.6f}",
        "final_accuracy": f"{float(final_entry['eval_accuracy']):.6f}",
        "final_precision": f"{float(final_entry['eval_precision']):.6f}",
        "final_recall": f"{float(final_entry['eval_recall']):.6f}",
        "final_f1": f"{float(final_entry['eval_f1']):.6f}",
        "runtime_sec": f"{runtime_sec:.2f}",
        "is_new_best_model": str(is_new_best),
    }
    append_result_csv(row)

    print(
        f"[DONE] E={num_of_epochs} BS={batch_size} LR={learning_rate} WS={warmup_steps} | "
        f"best_f1={best_f1:.6f} (ep {row['best_epoch']}) acc={row['best_accuracy']} "
        f"loss={row['best_eval_loss']} | time={runtime_sec:.1f}s"
        + (" [NEW BEST MODEL SAVED]" if is_new_best else ""),
        flush=True,
    )

    del predictions, trainer, model
    cleanup_checkpoints()
    cleanup_gpu()
    return current_best_f1


def main():
    parser = argparse.ArgumentParser(description="Grid search worker (runs a small batch of configs)")
    parser.add_argument("--configs-json", required=True, help="JSON list of hyperparameter dicts")
    args = parser.parse_args()

    configs = json.loads(args.configs_json)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[WORKER] Starting batch of {len(configs)} runs on device: {device}", flush=True)

    tokenizer, train_dataset, test_dataset, y_test = load_datasets()
    current_best_f1 = get_current_best_f1()

    for cfg in configs:
        current_best_f1 = run_single_config(
            cfg, tokenizer, train_dataset, test_dataset, y_test, current_best_f1
        )

    print("[WORKER] Batch completed cleanly. Exiting subprocess.", flush=True)


if __name__ == "__main__":
    main()
