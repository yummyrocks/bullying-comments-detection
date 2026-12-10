"""Training, evaluation, persistence, and comparison for the 4 preprocessing runs.

Every run keeps its own saved fine-tuned model, tokenizer, dataset, logs,
predictions, metrics, and evaluation graph under `<output_root>/<run_id>/`.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .colab_utils import is_rocm_host
from .metrics import (
    accuracy_score,
    classification_report,
    compute_metrics,
    confusion_matrix,
    precision_recall_fscore_support,
)
from .preprocessing import (
    DEFAULT_SAMPLE_COMMENTS,
    EXPERIMENT_ORDER,
    EXPERIMENTS,
    build_experiment_dataframe,
    preprocess_text,
)

SRC_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = SRC_DIR / "preprocessing_experiments"


def configure_rocm_env() -> None:
    """Set ROCm allocator/override env vars on AMD ROCm hosts before importing torch."""
    if not is_rocm_host():
        return
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    os.environ.setdefault(
        "PYTORCH_HIP_ALLOC_CONF",
        "garbage_collection_threshold:0.6,max_split_size_mb:512,expandable_segments:True",
    )


@dataclass
class TrainConfig:
    """Training hyperparameters (defaults match src/train_one_model.ipynb)."""

    model_name: str = "indolem/indobert-base-uncased"
    num_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 4e-5
    warmup_steps: float = 0.1
    weight_decay: float = 0.01
    label_smoothing_factor: float = 0.05
    max_length: int = 128
    test_size: float = 0.2
    seed: int = 42
    logging_steps: int = 25
    use_augmentation: bool = True
    disable_tqdm: bool = False


def cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass


def _extract_epoch_history(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eval_logs = [entry for entry in log_history if "eval_loss" in entry]
    train_loss_by_epoch: dict[int, list[float]] = {}
    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            ep = int(np.ceil(entry["epoch"]))
            train_loss_by_epoch.setdefault(ep, []).append(float(entry["loss"]))

    epochs_summary: list[dict[str, Any]] = []
    for entry in eval_logs:
        ep = int(round(entry["epoch"]))
        tr_losses = train_loss_by_epoch.get(ep, [])
        epochs_summary.append(
            {
                "epoch": ep,
                "train_loss": float(np.mean(tr_losses)) if tr_losses else None,
                "eval_loss": float(entry.get("eval_loss", float("nan"))),
                "eval_accuracy": float(entry.get("eval_accuracy", float("nan"))),
                "eval_precision": float(entry.get("eval_precision", float("nan"))),
                "eval_recall": float(entry.get("eval_recall", float("nan"))),
                "eval_f1": float(entry.get("eval_f1", float("nan"))),
            }
        )
    return epochs_summary


def log_training_results(
    epoch_history: list[dict[str, Any]],
    mode: str,
    config: TrainConfig,
    log_file: str | Path,
) -> Path:
    """Write epoch-by-epoch metrics table (matching src/train_one_model.ipynb format)."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    spec = EXPERIMENTS[mode]

    lines = [
        "=" * 82,
        f"Timestamp     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Run ID        : {spec.run_id} ({spec.display_name})",
        f"num_epochs    : {config.num_epochs}",
        f"batch_size    : {config.batch_size}",
        f"learning_rate : {config.learning_rate}",
        f"warmup_steps  : {config.warmup_steps}",
        f"augmentation  : {config.use_augmentation}",
        "-" * 82,
        (
            f"{'Epoch':>5} | {'Training Loss':>13} | {'Validation Loss':>15} | "
            f"{'Accuracy':>8} | {'Precision':>9} | {'Recall':>8} | {'F1':>8}"
        ),
        "-" * 82,
    ]

    for row in epoch_history:
        tr_str = f"{row['train_loss']:.6f}" if row["train_loss"] is not None else "N/A"
        lines.append(
            f"{row['epoch']:>5} | {tr_str:>13} | {row['eval_loss']:>15.6f} | "
            f"{row['eval_accuracy']:>8.6f} | {row['eval_precision']:>9.6f} | "
            f"{row['eval_recall']:>8.6f} | {row['eval_f1']:>8.6f}"
        )

    lines.append("=" * 82)
    lines.append("")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return log_path


def save_eval_graph(
    epoch_history: list[dict[str, Any]],
    cm: np.ndarray,
    mode: str,
    image_path: str | Path,
    show: bool = False,
) -> Path:
    """Save 3-panel evaluation plot (Loss, Validation Accuracy %, Confusion Matrix)."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    spec = EXPERIMENTS[mode]

    epochs = [row["epoch"] for row in epoch_history]
    train_loss = [
        row["train_loss"] if row["train_loss"] is not None else float("nan")
        for row in epoch_history
    ]
    val_loss = [row["eval_loss"] for row in epoch_history]
    val_acc_pct = [row["eval_accuracy"] * 100.0 for row in epoch_history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"IndoBERT Evaluation - {spec.display_name} ({spec.run_id})", fontsize=13, fontweight="bold")

    # 1. Training vs Validation Loss
    axes[0].plot(epochs, train_loss, marker="o", label="Training Loss", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, marker="s", label="Validation Loss", color="#ff7f0e", linewidth=2)
    axes[0].set_title("Training & Validation Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. Validation Accuracy (%)
    axes[1].plot(epochs, val_acc_pct, marker="o", color="#2ca02c", linewidth=2)
    axes[1].set_title("Validation Accuracy Curve (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs)
    y_min = min(75.0, max(0.0, min(val_acc_pct) - 5.0)) if val_acc_pct else 0.0
    y_max = max(95.0, min(100.0, max(val_acc_pct) + 3.0)) if val_acc_pct else 100.0
    axes[1].set_ylim(y_min, y_max)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3. Confusion Matrix Heatmap
    axes[2].imshow(cm, interpolation="nearest", cmap="Blues")
    labels_text = ["Non-Bullying (0)", "Bullying (1)"]
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(labels_text)
    axes[2].set_yticklabels(labels_text)
    thresh = cm.max() / 2.0 if cm.size else 0.0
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
    axes[2].set_title("Confusion Matrix (Best Epoch)")
    axes[2].set_xlabel("Predicted Label")
    axes[2].set_ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(image_path, dpi=300)
    if show:
        plt.show()
    plt.close(fig)
    return image_path


def is_run_completed(mode: str, output_root: str | Path = DEFAULT_OUTPUT_ROOT) -> bool:
    """Return True if a run already has its saved metrics and saved model directory."""
    run_dir = Path(output_root) / mode
    return (run_dir / "metrics.json").exists() and (run_dir / "model" / "experiment_meta.json").exists()


def run_single_experiment(
    mode: str,
    config: TrainConfig | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    raw_csv_path: str | Path | None = None,
    force: bool = False,
    show_graph: bool = False,
) -> dict[str, Any]:
    """Run one preprocessing experiment end-to-end and keep its saved model and artifacts."""
    if mode not in EXPERIMENTS:
        valid = ", ".join(EXPERIMENT_ORDER)
        raise ValueError(f"Unknown experiment mode {mode!r}. Expected one of: {valid}")

    cfg = TrainConfig() if config is None else config
    spec = EXPERIMENTS[mode]
    output_root = Path(output_root)
    run_dir = output_root / mode
    model_dir = run_dir / "model"
    checkpoint_dir = run_dir / "_checkpoints"
    metrics_path = run_dir / "metrics.json"

    if not force and is_run_completed(mode, output_root):
        print(f"[SKIP] '{mode}' already completed at {run_dir} (use force=True / --force to re-run).", flush=True)
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    configure_rocm_env()
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    cleanup_gpu()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 82, flush=True)
    print(f"[RUN] {spec.run_id} - {spec.display_name}", flush=True)
    print(f"      {spec.description}", flush=True)
    print(
        f"      Device: {device} | E={cfg.num_epochs} BS={cfg.batch_size} "
        f"LR={cfg.learning_rate} WS={cfg.warmup_steps} Seed={cfg.seed}",
        flush=True,
    )
    print("=" * 82, flush=True)

    # 1. Build & export deterministic preprocessed dataset for this run
    df = build_experiment_dataframe(
        mode=mode,
        raw_csv_path=raw_csv_path,
        test_size=cfg.test_size,
        random_state=cfg.seed,
        use_augmentation=cfg.use_augmentation,
    )
    dataset_csv_path = run_dir / "dataset.csv"
    df.to_csv(dataset_csv_path, index=False)

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    X_train = df_train["clean_text"].astype(str).tolist()
    y_train = df_train["label"].astype(int).tolist()
    X_test = df_test["clean_text"].astype(str).tolist()
    y_test = df_test["label"].astype(int).tolist()
    raw_test = df_test["raw_text"].astype(str).tolist()

    n_aug = int(df_train["is_augmented"].sum())
    print(
        f"[DATA] Saved {dataset_csv_path} -> Train: {len(X_train)} (orig: {len(X_train) - n_aug}, aug: {n_aug}) | "
        f"Test: {len(X_test)}",
        flush=True,
    )

    # 2. Tokenize
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=cfg.max_length)
    test_encodings = tokenizer(X_test, truncation=True, padding=True, max_length=cfg.max_length)
    train_dataset = Dataset.from_dict({**dict(train_encodings), "labels": y_train})
    test_dataset = Dataset.from_dict({**dict(test_encodings), "labels": y_test})

    # 3. Initialize model & Trainer (exact configuration from src/train_one_model.ipynb)
    set_seed(cfg.seed)
    t0 = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=2, use_kernels=False
    )

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
        label_smoothing_factor=cfg.label_smoothing_factor,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=cfg.logging_steps,
        seed=cfg.seed,
        report_to="none",
        disable_tqdm=cfg.disable_tqdm,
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

    # 4. Log epoch history
    epoch_history = _extract_epoch_history(list(trainer.state.log_history))
    log_path = log_training_results(
        epoch_history, mode=mode, config=cfg, log_file=run_dir / "training_log.txt"
    )

    # 5. Evaluate best model of THIS run on test set
    predictions = trainer.predict(test_dataset)
    logits = predictions.predictions
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    y_pred = logits.argmax(-1)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", labels=[0, 1]
    )
    report_str = classification_report(
        y_test, y_pred, target_names=["Non-Bullying (0)", "Bullying (1)"], digits=4
    )

    print(f"\n=== CLASSIFICATION REPORT ({spec.display_name}) ===", flush=True)
    print(report_str, flush=True)
    print("Confusion Matrix:\n", cm, flush=True)

    # Save test predictions for FP/FN error analysis across runs
    df_preds = pd.DataFrame(
        {
            "raw_text": raw_test,
            "clean_text": X_test,
            "true_label": y_test,
            "pred_label": y_pred.tolist(),
            "prob_non_bullying": probs[:, 0].round(6),
            "prob_bullying": probs[:, 1].round(6),
            "is_error": [int(t != p) for t, p in zip(y_test, y_pred.tolist())],
        }
    )
    preds_path = run_dir / "predictions.csv"
    df_preds.to_csv(preds_path, index=False)

    # Save 3-panel evaluation plot
    graph_path = save_eval_graph(
        epoch_history, cm=cm, mode=mode, image_path=run_dir / "eval_graph.png", show=show_graph
    )

    # 6. Keep THIS run's fine-tuned model + tokenizer permanently in its own model/ folder
    if model_dir.exists():
        shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    best_epoch_row = max(epoch_history, key=lambda r: r["eval_f1"])
    final_epoch_row = epoch_history[-1]

    result_payload: dict[str, Any] = {
        "run_id": spec.run_id,
        "display_name": spec.display_name,
        "description": spec.description,
        "full_cleaning": spec.full_cleaning,
        "use_slang_map": spec.use_slang_map,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": device,
        "runtime_sec": round(runtime_sec, 2),
        "train_size": len(X_train),
        "train_orig_size": len(X_train) - n_aug,
        "train_aug_size": n_aug,
        "test_size": len(X_test),
        "best_epoch": int(best_epoch_row["epoch"]),
        "best_eval_loss": round(float(best_epoch_row["eval_loss"]), 6),
        "accuracy": round(float(acc), 6),
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1": round(float(f1), 6),
        "final_epoch": int(final_epoch_row["epoch"]),
        "final_eval_loss": round(float(final_epoch_row["eval_loss"]), 6),
        "final_f1": round(float(final_epoch_row["eval_f1"]), 6),
        "confusion_matrix": cm.tolist(),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "classification_report": report_str,
        "epoch_history": epoch_history,
        "config": asdict(cfg),
        "artifacts": {
            "model_dir": str(model_dir),
            "dataset_csv": str(dataset_csv_path),
            "predictions_csv": str(preds_path),
            "training_log": str(log_path),
            "eval_graph": str(graph_path),
        },
    }

    with open(model_dir / "experiment_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": spec.run_id,
                "display_name": spec.display_name,
                "full_cleaning": spec.full_cleaning,
                "use_slang_map": spec.use_slang_map,
                "saved_at": result_payload["timestamp"],
                "best_epoch": result_payload["best_epoch"],
                "accuracy": result_payload["accuracy"],
                "precision": result_payload["precision"],
                "recall": result_payload["recall"],
                "f1": result_payload["f1"],
                "config": asdict(cfg),
            },
            f,
            indent=2,
        )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    print(
        f"[SAVED] Model for '{mode}' saved to {model_dir}\n"
        f"        Best Ep={result_payload['best_epoch']} | F1={result_payload['f1']:.4f} | "
        f"Acc={result_payload['accuracy']:.4f} | Prec={result_payload['precision']:.4f} | "
        f"Rec={result_payload['recall']:.4f} | Loss={result_payload['best_eval_loss']:.4f} | "
        f"Time={runtime_sec:.1f}s",
        flush=True,
    )

    # Clean up temporary Trainer checkpoints and GPU memory (keep model_dir intact!)
    del predictions, trainer, model
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    cleanup_gpu()

    return result_payload


def load_experiment_results(
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    modes: Iterable[str] = EXPERIMENT_ORDER,
) -> list[dict[str, Any]]:
    """Load metrics.json for all completed runs in canonical order."""
    output_root = Path(output_root)
    results = []
    for mode in modes:
        metrics_path = output_root / mode / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                results.append(json.load(f))
    return results


def save_comparison_graph(
    results: list[dict[str, Any]],
    image_path: str | Path,
    show: bool = False,
) -> Path | None:
    """Save a 2-panel comparison figure across all completed runs."""
    if not results:
        return None

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    fig.suptitle("Preprocessing Ablation Comparison (IndoBERT)", fontsize=14, fontweight="bold")

    # Panel 1: Grouped Bar Chart of Test Metrics
    labels = [r["display_name"] for r in results]
    metric_keys = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    x = np.arange(len(labels))
    bar_width = 0.19
    all_vals = []
    for idx, ((key, title), color) in enumerate(zip(metric_keys, colors)):
        vals = [float(r[key]) * 100.0 for r in results]
        all_vals.extend(vals)
        offset = (idx - 1.5) * bar_width
        bars = axes[0].bar(x + offset, vals, width=bar_width, label=title, color=color, alpha=0.9)
        for bar, v in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    y_low = max(0.0, min(all_vals) - 8.0) if all_vals else 0.0
    axes[0].set_ylim(y_low, 102.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=12, ha="right")
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Test Metrics by Preprocessing Run")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.45)

    # Panel 2: Validation F1 across Epochs for all runs
    line_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    markers = ["o", "s", "^", "D"]
    for idx, r in enumerate(results):
        hist = r.get("epoch_history", [])
        if not hist:
            continue
        eps = [h["epoch"] for h in hist]
        f1s = [h["eval_f1"] * 100.0 for h in hist]
        axes[1].plot(
            eps,
            f1s,
            marker=markers[idx % len(markers)],
            color=line_colors[idx % len(line_colors)],
            linewidth=2,
            label=f"{r['display_name']} (best {r['f1'] * 100:.2f}%)",
        )
    axes[1].set_title("Validation F1 Curve by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score (%)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(image_path, dpi=300)
    if show:
        plt.show()
    plt.close(fig)
    return image_path


def summarize_experiments(
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    modes: Iterable[str] = EXPERIMENT_ORDER,
    show_graph: bool = False,
) -> pd.DataFrame:
    """Export comparison_summary.csv + comparison_graph.png and return summary DataFrame."""
    output_root = Path(output_root)
    results = load_experiment_results(output_root=output_root, modes=modes)
    if not results:
        print(f"[SUMMARY] No completed runs found in {output_root}.", flush=True)
        return pd.DataFrame()

    rows = []
    for r in results:
        rows.append(
            {
                "run_id": r["run_id"],
                "display_name": r["display_name"],
                "full_cleaning": r["full_cleaning"],
                "use_slang_map": r["use_slang_map"],
                "train_size": r["train_size"],
                "test_size": r["test_size"],
                "best_epoch": r["best_epoch"],
                "accuracy": r["accuracy"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "best_eval_loss": r["best_eval_loss"],
                "false_positives": r["false_positives"],
                "false_negatives": r["false_negatives"],
                "runtime_sec": r["runtime_sec"],
                "model_dir": r["artifacts"]["model_dir"],
            }
        )

    df_summary = pd.DataFrame(rows)
    summary_csv = output_root / "comparison_summary.csv"
    df_summary.to_csv(summary_csv, index=False)

    graph_path = save_comparison_graph(
        results, image_path=output_root / "comparison_graph.png", show=show_graph
    )

    print("\n" + "=" * 108, flush=True)
    print(f"PREPROCESSING EXPERIMENT COMPARISON ({len(results)} completed runs)", flush=True)
    print("=" * 108, flush=True)
    print(
        f"{'Run ID':<15} | {'BestEp':>6} | {'F1':>8} | {'Acc':>8} | {'Prec':>8} | "
        f"{'Rec':>8} | {'ValLoss':>8} | {'FP':>3} | {'FN':>3} | {'Time(s)':>7}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for row in rows:
        print(
            f"{row['run_id']:<15} | {row['best_epoch']:>6} | {row['f1']:>8.4f} | "
            f"{row['accuracy']:>8.4f} | {row['precision']:>8.4f} | {row['recall']:>8.4f} | "
            f"{row['best_eval_loss']:>8.4f} | {row['false_positives']:>3} | "
            f"{row['false_negatives']:>3} | {row['runtime_sec']:>7.1f}",
            flush=True,
        )
    print("=" * 108, flush=True)
    print(f"[SUMMARY] CSV saved to   : {summary_csv}", flush=True)
    if graph_path is not None:
        print(f"[SUMMARY] Graph saved to : {graph_path}", flush=True)
    print("[SUMMARY] Saved models:", flush=True)
    for row in rows:
        print(f"          - {row['run_id']:<15} -> {row['model_dir']}", flush=True)

    return df_summary


def predict_with_saved_model(
    comments: Iterable[str],
    model_dir: str | Path,
    mode: str | None = None,
    max_length: int = 128,
) -> pd.DataFrame:
    """Load one saved run's model, apply its matching preprocessor, and predict."""
    model_path = Path(model_dir)
    meta_path = model_path / "experiment_meta.json"
    if mode is None:
        if not meta_path.exists():
            raise ValueError(
                f"Cannot infer preprocessing mode because {meta_path} does not exist. Pass mode explicitly."
            )
        with open(meta_path, "r", encoding="utf-8") as f:
            mode = json.load(f)["run_id"]

    configure_rocm_env()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), use_kernels=False
    ).to(device)
    model.eval()

    comment_list = list(comments)
    rows = []
    try:
        for text in comment_list:
            cleaned = preprocess_text(text, mode)
            inputs = tokenizer(
                cleaned,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1)[0]
                pred_idx = int(torch.argmax(probs).item())
                confidence = float(probs[pred_idx].item()) * 100.0

            rows.append(
                {
                    "Komentar Asli": text,
                    "Hasil Preprocessing": cleaned,
                    "Prediksi Kategori": "Bullying" if pred_idx == 1 else "Non-bullying",
                    "Confidence": f"{confidence:.2f}%",
                    "prob_bullying": round(float(probs[1].item()), 6),
                }
            )
    finally:
        del model, tokenizer
        cleanup_gpu()

    return pd.DataFrame(rows)


def compare_saved_models(
    comments: Iterable[str] | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    modes: Iterable[str] = EXPERIMENT_ORDER,
) -> pd.DataFrame:
    """Run batch inference across all saved models and return a side-by-side table."""
    output_root = Path(output_root)
    comment_list = list(DEFAULT_SAMPLE_COMMENTS if comments is None else comments)
    df_out = pd.DataFrame({"Komentar Asli": comment_list})

    loaded_any = False
    for mode in modes:
        model_dir = output_root / mode / "model"
        if not model_dir.exists():
            print(f"[COMPARE] Skipping '{mode}' (no saved model at {model_dir}).", flush=True)
            continue
        loaded_any = True
        df_pred = predict_with_saved_model(comment_list, model_dir=model_dir, mode=mode)
        df_out[mode] = [
            f"{lbl} ({conf})"
            for lbl, conf in zip(df_pred["Prediksi Kategori"], df_pred["Confidence"])
        ]

    if not loaded_any:
        print(f"[COMPARE] No saved models found under {output_root}.", flush=True)
    return df_out
