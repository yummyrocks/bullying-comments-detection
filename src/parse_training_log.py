#!/usr/bin/env python3
"""Parse grid search training_log.txt and sort runs from best to worst performance."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "grid_search_logs" / "training_log.txt"

HIGHER_IS_BETTER = {"f1", "accuracy", "precision", "recall"}
LOWER_IS_BETTER = {"validation_loss", "training_loss"}
ALL_METRICS = (*HIGHER_IS_BETTER, *LOWER_IS_BETTER)


@dataclass
class EpochResult:
    epoch: int
    training_loss: float
    validation_loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass
class RunResult:
    run_id: int
    timestamp: str
    num_of_epochs: int
    batch_size: int
    learning_rate: float
    warmup_steps: float
    epochs: list[EpochResult]


@dataclass
class RankedRow:
    run_id: int
    timestamp: str
    num_of_epochs: int
    batch_size: int
    learning_rate: float
    warmup_steps: float
    epoch: int
    training_loss: float
    validation_loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float


METADATA_RE = re.compile(r"^\s*([A-Za-z_]+)\s*:\s*(.+?)\s*$")
EPOCH_ROW_RE = re.compile(
    r"^\s*(\d+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*"
    r"([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*$"
)


def parse_training_log(log_path: Path) -> list[RunResult]:
    """Parse all experiment blocks from a training_log.txt file."""
    text = log_path.read_text(encoding="utf-8")
    runs: list[RunResult] = []

    meta: dict[str, str] = {}
    epochs: list[EpochResult] = []

    def flush_run() -> None:
        if not meta or not epochs:
            return
        runs.append(
            RunResult(
                run_id=len(runs) + 1,
                timestamp=meta["Timestamp"],
                num_of_epochs=int(meta["num_of_epochs"]),
                batch_size=int(meta["batch_size"]),
                learning_rate=float(meta["learning_rate"]),
                warmup_steps=float(meta["warmup_steps"]),
                epochs=list(epochs),
            )
        )
        meta.clear()
        epochs.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush_run()
            continue

        if set(stripped) == {"="}:
            if epochs:
                flush_run()
            continue

        if set(stripped) == {"-"} or stripped.startswith("Epoch |"):
            continue

        if row_match := EPOCH_ROW_RE.match(line):
            epochs.append(
                EpochResult(
                    epoch=int(row_match.group(1)),
                    training_loss=float(row_match.group(2)),
                    validation_loss=float(row_match.group(3)),
                    accuracy=float(row_match.group(4)),
                    precision=float(row_match.group(5)),
                    recall=float(row_match.group(6)),
                    f1=float(row_match.group(7)),
                )
            )
            continue

        if meta_match := METADATA_RE.match(line):
            meta[meta_match.group(1)] = meta_match.group(2)

    flush_run()
    return runs


def metric_sort_key(metric: str, row: EpochResult | RankedRow) -> tuple[float, ...]:
    """Return a sort key where smaller tuple values come first (best -> worst)."""
    primary = getattr(row, metric)
    primary_key = -primary if metric in HIGHER_IS_BETTER else primary
    # Tie-breakers: higher F1, higher accuracy, lower validation loss
    return (primary_key, -row.f1, -row.accuracy, row.validation_loss)


def to_ranked_row(run: RunResult, ep: EpochResult) -> RankedRow:
    return RankedRow(
        run_id=run.run_id,
        timestamp=run.timestamp,
        num_of_epochs=run.num_of_epochs,
        batch_size=run.batch_size,
        learning_rate=run.learning_rate,
        warmup_steps=run.warmup_steps,
        epoch=ep.epoch,
        training_loss=ep.training_loss,
        validation_loss=ep.validation_loss,
        accuracy=ep.accuracy,
        precision=ep.precision,
        recall=ep.recall,
        f1=ep.f1,
    )


def rank_runs(runs: list[RunResult], metric: str = "f1", epoch_mode: str = "best") -> list[RankedRow]:
    """Select epochs according to epoch_mode and sort from best to worst."""
    rows: list[RankedRow] = []
    for run in runs:
        if epoch_mode == "best":
            best_ep = min(run.epochs, key=lambda ep: metric_sort_key(metric, ep))
            rows.append(to_ranked_row(run, best_ep))
        elif epoch_mode == "last":
            rows.append(to_ranked_row(run, run.epochs[-1]))
        elif epoch_mode == "all":
            rows.extend(to_ranked_row(run, ep) for ep in run.epochs)
        else:
            raise ValueError(f"Unsupported epoch_mode: {epoch_mode}")

    rows.sort(key=lambda r: metric_sort_key(metric, r))
    return rows


def format_table(rows: list[RankedRow]) -> str:
    headers = [
        "Rank",
        "Run",
        "Epochs",
        "BestEp",
        "BS",
        "LR",
        "Warmup",
        "F1",
        "Accuracy",
        "Precision",
        "Recall",
        "Val Loss",
        "Train Loss",
        "Timestamp",
    ]
    formatted_rows = [
        [
            str(rank),
            str(r.run_id),
            str(r.num_of_epochs),
            str(r.epoch),
            str(r.batch_size),
            f"{r.learning_rate:g}",
            f"{r.warmup_steps:g}",
            f"{r.f1:.6f}",
            f"{r.accuracy:.6f}",
            f"{r.precision:.6f}",
            f"{r.recall:.6f}",
            f"{r.validation_loss:.6f}",
            f"{r.training_loss:.6f}",
            r.timestamp,
        ]
        for rank, r in enumerate(rows, start=1)
    ]

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in formatted_rows)) if formatted_rows else len(headers[i])
        for i in range(len(headers))
    ]

    def fmt_line(cols: list[str]) -> str:
        return " | ".join(
            col.ljust(widths[i]) if i == len(cols) - 1 else col.rjust(widths[i])
            for i, col in enumerate(cols)
        )

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_line(headers), sep, *(fmt_line(row) for row in formatted_rows)]
    return "\n".join(lines)


def write_csv(rows: list[RankedRow], output_path: Path) -> None:
    fieldnames = [
        "rank",
        "run_id",
        "timestamp",
        "num_of_epochs",
        "epoch",
        "batch_size",
        "learning_rate",
        "warmup_steps",
        "f1",
        "accuracy",
        "precision",
        "recall",
        "validation_loss",
        "training_loss",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, r in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "run_id": r.run_id,
                    "timestamp": r.timestamp,
                    "num_of_epochs": r.num_of_epochs,
                    "epoch": r.epoch,
                    "batch_size": r.batch_size,
                    "learning_rate": r.learning_rate,
                    "warmup_steps": r.warmup_steps,
                    "f1": r.f1,
                    "accuracy": r.accuracy,
                    "precision": r.precision,
                    "recall": r.recall,
                    "validation_loss": r.validation_loss,
                    "training_loss": r.training_loss,
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse training_log.txt and sort grid search runs from best to worst."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help=f"Path to training_log.txt (default: {DEFAULT_LOG_PATH})",
    )
    parser.add_argument(
        "-m",
        "--metric",
        choices=sorted(ALL_METRICS),
        default="f1",
        help="Metric to sort by (default: f1)",
    )
    parser.add_argument(
        "-e",
        "--epoch-mode",
        choices=["best", "last", "all"],
        default="best",
        help="Per-run epoch selection: best epoch, last epoch, or all epochs (default: best)",
    )
    parser.add_argument(
        "-n",
        "--top",
        type=int,
        default=None,
        help="Show only the top N rows (default: all)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to export sorted results as CSV",
    )
    args = parser.parse_args()

    runs = parse_training_log(args.input)
    ranked = rank_runs(runs, metric=args.metric, epoch_mode=args.epoch_mode)

    if args.output is not None:
        write_csv(ranked, args.output)
        print(f"Saved {len(ranked)} sorted rows to {args.output}")

    displayed = ranked[: args.top] if args.top is not None else ranked
    print(f"Parsed {len(runs)} runs ({len(ranked)} rows) | Sorted by: {args.metric} (epoch_mode={args.epoch_mode})")
    print()
    print(format_table(displayed))


if __name__ == "__main__":
    main()
