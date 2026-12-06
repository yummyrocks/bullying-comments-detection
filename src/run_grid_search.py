import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT = SRC_DIR / "grid_search_worker.py"
RESULTS_CSV = SRC_DIR / "grid_search_results.csv"

NUM_EPOCHS_LIST = [3, 4, 5]
LEARNING_RATES = [1e-5, 2e-5, 3e-5, 4e-5, 5e-5]
WARMUP_STEPS_LIST = [0.1, 0.2, 0.3, 0.4]
BATCH_SIZES = [16, 32]

RUNS_PER_WORKER = 3


def config_key(num_of_epochs, batch_size, learning_rate, warmup_steps):
    return (
        int(num_of_epochs),
        int(batch_size),
        f"{float(learning_rate):.1e}",
        f"{float(warmup_steps):.2f}",
    )


def build_all_configs():
    configs = []
    for num_of_epochs, learning_rate, warmup_steps, batch_size in itertools.product(
        NUM_EPOCHS_LIST, LEARNING_RATES, WARMUP_STEPS_LIST, BATCH_SIZES
    ):
        configs.append(
            {
                "num_of_epochs": num_of_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "warmup_steps": warmup_steps,
            }
        )
    return configs


def load_completed_keys(csv_path=RESULTS_CSV):
    completed = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return completed
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                completed.add(
                    config_key(
                        row["num_of_epochs"],
                        row["batch_size"],
                        row["learning_rate"],
                        row["warmup_steps"],
                    )
                )
            except (KeyError, ValueError, TypeError):
                continue
    return completed


def print_summary(csv_path=RESULTS_CSV, top_k=10):
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        print("[SUMMARY] No results found.")
        return
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (float(r["best_f1"]), float(r["best_accuracy"])), reverse=True)
    print("\n" + "=" * 95)
    print(f"GRID SEARCH SUMMARY ({len(rows)} total completed runs) - TOP {min(top_k, len(rows))}")
    print("=" * 95)
    print(
        f"{'Rank':>4} | {'E':>2} | {'BS':>2} | {'LR':>7} | {'WS':>4} | "
        f"{'BestEp':>6} | {'BestF1':>8} | {'BestAcc':>8} | {'Prec':>8} | {'Rec':>8} | {'ValLoss':>8}"
    )
    print("-" * 95)
    for idx, r in enumerate(rows[:top_k], start=1):
        print(
            f"{idx:>4} | {int(r['num_of_epochs']):>2} | {int(r['batch_size']):>2} | "
            f"{float(r['learning_rate']):>7.1e} | {float(r['warmup_steps']):>4.1f} | "
            f"{int(r['best_epoch']):>6} | {float(r['best_f1']):>8.6f} | "
            f"{float(r['best_accuracy']):>8.6f} | {float(r['best_precision']):>8.6f} | "
            f"{float(r['best_recall']):>8.6f} | {float(r['best_eval_loss']):>8.6f}"
        )
    print("=" * 95, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Crash-safe IndoBERT 120-run grid search orchestrator")
    parser.add_argument(
        "--runs-per-worker",
        type=int,
        default=RUNS_PER_WORKER,
        help="Number of training runs per fresh worker subprocess (default: 3)",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional cap on how many pending runs to execute (useful for sanity checks)",
    )
    args = parser.parse_args()

    all_configs = build_all_configs()
    completed = load_completed_keys()
    pending = [
        cfg
        for cfg in all_configs
        if config_key(
            cfg["num_of_epochs"],
            cfg["batch_size"],
            cfg["learning_rate"],
            cfg["warmup_steps"],
        )
        not in completed
    ]

    if args.max_runs is not None:
        pending = pending[: args.max_runs]

    total_grid = len(all_configs)
    print(
        f"[ORCHESTRATOR] Grid total: {total_grid} | Already completed: {len(completed)} | "
        f"To run now: {len(pending)} | Runs per worker: {args.runs_per_worker}",
        flush=True,
    )

    if not pending:
        print("[ORCHESTRATOR] All grid search combinations are already completed!", flush=True)
        print_summary()
        return

    t_start = time.perf_counter()
    num_batches = (len(pending) + args.runs_per_worker - 1) // args.runs_per_worker

    for batch_idx in range(num_batches):
        batch = pending[batch_idx * args.runs_per_worker : (batch_idx + 1) * args.runs_per_worker]
        done_so_far = len(load_completed_keys())
        print(
            f"\n[ORCHESTRATOR] Spawning fresh worker {batch_idx + 1}/{num_batches} "
            f"(overall progress: {done_so_far}/{total_grid})...",
            flush=True,
        )
        cmd = [
            sys.executable,
            str(WORKER_SCRIPT),
            "--configs-json",
            json.dumps(batch),
        ]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(
                f"[ORCHESTRATOR] ERROR: Worker {batch_idx + 1}/{num_batches} exited with code {result.returncode}. "
                f"Progress is saved in {RESULTS_CSV}. Re-run this script to resume.",
                flush=True,
            )
            sys.exit(result.returncode)

    elapsed = time.perf_counter() - t_start
    print(f"\n[ORCHESTRATOR] Finished requested runs in {elapsed / 60:.2f} minutes.", flush=True)
    print_summary()


if __name__ == "__main__":
    main()
