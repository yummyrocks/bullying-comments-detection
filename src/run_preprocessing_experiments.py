"""Easy CLI runner for the 4 preprocessing ablation experiments.

Runs (each saves its own fine-tuned model under src/preprocessing_experiments/<run_id>/model/):
  1. minimal        - Minimal preprocessing (only remove <USERNAME> / USERNAME)
  2. minimal_slang  - Minimal preprocessing + SLANG_MAP
  3. full           - Full preprocessing (train_one_model.ipynb cleaning without SLANG_MAP)
  4. full_slang     - Full preprocessing + SLANG_MAP (exact train_one_model.ipynb pipeline)

By default, each run executes in a fresh worker subprocess so ROCm/CUDA VRAM is
completely released between runs and completed runs are never lost on crashes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fp_machine_learning.experiment import (
    DEFAULT_OUTPUT_ROOT,
    TrainConfig,
    compare_saved_models,
    is_run_completed,
    run_single_experiment,
    summarize_experiments,
)
from fp_machine_learning.preprocessing import (
    DEFAULT_SAMPLE_COMMENTS,
    EXPERIMENT_ORDER,
    EXPERIMENTS,
    build_experiment_dataframe,
    preview_preprocessing,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run and compare the 4 IndoBERT preprocessing experiments (keeps all 4 models)."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        choices=list(EXPERIMENT_ORDER),
        default=list(EXPERIMENT_ORDER),
        help="Subset of experiments to run in order (default: all 4 runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root directory to store per-run models and results (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="Optional explicit path to ig_comment.csv.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5, matching src/train_one_model.ipynb).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Train/eval batch size (default: 32, matching src/train_one_model.ipynb).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=4e-5,
        help="Learning rate (default: 4e-5, matching src/train_one_model.ipynb).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=float,
        default=0.1,
        help="Warmup steps / ratio (default: 0.1, matching src/train_one_model.ipynb).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split, shuffling, and training (default: 42).",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable short-comment training augmentation.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run experiments even if saved model and metrics already exist.",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run all selected experiments in the current Python process instead of spawning one fresh worker subprocess per run.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Only preview how the 4 preprocessing modes transform sample comments and print dataset split sizes (no training).",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip training; regenerate comparison summary/graph and compare all saved models on test comments.",
    )
    parser.add_argument(
        "--comments",
        nargs="+",
        default=None,
        help="Custom comments to test across all saved models when using --compare-only or after training.",
    )
    parser.add_argument(
        "--skip-sample-inference",
        action="store_true",
        help="Skip running inference on sample comments after training finishes.",
    )
    parser.add_argument(
        "--worker-run",
        choices=list(EXPERIMENT_ORDER),
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def make_config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        use_augmentation=not args.no_augmentation,
        disable_tqdm=args.worker_run is not None,
    )


def run_preview(args: argparse.Namespace) -> None:
    print("=" * 95)
    print("PREPROCESSING MODES OVERVIEW")
    print("=" * 95)
    for mode in args.runs:
        spec = EXPERIMENTS[mode]
        print(f"- {spec.run_id:<15} | {spec.display_name:<22} | {spec.description}")

    print("\n" + "=" * 95)
    print("DATASET SPLIT SIZES (SHARED FIXED TEST SET)")
    print("=" * 95)
    for mode in args.runs:
        df = build_experiment_dataframe(
            mode=mode,
            raw_csv_path=args.raw_csv,
            random_state=args.seed,
            use_augmentation=not args.no_augmentation,
        )
        n_train = int((df["split"] == "train").sum())
        n_aug = int(df["is_augmented"].sum())
        n_test = int((df["split"] == "test").sum())
        print(
            f"- {mode:<15} | train={n_train} (orig={n_train - n_aug}, aug={n_aug}) | test={n_test}"
        )

    print("\n" + "=" * 95)
    print("SAMPLE TRANSFORMATIONS")
    print("=" * 95)
    df_preview = preview_preprocessing(comments=args.comments, modes=args.runs)
    for idx, row in df_preview.iterrows():
        print(f"\n[Sample {idx + 1}] RAW          : {row['raw']}")
        for mode in args.runs:
            print(f"           {mode:<13}: {row[mode]}")


def run_compare(args: argparse.Namespace) -> None:
    summarize_experiments(output_root=args.output_dir, modes=args.runs)
    comments = args.comments if args.comments is not None else DEFAULT_SAMPLE_COMMENTS
    df_cmp = compare_saved_models(
        comments=comments, output_root=args.output_dir, modes=args.runs
    )
    if len(df_cmp.columns) > 1:
        print("\n" + "=" * 108)
        print("SIDE-BY-SIDE SAMPLE PREDICTIONS ACROSS SAVED MODELS")
        print("=" * 108)
        print(df_cmp.to_string(index=False))


def spawn_worker(mode: str, args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-run",
        mode,
        "--output-dir",
        str(args.output_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--warmup-steps",
        str(args.warmup_steps),
        "--seed",
        str(args.seed),
    ]
    if args.raw_csv is not None:
        cmd.extend(["--raw-csv", str(args.raw_csv)])
    if args.no_augmentation:
        cmd.append("--no-augmentation")
    if args.force:
        cmd.append("--force")

    result = subprocess.run(cmd)
    return result.returncode


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Internal single-run worker mode (used for crash-safe ROCm/VRAM isolation)
    if args.worker_run is not None:
        cfg = make_config(args)
        run_single_experiment(
            mode=args.worker_run,
            config=cfg,
            output_root=args.output_dir,
            raw_csv_path=args.raw_csv,
            force=args.force,
        )
        return

    if args.preview_only:
        run_preview(args)
        return

    if args.compare_only:
        run_compare(args)
        return

    cfg = make_config(args)
    selected_runs = list(args.runs)
    print(
        f"[EXPERIMENT SUITE] Runs: {', '.join(selected_runs)} | Output: {args.output_dir} | "
        f"E={cfg.num_epochs} BS={cfg.batch_size} LR={cfg.learning_rate} WS={cfg.warmup_steps} "
        f"Aug={cfg.use_augmentation} | Isolated workers: {not args.in_process}",
        flush=True,
    )

    t_start = time.perf_counter()
    for idx, mode in enumerate(selected_runs, start=1):
        if not args.force and is_run_completed(mode, args.output_dir):
            print(
                f"\n[{idx}/{len(selected_runs)}] Skipping '{mode}' (already completed; pass --force to re-run).",
                flush=True,
            )
            continue

        print(
            f"\n[{idx}/{len(selected_runs)}] Starting '{mode}' ({EXPERIMENTS[mode].display_name})...",
            flush=True,
        )
        if args.in_process:
            run_single_experiment(
                mode=mode,
                config=cfg,
                output_root=args.output_dir,
                raw_csv_path=args.raw_csv,
                force=args.force,
            )
        else:
            rc = spawn_worker(mode, args)
            if rc != 0:
                print(
                    f"[ERROR] Worker for '{mode}' exited with code {rc}. "
                    f"Completed runs are preserved in {args.output_dir}. Re-run to resume.",
                    flush=True,
                )
                sys.exit(rc)

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"\n[EXPERIMENT SUITE] Finished all requested runs in {total_min:.2f} minutes.", flush=True)

    summarize_experiments(output_root=args.output_dir, modes=selected_runs)

    if not args.skip_sample_inference:
        comments = args.comments if args.comments is not None else DEFAULT_SAMPLE_COMMENTS
        df_cmp = compare_saved_models(
            comments=comments, output_root=args.output_dir, modes=selected_runs
        )
        if len(df_cmp.columns) > 1:
            print("\n" + "=" * 108)
            print("SIDE-BY-SIDE SAMPLE PREDICTIONS ACROSS SAVED MODELS")
            print("=" * 108)
            print(df_cmp.to_string(index=False))


if __name__ == "__main__":
    main()
