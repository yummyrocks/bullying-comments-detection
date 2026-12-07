"""IndoBERT Indonesian bullying comments detection & preprocessing experiment suite."""

from .colab_utils import is_colab, is_rocm_host, setup_colab_env
from .experiment import (
    DEFAULT_OUTPUT_ROOT,
    TrainConfig,
    compare_saved_models,
    is_run_completed,
    load_experiment_results,
    predict_with_saved_model,
    run_single_experiment,
    summarize_experiments,
)
from .metrics import (
    accuracy_score,
    classification_report,
    compute_metrics,
    confusion_matrix,
    precision_recall_fscore_support,
    stratified_split_indices,
    stratified_train_test_split,
)
from .preprocessing import (
    DEFAULT_SAMPLE_COMMENTS,
    EXPERIMENT_ORDER,
    EXPERIMENTS,
    SHORT_BULLYING_AUG,
    SHORT_NON_BULLYING_AUG,
    SLANG_MAP,
    ExperimentSpec,
    apply_slang_map,
    build_experiment_dataframe,
    load_raw_with_fixed_split,
    preprocess_text,
    preview_preprocessing,
    resolve_raw_dataset_path,
)

__all__ = [
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_SAMPLE_COMMENTS",
    "EXPERIMENTS",
    "EXPERIMENT_ORDER",
    "ExperimentSpec",
    "SHORT_BULLYING_AUG",
    "SHORT_NON_BULLYING_AUG",
    "SLANG_MAP",
    "TrainConfig",
    "accuracy_score",
    "apply_slang_map",
    "build_experiment_dataframe",
    "classification_report",
    "compare_saved_models",
    "compute_metrics",
    "confusion_matrix",
    "is_colab",
    "is_rocm_host",
    "is_run_completed",
    "load_experiment_results",
    "load_raw_with_fixed_split",
    "precision_recall_fscore_support",
    "predict_with_saved_model",
    "preprocess_text",
    "preview_preprocessing",
    "resolve_raw_dataset_path",
    "run_single_experiment",
    "setup_colab_env",
    "stratified_split_indices",
    "stratified_train_test_split",
    "summarize_experiments",
]


def main() -> None:
    print("Use `uv run python src/run_preprocessing_experiments.py` to run the 4 preprocessing experiments.")
