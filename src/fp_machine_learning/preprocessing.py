"""Preprocessing pipelines and dataset preparation for the 4 ablation experiments.

Refers directly to src/main.ipynb for SLANG_MAP, full cleaning rules,
short-comment augmentation lists, and default test samples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .metrics import stratified_split_indices

SLANG_MAP: dict[str, str] = {
    # Variasi "bangsat"
    "bgsd": "bangsat",
    "bgst": "bangsat",
    "bangsad": "bangsat",
    "bngst": "bangsat",
    "bngsd": "bangsat",
    "bangst": "bangsat",
    "bangsd": "bangsat",
    "bgsat": "bangsat",
    "bangsat": "bangsat",
    # Variasi "anjing"
    "ajg": "anjing",
    "anjg": "anjing",
    "anjng": "anjing",
    "anjink": "anjing",
    "anjeng": "anjing",
    "njing": "anjing",
    "njg": "anjing",
    "ajng": "anjing",
    "anjing": "anjing",
    # Variasi "goblok"
    "gblk": "goblok",
    "gblg": "goblok",
    "goblog": "goblok",
    "gblok": "goblok",
    "goblok": "goblok",
    # Variasi "tolol"
    "tll": "tolol",
    "tlol": "tolol",
    "tolol": "tolol",
    # Variasi "kontol"
    "kntl": "kontol",
    "kntol": "kontol",
    "kontl": "kontol",
    "kontol": "kontol",
    # Variasi "bego" & "bodoh"
    "bgo": "bego",
    "begok": "bego",
    "bego": "bego",
    "bdh": "bodoh",
    "bodoh": "bodoh",
    # Variasi "bacot"
    "bct": "bacot",
    "bcot": "bacot",
    "bacod": "bacot",
    "bacot": "bacot",
    # Variasi "bajingan"
    "bjngn": "bajingan",
    "bjingan": "bajingan",
    "bajingn": "bajingan",
    "bajingan": "bajingan",
    # Variasi umpatan umum lainnya
    "mmk": "memek",
    "mmek": "memek",
    "memek": "memek",
    "ngntt": "ngentot",
    "ngntot": "ngentot",
    "ngentod": "ngentot",
    "ngentot": "ngentot",
    "jnck": "jancok",
    "jncok": "jancok",
    "jancuk": "jancok",
    "jncuk": "jancok",
    "jancok": "jancok",
    "taik": "tai",
    "lnte": "lonte",
    "lonthe": "lonte",
    "lonte": "lonte",
    "kmprt": "kampret",
    "kmpret": "kampret",
    "kampret": "kampret",
    "brngsk": "brengsek",
    "brngsek": "brengsek",
    "brengsek": "brengsek",
}

SHORT_BULLYING_AUG: list[str] = [
    "bangsat",
    "bangsat lu",
    "dasar bangsat",
    "bangsat banget",
    "bangsat lo",
    "orang bangsat",
    "anak bangsat",
    "bangsat kau",
    "dasar bangsat lu",
    "bangsat bener dah",
    "anjing",
    "anjing lu",
    "dasar anjing",
    "anjing banget",
    "goblok",
    "goblok lu",
    "dasar goblok",
    "goblok banget",
    "tolol",
    "tolol lu",
    "dasar tolol",
    "tolol banget",
    "bego",
    "bego lu",
    "dasar bego",
    "bodoh",
    "bodoh lu",
    "kontol",
    "kontol lu",
    "bacot",
    "bacot lu",
    "banyak bacot",
    "bajingan",
    "dasar bajingan",
    "kampret",
    "kampret lu",
    "brengsek",
    "dasar brengsek",
    "jancok",
    "jancok lu",
    "tai lu",
    "dasar asu",
    "memek",
    "ngentot",
    "lonte",
    "dasar lonte",
    "dasar sampah",
    "sampah masyarakat",
    "mati aja lu",
    "mending mati aja",
    "muka lu jelek",
    "najis banget lu",
]

SHORT_NON_BULLYING_AUG: list[str] = [
    "anak bangsa",
    "cinta bangsa",
    "pahlawan bangsa",
    "generasi bangsa",
    "bangsa yang besar",
    "kemajuan bangsa",
    "persatuan bangsa",
    "bangsa maju",
    "bagus banget",
    "keren sekali",
    "semangat terus",
    "sukses selalu",
    "mantap jiwa",
    "terima kasih",
    "sehat selalu",
]

DEFAULT_SAMPLE_COMMENTS: list[str] = [
    "bangsat",
    "bgsd",
    "bangsad",
    "bgst",
    "bangsatttt",
    "Bangsat lu",
    "anjing",
    "Bangsat Lu anjing",
    "Kakak mending mati aja deh",
    "gblk",
    "tll",
    "b*n*s*t",
    "Ajg",
    "anj**g",
    "k*nt*l",
    "bangsa",
    "bangsa indonesia",
    "semangat kak",
    "keren banget",
    "kamu gak tolol kok kak",
]


@dataclass(frozen=True)
class ExperimentSpec:
    run_id: str
    display_name: str
    full_cleaning: bool
    use_slang_map: bool
    description: str


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "minimal": ExperimentSpec(
        run_id="minimal",
        display_name="Minimal Preprocessing",
        full_cleaning=False,
        use_slang_map=False,
        description="Only remove <USERNAME> / USERNAME and tidy extra spaces; keep original punctuation, symbols, and casing.",
    ),
    "minimal_slang": ExperimentSpec(
        run_id="minimal_slang",
        display_name="Minimal + Slang Map",
        full_cleaning=False,
        use_slang_map=True,
        description="Minimal preprocessing + SLANG_MAP word normalization while preserving punctuation and sentence structure.",
    ),
    "full": ExperimentSpec(
        run_id="full",
        display_name="Full Preprocessing",
        full_cleaning=True,
        use_slang_map=False,
        description="Full cleaning from main.ipynb (remove <USERNAME>, strip outer quotes, lowercase, remove URLs & non-alphanumeric, collapse 3+ repeated letters) without SLANG_MAP.",
    ),
    "full_slang": ExperimentSpec(
        run_id="full_slang",
        display_name="Full + Slang Map",
        full_cleaning=True,
        use_slang_map=True,
        description="Full cleaning + SLANG_MAP normalization (exact preprocess_bert pipeline from src/main.ipynb).",
    ),
}

EXPERIMENT_ORDER: tuple[str, ...] = tuple(EXPERIMENTS.keys())

_USERNAME_RE = re.compile(r"<USERNAME>|\bUSERNAME\b", flags=re.IGNORECASE)
_HANDLE_RE = re.compile(r"@\S+", flags=re.IGNORECASE)
_URL_RE = re.compile(r"http\S+|www\S+|https\S+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_REPEAT_3PLUS_RE = re.compile(r"([a-z])\1{2,}")
_REPEAT_2PLUS_RE = re.compile(r"([a-z])\1+")
_WORD_BOUNDARY_ALPHA_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]+)(?![A-Za-z0-9])")
_WHITESPACE_RE = re.compile(r"\s+")


def apply_slang_map(text: str, slang_map: dict[str, str] | None = None) -> str:
    """Normalize slang tokens using word boundaries so punctuation is preserved.

    Checks exact lowercase match first, then falls back to collapsing repeated
    letters (e.g. 'bangsatttt' / 'bgstt') just like src/main.ipynb.
    """
    mapping = SLANG_MAP if slang_map is None else slang_map

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        low = tok.lower()
        if low in mapping:
            return mapping[low]
        dedup_tok = _REPEAT_2PLUS_RE.sub(r"\1", low)
        if dedup_tok in mapping:
            return mapping[dedup_tok]
        return tok

    return _WORD_BOUNDARY_ALPHA_RE.sub(_replace, text)


def preprocess_text(text: str, mode: str) -> str:
    """Preprocess a single comment according to one of the 4 experiment modes."""
    if mode not in EXPERIMENTS:
        valid = ", ".join(EXPERIMENT_ORDER)
        raise ValueError(f"Unknown preprocessing mode {mode!r}. Expected one of: {valid}")
    if not isinstance(text, str):
        return ""

    spec = EXPERIMENTS[mode]

    # Step 1 (shared across all 4 runs): delete <USERNAME> / USERNAME & handle (@adkos)
    cleaned = _USERNAME_RE.sub("", text)
    cleaned = _HANDLE_RE.sub("", cleaned)
    cleaned = _URL_RE.sub("", cleaned)


    # Step 2 (full runs only): exact full cleaning from src/main.ipynb
    if spec.full_cleaning:
        cleaned = cleaned.strip('"').lower()
        cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
        cleaned = _REPEAT_3PLUS_RE.sub(r"\1", cleaned)

    # Step 3 (slang_map runs only): normalize slang/abbreviations
    if spec.use_slang_map:
        cleaned = apply_slang_map(cleaned)

    # Tidy extra whitespace left by removals
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def resolve_raw_dataset_path(raw_csv_path: str | Path | None = None) -> Path:
    """Locate src/ig_comment.csv regardless of whether invoked from repo root or src/."""
    if raw_csv_path is not None:
        path = Path(raw_csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Raw dataset not found: {path}")
        return path

    pkg_src_dir = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_src_dir / "ig_comment.csv",
        Path("ig_comment.csv"),
        Path("src/ig_comment.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate ig_comment.csv. Pass raw_csv_path explicitly."
    )


def load_raw_with_fixed_split(
    raw_csv_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load raw dataset, deduplicate by Komentar, and assign a fixed stratified split.

    Splitting BEFORE preprocessing guarantees all 4 runs are evaluated on the
    exact same test comments (no split drift across preprocessing modes).
    """
    path = resolve_raw_dataset_path(raw_csv_path)
    df_raw = pd.read_csv(path)
    df_raw = df_raw.drop_duplicates(subset=["Komentar"]).reset_index(drop=True)
    df_raw["label"] = df_raw["Kategori"].map({"Non-bullying": 0, "Bullying": 1})
    df_raw = df_raw.dropna(subset=["Komentar", "label"]).reset_index(drop=True)
    df_raw["label"] = df_raw["label"].astype(int)

    train_idx, test_idx = stratified_split_indices(
        df_raw["label"].tolist(), test_size=test_size, random_state=random_state
    )

    df_train = df_raw.iloc[train_idx].copy()
    df_train["split"] = "train"
    df_test = df_raw.iloc[test_idx].copy()
    df_test["split"] = "test"

    df_combined = pd.concat([df_train, df_test], ignore_index=True)
    df_combined = df_combined.rename(columns={"Komentar": "raw_text"})
    return df_combined[["raw_text", "Kategori", "label", "split"]]


def build_experiment_dataframe(
    mode: str,
    raw_csv_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    use_augmentation: bool = True,
) -> pd.DataFrame:
    """Build the full train+test DataFrame for a specific preprocessing experiment mode."""
    if mode not in EXPERIMENTS:
        valid = ", ".join(EXPERIMENT_ORDER)
        raise ValueError(f"Unknown preprocessing mode {mode!r}. Expected one of: {valid}")

    df_base = load_raw_with_fixed_split(
        raw_csv_path=raw_csv_path, test_size=test_size, random_state=random_state
    )
    df_base["clean_text"] = df_base["raw_text"].apply(lambda t: preprocess_text(t, mode))
    df_base["is_augmented"] = False

    df_train = df_base[df_base["split"] == "train"].copy()
    df_test = df_base[df_base["split"] == "test"].copy()

    # Drop empty rows and deduplicate within training split only (never alter the shared test set)
    df_train = df_train[df_train["clean_text"].str.len() > 0]
    df_train = df_train.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)

    df_test = df_test[df_test["clean_text"].str.len() > 0].reset_index(drop=True)

    if use_augmentation:
        aug_raw = SHORT_BULLYING_AUG + SHORT_NON_BULLYING_AUG
        df_aug = pd.DataFrame(
            {
                "raw_text": aug_raw,
                "clean_text": [preprocess_text(t, mode) for t in aug_raw],
                "Kategori": ["Bullying"] * len(SHORT_BULLYING_AUG)
                + ["Non-bullying"] * len(SHORT_NON_BULLYING_AUG),
                "label": [1] * len(SHORT_BULLYING_AUG) + [0] * len(SHORT_NON_BULLYING_AUG),
                "split": "train",
                "is_augmented": True,
            }
        )
        df_train = pd.concat([df_train, df_aug], ignore_index=True)
        df_train = df_train.drop_duplicates(subset=["clean_text"], keep="first").reset_index(
            drop=True
        )

    # Deterministic shuffle of training split (matches src/main.ipynb)
    rng_aug = np.random.default_rng(random_state)
    perm = rng_aug.permutation(len(df_train))
    df_train = df_train.iloc[perm].reset_index(drop=True)

    cols = ["raw_text", "clean_text", "Kategori", "label", "split", "is_augmented"]
    return pd.concat([df_train[cols], df_test[cols]], ignore_index=True)


def preview_preprocessing(
    comments: Iterable[str] | None = None,
    modes: Iterable[str] = EXPERIMENT_ORDER,
) -> pd.DataFrame:
    """Return a side-by-side DataFrame showing how each mode transforms sample comments."""
    if comments is None:
        comments = [
            ' <USERNAME> lah goblok amat, gak semua netizen yg kontra! Ajg banget!!',
            '"Lo itu kontol gak guna ajg anak dakjal"',
            '"NARKOBOYY NGELUARIN LIDAHH, AJG MAU APA!!!"',
            '"Bangsatttt lu, muka kek badak!! https://t.co/xyz"',
            '"Ya emang ga ada yang sama soalnya muka kamu sama dengan muka badak,,,"',
            'Semangat terus kak!! Keren banget karyanya :)',
        ]
    rows = []
    mode_list = list(modes)
    for comment in comments:
        row = {"raw": comment}
        for mode in mode_list:
            row[mode] = preprocess_text(comment, mode)
        rows.append(row)
    return pd.DataFrame(rows)
