# Folder `src/` — Kode Sumber, Notebook & Eksperimen

Folder ini berisi seluruh notebook, skrip CLI, paket Python, dataset, dan artefak hasil eksperimen untuk proyek **Deteksi Komentar Bullying** menggunakan IndoBERT (`indolem/indobert-base-uncased`). Untuk panduan instalasi lokal (`uv`) dan Google Colab CLI, lihat [README utama](../README.md).

## Isi Folder

| Path | Deskripsi |
| --- | --- |
| `train_one_model.ipynb` | Pipeline utama untuk melatih 1 model IndoBERT (preprocessing, fine-tuning, inferensi, grafik evaluasi) |
| `preprocessing_experiment.ipynb` | Notebook eksperimen ablasi 4 variasi preprocessing (`minimal`, `minimal_slang`, `full`, `full_slang`) |
| `run_preprocessing_experiments.py` | CLI runner untuk menjalankan, mem-preview, dan membandingkan 4 eksperimen preprocessing |
| `fp_machine_learning/` | Paket Python berisi utilitas preprocessing (`preprocessing.py`), training & evaluasi (`experiment.py`), metrik (`metrics.py`), dan helper Colab (`colab_utils.py`) |
| `preprocessing_experiments/` | Direktori output untuk 4 run eksperimen ablasi (model tersimpan, `metrics.json`, `predictions.csv`, `eval_graph.png`, `comparison_summary.csv`, `comparison_graph.png`) |
| `EDA/` | Notebook dan laporan Exploratory Data Analysis (lihat [`EDA/README.md`](EDA/README.md)) |
| `ig_comment.csv` | Dataset mentah komentar Instagram (2.300 baris) |
| `ig_comments_cleaned.csv` | Dataset hasil preprocessing |

## Menjalankan di Google Colab

| Notebook | Colab |
| --- | --- |
| `src/train_one_model.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/train_one_model.ipynb) |
| `src/preprocessing_experiment.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/preprocessing_experiment.ipynb) |
| `src/EDA/notebooks/EDA_Bullying_Comments.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/EDA/notebooks/EDA_Bullying_Comments.ipynb) |

## Menjalankan Secara Lokal

Pastikan dependensi sudah terpasang dari root repositori (`uv sync` untuk AMD ROCm atau `uv sync --no-default-groups --group cuda` untuk NVIDIA CUDA).

### Training 1 Model

Buka `src/train_one_model.ipynb` dengan kernel `.venv` proyek, lalu jalankan cell secara berurutan:
1. **Preprocessing & Export Dataset** — membersihkan `ig_comment.csv` dan mengekspor ke `ig_comments_cleaned_2.csv`.
2. **Training** — fine-tuning `indolem/indobert-base-uncased` dan menyimpan model ke `src/model_indobert_final/`.
3. **Testing** — inferensi pada sampel komentar menggunakan model tersimpan.
4. **Graph Evaluasi** — menyimpan grafik loss, akurasi validasi, dan confusion matrix (`graph-E5-WS0.1-BS32-LR4e-05.png`).

### Eksperimen Ablasi Preprocessing (CLI)

Jalankan dari root repositori:

```bash
# Preview 4 mode preprocessing & ukuran split
uv run python src/run_preprocessing_experiments.py --preview-only

# Jalankan semua 4 eksperimen (1 subprocess per run agar VRAM bersih)
uv run python src/run_preprocessing_experiments.py

# Jalankan subset tertentu atau paksa training ulang
uv run python src/run_preprocessing_experiments.py --runs minimal minimal_slang --force

# Bandingkan model tersimpan di src/preprocessing_experiments/ tanpa training ulang
uv run python src/run_preprocessing_experiments.py --compare-only
```
