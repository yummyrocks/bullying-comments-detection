# Deteksi Komentar Bullying

Klasifikasi komentar bullying Instagram berbahasa Indonesia menggunakan IndoBERT (`indolem/indobert-base-uncased`) yang di-fine-tune.

## Struktur Proyek

```text
.
├── README.md
├── pyproject.toml                       # Konfigurasi proyek & dependensi lokal (uv)
├── requirements-colab.txt               # Dependensi untuk Google Colab
├── dataset_final.xlsx                   # Dataset sumber (Excel)
└── src/
    ├── README.md                        # Panduan ringkas folder src/
    ├── ig_comment.csv                   # Dataset mentah (2.300 komentar)
    ├── ig_comments_cleaned.csv          # Contoh dataset hasil preprocessing
    ├── train_one_model.ipynb            # Pipeline utama training 1 model IndoBERT
    ├── preprocessing_experiment.ipynb   # Notebook eksperimen ablasi 4 variasi preprocessing
    ├── run_preprocessing_experiments.py # CLI runner untuk eksperimen ablasi preprocessing
    ├── fp_machine_learning/             # Modul Python (preprocessing, training, metrik, Colab)
    ├── preprocessing_experiments/       # Hasil, grafik, ringkasan & model tersimpan dari 4 run
    └── EDA/                             # Notebook & laporan Exploratory Data Analysis
```

## Menjalankan di Google Colab

Klik salah satu tombol di bawah untuk membuka notebook langsung di Google Colab (pilih **Runtime → Change runtime type → T4 GPU** untuk training):

| Notebook | Deskripsi | Colab |
| --- | --- | --- |
| `src/train_one_model.ipynb` | Pipeline utama (preprocessing, fine-tuning 1 model IndoBERT, inferensi, grafik evaluasi) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/train_one_model.ipynb) |
| `src/preprocessing_experiment.ipynb` | Eksperimen ablasi 4 variasi preprocessing & perbandingan model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/preprocessing_experiment.ipynb) |
| `src/EDA/notebooks/EDA_Bullying_Comments.ipynb` | Exploratory Data Analysis (EDA) dataset komentar | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/EDA/notebooks/EDA_Bullying_Comments.ipynb) |

Cell **Google Colab Setup** di bagian atas setiap notebook akan otomatis mengkloning repositori ini, memasang `requirements-colab.txt`, dan mengatur direktori kerja. Ubah `USE_GOOGLE_DRIVE = True` jika ingin menyimpan model dan hasil ke Google Drive.

### Menjalankan via Google Colab CLI (`colab`)

```bash
colab new -s bullying-gpu --gpu T4
colab exec -s bullying-gpu "!git clone https://github.com/yummyrocks/bullying-comments-detection.git /content/bullying-comments-detection"
colab install -s bullying-gpu -r requirements-colab.txt
colab exec -s bullying-gpu "!PYTHONPATH=/content/bullying-comments-detection/src python /content/bullying-comments-detection/src/run_preprocessing_experiments.py --preview-only"
# Jangan lupa matikan VM setelah selesai:
colab stop -s bullying-gpu
```

## Prasyarat (Lokal)

- Linux (`x86_64`)
- Python 3.11+
- Package manager [`uv`](https://docs.astral.sh/uv/)
- GPU AMD (ROCm 6.3) atau GPU NVIDIA (CUDA 12.8) — tetap bisa berjalan di CPU jika GPU tidak tersedia

## Inisialisasi & Instalasi

1. **Install dependensi**

   - **AMD ROCm (default):**
     ```bash
     uv sync
     ```
   - **NVIDIA CUDA:**
     ```bash
     uv sync --no-default-groups --group cuda
     ```

2. **Verifikasi PyTorch & deteksi GPU**
   ```bash
   uv run python -c "import torch; print(torch.__version__, 'GPU tersedia:', torch.cuda.is_available())"
   ```

## Menjalankan Proyek

### 1. Training 1 Model (`src/train_one_model.ipynb`)

Buka `src/train_one_model.ipynb` di VS Code (atau Jupyter) lalu pilih interpreter Python `.venv` proyek sebagai kernel notebook. Jalankan cell secara berurutan:

1. **Google Colab Setup** — Otomatis dilewati saat dijalankan secara lokal.
2. **Preprocessing & Export Dataset** — Membersihkan `src/ig_comment.csv`, melakukan normalisasi slang dan augmentasi komentar pendek, lalu mengekspor hasilnya ke `src/ig_comments_cleaned_2.csv`.
3. **Training** — Membagi dataset (80/20 stratified), melakukan fine-tuning `indolem/indobert-base-uncased` (5 epoch, batch size 32, LR `4e-5`, warmup `0.1`), menampilkan metrik evaluasi serta error analysis, lalu menyimpan model ke `src/model_indobert_final/`.
4. **Testing** — Menjalankan pengujian inferensi pada beberapa contoh komentar menggunakan model yang telah di-fine-tune di `src/model_indobert_final/`.
5. **Graph Evaluasi** — Menampilkan grafik training/validation loss, validation accuracy, dan confusion matrix, lalu menyimpannya sebagai `graph-E5-WS0.1-BS32-LR4e-05.png` (menyesuaikan hyperparameter yang dipakai).

### 2. Eksperimen Ablasi Preprocessing (`src/preprocessing_experiment.ipynb` / CLI)

Membandingkan 4 variasi preprocessing (`minimal`, `minimal_slang`, `full`, `full_slang`) pada test set yang identik dan menyimpan setiap model serta artefak evaluasinya di `src/preprocessing_experiments/<run_id>/` (beserta `comparison_summary.csv` dan `comparison_graph.png`).

- **Via Notebook:** Buka `src/preprocessing_experiment.ipynb` dan jalankan cell secara berurutan.
- **Via CLI (disarankan untuk isolasi VRAM penuh antar run):**
  ```bash
  # Preview transformasi preprocessing & ukuran split (tanpa training)
  uv run python src/run_preprocessing_experiments.py --preview-only

  # Jalankan semua 4 eksperimen (otomatis melewati run yang sudah selesai)
  uv run python src/run_preprocessing_experiments.py

  # Bandingkan ulang model yang sudah tersimpan tanpa training ulang
  uv run python src/run_preprocessing_experiments.py --compare-only
  ```

### 3. Exploratory Data Analysis (EDA)

Buka `src/EDA/notebooks/EDA_Bullying_Comments.ipynb` atau lihat panduan lengkap serta ringkasan hasil di [`src/EDA/README.md`](src/EDA/README.md).
