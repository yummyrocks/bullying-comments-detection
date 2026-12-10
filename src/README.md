# Deteksi Komentar Bullying

Klasifikasi komentar bullying Instagram berbahasa Indonesia menggunakan IndoBERT (`indolem/indobert-base-uncased`) yang di-fine-tune.

## Menjalankan di Google Colab

Klik salah satu tombol di bawah untuk membuka notebook langsung di Google Colab (pilih **Runtime → Change runtime type → T4 GPU** untuk training):

| Notebook | Deskripsi | Colab |
| --- | --- | --- |
| `src/train_one_model.ipynb` | Pipeline utama (preprocessing, fine-tuning IndoBERT, inferensi, grafik evaluasi) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yummyrocks/bullying-comments-detection/blob/master/src/main.ipynb) |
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

Buka `src/main.ipynb` di VS Code (atau Jupyter) lalu pilih interpreter Python `.venv` proyek sebagai kernel notebook.

Jalankan cell secara berurutan:

1. **Preprocessing & Export Dataset** — Membersihkan `src/ig_comment.csv`, melakukan normalisasi slang dan augmentasi komentar pendek, lalu mengekspor hasilnya ke `src/ig_comments_cleaned.csv`.
2. **Training** — Membagi dataset (80/20 stratified), melakukan fine-tuning `indolem/indobert-base-uncased`, menampilkan metrik evaluasi serta error analysis, lalu menyimpan model ke `model_indobert_final/`.
3. **Testing** — Menjalankan pengujian inferensi pada beberapa contoh komentar menggunakan model yang telah di-fine-tune.
4. **Graph Evaluasi** — Menampilkan grafik training/validation loss, validation accuracy, dan confusion matrix, lalu menyimpannya sebagai `hasil_evaluasi_indobert.png`.
