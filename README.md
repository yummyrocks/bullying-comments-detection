# Deteksi Komentar Bullying

Klasifikasi komentar bullying Instagram berbahasa Indonesia menggunakan IndoBERT (`indolem/indobert-base-uncased`) yang di-fine-tune.

## Prasyarat

- Linux (`x86_64`)
- Python 3.13+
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
