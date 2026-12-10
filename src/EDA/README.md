# Exploratory data analysis (EDA)

Folder ini memuat notebook dan hasil exploratory data analysis (EDA) untuk dataset komentar Instagram pada proyek Bullying Comments Detection. Analisis ini memeriksa struktur data, duplikasi dan konsistensi label, panjang komentar, serta frekuensi kata pada `src/ig_comment.csv` sebelum tahap preprocessing dan pelatihan model.

## Struktur folder

```text
EDA/
├── .venv/
├── notebooks/
│   └── EDA_Bullying_Comments.ipynb
├── outputs/
│   ├── figures/
│   └── reports/
│       ├── EDA_REPORT.md
│       └── *.csv
└── README.md
```

## Dataset

Analisis ini memakai dataset asli di `src/ig_comment.csv`.

| Informasi | Keterangan |
|---|---|
| Nama file | `ig_comment.csv` |
| Lokasi | `src/ig_comment.csv` |
| Jumlah baris | 2.300 |
| Jumlah kolom | 3 |
| Kolom | `Komentar`, `Kategori`, `severity` |

Distribusi kategori:
- Bullying: 1.200 komentar
- Non-bullying: 1.100 komentar

## Tahapan analisis

Notebook `notebooks/EDA_Bullying_Comments.ipynb` menjalankan 13 tahap berikut:

1. Pendahuluan dan konfigurasi project.
2. Memuat dan memahami dataset.
3. Pemeriksaan kualitas data.
4. Analisis duplikasi dan konsistensi label.
5. Analisis panjang teks.
6. Analisis frekuensi kata.
7. Visualisasi WordCloud.
8. Analisis stopwords.
9. Perbandingan frekuensi kata berdasarkan kategori.
10. Analisis konteks kata.
11. Analisis panjang token setelah filtering.
12. Findings.
13. Limitations.

## Hasil analisis

### Figures

Folder `outputs/figures/` memuat 12 grafik hasil EDA, antara lain distribusi panjang teks, frekuensi kata, WordCloud, dan perbandingan teks per kategori.

### Reports

Folder `outputs/reports/` memuat:
- `EDA_REPORT.md` sebagai ringkasan hasil EDA.
- File CSV frekuensi kata.
- File CSV perbandingan frekuensi kata per kategori.

## Environment

Notebook EDA dapat dijalankan di **Google Colab** (melalui cell *Google Colab Setup* di bagian atas notebook), memakai environment utama proyek (`uv`), atau memakai virtual environment terpisah di `src/EDA/.venv/` agar tidak bentrok dengan environment training utama.

Library yang dipakai:
- pandas
- numpy
- matplotlib
- seaborn
- jupyter
- ipykernel
- wordcloud
- openpyxl
- Sastrawi

## Menjalankan notebook

Pastikan Python dan semua library di atas sudah terpasang, lalu pastikan path dataset mengarah ke `src/ig_comment.csv`.

Aktifkan virtual environment dari root repository:

```powershell
.\src\EDA\.venv\Scripts\Activate.ps1
```

Jalankan Jupyter:

```powershell
jupyter notebook src/EDA/notebooks/EDA_Bullying_Comments.ipynb
```

Jika memakai Visual Studio Code, buka `src/EDA/notebooks/EDA_Bullying_Comments.ipynb` dan pilih interpreter `src/EDA/.venv/Scripts/python.exe`.

## Catatan

- Notebook ini tidak mengubah file `src/ig_comment.csv`.
- Data hasil filtering hanya menjadi data turunan untuk eksplorasi di dalam notebook.
- Hasil analisis hanya deskriptif. Kemunculan satu kata saja tidak membuktikan sebuah komentar termasuk bullying.
