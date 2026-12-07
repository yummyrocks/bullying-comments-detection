# Exploratory Data Analysis (EDA)
## Bullying Comments Detection

Folder ini berisi proses Exploratory Data Analysis (EDA) terhadap dataset komentar Instagram yang digunakan dalam proyek Bullying Comments Detection.

EDA bertujuan memahami struktur dataset, kualitas data, distribusi kategori, karakteristik teks, dan pola frekuensi kata sebelum tahap preprocessing dan pemodelan.

## 1. Ruang Lingkup

Analisis dilakukan terhadap dataset asli:

```text
src/ig_comment.csv
```

## 2. Struktur Folder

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

## 3. Dataset

| Informasi | Keterangan |
|---|---|
| Nama file | `ig_comment.csv` |
| Lokasi | `src/ig_comment.csv` |
| Jumlah baris | 2.300 |
| Jumlah kolom | 3 |
| Kolom utama | `Komentar`, `Kategori`, `severity` |

Distribusi kategori:
- Bullying: 1.200 komentar.
- Non-bullying: 1.100 komentar.

## 4. Tahapan Analisis

Notebook mencakup tahapan berikut:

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

## 5. Hasil Analisis

Hasil analisis tersedia pada folder berikut:

### Figures

`outputs/figures/`

Berisi 12 visualisasi hasil EDA, termasuk distribusi panjang teks, frekuensi kata, WordCloud, dan perbandingan karakteristik teks berdasarkan kategori.

### Reports

`outputs/reports/`

Berisi:
- `EDA_REPORT.md`: ringkasan hasil EDA.
- File CSV frekuensi kata.
- File CSV perbandingan frekuensi kata berdasarkan kategori.

## 6. Environment

EDA menggunakan virtual environment terpisah agar tidak mengganggu environment training utama.

Library yang digunakan:
- pandas
- numpy
- matplotlib
- seaborn
- jupyter
- ipykernel
- wordcloud
- openpyxl
- Sastrawi

Interpreter yang digunakan:

```text
src/EDA/.venv/Scripts/python.exe
```

## 7. Menjalankan Notebook

Pastikan Python dan seluruh dependency EDA sudah terpasang.

Aktifkan virtual environment dari root repository:

```powershell
.\src\EDA\.venv\Scripts\Activate.ps1
```

Jalankan Jupyter:

```powershell
jupyter notebook src/EDA/notebooks/EDA_Bullying_Comments.ipynb
```

Alternatifnya, buka notebook langsung melalui Visual Studio Code dan pilih interpreter:

```text
src/EDA/.venv/Scripts/python.exe
```

Pastikan path dataset tetap mengarah ke:

```text
src/ig_comment.csv
```

## 8. Catatan

- Dataset asli dipertahankan tanpa perubahan selama EDA.
- Hasil filtering merupakan data turunan untuk eksplorasi.
- Hasil analisis bersifat deskriptif dan bukan bukti bahwa kata tertentu secara mandiri menentukan kategori bullying.
