# Exploratory Data Analysis (EDA)
## Bullying Comments Detection

### 1. Pendahuluan

Exploratory Data Analysis (EDA) dilakukan untuk memahami karakteristik dataset komentar Instagram yang digunakan dalam proyek klasifikasi komentar bullying.

Analisis ini bertujuan mengidentifikasi struktur dataset, kualitas data, distribusi kategori, karakteristik teks, serta pola penggunaan kata pada kategori Bullying dan Non-bullying.

EDA dilakukan terhadap dataset mentah sebelum preprocessing, augmentasi, maupun pelatihan model machine learning.

### 2. Sumber dan Deskripsi Dataset

**Sumber dataset:** `src/ig_comment.csv`

**Jumlah data:** 2.300 baris

**Jumlah kolom:** 3 kolom

| Kolom | Deskripsi |
|---|---|
| `Komentar` | Isi komentar Instagram |
| `Kategori` | Kategori komentar, yaitu Bullying atau Non-bullying |
| `severity` | Tingkat keparahan komentar |

Dataset memiliki tiga kolom dengan seluruh 2.300 baris terisi pada setiap kolom.

### 3. Distribusi Dataset

Distribusi kategori:

| Kategori | Jumlah | Persentase |
|---|---:|---:|
| Bullying | 1.200 | 52,17% |
| Non-bullying | 1.100 | 47,83% |
| **Total** | **2.300** | **100%** |

Distribusi kategori relatif berimbang, dengan jumlah komentar Bullying sedikit lebih banyak.

Distribusi severity:

| Severity | Jumlah | Persentase |
|---|---:|---:|
| None | 1.100 | 47,83% |
| Low | 770 | 33,48% |
| High | 230 | 10,00% |
| Medium | 200 | 8,70% |
| **Total** | **2.300** | **100%** |

Seluruh komentar Non-bullying memiliki severity `none`, sedangkan komentar Bullying memiliki severity `low`, `medium`, atau `high`.

### 4. Data Quality Assessment

Pemeriksaan kualitas data menghasilkan temuan berikut:

| Pemeriksaan | Hasil |
|---|---:|
| Missing values | 0 |
| String kosong | 0 |
| Duplikasi baris | 97 |
| Persentase duplikasi | 4,22% |

Tidak ditemukan nilai kosong maupun string kosong pada ketiga kolom dataset.

Terdapat 97 baris duplikat atau sekitar 4,22% dari keseluruhan data. Pemeriksaan konsistensi label menunjukkan tidak ditemukan komentar berulang yang memiliki perbedaan kategori maupun severity.

Duplikasi tetap dipertahankan selama proses EDA karena analisis dilakukan terhadap dataset asli.

### 5. Analisis Panjang Teks

Analisis panjang teks dilakukan dengan menghitung jumlah karakter dan jumlah kata pada setiap komentar.

Analisis ini bertujuan memahami variasi panjang komentar secara keseluruhan maupun berdasarkan kategori.

Hasil visualisasi distribusi panjang karakter dan kata disimpan pada folder `outputs/figures/`.

### 6. Analisis Frekuensi Kata

Analisis frekuensi kata dilakukan dengan mengubah teks menjadi huruf kecil dan mengambil token alfanumerik menggunakan tokenisasi berbasis regular expression.

Pada analisis awal, kata-kata umum dan bahasa informal masih muncul dalam daftar frekuensi tertinggi.

Beberapa kata yang paling sering muncul antara lain:

| Kata | Frekuensi |
|---|---:|
| yg | 380 |
| itu | 350 |
| ya | 339 |
| banget | 283 |
| ga | 280 |
| aja | 277 |
| di | 275 |
| ini | 266 |
| dan | 266 |
| yang | 232 |

Hasil ini menunjukkan bahwa bahasa informal dan kata umum banyak digunakan dalam komentar pada dataset.

### 7. Analisis Stopwords dan WordCloud

Stopwords filtering dilakukan menggunakan daftar stopwords Bahasa Indonesia dari Sastrawi dengan tambahan kata informal yang ditemukan pada dataset.

Pada analisis revisi, sejumlah kata negasi seperti `belum`, `ga`, `gak`, `enggak`, `tidak`, `bukan`, `jangan`, `tanpa`, dan `kurang` dipertahankan agar informasi penting dalam kalimat tidak hilang.

WordCloud digunakan untuk memberikan gambaran visual mengenai kata-kata yang sering muncul sebelum dan sesudah filtering.

WordCloud merupakan visualisasi frekuensi kata dan bukan representasi keseluruhan konteks komentar.

### 8. Perbandingan Frekuensi Kata Berdasarkan Kategori

Analisis dilakukan secara terpisah untuk kategori Bullying dan Non-bullying.

Beberapa kata yang relatif lebih sering muncul pada kategori Bullying antara lain:

- `lonte`
- `anaknya`
- `badan`
- `muka`
- `jelek`

Sementara itu, pada kategori Non-bullying ditemukan kata-kata seperti:

- `bagus`
- `sekali`
- `cantik`
- `lucunya`
- `keren`

Perbedaan tersebut memberikan gambaran awal mengenai karakteristik kosakata pada kedua kategori.

### 9. Perbandingan Frekuensi Relatif

Perbandingan frekuensi relatif dilakukan dengan menghitung kemunculan kata per 1.000 token pada masing-masing kategori.

Jumlah token setelah stopwords filtering revisi:

| Kategori | Jumlah Token |
|---|---:|
| Bullying | 15.121 |
| Non-bullying | 9.213 |

Contoh hasil perbandingan:

| Kata | Bullying per 1.000 token | Non-bullying per 1.000 token |
|---|---:|---:|
| lonte | 10,32 | 0,00 |
| badan | 6,68 | 0,11 |
| muka | 7,34 | 0,87 |
| bagus | 1,12 | 17,04 |
| sekali | 0,66 | 14,76 |
| cantik | 2,31 | 9,23 |

Hasil tersebut menunjukkan bahwa beberapa kosakata memiliki frekuensi relatif yang berbeda di antara kedua kategori.

Perbandingan ini bersifat deskriptif dan tidak membuktikan bahwa suatu kata secara mandiri menentukan kategori komentar.

### 10. Analisis Panjang Token Setelah Filtering

Analisis ini menghitung jumlah token yang tersisa setelah stopwords filtering revisi pada setiap komentar.

Hasil statistik:

| Statistik | Bullying | Non-bullying |
|---|---:|---:|
| Jumlah komentar | 1.200 | 1.100 |
| Mean | 12,60 | 8,38 |
| Standard deviation | 10,14 | 6,20 |
| Minimum | 2 | 1 |
| Q1 | 6 | 5 |
| Median | 9 | 7 |
| Q3 | 15 | 9 |
| Maximum | 60 | 49 |

Rata-rata jumlah token tersaring pada kategori Bullying lebih tinggi dibandingkan Non-bullying.

Variasi jumlah token pada kategori Bullying juga lebih besar berdasarkan nilai standar deviasi.

Hasil ini menunjukkan perbedaan karakteristik panjang teks setelah filtering, tetapi tidak berarti panjang komentar dapat menjadi satu-satunya penentu kategori.

### 11. Findings and Discussion

Berdasarkan keseluruhan analisis, diperoleh beberapa temuan utama:

1. Dataset memiliki 2.300 komentar dengan distribusi kategori yang relatif berimbang.
2. Tidak ditemukan missing values maupun string kosong.
3. Terdapat 97 baris duplikat, tetapi tidak ditemukan ketidakkonsistenan label pada komentar yang berulang.
4. Distribusi severity sangat berkaitan dengan kategori komentar.
5. Terdapat perbedaan pola kosakata antara kategori Bullying dan Non-bullying.
6. Jumlah token setelah stopwords filtering pada kategori Bullying cenderung lebih tinggi.
7. Kata-kata yang sering muncul perlu ditafsirkan berdasarkan konteks kalimat, bukan hanya frekuensinya.

### 12. Limitations

EDA ini memiliki beberapa keterbatasan:

1. Dataset hanya terdiri dari 2.300 komentar sehingga belum tentu mewakili seluruh komentar Instagram.
2. Bahasa informal, singkatan, variasi ejaan, dan typo dapat memengaruhi hasil tokenisasi.
3. Tokenisasi berbasis regular expression belum memahami konteks bahasa secara utuh.
4. Stopwords filtering berpotensi menghilangkan informasi penting apabila kata negasi tidak ditangani dengan benar.
5. WordCloud dan frekuensi kata tidak dapat menangkap sarkasme, ironi, maupun maksud penulis secara menyeluruh.
6. Duplikasi komentar berpotensi menyebabkan data leakage apabila komentar identik tersebar pada data training dan testing.
7. Hubungan kategori dan severity perlu diperhatikan ketika menentukan fitur dan strategi pemodelan.

### 13. Conclusion

EDA memberikan gambaran mengenai struktur, kualitas, distribusi label, karakteristik teks, dan pola kosakata dalam dataset komentar Instagram.

Hasil analisis menunjukkan adanya perbedaan karakteristik kosakata dan panjang token antara kategori Bullying dan Non-bullying.

Temuan ini dapat digunakan sebagai dasar pertimbangan untuk menentukan strategi preprocessing dan evaluasi model klasifikasi komentar bullying pada tahap selanjutnya.

### 14. Recommendations for Further Modeling

Berdasarkan hasil EDA, beberapa rekomendasi untuk tahap berikutnya adalah:

1. Mempertimbangkan pembagian data berbasis grup komentar identik untuk mengurangi risiko data leakage.
2. Melakukan normalisasi bahasa informal secara hati-hati.
3. Mempertahankan kata negasi yang dapat memengaruhi makna komentar.
4. Mempertimbangkan konteks kalimat dalam proses klasifikasi.
5. Memeriksa sampel label untuk memastikan kesesuaian kategori.
6. Mengevaluasi model menggunakan precision, recall, F1-score, dan confusion matrix.

Rekomendasi tersebut merupakan pertimbangan berdasarkan hasil EDA dan perlu diuji pada tahap pengembangan model berikutnya.

---

**Catatan:** Analisis ini dilakukan terhadap dataset mentah dan tidak mencakup proses preprocessing final, augmentasi data, maupun pelatihan model.