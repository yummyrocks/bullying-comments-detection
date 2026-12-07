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

Terdapat 97 baris duplikat atau sekitar 4,22% dari keseluruhan data. Pemeriksaan konsistensi label menunjukkan tidak ditemukan komentar berulang yang memiliki perbedaan kategori maupun severity. Beberapa komentar identik muncul berulang cukup banyak, misalnya `"muka begini kok pede banget ya"` (14 kali), `"dari tadi liat mukanya kayak berantakan bgt"` (13 kali), dan `"beneran ini muka chaos banget sih"` (13 kali).

Selain duplikasi identik, inspeksi isi komentar menunjukkan keberadaan *near-duplicates* (komentar yang hampir identik namun berbeda pada tanda baca, kata sisipan, atau sensor huruf) sehingga 11 pasang komentar unik tambahan bertabrakan setelah pembersihan teks penuh.

Pemeriksaan lanjutan terhadap artefak format dan karakter khusus juga menemukan distribusi yang tidak seimbang antar kategori:

| Artefak / Karakteristik Teks | Bullying (n=1.200) | Non-bullying (n=1.100) | Keterangan |
|---|---:|---:|---|
| Sensor tanda bintang (`*`) | 61 (5,08%) | 1 (0,09%) | Mayoritas penyensoran kata kasar (mis. `l*nte`, `anj*ng`, `g*k`, `b*bi`) |
| Tanda kutip luar (`"..."`) | 205 (17,08%) | 298 (27,09%) | Artefak format sumber data, bukan tanda baca alami |
| Karakter non-ASCII (emoji, elipsis `…`) | 165 (13,75%) | 46 (4,18%) | Lebih sering muncul pada kategori Bullying |

Duplikasi dan artefak format tetap dipertahankan selama proses EDA karena analisis dilakukan terhadap dataset asli.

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

| Kata | Bullying per 1.000 token | Non-bullying per 1.000 token | Keterangan Pola |
|---|---:|---:|---|
| ga | 14,62 | 6,40 | Negasi informal (dominan di Bullying) |
| lonte | 10,32 | 0,00 | Kata kasar / hinaan |
| gak | 10,18 | 4,99 | Negasi informal (dominan di Bullying) |
| anaknya | 8,80 | 0,33 | Pola kosakata / topik Bullying |
| muka | 7,34 | 0,87 | Serangan terhadap penampilan fisik |
| badan | 6,68 | 0,11 | Serangan terhadap penampilan fisik |
| k | 4,43 | 0,00 | Artefak tokenisasi dari kata bersensor `*` |
| segede / gaban | 4,17 | 0,00 | Frasa berulang pada kategori Bullying |
| l | 3,24 | 0,11 | Artefak tokenisasi dari kata bersensor `*` |
| bagus | 1,12 | 17,04 | Pujian / apresiasi |
| sekali | 0,66 | 14,76 | Pujian / penekanan positif |
| cantik | 2,31 | 9,23 | Pujian penampilan |
| lucunya | 0,00 | 7,71 | Ekspresi positif |
| batak | 0,00 | 4,78 | Bias topik (suku/agama pada Non-bullying) |
| jawa | 0,13 | 4,56 | Bias topik (suku/agama pada Non-bullying) |

Hasil tersebut menunjukkan beberapa temuan penting selain perbedaan sentimen umum:

- **Dominasi negasi informal pada Bullying:** Setelah kata negasi dipertahankan pada analisis revisi, `ga` (221 vs 59) dan `gak` (154 vs 46) termasuk dalam 8 besar kata paling condong ke kategori Bullying.
- **Artefak tokenisasi akibat sensor `*`:** Kemunculan huruf tunggal `k` (67 vs 0) dan `l` (49 vs 1) pada 20 besar token kategori Bullying berasal dari kata yang disensor tanda bintang (seperti `l*nte`, `g*k`, `k*ya`, `d*kj*l`) yang terpecah saat tokenisasi berbasis karakter alfanumerik.
- **Bias topik/domain:** Kategori Non-bullying mengandung konsentrasi tinggi kata bertema suku dan agama (`batak`: 44 vs 0, `jawa`: 42 vs 2, `suku`: 24 vs 0, `muslim`: 23 vs 0, `agama`: 25 vs 4), sedangkan kategori Bullying memiliki beberapa frasa berulang spesifik (`anaknya`, `segede`, `gaban`).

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
8. Ditemukan artefak format dan teks yang tidak seimbang antar kelas, meliputi sensor tanda bintang (`*`) pada 5,08% komentar Bullying vs 0,09% Non-bullying (yang memicu token pecahan seperti `k` dan `l`), tanda kutip luar `"..."` pada 27,09% Non-bullying vs 17,08% Bullying, serta karakter non-ASCII/emoji pada 13,75% Bullying vs 4,18% Non-bullying.
9. Selain 97 duplikat identik, terdapat *near-duplicates* dengan variasi minor (tanda baca, kata sisipan, atau sensor `*`) serta bias topik tertentu (seperti kosakata suku/agama pada Non-bullying) yang berpotensi memengaruhi generalisasi model.

### 12. Limitations

EDA ini memiliki beberapa keterbatasan:

1. Dataset hanya terdiri dari 2.300 komentar sehingga belum tentu mewakili seluruh komentar Instagram.
2. Bahasa informal, singkatan, variasi ejaan, dan typo dapat memengaruhi hasil tokenisasi.
3. Tokenisasi berbasis regular expression belum memahami konteks bahasa secara utuh.
4. Stopwords filtering berpotensi menghilangkan informasi penting apabila kata negasi tidak ditangani dengan benar.
5. WordCloud dan frekuensi kata tidak dapat menangkap sarkasme, ironi, maupun maksud penulis secara menyeluruh.
6. Duplikasi komentar (baik duplikat identik maupun *near-duplicates*) berpotensi menyebabkan data leakage apabila komentar yang sama atau hampir identik tersebar pada data training dan testing.
7. Hubungan kategori dan severity perlu diperhatikan ketika menentukan fitur dan strategi pemodelan.
8. Artefak format (seperti tanda kutip luar `"..."` dan sensor tanda bintang `*`), ketidakseimbangan emoji, serta bias topik tertentu berpotensi dimanfaatkan model sebagai *shortcut signal* jika tidak ditangani secara konsisten pada tahap preprocessing dan evaluasi.

### 13. Conclusion

EDA memberikan gambaran mengenai struktur, kualitas, distribusi label, karakteristik teks, dan pola kosakata dalam dataset komentar Instagram.

Hasil analisis menunjukkan adanya perbedaan karakteristik kosakata dan panjang token antara kategori Bullying dan Non-bullying.

Temuan ini dapat digunakan sebagai dasar pertimbangan untuk menentukan strategi preprocessing dan evaluasi model klasifikasi komentar bullying pada tahap selanjutnya.

### 14. Recommendations for Further Modeling

Berdasarkan hasil EDA, beberapa rekomendasi untuk tahap berikutnya adalah:

1. Mempertimbangkan pembagian data berbasis grup komentar identik serta pemeriksaan *near-duplicates* untuk mengurangi risiko data leakage.
2. Membersihkan artefak format dataset secara konsisten di seluruh skenario preprocessing (terutama menghapus tanda kutip luar `"..."` agar tidak menjadi sinyal semu pembeda kelas).
3. Menangani kata bersensor tanda bintang (`*`) secara hati-hati — hindari mengganti `*` menjadi spasi secara langsung karena akan memecah kata (`l*nte` menjadi `l nte`) dan menghambat normalisasi kosakata.
4. Melakukan normalisasi bahasa informal secara hati-hati, termasuk mempertimbangkan singkatan umum berfrekuensi tinggi (`yg`, `ga`, `gak`, `aja`, `udah`) selain variasi kata kasar.
5. Mempertahankan kata negasi (`ga`, `gak`, `tidak`, `bukan`, dll.) yang memiliki peran penting dan frekuensi tinggi pada kategori Bullying.
6. Mempertimbangkan konteks kalimat serta menguji dampak emoji/tanda baca secara terukur dalam eksperimen preprocessing.
7. Memeriksa sampel label untuk memastikan kesesuaian kategori dan mengantisipasi bias topik.
8. Mengevaluasi model menggunakan precision, recall, F1-score, dan confusion matrix.

Rekomendasi tersebut merupakan pertimbangan berdasarkan hasil EDA dan perlu diuji pada tahap pengembangan model berikutnya.

---

**Catatan:** Analisis ini dilakukan terhadap dataset mentah dan tidak mencakup proses preprocessing final, augmentasi data, maupun pelatihan model.