# CardioPredict – Sistem Prediksi Risiko Penyakit Kardiovaskular Menggunakan Algoritma SVM

Aplikasi web Streamlit untuk edukasi, penelitian, dan demonstrasi Machine Learning. **Bukan alat diagnosis medis.**

## Alur Sistem (10 tahap)
| # | Tahap | Dikerjakan di |
|---|---|---|
| 1 | Dataset penyakit jantung (`cardio_train.csv`, pemisah `;`) | `core.load_raw` |
| 2 | Preprocessing: hapus id dan duplikat, usia hari → tahun, nilai tidak wajar dikosongkan | `core.clean_data` |
| 3 | Split data 80:20, stratified, `random_state=42` | `core.split_data` |
| 4 | **SMOTE hanya pada data training** | `core.smote` (dipanggil dari `CardioModel.fit`) |
| 5 | **Seleksi fitur Information Gain dari data training** (hasil SMOTE) | `core.information_gain` |
| 6 | Data training hasil SMOTE dan seleksi melatih **SVM RBF** | `CardioModel.fit` |
| 7 | Data testing diproses dengan imputer, scaler, dan kolom terpilih yang sama | `CardioModel.transform` |
| 8 | Prediksi dengan SVM | `CardioModel.predict` |
| 9 | Evaluasi dengan Confusion Matrix | halaman Evaluasi Model |
| 10 | Accuracy, precision, recall, F1-score | halaman Evaluasi Model |

Semua tahap ditampilkan dengan angka nyata pada halaman **Alur Proses**.

### Mencegah kebocoran data
- Imputasi median dan `StandardScaler` dipelajari hanya dari data training.
- SMOTE hanya mengubah data training (data sintetis dibuat dari data training). Data testing tidak diubah.
- Information gain dihitung dari data training hasil SMOTE; kolom terpilih dipakai ulang apa adanya pada data testing dan input prediksi.
- Jumlah fitur dipilih dengan cross validation pada data training, dengan SMOTE dan seleksi diulang di dalam tiap fold.

### Tentang SMOTE di project ini
Pustaka `imbalanced-learn` tidak dipakai. SMOTE ditulis sendiri di `core.py` (k = 5 tetangga, fitur numerik diinterpolasi, fitur kategori mengambil nilai terbanyak dari tetangga seperti varian SMOTE-NC) dan diuji. Data training dataset ini hampir seimbang (28.003 vs 27.977), sehingga SMOTE hanya menambah **26** data sintetis dan efeknya sangat kecil. Agar fungsi SMOTE tetap terlihat, `analysis.py` menjalankan simulasi dengan data training yang sengaja dibuat timpang.

### Information Gain
`IG(Y, X) = H(Y) − H(Y | X)` dalam bit. Fitur numerik dikelompokkan menjadi 10 kelompok kuantil, fitur kategori dipakai apa adanya. Fitur terurut: tekanan sistolik (0,169), diastolik (0,096), usia (0,042), kolesterol (0,037), berat badan (0,025); sisanya mendekati nol. Jumlah fitur terpilih adalah **5**, yaitu jumlah terkecil yang accuracy cross validation-nya tidak lebih dari 0,2 poin di bawah yang terbaik. Selisih antar jumlah fitur lebih kecil daripada simpangan baku, jadi seleksi ini terutama menyederhanakan model. Fitur yang tidak terpilih tetap diisi pada form prediksi, tetapi tidak memengaruhi hasil.

### Model
`CardioModel` (imputasi median → StandardScaler → SMOTE → seleksi IG → `SVC(kernel='rbf', C=1.0, gamma='scale')`). Probabilitas berasal dari `CalibratedClassifierCV(method='sigmoid', cv=3, ensemble=False)`, pengganti resmi `SVC(probability=True)` yang deprecated sejak scikit-learn 1.9. Probabilitas adalah **estimasi model** dan belum tentu terkalibrasi.

## Hasil Evaluasi (data testing 13.996 baris, scikit-learn 1.9.1)
| Metrik | Nilai |
|---|---|
| Accuracy | 73,13% |
| Precision (kelas 1) | 75,09% |
| Recall (kelas 1) | 69,19% |
| F1-score (kelas 1) | 72,02% |
| ROC-AUC | 0,7847 |

Confusion matrix: TN 5.395 · FP 1.606 · FN 2.155 · TP 4.840. Tebakan kelas mayoritas: 50,02%. Aplikasi menghitung ulang semua angka; tabel ini hanya catatan.

### Analisis tambahan (`python analysis.py`, hasil di `models/analysis.json`)
- Cross validation 5-fold pada data training (pipeline lengkap di dalam tiap fold, SVM tanpa kalibrasi): accuracy 73,23% (simpangan baku 0,32%), recall 67,46%, F1 71,58%, ROC-AUC 0,7822.
- Accuracy training 73,28% dan testing 73,13%: tidak ada tanda overfitting berarti.
- **Ablasi** (SVM tanpa kalibrasi, accuracy / recall / ROC-AUC): tanpa SMOTE dan semua fitur 73,44% / 67,53% / 0,7941; SMOTE saja 73,43% / 67,58% / 0,7942; seleksi IG saja 73,37% / 67,25% / 0,7848; SMOTE + IG 73,39% / 67,28% / 0,7847. Pada dataset ini SMOTE tidak mengubah hasil, dan seleksi fitur menurunkan ROC-AUC sekitar 0,009 tanpa mengubah accuracy dan recall secara berarti.
- **Simulasi data timpang** (kelas 1 hanya 5.601 dari 33.604 data training): tanpa SMOTE accuracy 57,32% dan recall 17,41%; dengan SMOTE accuracy 72,83% dan recall 65,80%. Ini simulasi, bukan model aplikasi.
- Perbandingan model (sampel 10.000 data training, 3-fold): SVM RBF 73,75%, Regresi Logistik 73,17%, SVM Linear 73,13%, SVM Polynomial 71,03%.
- Permutation importance: tekanan sistolik paling berpengaruh, disusul kolesterol dan usia.

Bila `analysis.json` tidak ada atau tidak cocok dengan versi library/data, tab terkait menampilkan petunjuk untuk menjalankan `python analysis.py` (sekitar 10 menit).

Keterbatasan: tidak ada validasi eksternal, kalibrasi probabilitas hanya dinilai pada data testing ini, batas keputusan 0,5 belum dioptimalkan, dan batas kewajaran data (misalnya tekanan darah) adalah aturan project, bukan standar klinis.

## Dataset
`cardio_train.csv`, 70.000 baris, 13 kolom. `gender`: 1 = perempuan, 2 = laki-laki (mengikuti dokumentasi publik dataset; konsisten dengan rata-rata tinggi badan). `cholesterol` dan `gluc`: 1 = normal, 2 = di atas normal, 3 = tinggi. `smoke`, `alco`, `active`: 0/1. `cardio`: 0 = kelas negatif, 1 = kelas positif.

Pembersihan: 24 duplikat dihapus (tersisa 69.976 baris). Nilai tidak wajar dikosongkan tanpa menghapus baris, lalu diisi median data training: tinggi di luar 120–220 (53), berat di luar 30–200 (7), sistolik di luar 60–250 (228), diastolik di luar 30–200 (1.006), sistolik ≤ diastolik (103).

## Struktur Project
```
cardio_predict/
├── app.py          # halaman dan alur aplikasi
├── core.py         # data, preprocessing, SMOTE, information gain, CardioModel, validasi
├── charts.py       # grafik Matplotlib/Seaborn
├── ui.py           # CSS, ikon SVG, background, komponen
├── analysis.py     # analisis tambahan (opsional)
├── cardio_train.csv
├── requirements.txt
├── README.md
├── assets/         # logo.svg, logo.png
├── .streamlit/config.toml
└── models/         # svm_model.pkl, analysis.json
```

## Instalasi dan Menjalankan
1. Instal Python 3.11 atau lebih baru.
2. Buka folder project: `cardio_predict`
3. (Disarankan) virtual environment: `python -m venv .venv`, lalu aktifkan (`.venv\Scripts\activate` di Windows, `source .venv/bin/activate` di macOS/Linux).
4. `pip install -r requirements.txt`
5. `streamlit run app.py`, lalu buka `http://localhost:8501`.

Model tersimpan dipakai bila versi scikit-learn, isi dataset, dan konfigurasi sama. Jika berbeda, model dilatih ulang otomatis (sekitar 4 menit pada mesin 2 core). Muat hanya file `.pkl` dari sumber tepercaya.

## Halaman Aplikasi
Dashboard · Dataset · Exploratory Data Analysis · **Alur Proses** (10 tahap) · **Evaluasi Model** (metrik, confusion matrix, ROC, kalibrasi, cross validation, perbandingan, pengaruh fitur, SMOTE dan seleksi fitur) · Prediksi · Pembahasan · Tentang Sistem.

## Disclaimer Medis
Prediksi ini merupakan hasil klasifikasi Machine Learning berdasarkan pola pada dataset dan bukan diagnosis medis. Hasil prediksi tidak dapat menggantikan pemeriksaan, diagnosis, atau konsultasi dengan tenaga medis profesional.
