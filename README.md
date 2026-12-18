# Proyek UAS Machine Learning — K-Means, PCA, dan Q-Learning (NumPy-Only)

Repositori ini berisi implementasi dan analisis proyek Ujian Akhir Semester (UAS) mata kuliah Machine Learning menggunakan algoritma inti yang dibangun dari nol (**NumPy-only**): `StandardScaler`, `KMeans`, `PCA`, dan `Q-Learning`.

## Identitas Mahasiswa

* **NIM:** 241011402776
* **Kelas:** Reg B
* **Random State:** `76`

## Struktur Repositori

```text
.
├── tugas\_UAS.ipynb          # Notebook utama (kode + output + analisis)
├── Kopi\_Data.csv            # Dataset Bagian A (120 baris)
├── Smartphone\_Data.csv      # Dataset Bagian B (120 x 7)
├── Maze\_Map.csv             # Peta labirin Bagian C (7 x 9)
└── README.md                # Dokumentasi proyek
```

## Ringkasan Isi \& Hasil Analisis

### Bagian A — K-Means Clustering (20%)

* **Dataset:** `Kopi\_Data.csv` (120 pelanggan).
* **Metode:** Standarisasi fitur dengan `StandardScaler` dan clustering menggunakan `KMeans` (NumPy).
* **Hasil:** Evaluasi *Elbow Method* dan *Silhouette Score* menghasilkan pemilihan **$K = 4$** cluster beserta profiling masing-masing segmen pelanggan untuk rekomendasi strategi promosi.

### Bagian B — PCA \& K-Means (30%)

* **Dataset:** `Smartphone\_Data.csv` (120 smartphone × 7 fitur: `Harga`, `RAM`, `Storage`, `Kamera`, `Baterai`, `Berat`, `Layar`).
* **B1 (Eksplorasi \& Korelasi):** Rentang skala antarfitur sangat berbeda (sehingga wajib di-scaling). Korelasi positif kuat muncul pada kelompok performa/harga (`RAM`–`Storage` 0.78, `Harga`–`RAM` 0.78, `Harga`–`Storage` 0.65) dan kelompok dimensi/daya (`Baterai`–`Berat` 0.67, `Baterai`–`Layar` 0.63).
* **B2 (Explained Variance):**

  * **PC1:** 44.52% | **PC2:** 34.43% (total 2 komponen: **78.95%**)
  * Minimal komponen untuk ≥ 80% variansi: **3 komponen** (**85.81%** kumulatif).
* **B3 (Interpretasi Loading):**

  * **PC1** merepresentasikan dimensi **Performa \& Harga** (`RAM`, `Storage`, `Kamera`).
  * **PC2** merepresentasikan dimensi **Dimensi \& Daya Tahan** (`Berat`, `Baterai`, `Layar`).
* **B4 (Perbandingan PCA vs Scaled):** Hasil K-Means ($K=4$) pada ruang 2D PCA cocok dengan ruang 7D ter-scaling sebesar **98.33%** (hanya **2 dari 120** smartphone berbeda label setelah *matching*).
* **B5 (Profil Segmen Fitur Asli):**

  * **Cluster 0 (30 unit):** *Gaming / Power User (Baterai \& Layar Jumbo)*
  * **Cluster 1 (27 unit):** *Flagship / Kamera Premium*
  * **Cluster 2 (30 unit):** *Entry-Level / Budget*
  * **Cluster 3 (33 unit):** *Mid-Range Ringkas / All-Rounder*
* **B6 (Prediksi Smartphone Baru H1–H4):**

  * `H1` → *Entry-Level* (jarak centroid: `2.584`)
  * `H2` → *Flagship Kamera* (jarak centroid: `2.629`)
  * `H3` → *Gaming/Baterai Jumbo* (jarak centroid: `3.495`)
  * `H4` → *Mid-Range Ringkas* (jarak centroid: `2.315`)

### Bagian C — Q-Learning pada GridWorld (30%)

* **Dataset:** `Maze\_Map.csv` (7×9) dengan sel lumpur `M` di `(3, 1)` (penalti `-10`, episode tidak berakhir).
* **C1–C2 (Eksplorasi \& Random Agent):** Jalur manual memutar (10 langkah, reward **+11.0**) lebih baik dibanding lewat lumpur (8 langkah, reward **+4.0**). Random agent (1000 episode) mayoritas jatuh ke lubang (`hole=920`, `goal=50`, `time out=30`, rata-rata reward `-55.38`).
* **C3–C4 (Training \& Policy):** Q-Learning (`alpha=0.1`, `gamma=0.9`, `epsilon\_decay=0.99`, 500 episode) meningkatkan rata-rata reward dari **-44.90** (50 episode awal) menjadi **+10.32** (50 episode akhir). Jalur optimal hasil `play()` mengambil **10 langkah** dengan reward **+11.0** (menghindari lumpur).
* **C5 (Eksperimen Reward Lumpur):**

  * `mud\_reward = -1` dan `-2` → agent memilih lewat lumpur (8 langkah, reward `+13.0` dan `+12.0`).
  * `mud\_reward = -5` dan `-10` → agent memilih memutar (10 langkah, reward `+11.0`).
* **C6 (Eksperimen Hyperparameter):** `alpha=0.01` terlalu lambat konvergen dalam 500 episode (`mean\_last50=-15.56`), sedangkan `epsilon\_decay=0.999` menjaga eksplorasi terlalu lama sehingga reward training rendah (`mean\_last50=-19.84`, `holes=360`) meskipun jalur greedy sudah optimal.

### Bagian D — Pemahaman Konsep (10%)

Berisi jawaban konseptual untuk **D1–D5** meliputi perbedaan *supervised/unsupervised/reinforcement learning*, alasan *silhouette score* dibanding *inertia*, trade-off reduksi dimensi PCA, dilema *exploration vs exploitation*, serta dampak desain *reward* terhadap *reward hacking*.

## Library yang Digunakan

* `numpy` (implementasi inti algoritma)
* `pandas` (pembacaan \& manipulasi tabel)
* `matplotlib` (visualisasi grafik \& labirin)

