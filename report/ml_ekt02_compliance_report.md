# Laporan Kepatuhan & Audit Analisis ML (EKT-02) — Deteksi Fraud PaySim

> **Status dokumen:** Awalnya dibuat aditif pada *branch* `feat/ml-ekt02-compliance` dan telah termerge ke `origin/main` (`165193d` via PR #11 `632aa12`); perapihan catatan audit dilakukan di *branch* `docs/ml-audit-cleanup`.

## 1. Ringkasan Eksekutif & Integritas Dataset

- **Sumber data:** `data/processed/paysim` (Apache Spark `4.2.0` MLlib, `seed=42`).
- **Total baris:** **6.362.620** transaksi (**6.354.407** Normal / `99,8709%` vs **8.213** Fraud / `0,1291%`, rasio ketimpangan **`773,70 : 1`**).
- **Kualitas nilai hilang:** **`0`** NULL/NaN di seluruh 9 kolom wajib yang diperiksa `src/ml/ml_ekt02_analysis.py`.
- **Kesesuaian model klaster tersimpan:** `pca_ev_max_abs_diff_vs_fresh = 0.0` (`pca_matches_fresh_tol_1e5 = True`, dibandingkan pada *explained variance* yang dibulatkan 6 desimal), membuktikan distribusi fitur sesuai dengan `models/pca_kmeans_model`.
- **Temuan utama:** (1) 100% kasus *fraud* hanya terjadi pada `TRANSFER` dan `CASH_OUT`; (2) agregat klaster lama menyamarkan *Simpson's paradox* kritis pada Cluster 2 (`TRANSFER`: **`454/472` = `96,19%`** *fraud*); (3) tiga pasangan fitur mengalami multikolinearitas ekstrem (`|r| >= 0,97`); (4) **Random Forest (`numTrees=30`, `maxDepth=10`)** menurunkan *False Positive* dari **155.818** (LR) menjadi **57** (`-99,96%`), tetapi **`68,03%`** bobot Top-10 bergantung pada fitur pasca-transaksi (`errorBalanceOrig`, `isAccountDrained`, `newbalanceOrig`, `errorBalanceDest`).
- **Catatan klaim `0 duplikat`:** hasil `0 duplikat`, `0 missing` (11 kolom), dan `0 invalid` pada `data/processed/paysim` **sudah terverifikasi di notebook batch** (`notebooks/PaySim_Data_Engineering_Batch_Presentation.ipynb`, Cell 08; metadata sel kosong, commit `b1e9e63` 15 Des 2026), tetapi **belum diverifikasi oleh skrip `src/ml/*` mana pun** (termasuk `ml_ekt02_analysis.py`); Cell 08 juga belum memeriksa `isnan` maupun *outlier*.

## 2. Analisis Statistik Eksploratif (Chi-Square & Korelasi Pearson)

### 2.1 Kontingensi Tipe Transaksi vs `isFraud` (`fig02`)

Uji independensi Chi-Square menghasilkan **`chi2 = 22.082,5357`**, **`df = 4`**, `p < 0,001` (*float64 underflow*, nilai mentah `0.0`). Seluruh **8.213** transaksi *fraud* terkonsentrasi **100%** hanya pada `TRANSFER` dan `CASH_OUT`.

| Tipe Transaksi | Total Transaksi | Fraud | Fraud Rate (%) |
| :--- | ---: | ---: | ---: |
| `CASH_OUT` | 2.237.500 | 4.116 | 0,1840% |
| `PAYMENT` | 2.151.495 | 0 | 0,0000% |
| `CASH_IN` | 1.399.284 | 0 | 0,0000% |
| `TRANSFER` | 532.909 | 4.097 | 0,7688% |
| `DEBIT` | 41.432 | 0 | 0,0000% |

Visualisasi: `report/figures/fig02_type_fraud_and_chisquare.png`

### 2.2 Korelasi Pearson terhadap `isFraud` & Multikolinearitas (`fig01`)

Korelasi linear individual terhadap `isFraud` bersifat lemah akibat ketimpangan kelas ekstrem dan hubungan non-linear:

| Fitur Numerik | Pearson `r` vs `isFraud` |
| :--- | ---: |
| `amount` | 0,076688 |
| `isAccountDrained` | 0,062091 |
| `errorBalanceDest` | 0,055120 |
| `dayOfMonth` | 0,032577 |
| `hourOfDay` | -0,031403 |
| `isDestMerchant` | -0,025697 |
| `errorBalanceOrig` | 0,011283 |
| `oldbalanceOrg` | 0,010154 |
| `newbalanceOrig` | -0,008148 |
| `oldbalanceDest` | -0,005885 |
| `amountToOldBalOrigRatio` | -0,004915 |
| `newbalanceDest` | 0,000535 |

**Pasangan multikolinearitas tinggi (`|r| >= 0,80`):**

| Pasangan Fitur | Pearson `r` |
| :--- | ---: |
| `oldbalanceOrg` ↔ `newbalanceOrig` | 0,998803 |
| `oldbalanceDest` ↔ `newbalanceDest` | 0,976569 |
| `amount` ↔ `errorBalanceOrig` | -0,970660 |
| `amount` ↔ `amountToOldBalOrigRatio` | 0,817079 |
| `errorBalanceOrig` ↔ `amountToOldBalOrigRatio` | -0,808789 |

**Catatan kontras `errorBalanceOrig`:** meski korelasi linear terhadap `isFraud` sangat rendah (`+0,011283`), fitur ini menjadi **peringkat #1 *feature importance* Random Forest (`32,99%`)**. Diskrepansi saldo besar juga muncul pada transaksi `TRANSFER` normal bernilai ekstrem (seperti Cluster 1 dengan `Avg ErrOrig = -14.856.392,47`), sehingga sinyal *fraud* hanya tertangkap jelas oleh pemisahan non-linear.

Visualisasi: `report/figures/fig01_pearson_correlation_heatmap.png`

## 3. Analisis Unsupervised: PCA (`k=5`) & K-Means (`k=2..6`)

### 3.1 Variansi Terjelaskan & Struktur *Loadings* PCA (`fig03`)

Pipeline unsupervised menerapkan `StandardScaler(withMean=True, withStd=True)` pada 12 fitur numerik lalu `PCA(k=5)`, menjelaskan **`76,52%`** variansi kumulatif (`PC1`: `29,01%`, `PC2`: `18,09%`, `PC3`: `11,38%`, `PC4`: `9,42%`, `PC5`: `8,62%`).

| Fitur Numerik | PC1 | PC2 | PC3 | PC4 | PC5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `amount` | -0,4756 | 0,0888 | -0,3261 | -0,0572 | 0,0368 |
| `oldbalanceOrg` | -0,0400 | -0,6506 | -0,1337 | -0,0214 | -0,0229 |
| `newbalanceOrig` | -0,0402 | -0,6527 | -0,1330 | -0,0167 | -0,0221 |
| `oldbalanceDest` | -0,3549 | -0,0870 | 0,6120 | 0,1235 | -0,0412 |
| `newbalanceDest` | -0,4204 | -0,0385 | 0,5076 | 0,1065 | -0,0578 |
| `errorBalanceOrig` | 0,4768 | -0,0399 | 0,3292 | 0,0352 | -0,0394 |
| `errorBalanceDest` | 0,1157 | -0,2280 | 0,0418 | -0,0139 | 0,2137 |
| `amountToOldBalOrigRatio` | -0,4423 | 0,0998 | -0,2945 | 0,1534 | 0,0292 |
| `isAccountDrained` | -0,0140 | 0,1742 | 0,0540 | -0,7730 | 0,0720 |
| `isDestMerchant` | 0,1757 | 0,1994 | -0,1490 | 0,5673 | -0,0609 |
| `hourOfDay` | 0,0142 | -0,0031 | 0,0418 | 0,1582 | 0,6045 |
| `dayOfMonth` | -0,0174 | 0,0097 | 0,0463 | 0,0092 | 0,7551 |

Interpretasi sumbu utama: **PC1** merepresentasikan skala nominal, saldo tujuan, dan `errorBalanceOrig`; **PC2** saldo awal/akhir pengirim (`-0,6506` / `-0,6527`); **PC3** kontras saldo tujuan vs nominal; **PC4** `isAccountDrained` (`-0,7730`) vs `isDestMerchant` (`+0,5673`); **PC5** komponen waktu (`dayOfMonth +0,7551`, `hourOfDay +0,6045`).

Visualisasi: `report/figures/fig03_pca_scree_and_loadings.png`

### 3.2 Evaluasi Pemilihan `k` K-Means (`k=2..6`, `fig04`)

| `k` | WSSSE | Perubahan WSSSE | Silhouette | Iterasi |
| :---: | ---: | ---: | ---: | :---: |
| `2` | 47.949.526,20 | — | 0,9926 | `20` |
| `3` | 42.717.026,83 | -5.232.499,37 (-10,91%) | 0,8102 | `20` |
| `4` | 33.432.040,10 | -9.284.986,73 (-21,74%) | 0,7773 | `20` |
| `5` | 28.151.565,76 | -5.280.474,34 (-15,79%) | 0,4687 | `20` |
| `6` | 24.981.109,85 | -3.170.455,91 (-11,26%) | 0,4749 | `20` |

- **`k=2`** menghasilkan Silhouette tertinggi (`0,9926`), tetapi berisiko hanya memisahkan segelintir transaksi bernilai ekstrem (*outlier peeling*).
- **`k=4`** dipilih karena mencatat **penurunan WSSSE terbesar** baik absolut maupun relatif dari `k=3 -> 4` (**`-9.284.986,73` / `-21,74%`**) sambil mempertahankan Silhouette **`0,7773`** sebelum turun tajam **`-0,3086`** ke `0,4687` pada `k=5`.
- **Keterbatasan iterasi:** seluruh kandidat `k=2..6` berhenti pada **`iter=20`** (batas *default* `maxIter=20` PySpark `KMeans` pada `src/ml/clustering_pca.py`), sehingga **konvergensi penuh belum teruji** pada `maxIter` lebih tinggi.

Visualisasi: `report/figures/fig04_kmeans_elbow_silhouette.png`

### 3.3 Proyeksi 2D PCA (`fig05`)

Berkas `report/ml_pca_sample.csv` (`632.238` byte, `seed=42`, `stratified=True`, `limit_applied=False`) memuat **23.394** titik: seluruh **8.213** *fraud* (`frac=1,0`) dan **15.181** transaksi normal (`frac=0,002361`). Cluster 1 terwakili secara proporsional oleh **13 titik** yang terisolasi di rentang ekstrem (`PC1: -134,53` s.d. `-26,70`; `PC2: +3,33` s.d. `+40,09`), sehingga `fig05` menyajikan panel *full-range* dan *zoom* inti (`PC1 [-12 ; 1,5]`, `PC2 [-12 ; 3,0]`).

Visualisasi: `report/figures/fig05_pca_2d_clusters_and_fraud.png`

### 3.4 Audit Profil Cluster & Koreksi *Simpson's Paradox* (`fig06`)

**Ringkasan Agregat Cluster (`k=4`, `n=6.362.620`):**

| Cluster | Total Tx (% Pop.) | Fraud (% Total Fraud) | Fraud Rate | Avg Amount | Avg ErrOrig | Drained % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cluster 0** | 5.785.494 (90,93%) | 7.259 (88,38%) | 0,1255% | 139.704,01 | -152.900,13 | 25,50% |
| **Cluster 1** | 4.618 (0,07%) | 0 (0,00%) | 0,0000% | 14.867.448,28 | -14.856.392,47 | 12,54% |
| **Cluster 2** | 363.387 (5,71%) | 454 (5,53%) | 0,1249% | 177.317,70 | -335.828,23 | 0,08% |
| **Cluster 3** | 209.121 (3,29%) | 500 (6,09%) | 0,2391% | 970.937,34 | -976.610,34 | 21,12% |

**Rincian Silang `Cluster × type × isDestMerchant` (17 Baris):**

| Cluster | Tipe | `isDestMerchant` | Total Tx | Fraud | Fraud Rate | Avg Amount |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `0` | `CASH_OUT` | `0` | 2.156.091 | 3.617 | 0,1678% | 173.586,29 |
| `0` | `PAYMENT` | `1` | 2.151.419 | 0 | 0,0000% | 13.057,55 |
| `0` | `CASH_IN` | `0` | 995.298 | 0 | 0,0000% | 168.218,07 |
| `0` | `TRANSFER` | `0` | 442.601 | 3.642 | 0,8229% | 538.295,20 |
| `0` | `DEBIT` | `0` | 40.085 | 0 | 0,0000% | 5.476,83 |
| `1` | `TRANSFER` | `0` | 4.596 | 0 | 0,0000% | 14.937.847,33 |
| `1` | `CASH_OUT` | `0` | 14 | 0 | 0,0000% | 170.266,62 |
| `1` | `CASH_IN` | `0` | 7 | 0 | 0,0000% | 160.248,84 |
| `1` | `DEBIT` | `0` | 1 | 0 | 0,0000% | 24.358,02 |
| `2` | `CASH_IN` | `0` | 362.799 | 0 | 0,0000% | 168.079,31 |
| `2` | `TRANSFER` | `0` | 472 | 454 | 96,1864% | 7.305.662,76 |
| `2` | `PAYMENT` | `1` | 76 | 0 | 0,0000% | 14.593,78 |
| `2` | `CASH_OUT` | `0` | 40 | 0 | 0,0000% | 163.963,04 |
| `3` | `TRANSFER` | `0` | 85.240 | 1 | 0,0012% | 2.052.315,53 |
| `3` | `CASH_OUT` | `0` | 81.355 | 499 | 0,6134% | 247.510,49 |
| `3` | `CASH_IN` | `0` | 41.180 | 0 | 0,0000% | 193.301,62 |
| `3` | `DEBIT` | `0` | 1.346 | 0 | 0,0000% | 5.673,08 |

**Koreksi terhadap narasi laporan lama:**
- **Cluster 2 bukan "transaksi ritel reguler dan saldo stabil":** agregat `0,1249%` tersamarkan oleh `CASH_IN` (`362.799` tx / `99,84%`, `0` *fraud*). Sub-segmen **`TRANSFER` di Cluster 2** hanya `472` transaksi namun mencatat **`454` *fraud* (`96,1864%`)**.
- **Cluster 3 (`0,2391%` agregat):** **`499/500` (`99,80%`)** kasus *fraud* berasal dari `CASH_OUT` (`0,6134%`), bukan `TRANSFER` (`1/85.240` = `0,0012%`).
- **Cluster 0:** menampung **`88,38%`** total *fraud* (`7.259/8.213`), dengan sub-segmen `TRANSFER` memiliki *fraud rate* **`0,8229%`** (lebih tinggi daripada rata-rata Cluster 3) serta `Drained %` tertinggi (**`25,50%`**).
- **Cluster 1 (`4.618` tx, `0` *fraud*):** tidak berhak diberi label *"nasabah institusional"* karena PaySim tidak menyediakan atribut tersebut; fakta terkonfirmasi ialah `isDestMerchant=0` dan `4.596` `TRANSFER` bernilai sangat besar (`avg 14.937.847,33`). Penyebab level-baris `22` transaksi kecil non-`TRANSFER` (`14 CASH_OUT`, `7 CASH_IN`, `1 DEBIT`) masih berstatus *hipotesis*.

Visualisasi: `report/figures/fig06_cluster_simpson_paradox_profile.png`

## 4. Evaluasi Model Supervised MLlib

### 4.1 Konfigurasi Pipeline & Hyperparameter Pemenang

- **Feature pipeline (`src/ml/fraud_classification.py`):** `StringIndexer(inputCol='type', handleInvalid='keep')` → `OneHotEncoder` (*default* `dropLast=True`; karena `labelsArray` memuat 5 tipe valid dan `categorySizes=[[6]]`, slot kategori ke-6 (indeks ke-5, untuk nilai *unseen/invalid* akibat `handleInvalid='keep'`) yang dibuang sehingga seluruh 5 tipe termasuk `DEBIT` tetap direpresentasikan, `numFeatures=17`) → `VectorAssembler` (`typeVec` + 12 fitur numerik; catatan: `dayOfMonth = floor(step / 24)` berbasis `0`, rentang `0–30` untuk `step` `1..743`, bukan tanggal kalender `1..31`) → `StandardScaler(withMean=False, withStd=True)`.
- **Pembobotan kelas & split:** `weight_normal = 0,5006`, `weight_fraud = 387,3505`; `randomSplit([0.8, 0.2], seed=42)` menghasilkan *test set* **`1.272.154`** baris (`19,99%` populasi; **`1.592`** *fraud*, **`1.270.562`** normal).
- **Tuning:** `TrainValidationSplit(trainRatio=0.8, seed=42)` dengan evaluator `areaUnderPR`. Grid LR: `maxIter=40`, `regParam=[0.01, 0.1]`, `elasticNetParam=[0.0, 0.5]`. Grid RF: `numTrees=[30, 50]`, `maxDepth=[6, 10]`.
- **Hyperparameter pemenang (`models/best_fraud_model`, terverifikasi dari artefak lokal; tidak dilacak di `origin/main`):** `RandomForestClassificationModel` dengan **`numTrees=30`**, **`maxDepth=10`**, **`seed=42`**, `weightCol=classWeight`. Karena `maxDepth=10` menyentuh batas atas grid, kedalaman `> 10` belum dieksplorasi.
- **Catatan kelengkapan log training:** `report/ml_classification_report.txt` belum mencatat hyperparameter pemenang LR/RF maupun durasi *training* LR/RF (durasi yang tercatat baru `src/ml/ml_ekt02_analysis.py` pada Bagian 6.1).

### 4.2 Perbandingan Metrik & Confusion Matrix (`fig07`)

| Metrik Evaluasi (*Test Set* = 1.272.154 tx) | Logistic Regression (Tuned) | Random Forest (Tuned) |
| :--- | ---: | ---: |
| **ROC-AUC** | 0,9871 | **0,9994** |
| **PR-AUC (`areaUnderPR`)** | 0,3899 | **0,9936** |
| **Fraud Precision (Kelas 1)** | 0,99% | **96,53%** |
| **Fraud Recall (Kelas 1)** | 97,74% | **99,75%** |
| **Fraud F1-Score (Kelas 1)** | 0,0196 | **0,9812** |
| **Weighted F1-Score** | 0,9335 | **1,0000** |
| **Confusion Matrix** | `TP=1556, FP=155818, FN=36, TN=1114744` | **`TP=1588, FP=57, FN=4, TN=1270505`** |

Tingginya *False Positive* pada Logistic Regression (`155.818`) sejalan dengan kombinasi multikolinearitas ekstrem (`|r| >= 0,97`), rasio bobot kelas *fraud* `~773,77×` (dari bobot terbulat `387,3505 / 0,5006`; rasio populasi `6.354.407 / 8.213 = 773,70 : 1`) dengan ambang *default* `0,5`, serta pola *fraud* yang non-linear. Random Forest memangkas *False Positive* sebesar **`99,96%`** sekaligus menekan *False Negative* dari `36` menjadi `4`.

**Mengapa akurasi saja tidak cukup (ketimpangan kelas ekstrem):**
- Pada *test set* (`1.272.154` tx: `1.270.562` normal vs `1.592` *fraud*), model naif yang selalu memprediksi **normal (`0`)** langsung mencapai akurasi **`99,87%`** (`1.270.562 / 1.272.154`), padahal gagal menangkap satu pun kasus *fraud* (`Recall = 0,00%`, `F1 Fraud = 0,0000`).
- **Logistic Regression (Tuned)** justru memperoleh akurasi **`87,75%`** (`(1.556 + 1.114.744) / 1.272.154`, lebih rendah dari tebakan selalu normal) dan `Weighted F1 = 0,9335` yang tampak tinggi karena didominasi kelas normal, sementara **`99,01%`** alarm *fraud*-nya keliru (`155.818 / 157.374`; `Precision = 0,99%`, `F1 Fraud = 0,0196`).
- **Random Forest (Tuned)** mencapai akurasi **`99,9952%`** (`1.272.093 / 1.272.154`), tetapi keunggulan sesungguhnya wajib dibuktikan oleh **PR-AUC (`0,9936`)**, **Fraud Precision (`96,53%`)**, **Fraud Recall (`99,75%`)**, dan **Fraud F1 (`0,9812`)** yang tidak tertutupi dominasi kelas mayoritas.

Visualisasi: `report/figures/fig07_supervised_model_comparison.png`

### 4.3 Top 10 Feature Importances Random Forest (`fig08`)

| Peringkat | Fitur | Importance | Ketersediaan Real-Time |
| :---: | :--- | ---: | :--- |
| 1 | `errorBalanceOrig` | 32,99% | Pasca-transaksi (`newbalance*`) |
| 2 | `isAccountDrained` | 26,23% | Pasca-transaksi (`newbalance*`) |
| 3 | `amountToOldBalOrigRatio` | 14,59% | Pra-/saat transaksi |
| 4 | `newbalanceOrig` | 7,81% | Pasca-transaksi (`newbalance*`) |
| 5 | `oldbalanceOrg` | 5,70% | Pra-/saat transaksi |
| 6 | `amount` | 4,03% | Pra-/saat transaksi |
| 7 | `type_PAYMENT` | 2,64% | Pra-/saat transaksi |
| 8 | `dayOfMonth` | 1,12% | Pra-/saat transaksi |
| 9 | `type_CASH_IN` | 1,03% | Pra-/saat transaksi |
| 10 | `errorBalanceDest` | 1,00% | Pasca-transaksi (`newbalance*`) |

- **Total fitur pasca-transaksi di Top-10:** **`68,03%`** (menggunakan `newbalanceOrig`/`newbalanceDest`).
- **Total fitur pra-/saat transaksi di Top-10:** **`29,11%`**.
- **Sisa fitur di luar Top-10:** **`2,86%`**.

Visualisasi: `report/figures/fig08_rf_feature_importance.png`

## 5. Keterbatasan Metodologis, Risiko Validasi & Rekomendasi

1. **Bobot kelas dihitung sebelum *split* (`fraud_classification.py` baris `044–059`, `randomSplit` di `061`):** perbaikan produksi perlu menghitung bobot kelas hanya dari `train_df`.
2. **Split acak pada data berurutan waktu (`step`):** `randomSplit([0.8, 0.2])` mencampur transaksi masa depan dan masa lalu; evaluasi kronologis berbasis `step` disarankan untuk pengujian realistis.
3. **Skema validasi satu *holdout*:** `TrainValidationSplit` (80/20) bukan *k-fold* `CrossValidator`; eksplorasi `maxDepth > 10` dan kalibrasi *threshold* LR belum dijalankan.
4. **Kebocoran fitur pasca-transaksi (`68,03%` Top-10):** valid untuk deteksi *post-transaction* / audit historis, tetapi untuk pemblokiran *real-time pre-authorization* fitur berbasis `newbalance*` wajib diganti dengan fitur historis akun pra-transaksi (mis. *velocity*, agregasi jendela waktu).
5. **Konvergensi K-Means (`maxIter=20`):** seluruh `k=2..6` menyentuh batas *default* `maxIter=20`; uji ulang `maxIter` lebih tinggi bila ingin menjamin stabilitas *centroid*.
6. **Perbedaan `StandardScaler` & runtime Docker:** klasifikasi memakai `withMean=False` sedangkan clustering memakai `withMean=True`. Eksekusi Docker mencatat absennya `libblas.so.3`/`liblapack.so.3` (*fallback* JVM murni), peringatan `NativeCodeLoader`, dan `FutureWarning` `pandas >= 3.0.0`.
7. **Status PR #10 (`.gitignore`) — sudah diperbarui:** PR #10 (`2efa464`) telah termerge ke `origin/main` (`165193d`) dan menghapus baris `models/` penutup sehingga aturan `models/*` dan `!models/.gitkeep` (`L253`) aktif kembali. Artefak model biner tetap terabaikan oleh `models/*`, sedangkan `models/.gitkeep` ditambahkan pada *branch* `docs/ml-audit-cleanup`.
8. **Hal yang belum terverifikasi & sinkronisasi lintas komponen:** klaim `0 duplikat` sudah terverifikasi di notebook batch Cell 08 (metadata sel kosong; commit `b1e9e63` 15 Des 2026) tetapi belum di `src/ml/*` (dan Cell 08 belum memeriksa `isnan`/*outlier*). Penyebab level-baris `22` transaksi non-`TRANSFER` di Cluster 1 dan efek `maxIter > 20` masih perlu uji lanjut. `data/processed/paysim_split` (`origin/main` `165193d`, PR `#8` commit `d5c2c3e`, `6` file Parquet) berukuran **`311.149.005` B (`296,73 MiB`)** dengan `part-00004` (`+164 B`) dan `part-00005` (`+201.086 B`) melewati `50 MiB`; PR `#9` (`origin/feature/data-ingestion-batch` `5138ca7`, mencakup refactor `1af2284` 27 Des 2026) menambahkan `account_profile_split` (`3` file, **`185.757.569` B / `177,15 MiB`**, ketiganya `> 50 MiB`, gabungan **`496.906.574` B / `473,89 MiB`**) sehingga bertabrakan dengan larangan dataset besar EKT-02 dan `.gitignore` (`data/processed/*`). Selain itu, pada `origin/main` (`165193d`) ekspor PyArrow `src/ingestion/ingest_paysim.py` masih menghasilkan `step`, `isFraud`, dan `isFlaggedFraud` bertipe `long` (`int64`) di notebook batch Cell 06 (berbeda dari `IntegerType` Spark). Commit `1af2284` (PR `#9` `5138ca7`, belum termerge) menghapus jalur PyArrow ganda, menambahkan `isnan` dan `partitionBy("type")` ke `data/processed/paysim_partitioned`, serta mempertahankan penanda `SUCCESS:` dan `finally: spark.stop()`, tetapi masih memanggil `.unpersist()` tanpa `.cache()`, belum melempar error/exit non-0 saat verifikasi gagal, dan bentrok *runtime* dengan `origin/feature/airflow-orchestration` (`51190c6`) yang memeriksa `data/processed/paysim/part-00000.parquet`. Pada `src/batch/build_account_profile.py` (`5138ca7`), rumus `CAST(quantile_cont(step, 0.8) AS INTEGER)` dan `WHERE step <= ?` terverifikasi langsung (membaca `paysim_split/*.parquet`, menulis `data/processed/account_profile/part-00000.parquet`); output run aktual (`cutoff == 355`?) masih menunggu konfirmasi sehingga streaming dan evaluasi kronologis wajib memakai `step > cutoff`.

## 6. Inventaris Artefak & Waktu Eksekusi

### 6.1 Waktu Eksekusi `src/ml/ml_ekt02_analysis.py` (Docker)

| Tahap | Durasi |
| :--- | ---: |
| `load_and_null_check` | 17,90 detik |
| `stat_analysis` | 14,45 detik |
| `pca_fit_transform` | 17,05 detik |
| `kmeans_selection_loop` | 427,23 detik |
| `cluster_audit_and_sample` | 17,19 detik |
| `total_runtime` | 493,83 detik |

### 6.2 Daftar Grafik (`report/figures/`)

| Berkas | Ukuran | Dimensi (`px`) |
| :--- | ---: | :---: |
| `report/figures/fig01_pearson_correlation_heatmap.png` | 257.189 B (251,2 KiB) | `1907×1544` |
| `report/figures/fig02_type_fraud_and_chisquare.png` | 128.137 B (125,1 KiB) | `2156×958` |
| `report/figures/fig03_pca_scree_and_loadings.png` | 190.227 B (185,8 KiB) | `2083×1018` |
| `report/figures/fig04_kmeans_elbow_silhouette.png` | 172.358 B (168,3 KiB) | `1951×986` |
| `report/figures/fig05_pca_2d_clusters_and_fraud.png` | 545.842 B (533,0 KiB) | `2185×1978` |
| `report/figures/fig06_cluster_simpson_paradox_profile.png` | 192.830 B (188,3 KiB) | `2266×1024` |
| `report/figures/fig07_supervised_model_comparison.png` | 158.527 B (154,8 KiB) | `2352×1013` |
| `report/figures/fig08_rf_feature_importance.png` | 115.661 B (113,0 KiB) | `1943×988` |

### 6.3 Artefak Data & Skrip Pendukung

- `src/ml/ml_ekt02_analysis.py` (skrip analisis EKT-02 PySpark, berjalan di Docker).
- `src/ml/generate_ml_figures.py` (generator 8 grafik PNG via `matplotlib` & `numpy` host).
- `report/ml_ekt02_analysis.json` (keluaran statistik, matriks Pearson, *loadings* PCA, loop K-Means, profil klaster).
- `report/ml_pca_sample.csv` (`632.238` byte, `23.394` baris terstratifikasi tanpa `.limit()`).
- `report/ml_classification_report.txt` & `report/ml_clustering_pca_report.txt` (keluaran asli skrip tim).
