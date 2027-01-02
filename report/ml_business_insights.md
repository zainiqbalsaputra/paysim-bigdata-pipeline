# Laporan Machine Learning & Business Insight — Deteksi Fraud PaySim

## 1. Ringkasan Dataset & Penanganan Imbalance
- **Total Data Bersih**: 6.362.620 transaksi (`0 missing` pada 11 kolom, `0 duplikat`, dan `0 invalid` terverifikasi di notebook batch `Cell 08`; metadata sel kosong, commit `b1e9e63` 15 Des 2026; `0 NULL/NaN` pada 9 kolom wajib terverifikasi di `src/ml/ml_ekt02_analysis.py`; pemeriksaan duplikat dan *outlier* belum dijalankan oleh skrip `src/ml/*`).
- **Distribusi Kelas**: 6.354.407 Normal (`99,8709%`) vs 8.213 Fraud (`0,1291%`, rasio ketimpangan `773,70 : 1`). Seluruh *fraud* terjadi **100%** hanya pada `TRANSFER` (`4.097`) dan `CASH_OUT` (`4.116`).
- **Strategi Imbalance**: Pembobotan kelas proporsional (`weightNormal = 0,5006`, `weightFraud = 387,3505`) dan evaluasi berbasis **PR-AUC (`areaUnderPR`)**. *Catatan validasi:* bobot kelas dihitung sebelum `randomSplit([0.8, 0.2], seed=42)`; untuk produksi perlu dihitung dari `train_df` saja serta diuji dengan *split* kronologis berbasis `step`.

## 2. Perbandingan Model Supervised (Test Set: 1.272.154 Transaksi)

| Metrik Evaluasi | Logistic Regression (Tuned) | Random Forest (Tuned) |
| :--- | :---: | :---: |
| **ROC-AUC** | 0,9871 | **0,9994** |
| **PR-AUC (`areaUnderPR`)** | 0,3899 | **0,9936** |
| **Fraud Precision (Kelas 1)** | 0,99% | **96,53%** |
| **Fraud Recall (Kelas 1)** | 97,74% | **99,75%** |
| **Fraud F1-Score (Kelas 1)** | 0,0196 | **0,9812** |
| **Weighted F1-Score** | 0,9335 | **1,0000** |
| **Akurasi *(pembanding saja)*** | 87,75% | **99,9952%** |
| **Confusion Matrix** | TP=1.556, FP=155.818, FN=36, TN=1.114.744 | **TP=1.588, FP=57, FN=4, TN=1.270.505** |

- **Mengapa akurasi saja tidak cukup:** pada *test set* (`1.270.562` normal vs `1.592` *fraud*), model naif yang selalu memprediksi **normal (`0`)** langsung mencapai akurasi **`99,87%`** dengan `0` *fraud* tertangkap (`Recall = 0,00%`, `Fraud F1 = 0,0000`). Logistic Regression memperoleh akurasi **`87,75%`** dan `Weighted F1 = 0,9335` yang tampak tinggi akibat dominasi kelas normal, padahal **`99,01%`** alarm *fraud*-nya keliru (`155.818 / 157.374`). Keunggulan Random Forest (`numTrees=30`, `maxDepth=10`, `seed=42`; terverifikasi dari metadata artefak lokal `models/best_fraud_model`, tidak dilacak di `origin/main`) wajib dibuktikan melalui **PR-AUC (`0,9936`)**, **Fraud Precision (`96,53%`)**, **Fraud Recall (`99,75%`)**, dan **Fraud F1 (`0,9812`)**.
- **Kelengkapan log training:** `report/ml_classification_report.txt` belum mencatat hyperparameter pemenang LR/RF maupun durasi *training* LR/RF.

## 3. Faktor Pendorong Fraud (Top 5 Feature Importance)
1. **`errorBalanceOrig` (32,99%)**: Selisih antara saldo awal, nominal transaksi, dan saldo akhir pengirim (`oldbalanceOrg - amount - newbalanceOrig`).
2. **`isAccountDrained` (26,23%)**: Pengurasan saldo pengirim dari saldo awal positif (`> 0`) menjadi `0.0`.
3. **`amountToOldBalOrigRatio` (14,59%)**: Rasio nominal terhadap saldo awal pengirim (`amount / (oldbalanceOrg + 1.0)`; dapat bernilai lebih dari `1,0` saat `oldbalanceOrg = 0`).
4. **`newbalanceOrig` (7,81%)** & **`oldbalanceOrg` (5,70%)**: Profil saldo akhir dan saldo awal rekening pengirim.

> **Catatan operasional fitur:** Tiga dari lima fitur teratas (`errorBalanceOrig`, `isAccountDrained`, dan `newbalanceOrig`; `67,03%`) serta `errorBalanceDest` (`1,00%` di Top 10) bergantung pada saldo pasca-transaksi (`newbalance*`), sehingga total **`68,03%`** bobot Top-10 merupakan fitur pasca-transaksi (berbanding **`29,11%`** pra-/saat transaksi dan `2,86%` di luar Top-10). Valid untuk deteksi pasca-transaksi/audit historis, tetapi perlu refaktor fitur bila dipakai untuk pemblokiran *real-time* sebelum saldo diperbarui.

## 4. Analisis Unsupervised (PCA & K-Means Clustering)
- **PCA (5 Komponen Utama)**: Menjelaskan **76,52%** variansi kumulatif dari 12 fitur numerik (`StandardScaler(withMean=True, withStd=True)`).
- **K-Means (`k=4`, Silhouette = `0,7773`)** *(catatan: seluruh kandidat `k=2..6` berhenti pada batas default `maxIter=20`, sehingga konvergensi penuh belum teruji)*:
  - **Cluster 3 (`209.121` tx / `3,29%`, `500` fraud / `6,09%`)**: Segmen dengan *fraud rate* agregat tertinggi (**`0,2391%`**, `1,85×` rata-rata populasi), rata-rata nominal `970.937,34`, `Avg ErrOrig = -976.610,34`, dan `Drained % = 21,12%`. Audit silang menunjukkan **`499/500` (`99,80%`)** kasus *fraud* berasal dari **`CASH_OUT`** (`81.355` tx, `0,6134%`), bukan `TRANSFER` (`1/85.240` = `0,0012%`).
  - **Cluster 1 (`4.618` tx / `0,07%`, `0` fraud)**: Transaksi bernilai sangat tinggi (`avg 14.867.448,28`, `Avg ErrOrig = -14.856.392,47`, `Drained % = 12,54%`) dengan **`0,0000%` *fraud***. Audit silang menunjukkan `isDestMerchant = 0`, didominasi **`4.596` `TRANSFER`** bernilai besar (`avg 14.937.847,33`) ditambah `14 CASH_OUT`, `7 CASH_IN`, dan `1 DEBIT` (seluruhnya `0` *fraud*); atribut tipe nasabah tidak tersedia di PaySim sehingga tidak dilabeli *"institusional"*, dan penyebab level-baris `22` transaksi non-`TRANSFER` masih perlu uji lanjut.
  - **Cluster 0 (`5.785.494` tx / `90,93%`, `7.259` fraud / `88,38%`)**: Menampung mayoritas volume dan kasus *fraud* (`fraud rate` agregat `0,1255%`, rata-rata nominal `139.704,01`, `Avg ErrOrig = -152.900,13`, dan `Drained %` tertinggi **`25,50%`**). Sub-segmen `TRANSFER` (`442.601` tx, `3.642` *fraud*) mencatat *fraud rate* **`0,8229%`** (lebih tinggi dari rata-rata Cluster 3), dan `CASH_OUT` (`2.156.091` tx, `3.617` *fraud*) **`0,1678%`**.
  - **Cluster 2 (`363.387` tx / `5,71%`, `454` fraud / `5,53%`)**: *Fraud rate* agregat tampak rendah (`0,1249%`, `avg 177.317,70`, `Avg ErrOrig = -335.828,23`, `Drained %` terendah `0,08%`), namun menyimpan ***Simpson's paradox* kritis**: agregat tertutup oleh `CASH_IN` (`362.799` tx / `99,84%`, `0` *fraud*), sedangkan sub-segmen **`TRANSFER`** hanya `472` transaksi namun mencatat **`454` *fraud* (`96,19%` / `96,1864%`, `avg 7.305.662,76`)**.

## 5. Rekomendasi Bisnis Berbasis Bukti Terverifikasi
1. **Terapkan Random Forest (`PR-AUC = 0,9936`, `Fraud F1 = 0,9812`) untuk audit/deteksi pasca-transaksi, bukan Logistic Regression (`FP = 155.818`)**, serta pisahkan terlebih dahulu empat fitur pasca-transaksi (`68,03%` bobot Top-10) sebelum dipakai untuk pemblokiran pra-transaksi.
2. **Audit khusus sub-segmen `TRANSFER` bernilai tinggi pada Cluster 2 (`454/472` fraud = `96,19%`)**, karena angka agregat cluster (`0,1249%`) tertutupi dominasi `CASH_IN` (`362.799` tx, `0` *fraud*).
3. **Pisahkan antrean investigasi `CASH_OUT` (`4.116` *fraud*) dan `TRANSFER` (`4.097` *fraud*)** dengan prioritas eskalasi pada anomali `errorBalanceOrig` dan kejadian `isAccountDrained`.
4. **Lakukan *split* kronologis (`step > cutoff`) dan hitung `classWeight` di dalam `train_df`** pada siklus pelatihan ulang berikutnya agar bebas kebocoran data (rumus `CAST(quantile_cont(step, 0.8) AS INTEGER)` dan `WHERE step <= ?` terverifikasi di `build_account_profile.py` pada `5138ca7`; nilai aktual `355` masih menunggu konfirmasi output run).
5. **Uji konvergensi K-Means pada `maxIter > 20`** sebelum mengunci segmentasi produksi karena seluruh kandidat `k=2..6` berhenti pada batas iterasi ke-20.
