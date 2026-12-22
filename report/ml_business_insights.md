# Laporan Machine Learning & Business Insight — Deteksi Fraud PaySim

## 1. Ringkasan Dataset & Penanganan Imbalance
- **Total Data Bersih**: 6.362.620 transaksi (0 missing, 0 duplikat).
- **Distribusi Kelas**: 6.354.407 Normal (`99,871%`) vs 8.213 Fraud (`0,129%`, rasio ketimpangan `773,7 : 1`).
- **Strategi Imbalance**: Pembobotan kelas proporsional (`weightNormal = 0.5006`, `weightFraud = 387.3505`) dan evaluasi berbasis **PR-AUC (`areaUnderPR`)**.

## 2. Perbandingan Model Supervised (Test Set: 1.272.154 Transaksi)

| Metrik Evaluasi | Logistic Regression (Tuned) | Random Forest (Tuned) |
| :--- | :---: | :---: |
| **ROC-AUC** | 0,9871 | **0,9994** |
| **PR-AUC (`areaUnderPR`)** | 0,3899 | **0,9936** |
| **Fraud Precision (Kelas 1)** | 0,99% | **96,53%** |
| **Fraud Recall (Kelas 1)** | 97,74% | **99,75%** |
| **Fraud F1-Score (Kelas 1)** | 0,0196 | **0,9812** |
| **Confusion Matrix** | TP=1.556, FP=155.818, FN=36, TN=1.114.744 | **TP=1.588, FP=57, FN=4, TN=1.270.505** |

## 3. Faktor Pendorong Fraud (Top 5 Feature Importance)
1. **`errorBalanceOrig` (32,99%)**: Selisih antara saldo awal, nominal transaksi, dan saldo akhir pengirim (`oldbalanceOrg - amount - newbalanceOrig`).
2. **`isAccountDrained` (26,23%)**: Pengurasan saldo pengirim dari saldo awal positif (`> 0`) menjadi `0.0`.
3. **`amountToOldBalOrigRatio` (14,59%)**: Rasio nominal terhadap saldo awal pengirim (`amount / (oldbalanceOrg + 1.0)`; dapat bernilai lebih dari `1,0` saat `oldbalanceOrg = 0`).
4. **`newbalanceOrig` (7,81%)** & **`oldbalanceOrg` (5,70%)**: Profil saldo akhir dan saldo awal rekening pengirim.

> **Catatan operasional fitur:** Tiga dari lima fitur teratas (`errorBalanceOrig`, `isAccountDrained`, dan `newbalanceOrig`; total **67,03%**) serta `errorBalanceDest` (`1,00%` di Top 10) bergantung pada saldo pasca-transaksi (`newbalance*`). Valid untuk deteksi pasca-transaksi, namun perlu penyesuaian fitur jika model dipakai untuk pemblokiran *real-time* sebelum saldo diperbarui.

## 4. Analisis Unsupervised (PCA & K-Means Clustering)
- **PCA (5 Komponen Utama)**: Menjelaskan **76,52%** variansi kumulatif dari 12 fitur numerik.
- **K-Means (`k=4`, Silhouette = `0,7773`)**:
  - **Cluster 3 (209.121 tx, 500 fraud)**: Segmen dengan *fraud rate* tertinggi (**0,2391%**, `1,85x` rata-rata populasi), rata-rata nominal `970.937,34`, `Avg ErrOrig = -976.610,34`, dan `Drained % = 21,12%`.
  - **Cluster 1 (4.618 tx, 0 fraud)**: Transaksi bernilai sangat tinggi (`avg 14.867.448,28`, `Avg ErrOrig = -14.856.392,47`, `Drained % = 12,54%`) dengan **0,0000% fraud** — mengindikasikan aturan blokir statis berbasis nominal ekstrem saja berpotensi menimbulkan *false positive*, namun profil tipe transaksi dan jenis akun di klaster ini belum diaudit lebih lanjut.
  - **Cluster 0 (5.785.494 tx, 7.259 fraud)**: Mencakup `90,93%` total transaksi dan **`88,38%` total kasus *fraud*** (`fraud rate` `0,1255%`, rata-rata nominal `139.704,01`, `Avg ErrOrig = -152.900,13`, dan justru memiliki `Drained %` tertinggi yaitu **25,50%**).
  - **Cluster 2 (363.387 tx, 454 fraud)**: `fraud rate` `0,1249%`, rata-rata nominal `177.317,70`, `Avg ErrOrig = -335.828,23`, dan `Drained %` terendah (**0,08%**).
