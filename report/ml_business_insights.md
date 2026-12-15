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
1. **`errorBalanceOrig` (32,99%)**: Diskrepansi antara saldo awal, nominal transaksi, dan saldo akhir pengirim.
2. **`isAccountDrained` (26,23%)**: Pengurasan saldo pengirim hingga `0.0`.
3. **`amountToOldBalOrigRatio` (14,59%)**: Rasio penarikan dana mendekati total saldo awal.
4. **`newbalanceOrig` (7,81%)** & **`oldbalanceOrg` (5,70%)**: Profil saldo rekening asal.

## 4. Analisis Unsupervised (PCA & K-Means Clustering)
- **PCA (5 Komponen Utama)**: Menjelaskan **76,52%** variansi kumulatif dari 12 fitur numerik.
- **K-Means (`k=4`, Silhouette = `0,7773`)**:
  - **Cluster 3 (209.121 tx)**: Segmen risiko tertinggi dengan *fraud rate* **0,2391%** (1,85x rata-rata populasi) dan rata-rata nominal `970.937,34`.
  - **Cluster 1 (4.618 tx)**: Transaksi bernilai sangat tinggi (`avg 14,87 juta`) dengan **0,0000% fraud**, membuktikan aturan blokir statis berbasis nominal ekstrem berpotensi menimbulkan *false positive* pada nasabah institusional.
  - **Cluster 0 (5.785.494 tx)** & **Cluster 2 (363.387 tx)**: Transaksi ritel reguler dan saldo stabil (`fraud rate ~0,125%`).
