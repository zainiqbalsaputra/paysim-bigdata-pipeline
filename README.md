
# PaySim Big Data Pipeline

Proyek ini membangun pipeline big data end-to-end untuk mendeteksi fraud pada transaksi mobile money menggunakan Apache Spark. Pipeline mencakup pemrosesan batch, simulasi streaming, dan machine learning dengan MLlib.

## Gambaran Proyek

Kami menggunakan dataset PaySim Mobile Money untuk memahami pola transaksi, memproses data dalam skala besar, mensimulasikan aliran data transaksi, dan membangun model deteksi fraud.

Tujuan akhirnya adalah menghasilkan alur yang jelas dari data mentah sampai hasil analisis dan evaluasi model.

## Tujuan

- Melakukan ingest dan pemrosesan data secara batch.
- Melakukan pembersihan dan transformasi data.
- Menyimpan data hasil olahan dalam format Parquet.
- Mengembangkan pipeline pemrosesan data streaming.
- Membangun model baseline untuk deteksi fraud menggunakan Spark MLlib.
- Mengevaluasi performa model dan hasil analisis.

## Dataset

**PaySim Mobile Money Dataset**

Sumber: [Kaggle - PaySim Mobile Money](https://www.kaggle.com/datasets/ealaxi/paysim1)

Jenis data: data transaksi keuangan sintetis.

Dataset ini digunakan untuk analisis transaksi dan pendeteksian fraud.

Catatan: data mentah tidak diunggah ke repositori karena ukurannya besar.

## Cakupan Pekerjaan

1. Ingest data dan pemrosesan batch.
2. Pembersihan dan transformasi data.
3. Penyimpanan data dalam format Parquet.
4. Pemrosesan data streaming.
5. Machine learning menggunakan Spark MLlib.
6. Evaluasi model deteksi fraud.

## Anggota Tim

| Nama | Peran |
|---|---|
| Zain Iqbal Saputra | Data Engineering dan Batch, Koordinator Proyek, dan Maintainer GitHub |
| Olivia Meilinda Patsireron | Streaming dan Orkestrasi |
| Luthfi Akhyar Hasibuan | Machine Learning dan Insight |

## Pembagian Peran dan Dukungan Tim

### Zain — Data Engineering dan Batch

Zain bertanggung jawab menyiapkan data agar siap dipakai oleh seluruh pipeline. Fokusnya adalah membaca CSV dengan schema yang jelas, melakukan cleaning, membuat Parquet, menjalankan analisis batch, dan mengoptimalkan Spark.

Target awal Zain adalah kebutuhan Checkpoint 1: data sudah menjadi Parquet, cleaning selesai, dan minimal tiga pertanyaan bisnis dapat dijawab. Setelah itu, Zain melengkapi Spark SQL, join, Window Function, UDF, pivot atau agregasi bertingkat, serta bukti optimasi.

### Olivia — Streaming dan Orkestrasi

Olivia bertanggung jawab membuat transaksi seolah-olah masuk secara bertahap. Fokusnya adalah menyiapkan file-file kecil untuk simulasi, membuat `readStream`, window, watermark, stream-static join, output sink, checkpoint, dan DAG Airflow.

Pekerjaan pendukung Olivia dimulai sejak awal: memahami kolom `step`, menyiapkan folder streaming, membuat tabel dimensi risiko transaksi, dan mendokumentasikan alur streaming. Tabel dimensi tersebut dapat dipakai Zain untuk kebutuhan join pada analisis batch.

Panduan dan perintah persiapan streaming tersedia di [docs/streaming-preparation.md](docs/streaming-preparation.md).

### Luthfi — Machine Learning dan Insight

Luthfi bertanggung jawab membangun model deteksi fraud dan menerjemahkan hasilnya menjadi insight bisnis. Fokusnya adalah feature engineering, dua model MLlib, penanganan data fraud yang tidak seimbang, tuning, evaluasi AUC/F1/precision/recall, K-Means, PCA, dan penyimpanan model terbaik.

Luthfi mulai dengan memeriksa distribusi `isFraud`, menentukan fitur yang dipakai, serta menyiapkan kerangka training. Data Parquet hasil pekerjaan Zain menjadi sumber utama untuk tahap machine learning.

### Cara Kerja Antarperan

1. Zain menyiapkan data bersih dan Parquet.
2. Olivia dan Luthfi memakai data Parquet tersebut untuk streaming serta machine learning.
3. Olivia menyediakan tabel dimensi risiko yang dapat dipakai Zain untuk join batch dan Olivia sendiri untuk stream-static join.
4. Semua anggota menyimpan bukti hasil, memperbarui README bila alur berubah, dan saling review sebelum merge ke `develop`.

## Teknologi yang Digunakan

- Python
- Apache Spark (PySpark)
- Spark SQL
- Spark Structured Streaming
- Spark MLlib
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Git dan GitHub

## Struktur Repositori

```text
paysim-bigdata-pipeline/
├── data/
│   ├── raw/                 # data mentah lokal
│   ├── processed/           # hasil cleaning dan Parquet
│   └── streaming/           # file untuk simulasi streaming
├── notebooks/               # eksperimen dan dokumentasi analisis
├── report/                  # laporan dan slide
├── src/
│   ├── ingestion/           # ingest dan cleaning data
│   ├── batch/               # analisis batch
│   ├── streaming/           # Structured Streaming
│   ├── ml/                  # machine learning
│   └── utils/               # fungsi pendukung yang dapat dipakai ulang
├── .gitignore
├── LICENSE
├── README.md
└── reqruirements.txt
```

## Target Mingguan

| Minggu | Target |
|---|---|
| 11 | Pembentukan tim dan pemilihan dataset |
| 12 | Ingest batch, cleaning, Parquet, dan pertanyaan bisnis awal |
| 13–14 | Pipeline streaming, machine learning, optimasi, dan Airflow |
| 15 | Presentasi dan demonstrasi |
| 16 | Pengumpulan akhir |

## Status Saat Ini

Kode awal untuk ingest, cleaning, ekspor Parquet, dan lima pertanyaan bisnis sudah tersedia di branch `develop`. Hasil eksekusinya tetap perlu dijalankan dan disimpan sebagai bukti sebelum dinyatakan selesai.

## Aturan Kerja Git yang Sederhana

1. Buat branch dari `develop` sebelum mulai bekerja.
2. Kerjakan satu fokus utama dalam satu branch agar Pull Request mudah direview.
3. Jangan mengunggah data mentah, output besar, checkpoint, atau model besar ke GitHub.
4. Gunakan commit message yang menjelaskan perubahan, misalnya `docs: terjemahkan README` atau `feat: tambah simulasi streaming`.
5. Minta satu anggota lain mengecek perubahan sebelum merge ke `develop`.
