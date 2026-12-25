# Persiapan Streaming PaySim

Dokumen ini adalah panduan kerja Olivia untuk menyiapkan dan menjalankan simulasi streaming.

## Aturan Waktu Simulasi

Kolom `step` pada PaySim menyatakan urutan waktu dalam satuan jam. Untuk kebutuhan simulasi, proyek ini memakai aturan berikut:

```text
event_time = 2017-01-01 00:00:00 + step jam
```

Contoh: `step = 1` menjadi `2017-01-01 01:00:00`. Kolom `event_time` dibuat saat Spark Streaming berjalan. Tanggal awal ini hanya acuan simulasi, bukan waktu transaksi asli. Ketelitian data adalah satu jam, bukan satu menit.

## Struktur Folder Lokal

```text
data/streaming/
├── staging/       # file kecil yang sudah dibuat, tetapi belum dibaca Spark
├── source/        # folder yang akan dibaca readStream
├── output/        # hasil query streaming
├── checkpoint/    # state dan checkpoint Structured Streaming
└── dimensions/    # tabel statis untuk join
```

Seluruh isi folder `data/streaming/` diabaikan oleh Git. Jangan masukkan output, checkpoint, atau data hasil simulasi ke GitHub.

## Langkah Menyiapkan Data

Pastikan enam file Parquet transaksi ada di `data/processed/paysim_split/` dan profil akun ada di `data/processed/account_profile/profile.parquet`. Dari root repository jalankan:

```powershell
python src/streaming/setup_streaming_directories.py
python src/streaming/build_risk_dimension.py
python src/streaming/prepare_streaming_files.py --rows-per-file 1000 --max-files 3
```

Program membaca batas `profile_cutoff_step` dari profil dan memilih transaksi dengan `step` lebih besar dari batas itu. Profil yang diperiksa memiliki batas 355; konfirmasi cara profil dibuat kepada Zain sebelum menyimpulkan tidak ada informasi masa depan. Contoh perintah membuat maksimal tiga file berisi 1.000 transaksi per file untuk uji, bukan seluruh dataset. Hapus `--max-files 3` untuk menyiapkan seluruh transaksi setelah batas profil. Data sumber tetap utuh.

File kecil dibuat di `data/streaming/staging/`. Program menolak folder staging yang tidak kosong agar tidak menimpa data. Untuk percobaan lain, gunakan `--staging-dir` yang baru. `staging` dan `source` harus berada di filesystem yang sama agar pemindahan file lengkap terlihat secara atomik oleh Spark.

## Cara Membuat Micro-Batch

1. Jalankan query Structured Streaming terlebih dahulu. Query nanti membaca `data/streaming/source/`.
2. Jalankan streaming dari root project pada terminal pertama:

```powershell
python src/streaming/streaming_pipeline.py
```

3. Pada terminal kedua, lepaskan satu file ke folder source:

```powershell
python src/streaming/release_micro_batches.py --count 1
```

4. Tunggu output batch muncul, lalu jalankan perintah yang sama untuk file berikutnya.
5. Ulangi minimal tiga kali untuk kebutuhan demo. Tekan Ctrl+C pada terminal pertama untuk berhenti.

Satu file yang dilepas belum otomatis menjamin satu micro-batch; cek output dan progres query Spark saat demo. Query menampilkan ringkasan per jam dan jenis transaksi ke terminal (`update` mode). `jumlah_fraud_dataset` memakai label yang sudah tersedia dalam dataset simulasi, bukan prediksi langsung. Checkpoint disimpan terpisah di `data/streaming/checkpoint/paysim_profile`. Jangan menghapus atau menggunakan ulang checkpoint untuk percobaan berbeda tanpa memahami dampaknya.

`punya_profil = true` berarti akun ditemukan dalam profil; `false` berarti tidak ditemukan. Konfirmasi ke Zain bahwa profil hanya memakai riwayat sampai batas 355. Nilai rata-rata profil tidak ditampilkan pada ringkasan kelompok. Kolom step hanya memiliki ketelitian satu jam, sehingga contoh memakai jendela satu jam dan zona waktu UTC. Watermark dua jam mengatur keterlambatan event berdasarkan waktu simulasi, bukan waktu kedatangan file.

## Tabel Dimensi Risiko

File `src/streaming/transaction_type_risk.csv` adalah tabel statis berisi tingkat risiko awal per tipe transaksi. Tabel ini disalin ke `data/streaming/dimensions/` oleh `build_risk_dimension.py`.

Tabel ini dipakai dua kali:

- Zain dapat memakainya untuk join pada analisis batch.
- Olivia dapat memakainya untuk stream-static join pada Structured Streaming.

Nilai risiko di tabel ini adalah aturan awal untuk demonstrasi. Aturan tersebut harus dijelaskan di laporan dan dapat diperbaiki setelah analisis batch menunjukkan pola fraud yang lebih kuat.
