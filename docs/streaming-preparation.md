# Persiapan Streaming PaySim

Dokumen ini adalah panduan kerja Olivia untuk menyiapkan simulasi streaming sebelum kode `readStream` dibuat.

## Aturan Waktu Simulasi

Kolom `step` pada PaySim menyatakan urutan waktu dalam satuan jam. Untuk kebutuhan simulasi, proyek ini memakai aturan berikut:

```text
event_time = 2017-01-01 00:00:00 + step jam
```

Contoh: `step = 1` menjadi `2017-01-01 01:00:00`. Nilai `event_time` ditambahkan saat file CSV dipecah. Tanggal awal ini hanya acuan simulasi, bukan waktu transaksi asli.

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

Jalankan perintah berikut dari root repository setelah CSV PaySim ada pada `data/raw/`:

```powershell
python src/streaming/setup_streaming_directories.py
python src/streaming/build_risk_dimension.py
python src/streaming/prepare_streaming_files.py --rows-per-file 25000
```

Untuk uji cepat, batasi jumlah file:

```powershell
python src/streaming/prepare_streaming_files.py --rows-per-file 1000 --max-files 3 --overwrite
```

File kecil dibuat di `data/streaming/staging/`. Jangan menaruh semua file langsung ke `source/`, karena Spark akan membacanya sekaligus.

## Cara Membuat Micro-Batch

1. Jalankan query Structured Streaming terlebih dahulu. Query nanti membaca `data/streaming/source/`.
2. Lepaskan satu file ke folder source:

```powershell
python src/streaming/release_micro_batches.py --count 1
```

3. Tunggu query memproses satu micro-batch, lalu jalankan perintah yang sama untuk file berikutnya.
4. Ulangi minimal tiga kali untuk kebutuhan demo.

## Tabel Dimensi Risiko

File `src/streaming/transaction_type_risk.csv` adalah tabel statis berisi tingkat risiko awal per tipe transaksi. Tabel ini disalin ke `data/streaming/dimensions/` oleh `build_risk_dimension.py`.

Tabel ini dipakai dua kali:

- Zain dapat memakainya untuk join pada analisis batch.
- Olivia dapat memakainya untuk stream-static join pada Structured Streaming.

Nilai risiko di tabel ini adalah aturan awal untuk demonstrasi. Aturan tersebut harus dijelaskan di laporan dan dapat diperbaiki setelah analisis batch menunjukkan pola fraud yang lebih kuat.
