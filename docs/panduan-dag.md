# Panduan DAG PaySim

## DAG itu apa?

DAG adalah daftar pekerjaan berurutan. Airflow menjalankan tugas berikutnya jika tugas sebelumnya berhasil:

```text
siapkan_input → ingest_dan_cleaning → validasi_parquet → analisis_batch → training_model
```

1. `siapkan_input`: memeriksa CSV dan menyiapkan folder kerja khusus untuk satu run.
2. `ingest_dan_cleaning`: menjalankan skrip Zain. Ingest, cleaning, dan penulisan Parquet berada dalam satu skrip, jadi tidak dipisah menjadi dua task palsu.
3. `validasi_parquet`: memeriksa file Parquet dan tanda bahwa pemeriksaan jumlah baris di skrip ingest berhasil.
4. `analisis_batch`: menjalankan lima pertanyaan bisnis dengan Parquet dari run yang sama.
5. `training_model`: menjalankan klasifikasi Luthfi dan menyimpan model serta laporannya dalam folder run yang sama.

Jika salah satu task gagal, task berikutnya tidak dijalankan. DAG tidak dijalankan otomatis; tim perlu memulainya secara manual dari Airflow.

## Di mana hasilnya?

Setiap DAG run menggunakan folder berbeda dalam `data/airflow_runs/`. Skrip menyalin CSV dari `data/raw/` ke folder run, lalu menulis Parquet, model, serta laporan di folder itu. Folder hasil diabaikan Git. Ini menjaga data, model, laporan, dan checkpoint streaming yang sudah ada agar tidak tertimpa. Salinan CSV memerlukan ruang tambahan; folder run tidak dihapus otomatis.

Jika `siapkan_input` atau `ingest_dan_cleaning` sudah pernah dijalankan untuk run yang sama, jangan mengulangnya begitu saja: buat DAG run baru. Jika task training sudah menghasilkan model atau laporan, buat run baru sebelum menjalankannya lagi. Ini untuk menghindari penimpaan hasil yang sudah ada.

## Kebutuhan sebelum menjalankan

- `compose.airflow.yaml` dan `Dockerfile.airflow` menyiapkan layanan Airflow 2.10.5 terpisah. `compose.yaml` yang lama tetap digunakan untuk streaming PySpark.
- Project harus terlihat sebagai `/app` pada proses Airflow dan semua worker, termasuk skrip dan data. Semua task perlu memakai filesystem yang sama agar hasil satu task dapat dibaca task berikutnya. `BashOperator` menjalankan Python di lingkungan task Airflow; ia tidak otomatis menjalankan service `pyspark` pada Compose.
- Siapkan CSV di `data/raw/PS_20174392719_1491204439457_log.csv` pada laptop agar tersedia sebagai `/app/data/raw/PS_20174392719_1491204439457_log.csv` di container. Setiap anggota menyiapkan data secara lokal.
- Perlu ruang disk untuk hasil Parquet dan model setiap run, serta waktu dan memori untuk training penuh.
- DAG diletakkan di `dags/paysim_pipeline_dag.py` dan harus dapat ditemukan pada folder DAG Airflow. Pengaturan Airflow spesifik mengikuti lingkungan tim.

## Menyalakan Airflow di Docker

1. Buka Docker Desktop dan tunggu sampai Engine running.
2. Dari terminal PowerShell di folder project, jalankan:

   ```powershell
   docker compose -f compose.airflow.yaml up --build -d
   ```

3. Cek kondisi container: `docker compose -f compose.airflow.yaml ps`.
4. Buka `http://localhost:8088` di browser setelah Airflow selesai memulai. Airflow standalone membuat akun admin; password awal tersimpan di `/opt/airflow/standalone_admin_password.txt` dalam container. Jangan bagikan password ke grup atau commit ke Git.
5. Periksa DAG dengan `docker compose -f compose.airflow.yaml exec airflow airflow dags list-import-errors` dan `docker compose -f compose.airflow.yaml exec airflow airflow dags show paysim_batch_training --save /tmp/paysim-dag.png` jika graphviz tersedia. Jika graphviz tidak tersedia, lihat tab Graph pada UI.
6. Jangan langsung trigger DAG pada data asli sebelum CSV disiapkan dan tim memahami bahwa training membutuhkan sumber daya besar. Hasil ditulis ke folder run baru.

Untuk menghentikan layanan tanpa menghapus volume atau data: `docker compose -f compose.airflow.yaml stop`. Jangan gunakan `down -v`: itu akan menghapus volume Airflow.

## Keterbatasan yang perlu didiskusikan dengan tim

- Skrip ingest saat ini membaca CSV dua kali: hasil Spark menghapus duplikat, sedangkan ekspor PyArrow menerapkan filter tetapi tidak menghapus duplikat. DAG menghentikan alur jika pemeriksaan **jumlah baris** skrip ingest gagal. Jumlah yang cocok saja belum membuktikan isi baris benar-benar sama; tim perlu memperbaiki atau memverifikasi kesetaraan cleaning sebelum hasil dianggap final.
- Skrip batch dan training saat ini membaca `data/processed/paysim` relatif terhadap direktori kerja. DAG menjalankannya pada folder run sehingga keduanya membaca Parquet baru dari run itu, bukan enam file `paysim_split` yang sudah tersedia.
- DAG telah dicoba pada Airflow lokal: kelima task berhasil pada satu percobaan setelah task training dicoba ulang. Waktu dan kebutuhan sumber daya dapat berbeda di laptop lain.
- Streaming adalah query yang menunggu data terus-menerus, sehingga tidak dimasukkan sebagai task yang harus selesai dalam DAG batch ini. Demo streaming tetap dijalankan secara terpisah.
