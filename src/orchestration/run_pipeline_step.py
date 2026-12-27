"""Menjalankan skrip proyek dalam folder terpisah untuk setiap DAG run."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys


# Cari data mentah dengan nama yang digunakan oleh skrip ingest proyek.
RAW_NAME = "PS_20174392719_1491204439457_log.csv"


def run_directory(project, run_id):
    """Nama folder berasal dari hash run ID agar tidak mengandung karakter path."""
    # Bedakan folder setiap percobaan agar hasilnya tidak bercampur.
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:24]
    return project / "data" / "airflow_runs" / digest


def execute(stage, project, run_id):
    # Tentukan folder percobaan, data mentah, dan Parquet yang akan diperiksa.
    run_dir = run_directory(project, run_id)
    raw = project / "data" / "raw" / RAW_NAME
    parquet = run_dir / "data" / "processed" / "paysim" / "part-00000.parquet"
    if stage == "setup":
        # Pastikan CSV tersedia sebelum membuat folder percobaan baru.
        if not raw.is_file():
            raise FileNotFoundError(f"CSV tidak ditemukan: {raw}")
        run_dir.mkdir(parents=True, exist_ok=False)
        raw_dir = run_dir / "data" / "raw"
        raw_dir.mkdir(parents=True)
        # Salin CSV ke folder percobaan tanpa mengubah file sumber.
        shutil.copyfile(raw, raw_dir / RAW_NAME)
        print(f"Folder kerja run: {run_dir}", flush=True)
        return
    if not run_dir.is_dir():
        raise FileNotFoundError("Folder run belum tersedia; jalankan task siapkan_input terlebih dahulu.")
    if stage == "validate":
        # Periksa file Parquet dan tanda bahwa pemeriksaan ingest berhasil.
        marker = run_dir / "ingest_verified.txt"
        if not marker.is_file() or not parquet.is_file() or parquet.stat().st_size == 0:
            raise RuntimeError("Parquet belum tersedia atau verifikasi ingest belum berhasil.")
        print(f"Parquet dan tanda verifikasi tersedia: {parquet}", flush=True)
        return
    # Hubungkan nama tahap dengan skrip yang dikerjakan anggota kelompok.
    scripts = {
        "ingest": "src/ingestion/ingest_paysim.py",
        "batch": "src/batch/batch_analytics.py",
        "train": "src/ml/fraud_classification.py",
    }
    if stage not in scripts:
        raise ValueError(f"Tahap tidak dikenal: {stage}")
    # Hentikan tahap jika hasil yang dibutuhkan belum ada atau dapat tertimpa.
    if stage == "ingest" and (parquet.exists() or (run_dir / "ingest_verified.txt").exists()):
        raise FileExistsError("Hasil ingest sudah ada. Buat DAG run baru agar hasil sebelumnya aman.")
    if stage in {"batch", "train"} and (not parquet.is_file() or not (run_dir / "ingest_verified.txt").is_file()):
        raise RuntimeError("Parquet yang sudah diverifikasi belum tersedia.")
    if stage == "train" and ((run_dir / "models" / "best_fraud_model").exists() or
                             (run_dir / "report" / "ml_classification_report.txt").exists()):
        raise FileExistsError("Output training sudah ada. Buat DAG run baru agar hasil sebelumnya aman.")
    script = project / scripts[stage]
    print(f"Menjalankan {script} dalam {run_dir}", flush=True)
    if stage == "ingest":
        # Simpan catatan ingest karena skrip asal dapat memberi peringatan
        # tanpa menghentikan proses saat jumlah baris berbeda.
        log = run_dir / "ingest.log"
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run([sys.executable, str(script)], cwd=run_dir, stdout=output, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8", errors="replace")
        print(text, flush=True)
        # Lanjutkan hanya jika skrip melaporkan verifikasi dan Parquet tersedia.
        if result.returncode != 0 or "SUCCESS: Parquet verification passed." not in text or not parquet.is_file():
            raise RuntimeError("Ingest gagal atau jumlah baris Parquet tidak cocok; periksa ingest.log.")
        (run_dir / "ingest_verified.txt").write_text("Jumlah baris sesuai menurut skrip ingest.\n", encoding="utf-8")
    else:
        # Jalankan analisis atau training di folder percobaan yang sama.
        subprocess.run([sys.executable, str(script)], cwd=run_dir, check=True)


if __name__ == "__main__":
    # Terima satu nama tahap dan ID percobaan dari Airflow.
    if len(sys.argv) != 2:
        raise SystemExit("Gunakan: run_pipeline_step.py setup|ingest|validate|batch|train")
    run_id = os.environ.get("PAYSIM_RUN_ID")
    if not run_id:
        raise SystemExit("PAYSIM_RUN_ID belum diisi oleh Airflow.")
    project = Path(os.environ.get("PAYSIM_PROJECT_ROOT", "/app")).resolve()
    execute(sys.argv[1], project, run_id)
