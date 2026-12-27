"""DAG Airflow 2.10: urutan pipeline PaySim yang dijalankan secara manual."""
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


# Jalankan DAG secara manual agar waktu percobaan dapat dipilih.
# Gunakan satu task untuk ingest dan cleaning karena keduanya ada dalam satu skrip.
with DAG(
    dag_id="paysim_batch_training",
    description="Ingest dan cleaning, validasi, analisis batch, lalu training",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    tags=["paysim", "bigdata"],
) as dag:
    def task(task_id, stage):
        # Kirim nama tahap dan ID percobaan ke runner melalui perintah Python.
        # Gunakan folder /app yang dapat diakses oleh semua task Airflow.
        return BashOperator(
            task_id=task_id,
            bash_command=f'python /app/src/orchestration/run_pipeline_step.py {stage}',
            env={"PAYSIM_RUN_ID": "{{ run_id }}", "PAYSIM_PROJECT_ROOT": "/app"},
            append_env=True,
        )

    # Daftarkan setiap pekerjaan yang akan ditampilkan pada halaman Airflow.
    setup = task("siapkan_input", "setup")
    ingest = task("ingest_dan_cleaning", "ingest")
    validate = task("validasi_parquet", "validate")
    batch = task("analisis_batch", "batch")
    train = task("training_model", "train")
    # Jalankan tahap berikutnya hanya setelah tahap sebelumnya berhasil.
    setup >> ingest >> validate >> batch >> train
