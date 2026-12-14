from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    StringType,
    DoubleType
)
from pyspark.sql.functions import col, count, when

# ==========================================
# 1. Membuat SparkSession
# ==========================================
# SparkSession adalah pintu masuk untuk menjalankan proses Spark.

spark = (
    SparkSession.builder
    .appName("PaySim-Data-Ingestion")
    .master("local[*]")
    .getOrCreate()
)

input_path = "data/raw/PS_20174392719_1491204439457_log.csv"
output_path = "data/processed/paysim"

# ==========================================
# 2. Menentukan struktur kolom data
# ==========================================
# Schema dibuat sejak awal agar tipe data setiap kolom konsisten saat CSV dibaca.

schema = StructType([
    StructField("step", IntegerType(), True),
    StructField("type", StringType(), True),
    StructField("amount", DoubleType(), True),
    StructField("nameOrig", StringType(), True),
    StructField("oldbalanceOrg", DoubleType(), True),
    StructField("newbalanceOrig", DoubleType(), True),
    StructField("nameDest", StringType(), True),
    StructField("oldbalanceDest", DoubleType(), True),
    StructField("newbalanceDest", DoubleType(), True),
    StructField("isFraud", IntegerType(), True),
    StructField("isFlaggedFraud", IntegerType(), True)
])

# ==========================================
# 3. Membaca data mentah
# ==========================================
# File CSV dibaca dengan schema yang sudah ditentukan, bukan menebak tipe data otomatis.

df = (
    spark.read
    .option("header", True)
    .schema(schema)
    .csv(input_path)
)

total_rows = df.count()

print("\n=== DATA INGESTION ===")
print("Total Rows:", total_rows)
print("Total Columns:", len(df.columns))

df.printSchema()
df.show(5, truncate=False)

# ==========================================
# 4. Memeriksa kualitas data
# ==========================================
# Bagian ini menghitung nilai kosong sebelum data digunakan pada proses berikutnya.

print("\n=== MISSING VALUES ===")

df.select([
    count(when(col(c).isNull(), c)).alias(c)
    for c in df.columns
]).show()

rows_before = total_rows

print("\n=== DUPLICATE CHECK ===")

duplicate_count = rows_before - df.dropDuplicates().count()
print("Duplicate Rows:", duplicate_count)

# ==========================================
# 5. Menentukan data yang tidak valid
# ==========================================
# Baris dianggap tidak valid jika nilainya tidak masuk akal atau tidak sesuai aturan dataset.

print("\n=== INVALID VALUE CHECK ===")

invalid_condition = (
    (col("step") <= 0) |
    (col("amount") < 0) |
    (col("oldbalanceOrg") < 0) |
    (col("newbalanceOrig") < 0) |
    (col("oldbalanceDest") < 0) |
    (col("newbalanceDest") < 0) |
    (~col("isFraud").isin(0, 1)) |
    (~col("isFlaggedFraud").isin(0, 1)) |
    (~col("type").isin(
        "PAYMENT", "TRANSFER", "CASH_OUT",
        "DEBIT", "CASH_IN"
    ))
)

# Nilai kosong juga dianggap tidak valid agar data hasil cleaning siap dipakai untuk analisis.
for c in df.columns:
    invalid_condition = invalid_condition | col(c).isNull()

invalid_count = df.filter(invalid_condition).count()
print("Invalid Rows:", invalid_count)

# ==========================================
# 6. Membersihkan data
# ==========================================
# Hapus duplikat dan simpan hanya baris yang lolos seluruh pemeriksaan validitas.

df_clean = (
    df.dropDuplicates()
      .filter(~invalid_condition)
)

rows_after = df_clean.count()
removed_rows = rows_before - rows_after

print("\n=== CLEANING SUMMARY ===")
print("Rows Before Cleaning:", rows_before)
print("Rows After Cleaning:", rows_after)
print("Rows Removed:", removed_rows)

print("\n=== FRAUD DISTRIBUTION ===")
df_clean.groupBy("isFraud").count().show()

print("\n=== TRANSACTION TYPES ===")
df_clean.groupBy("type").count().show()

# ==========================================
# 7. Menyimpan data bersih sebagai Parquet
# ==========================================
# PyArrow membaca CSV per batch agar proses ekspor tidak harus memuat seluruh file sekaligus.

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pathlib import Path

output_dir = Path(output_path)
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "part-00000.parquet"

# Hapus hasil Parquet sebelumnya agar file yang tersisa hanya berasal dari proses terbaru.
if output_file.exists():
    output_file.unlink()

# Baca CSV secara bertahap untuk menghemat penggunaan memori.
reader = pacsv.open_csv(
    input_path,
    read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024)
)

writer = None
total_written = 0

valid_types = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

try:
    for batch in reader:
        invalid_conditions = [
            pc.less_equal(batch.column("step"), 0),
            pc.less(batch.column("amount"), 0),
            pc.less(batch.column("oldbalanceOrg"), 0),
            pc.less(batch.column("newbalanceOrig"), 0),
            pc.less(batch.column("oldbalanceDest"), 0),
            pc.less(batch.column("newbalanceDest"), 0),
            pc.invert(pc.is_in(
                batch.column("type"),
                value_set=pa.array(valid_types)
            )),
            pc.invert(pc.is_in(
                batch.column("isFraud"),
                value_set=pa.array([0, 1])
            )),
            pc.invert(pc.is_in(
                batch.column("isFlaggedFraud"),
                value_set=pa.array([0, 1])
            ))
        ]

        invalid = invalid_conditions[0]

        for condition in invalid_conditions[1:]:
            invalid = pc.or_kleene(invalid, condition)

        # Tambahkan pengecekan nilai kosong pada setiap kolom.
        for column in batch.schema.names:
            invalid = pc.or_kleene(
                invalid,
                pc.is_null(batch.column(column))
            )
            
        clean_batch = batch.filter(pc.invert(invalid))

        if writer is None:
            writer = pq.ParquetWriter(
                output_file,
                clean_batch.schema,
                compression="snappy"
            )

        if clean_batch.num_rows > 0:
            writer.write_batch(clean_batch)
            total_written += clean_batch.num_rows

finally:
    if writer is not None:
        writer.close()

print("\n=== PARQUET EXPORT ===")
print("Output Path:", output_file)
print("Rows Exported:", total_written)

# ==========================================
# 8. Memverifikasi hasil Parquet
# ==========================================
# Jumlah baris hasil ekspor harus sama dengan jumlah baris setelah proses cleaning.

parquet_file = pq.ParquetFile(output_file)

parquet_rows = parquet_file.metadata.num_rows
parquet_columns = parquet_file.metadata.num_columns

print("\n=== PARQUET VERIFICATION ===")
print("Rows After Cleaning:", rows_after)
print("Parquet Rows:", parquet_rows)
print("Parquet Columns:", parquet_columns)

if parquet_rows == rows_after:
    print("\nSUCCESS: Parquet verification passed.")
else:
    print("\nWARNING: Row count mismatch!")

print("\nINGESTION PIPELINE COMPLETED.")

spark.stop()
