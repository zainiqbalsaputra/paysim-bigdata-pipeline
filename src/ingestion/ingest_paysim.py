
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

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
# 1. INITIALIZE SPARK
# ==========================================

spark = (
    SparkSession.builder
    .appName("PaySim-Data-Ingestion")
    .master("local[*]")
    .getOrCreate()
)

input_path = "data/raw/PS_20174392719_1491204439457_log.csv"


# ==========================================
# 2. DEFINE SCHEMA
# ==========================================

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
# 3. DATA INGESTION
# ==========================================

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
# 4. DATA QUALITY CHECK
# ==========================================

print("\n=== MISSING VALUES ===")

df.select([
    count(
        when(col(c).isNull(), c)
    ).alias(c)
    for c in df.columns
]).show()

print("\n=== DUPLICATE CHECK ===")

duplicate_count = total_rows - df.dropDuplicates().count()
print("Duplicate Rows:", duplicate_count)

print("\n=== FRAUD DISTRIBUTION ===")
df.groupBy("isFraud").count().show()

print("\n=== TRANSACTION TYPES ===")
df.groupBy("type").count().show()


# ==========================================
# 5. STOP SPARK
# ==========================================

spark.stop()


# ==========================================
# 6. SAVE DATA AS PARQUET USING PYARROW
# ==========================================

print("\n=== PARQUET EXPORT ===")

output_dir = Path("data/processed/paysim")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "part-00000.parquet"

column_types = {
    "step": pa.int32(),
    "type": pa.string(),
    "amount": pa.float64(),
    "nameOrig": pa.string(),
    "oldbalanceOrg": pa.float64(),
    "newbalanceOrig": pa.float64(),
    "nameDest": pa.string(),
    "oldbalanceDest": pa.float64(),
    "newbalanceDest": pa.float64(),
    "isFraud": pa.int32(),
    "isFlaggedFraud": pa.int32()
}

reader = pacsv.open_csv(
    input_path,
    read_options=pacsv.ReadOptions(
        use_threads=True,
        block_size=16 * 1024 * 1024
    ),
    convert_options=pacsv.ConvertOptions(
        column_types=column_types
    )
)

writer = pq.ParquetWriter(
    output_file,
    reader.schema,
    compression="snappy"
)

written_rows = 0

try:
    for batch in reader:
        table = pa.Table.from_batches(
            [batch],
            schema=reader.schema
        )
        writer.write_table(table)
        written_rows += batch.num_rows

finally:
    writer.close()


# ==========================================
# 7. VERIFY PARQUET
# ==========================================

parquet_file = pq.ParquetFile(output_file)

print("\n=== PARQUET VERIFICATION ===")
print("Rows Written:", written_rows)
print("Parquet Rows:", parquet_file.metadata.num_rows)
print("Parquet Columns:", parquet_file.metadata.num_columns)
print("Parquet File:", output_file)
print("File Size (MB):", round(
    output_file.stat().st_size / (1024 * 1024), 2
))

if written_rows == total_rows:
    print("\nSUCCESS: All records exported to Parquet.")
else:
    print("\nWARNING: Row count mismatch. Check the output.")

print("\nINGESTION PIPELINE COMPLETED.")