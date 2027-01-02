from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    when,
    isnan,
)
from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    StringType,
    DoubleType,
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

# Staging output: jangan menimpa dataset lama dahulu.
OUTPUT_PATH = "data/processed/paysim_partitioned"

VALID_TYPES = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
    "CASH_IN",
]

NUMERIC_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

# =====================================================
# 2. INITIALIZE SPARK
# =====================================================

spark = (
    SparkSession.builder
    .appName("PaySim-Data-Ingestion")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "200")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    # =================================================
    # 3. DEFINE EXPLICIT SCHEMA
    # =================================================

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
        StructField("isFlaggedFraud", IntegerType(), True),
    ])

    # =================================================
    # 4. DATA INGESTION
    # =================================================

    df = (
        spark.read
        .option("header", True)
        .option("mode", "PERMISSIVE")
        .schema(schema)
        .csv(INPUT_PATH)
    )

    total_rows = df.count()

    print("\n========== DATA INGESTION ==========")
    print(f"Total rows   : {total_rows:,}")
    print(f"Total columns: {len(df.columns)}")

    df.printSchema()
    df.show(5, truncate=False)

    # =================================================
    # 5. MISSING VALUE & NaN CHECK
    # =================================================

    print("\n========== MISSING VALUE CHECK ==========")

    missing_expr = [
        count(when(col(c).isNull(), 1)).alias(c)
        for c in df.columns
    ]

    df.select(*missing_expr).show()

    print("\n========== NaN CHECK ==========")

    nan_expr = [
        count(when(isnan(col(c)), 1)).alias(c)
        for c in NUMERIC_COLUMNS
    ]

    df.select(*nan_expr).show()

    # =================================================
    # 6. DUPLICATE CHECK
    # =================================================

    print("\n========== DUPLICATE CHECK ==========")

    distinct_rows = df.dropDuplicates().count()
    duplicate_count = total_rows - distinct_rows

    print(f"Duplicate rows: {duplicate_count:,}")

    # =================================================
    # 7. INVALID VALUE CHECK
    # =================================================

    print("\n========== INVALID VALUE CHECK ==========")

    invalid_condition = (
        (col("step") <= 0)
        | (col("amount") < 0)
        | (col("oldbalanceOrg") < 0)
        | (col("newbalanceOrig") < 0)
        | (col("oldbalanceDest") < 0)
        | (col("newbalanceDest") < 0)
        | (~col("type").isin(VALID_TYPES))
        | (~col("isFraud").isin(0, 1))
        | (~col("isFlaggedFraud").isin(0, 1))
    )

    # Null checks
    for c in df.columns:
        invalid_condition = (
            invalid_condition | col(c).isNull()
        )

    # NaN checks for numeric double columns
    for c in NUMERIC_COLUMNS:
        invalid_condition = (
            invalid_condition | isnan(col(c))
        )

    invalid_count = df.filter(invalid_condition).count()

    print(f"Invalid rows: {invalid_count:,}")

    # =================================================
    # 8. DATA CLEANING
    # =================================================

    print("\n========== DATA CLEANING ==========")

    df_clean = (
        df.dropDuplicates()
        .filter(~invalid_condition)
    )

    rows_after = df_clean.count()
    removed_rows = total_rows - rows_after

    print(f"Rows before cleaning: {total_rows:,}")
    print(f"Rows after cleaning : {rows_after:,}")
    print(f"Rows removed        : {removed_rows:,}")

    print("\nFraud distribution:")
    df_clean.groupBy("isFraud").count().show()

    print("\nTransaction type distribution:")
    df_clean.groupBy("type").count().show()

    # =================================================
    # 9. PARQUET EXPORT WITH PARTITIONING
    # =================================================

    print("\n========== PARQUET EXPORT ==========")

    # One partitioning strategy based on transaction type.
    # The output will contain folders such as:
    # type=CASH_OUT/
    # type=PAYMENT/
    # type=TRANSFER/

    (
        df_clean
        .repartition(5, col("type"))
        .write
        .mode("overwrite")
        .option("compression", "snappy")
        .partitionBy("type")
        .parquet(OUTPUT_PATH)
    )

    print(f"Output path: {OUTPUT_PATH}")

    
    # =================================================
    # 10. PARQUET VERIFICATION
    # =================================================

    print("\n========== PARQUET VERIFICATION ==========")

    df_parquet = spark.read.parquet(OUTPUT_PATH)

    parquet_rows = df_parquet.count()

    source_schema = {
        field.name: field.dataType.simpleString()
        for field in df_clean.schema.fields
    }

    parquet_schema = {
        field.name: field.dataType.simpleString()
        for field in df_parquet.schema.fields
    }

    schema_match = source_schema == parquet_schema

    print(f"Cleaned rows : {rows_after:,}")
    print(f"Parquet rows : {parquet_rows:,}")
    print(f"Schema match : {schema_match}")

    if parquet_rows == rows_after and schema_match:
        print("\nSUCCESS: Parquet verification passed.")
    else:
        print("\nWARNING: Verification mismatch detected.")

        if parquet_rows != rows_after:
            print("ERROR: Row count mismatch.")

        if not schema_match:
            print("ERROR: Schema mismatch.")
            print("Source schema:", source_schema)
            print("Parquet schema:", parquet_schema)


    # =================================================
    # 11. CLEANUP
    # =================================================

    df_clean.unpersist()
    df.unpersist()

    print("\nINGESTION PIPELINE COMPLETED.")

finally:
    spark.stop()