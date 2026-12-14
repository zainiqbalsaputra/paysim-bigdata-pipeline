
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    count,
    sum,
    avg,
    round,
    desc,
    col
)

# ==========================================
# 1. SPARK SESSION
# ==========================================

spark = (
    SparkSession.builder
    .appName("PaySim Batch Analytics")
    .master("local[*]")
    .config("spark.hadoop.hadoop.native.lib", "false")
    .config("spark.hadoop.io.nativeio", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# ==========================================
# 2. LOAD PARQUET DATA
# ==========================================

data_path = "data/processed/paysim"

df = spark.read.parquet(data_path)

print("\n=== DATASET INFORMATION ===")
print("Total Rows:", df.count())
print("Total Columns:", len(df.columns))

# ==========================================
# BUSINESS QUESTION 1
# Transaction count by type
# ==========================================

print("\n=== QUESTION 1 ===")
print("How many transactions are there by transaction type?")

df.groupBy("type") \
    .agg(count("*").alias("total_transactions")) \
    .orderBy(desc("total_transactions")) \
    .show()

# ==========================================
# BUSINESS QUESTION 2
# Fraud count by transaction type
# ==========================================

print("\n=== QUESTION 2 ===")
print("Which transaction types have the most fraud cases?")

df.filter(col("isFraud") == 1) \
    .groupBy("type") \
    .agg(count("*").alias("fraud_count")) \
    .orderBy(desc("fraud_count")) \
    .show()

# ==========================================
# BUSINESS QUESTION 3
# Fraud vs non-fraud transaction amount
# ==========================================

print("\n=== QUESTION 3 ===")
print("How does the transaction amount compare between fraud and non-fraud?")

df.groupBy("isFraud") \
    .agg(
        count("*").alias("total_transactions"),
        round(sum("amount"), 2).alias("total_amount"),
        round(avg("amount"), 2).alias("average_amount")
    ) \
    .orderBy("isFraud") \
    .show()

# ==========================================
# BUSINESS QUESTION 4
# Transaction distribution by step
# ==========================================

print("\n=== QUESTION 4 ===")
print("How are transactions distributed over time?")

df.groupBy("step") \
    .agg(count("*").alias("total_transactions")) \
    .orderBy("step") \
    .show(20)

# ==========================================
# BUSINESS QUESTION 5
# Fraud rate by transaction type
# ==========================================

print("\n=== QUESTION 5 ===")
print("What is the fraud rate for each transaction type?")

df.groupBy("type") \
    .agg(
        count("*").alias("total_transactions"),
        sum("isFraud").alias("fraud_count")
    ) \
    .withColumn(
        "fraud_rate_percent",
        round(
            col("fraud_count") / col("total_transactions") * 100,
            4
        )
    ) \
    .orderBy(desc("fraud_rate_percent")) \
    .show()

# ==========================================
# 6. FINISH
# ==========================================

spark.stop()

print("\nBATCH ANALYTICS COMPLETED.")