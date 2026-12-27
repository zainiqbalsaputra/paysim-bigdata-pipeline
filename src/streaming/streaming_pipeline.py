"""Membaca transaksi Parquet bertahap dan menggabungkannya dengan profil akun."""

import argparse
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser(description="Demo streaming transaksi PaySim.")
    parser.add_argument("--staging-dir", default="data/streaming/staging")
    parser.add_argument("--source-dir", default="data/streaming/source")
    parser.add_argument("--profile", default="data/processed/account_profile/profile.parquet")
    parser.add_argument("--checkpoint", default="data/streaming/checkpoint/paysim_profile")
    args = parser.parse_args()

    # Saat dilanjutkan, staging dapat kosong karena file sudah masuk ke source.
    samples = sorted(Path(args.staging_dir).glob("*.parquet"))
    if not samples:
        samples = sorted(Path(args.source_dir).glob("*.parquet"))
    if not samples:
        raise SystemExit("Tidak ada Parquet di staging atau source. Siapkan file terlebih dahulu.")
    if not Path(args.profile).is_file():
        raise SystemExit(f"Profil akun tidak ditemukan: {args.profile}")
    Path(args.source_dir).mkdir(parents=True, exist_ok=True)

    spark = SparkSession.builder.appName("PaySim Streaming Olivia").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    try:
        schema = spark.read.parquet(str(samples[0])).schema

        # Profil sudah tersedia sebelum stream dimulai: inilah bagian statis.
        profile = spark.read.parquet(args.profile).select(
            "account_id", "avg_sent_amount", "profile_cutoff_step"
        )
        cutoff_row = profile.agg(
            F.min("profile_cutoff_step").alias("minimum"),
            F.max("profile_cutoff_step").alias("maximum"),
        ).first()
        if cutoff_row.minimum is None or cutoff_row.minimum != cutoff_row.maximum:
            raise ValueError("Batas step profil tidak tersedia atau tidak konsisten.")
        cutoff = cutoff_row.maximum

        # File baru yang masuk ke source dibaca bertahap, maksimal satu per batch.
        transactions = (
            spark.readStream.schema(schema)
            .option("maxFilesPerTrigger", 1)
            .parquet(args.source_dir)
            .filter(F.col("step") > F.lit(cutoff))
            .withColumn(
                "event_time",
                F.timestamp_seconds(F.lit(1483228800) + F.col("step").cast("long") * 3600),
            )
        )

        # Left join tetap mempertahankan akun yang belum ada dalam profil.
        joined = transactions.join(
            profile, transactions.nameOrig == profile.account_id, "left"
        ).withColumn("punya_profil", F.col("account_id").isNotNull())

        summary = (
            joined.withWatermark("event_time", "2 hours")
            .groupBy(F.window("event_time", "1 hour"), "type", "punya_profil")
            .agg(
                F.count("*").alias("jumlah_transaksi"),
                F.sum("amount").alias("total_nominal"),
                F.sum("isFraud").alias("jumlah_fraud_dataset"),
            )
            .select(
                F.col("window.start").alias("waktu_mulai_utc"),
                F.col("window.end").alias("waktu_selesai_utc"),
                "type", "punya_profil", "jumlah_transaksi", "total_nominal", "jumlah_fraud_dataset",
            )
        )
        query = (
            summary.writeStream.format("console").outputMode("update")
            .option("truncate", False).option("numRows", 50)
            .option("checkpointLocation", args.checkpoint)
            .trigger(processingTime="10 seconds").start()
        )
        print(f"Streaming aktif. Profil sampai step {cutoff}; menunggu file baru di {args.source_dir}.", flush=True)
        query.awaitTermination()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
