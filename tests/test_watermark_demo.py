"""Uji kecil terpisah untuk melihat data terlambat pada watermark dua jam.

Semua data dalam uji ini buatan, dan disimpan di folder sementara baru.
Data serta checkpoint proyek tidak diubah.
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructField, StructType, TimestampType


def main():
    with tempfile.TemporaryDirectory(prefix="paysim-watermark-") as tmp:
        root = Path(tmp)
        source = root / "source"
        source.mkdir()
        checkpoint = root / "checkpoint"
        schema = StructType([StructField("event_time", TimestampType(), False)])
        spark = (SparkSession.builder.master("local[2]")
                 .appName("Uji Watermark PaySim")
                 .config("spark.sql.shuffle.partitions", "2")
                 .getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        spark.conf.set("spark.sql.session.timeZone", "UTC")
        stream = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 1)
                  .parquet(str(source)))
        summary = (stream.withWatermark("event_time", "2 hours")
                   .groupBy(F.window("event_time", "1 hour"))
                   .count())
        query = (summary.writeStream.format("memory").queryName("uji_watermark")
                 .outputMode("update").option("checkpointLocation", str(checkpoint))
                 .start())
        try:
            for label, hour in [("pertama", 10), ("terlambat_diterima", 9),
                                ("terlalu_terlambat", 6)]:
                # File dibuat di luar source, kemudian dipindah setelah selesai ditulis.
                pending = root / f"{label}.parquet"
                pq.write_table(pa.table({"event_time": pa.array(
                    [datetime(2020, 1, 1, hour)], type=pa.timestamp("us"))}), pending)
                pending.rename(source / pending.name)
                query.processAllAvailable()
                rows = spark.sql("SELECT window.start AS mulai, count FROM uji_watermark ORDER BY mulai").collect()
                print("HASIL", label, [(str(row.mulai), row['count']) for row in rows], flush=True)
                progress = [json.loads(p) if isinstance(p, str) else p for p in query.recentProgress]
                print("PROGRES", label, [(p.get('numInputRows'), p.get('eventTime'),
                      [s.get('numRowsDroppedByWatermark') for s in p.get('stateOperators', [])])
                      for p in progress if p.get('numInputRows', 0) > 0], flush=True)
            rows = spark.sql("SELECT window.start AS mulai, count FROM uji_watermark").collect()
            hours = {r.mulai.hour for r in rows}
            assert 10 in hours and 9 in hours and 6 not in hours, hours
            print("UJI BERHASIL: jam 09 diterima; jam 06 tidak masuk hasil.", flush=True)
        finally:
            query.stop()
            spark.stop()


if __name__ == "__main__":
    main()
