import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
import math

input_file = Path(
    "data/processed/account_profile/part-00000.parquet"
)

output_dir = Path(
    "data/processed/account_profile_split"
)

NUM_PARTS = 3
BATCH_SIZE = 100_000

output_dir.mkdir(parents=True, exist_ok=True)

parquet_file = pq.ParquetFile(input_file)
total_rows = parquet_file.metadata.num_rows
schema = parquet_file.schema_arrow

rows_per_part = math.ceil(total_rows / NUM_PARTS)

writers = {}
part_rows = [0] * NUM_PARTS
current_part = 0

try:
    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE
    ):
        offset = 0

        while offset < batch.num_rows:
            if current_part >= NUM_PARTS:
                break

            remaining = (
                rows_per_part - part_rows[current_part]
            )

            take = min(
                remaining,
                batch.num_rows - offset
            )

            part = batch.slice(offset, take)

            output_file = (
                output_dir /
                f"part-{current_part:05d}.parquet"
            )

            if current_part not in writers:
                writers[current_part] = pq.ParquetWriter(
                    output_file,
                    schema,
                    compression="snappy"
                )

            writers[current_part].write_table(
                pa.Table.from_batches([part])
            )

            part_rows[current_part] += take
            offset += take

            if part_rows[current_part] >= rows_per_part:
                current_part += 1

finally:
    for writer in writers.values():
        writer.close()

print("\n=== ACCOUNT PROFILE SPLIT ===")

total_output = 0

for i in range(NUM_PARTS):
    path = output_dir / f"part-{i:05d}.parquet"

    metadata = pq.ParquetFile(path).metadata
    size_mb = path.stat().st_size / (1024 ** 2)

    total_output += metadata.num_rows

    print(
        f"{path.name}: "
        f"{metadata.num_rows:,} rows | "
        f"{size_mb:.2f} MB"
    )

print("\nOriginal rows:", total_rows)
print("Output rows:", total_output)

assert total_output == total_rows
print("SUCCESS: All rows preserved.")
