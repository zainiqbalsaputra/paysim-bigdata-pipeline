import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
import math

# ==========================================
# 1. CONFIGURATION
# ==========================================

input_file = Path("data/processed/paysim/part-00000.parquet")
output_dir = Path("data/processed/paysim_split")

NUM_PARTS = 6

if not input_file.exists():
    raise FileNotFoundError(f"Input file tidak ditemukan: {input_file}")

output_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. READ PARQUET METADATA
# ==========================================

parquet_file = pq.ParquetFile(input_file)

total_rows = parquet_file.metadata.num_rows
schema = parquet_file.schema_arrow
rows_per_part = math.ceil(total_rows / NUM_PARTS)

print("Total rows:", total_rows)
print("Target parts:", NUM_PARTS)
print("Rows per part:", rows_per_part)

# ==========================================
# 3. SPLIT PARQUET IN BATCHES
# ==========================================

writers = {}
part_rows = [0] * NUM_PARTS
current_part = 0

try:
    for batch in parquet_file.iter_batches(batch_size=100_000):
        offset = 0

        while offset < batch.num_rows:
            if current_part >= NUM_PARTS:
                raise RuntimeError("Jumlah partisi melebihi target.")

            remaining = rows_per_part - part_rows[current_part]
            take = min(remaining, batch.num_rows - offset)

            if take <= 0:
                current_part += 1
                continue

            part = batch.slice(offset, take)

            output_file = (
                output_dir / f"part-{current_part:05d}.parquet"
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

# ==========================================
# 4. VERIFY OUTPUT
# ==========================================

print("\n=== SPLIT VERIFICATION ===")

total_output_rows = 0

for i in range(NUM_PARTS):
    file = output_dir / f"part-{i:05d}.parquet"

    if not file.exists():
        print(f"Part {i}: FILE NOT FOUND")
        continue

    metadata = pq.ParquetFile(file).metadata
    size_mb = file.stat().st_size / (1024 ** 2)

    total_output_rows += metadata.num_rows

    print(
        f"{file.name}: "
        f"{metadata.num_rows:,} rows | "
        f"{size_mb:.2f} MB"
    )

print("\nOriginal rows:", total_rows)
print("Output rows:", total_output_rows)

if total_output_rows == total_rows:
    print("SUCCESS: All rows preserved.")
else:
    print("WARNING: Row count mismatch!")