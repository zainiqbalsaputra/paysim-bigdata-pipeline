"""Menyiapkan salinan transaksi Parquet setelah batas waktu profil akun."""

import argparse
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def prepare(input_dir, profile_path, staging_dir, rows_per_file, max_files):
    if rows_per_file <= 0 or (max_files is not None and max_files <= 0):
        raise ValueError("Jumlah baris dan jumlah file harus lebih besar dari 0.")
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Tidak ada Parquet transaksi di {input_dir}")
    profile = pq.ParquetFile(profile_path)
    index = profile.schema_arrow.get_field_index("profile_cutoff_step")
    if index < 0:
        raise ValueError("Profil tidak memiliki kolom profile_cutoff_step.")
    stats = [profile.metadata.row_group(i).column(index).statistics
             for i in range(profile.metadata.num_row_groups)]
    if not stats or any(s is None or not s.has_min_max for s in stats):
        raise ValueError("Batas profil tidak dapat dipastikan dari metadata.")
    minimum = min(s.min for s in stats)
    cutoff = max(s.max for s in stats)
    if minimum != cutoff:
        raise ValueError("Profil memiliki lebih dari satu batas step; periksa bersama Zain.")
    staging_dir.mkdir(parents=True, exist_ok=True)
    if any(staging_dir.iterdir()):
        raise FileExistsError(f"Folder staging tidak kosong: {staging_dir}. Gunakan folder baru agar data lama aman.")

    writer = None
    count = rows = total = 0
    try:
        for path in files:
            file = pq.ParquetFile(path)
            if "step" not in file.schema_arrow.names:
                raise ValueError(f"Kolom step tidak ada di {path}")
            for batch in file.iter_batches(batch_size=100000):
                batch = batch.filter(pc.greater(batch.column(batch.schema.get_field_index("step")), cutoff))
                offset = 0
                while offset < batch.num_rows:
                    if writer is None:
                        if max_files is not None and count >= max_files:
                            return cutoff, count, total
                        count += 1
                        writer = pq.ParquetWriter(staging_dir / f"transactions_{count:05d}.parquet", batch.schema, compression="snappy")
                        rows = 0
                    take = min(rows_per_file - rows, batch.num_rows - offset)
                    writer.write_table(pa.Table.from_batches([batch.slice(offset, take)]))
                    rows += take
                    total += take
                    offset += take
                    if rows == rows_per_file:
                        writer.close()
                        writer = None
    finally:
        if writer is not None:
            writer.close()
    return cutoff, count, total


def main():
    parser = argparse.ArgumentParser(description="Siapkan Parquet setelah batas profil untuk simulasi streaming.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/paysim_split"))
    parser.add_argument("--profile", type=Path, default=Path("data/processed/account_profile/profile.parquet"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/streaming/staging"))
    parser.add_argument("--rows-per-file", type=int, default=100000)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    cutoff, count, total = prepare(args.input_dir, args.profile, args.staging_dir, args.rows_per_file, args.max_files)
    print(f"Batas profil: step {cutoff}. Transaksi yang disiapkan: step > {cutoff}.")
    print(f"Selesai: {count} file, {total:,} transaksi di {args.staging_dir}.")


if __name__ == "__main__":
    main()
