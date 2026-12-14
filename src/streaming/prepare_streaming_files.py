"""Menyiapkan file transaksi PaySim kecil untuk simulasi Structured Streaming."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path


# PaySim menggunakan step sebagai satuan jam. Tanggal awal ini dipakai hanya
# untuk membuat event time simulasi yang konsisten di seluruh tim.
SIMULATION_START = datetime(2017, 1, 1, 0, 0, 0)
EVENT_TIME_COLUMN = "event_time"


def event_time_from_step(step: str) -> str:
    """Mengubah nilai step PaySim menjadi waktu event dalam format ISO 8601."""
    try:
        step_hour = int(step)
    except ValueError as error:
        raise ValueError(f"Nilai step tidak valid: {step!r}") from error

    if step_hour < 0:
        raise ValueError(f"Nilai step tidak boleh negatif: {step_hour}")

    return (SIMULATION_START + timedelta(hours=step_hour)).isoformat(sep=" ")


def ensure_empty_directory(directory: Path, overwrite: bool) -> None:
    """Memastikan folder staging aman dipakai tanpa menghapus file tanpa izin."""
    directory.mkdir(parents=True, exist_ok=True)
    existing_files = [item for item in directory.iterdir() if item.is_file()]

    if existing_files and not overwrite:
        raise FileExistsError(
            f"Folder {directory} sudah berisi file. Gunakan --overwrite jika "
            "memang ingin mengganti file staging yang ada."
        )

    if overwrite:
        for file_path in existing_files:
            file_path.unlink()


def split_csv(
    input_path: Path,
    staging_directory: Path,
    rows_per_file: int,
    max_files: int | None,
) -> int:
    """Membagi CSV besar menjadi beberapa file kecil dan menambah event_time."""
    if rows_per_file <= 0:
        raise ValueError("--rows-per-file harus lebih besar dari 0.")

    with input_path.open("r", encoding="utf-8", newline="") as source_file:
        reader = csv.DictReader(source_file)
        if not reader.fieldnames or "step" not in reader.fieldnames:
            raise ValueError("CSV harus memiliki header dan kolom step.")

        fieldnames = [*reader.fieldnames, EVENT_TIME_COLUMN]
        output_file = None
        writer = None
        rows_in_file = 0
        file_count = 0

        try:
            for row in reader:
                if writer is None or rows_in_file == rows_per_file:
                    if output_file is not None:
                        output_file.close()

                    if max_files is not None and file_count >= max_files:
                        break

                    file_count += 1
                    output_path = staging_directory / f"transactions_{file_count:05d}.csv"
                    output_file = output_path.open("w", encoding="utf-8", newline="")
                    writer = csv.DictWriter(output_file, fieldnames=fieldnames)
                    writer.writeheader()
                    rows_in_file = 0

                row[EVENT_TIME_COLUMN] = event_time_from_step(row["step"])
                writer.writerow(row)
                rows_in_file += 1
        finally:
            if output_file is not None:
                output_file.close()

    return file_count


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membagi CSV PaySim menjadi file kecil untuk simulasi streaming."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/PS_20174392719_1491204439457_log.csv"),
        help="Lokasi CSV PaySim mentah.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("data/streaming/staging"),
        help="Folder file kecil sebelum dilepas ke source streaming.",
    )
    parser.add_argument(
        "--rows-per-file",
        type=int,
        default=25000,
        help="Jumlah baris pada setiap file kecil.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Batas jumlah file yang dibuat. Berguna untuk uji cepat.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Hapus file yang sudah ada di folder staging sebelum membuat file baru.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not arguments.input.is_file():
        raise FileNotFoundError(f"File input tidak ditemukan: {arguments.input}")

    ensure_empty_directory(arguments.staging_dir, arguments.overwrite)
    file_count = split_csv(
        input_path=arguments.input,
        staging_directory=arguments.staging_dir,
        rows_per_file=arguments.rows_per_file,
        max_files=arguments.max_files,
    )
    print(f"Selesai membuat {file_count} file streaming di {arguments.staging_dir}.")


if __name__ == "__main__":
    main()
