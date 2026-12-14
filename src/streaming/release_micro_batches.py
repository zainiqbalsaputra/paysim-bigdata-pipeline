"""Memindahkan file staging ke folder source secara bertahap untuk micro-batch."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def release_files(staging_directory: Path, source_directory: Path, count: int) -> int:
    """Memindahkan sejumlah file paling awal dari staging ke source streaming."""
    if count <= 0:
        raise ValueError("--count harus lebih besar dari 0.")

    source_directory.mkdir(parents=True, exist_ok=True)
    source_files = sorted(staging_directory.glob("*.csv"))
    released_count = 0

    for source_file in source_files[:count]:
        destination_file = source_directory / source_file.name
        if destination_file.exists():
            raise FileExistsError(
                f"File tujuan sudah ada: {destination_file}. "
                "Jangan lepaskan batch yang sama dua kali."
            )

        shutil.move(str(source_file), str(destination_file))
        released_count += 1

    return released_count


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Melepas file CSV secara bertahap ke folder source streaming."
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("data/streaming/staging"),
        help="Folder berisi file yang belum diproses streaming.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/streaming/source"),
        help="Folder yang dibaca oleh readStream.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Jumlah file yang dilepas dalam satu perintah.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not arguments.staging_dir.is_dir():
        raise FileNotFoundError(f"Folder staging tidak ditemukan: {arguments.staging_dir}")

    released_count = release_files(
        staging_directory=arguments.staging_dir,
        source_directory=arguments.source_dir,
        count=arguments.count,
    )
    print(f"Selesai melepas {released_count} file ke {arguments.source_dir}.")


if __name__ == "__main__":
    main()
