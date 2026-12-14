"""Menyalin tabel dimensi risiko transaksi ke folder data streaming lokal."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


DEFAULT_SOURCE = Path("src/streaming/transaction_type_risk.csv")
DEFAULT_OUTPUT = Path("data/streaming/dimensions/transaction_type_risk.csv")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Menyiapkan tabel dimensi risiko untuk stream-static join."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not arguments.source.is_file():
        raise FileNotFoundError(f"Tabel dimensi sumber tidak ditemukan: {arguments.source}")

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(arguments.source, arguments.output)
    print(f"Tabel dimensi risiko siap di: {arguments.output}")


if __name__ == "__main__":
    main()
