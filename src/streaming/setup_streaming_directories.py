"""Membuat seluruh folder lokal yang diperlukan oleh simulasi streaming."""

from pathlib import Path


STREAMING_DIRECTORIES = [
    Path("data/streaming/staging"),
    Path("data/streaming/source"),
    Path("data/streaming/output"),
    Path("data/streaming/checkpoint"),
    Path("data/streaming/dimensions"),
]


def main() -> None:
    """Membuat folder tanpa menghapus isi folder yang sudah ada."""
    for directory in STREAMING_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Folder siap: {directory}")


if __name__ == "__main__":
    main()
