"""Rejoin the private PC transfer archive and verify the complete ZIP."""

import argparse
import hashlib
import tempfile
from pathlib import Path


ARCHIVE_NAME = "PC_Transfer_Extra.zip"
PART_SIZES = (200 * 1024**2,) * 5 + (137_768_930,)
EXPECTED_SHA256 = "7f7f18826739c86f9bff2b451217389dd62b6694c833833acf7ec60e1b4511e6"


def join_parts(parts_directory: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"{output} already exists. Move it aside or use it with restore.py.")

    parts = [
        parts_directory / f"{ARCHIVE_NAME}.{index:03d}"
        for index in range(1, len(PART_SIZES) + 1)
    ]
    for part, expected_size in zip(parts, PART_SIZES):
        if part.stat().st_size != expected_size:
            raise ValueError(f"Incorrect size for {part}. Copy it again before retrying.")

    sha256 = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged_archive = Path(staging) / ARCHIVE_NAME
        with staged_archive.open("wb") as destination:
            for part in parts:
                with part.open("rb") as source:
                    while block := source.read(1024 * 1024):
                        sha256.update(block)
                        destination.write(block)
        if sha256.hexdigest() != EXPECTED_SHA256:
            raise ValueError("ZIP checksum mismatch. Check the pieces against SHA256SUMS.txt.")
        staged_archive.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts_directory", type=Path, help="Directory containing parts .001 to .006")
    args = parser.parse_args()
    output = Path(ARCHIVE_NAME)
    try:
        join_parts(args.parts_directory, output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Rejoined and verified {output}")


if __name__ == "__main__":
    main()
