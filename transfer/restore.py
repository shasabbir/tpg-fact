"""Verify or restore the study outputs from the repository and optional local archive."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import zstandard

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "transfer/results"


def digest(stream, destination=None):
    sha = hashlib.sha256()
    size = 0
    while block := stream.read(1024 * 1024):
        sha.update(block)
        size += len(block)
        if destination is not None:
            destination.write(block)
    return sha.hexdigest(), size


def verify_or_restore(manifest, open_blob, verify_only):
    checked = set()
    restored = 0
    for name, entry in manifest.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
            raise ValueError(f"Invalid path {name}")
        path = ROOT.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid destination {name}")
        expected = (entry["sha256"], entry["size"])
        if path.exists() and (not verify_only or entry.get("tracked")):
            with path.open("rb") as src:
                if digest(src) != expected:
                    raise ValueError(f"Existing file differs. Move it aside before restoring {name}")
        elif entry.get("tracked"):
            raise FileNotFoundError(f"Missing tracked file {name}")

        if entry.get("tracked") or (expected in checked and (verify_only or path.exists())):
            continue
        with open_blob(expected[0] + ".zst") as blob:
            with zstandard.ZstdDecompressor().stream_reader(blob) as stream:
                if verify_only or path.exists():
                    if digest(stream) != expected:
                        raise ValueError(f"Bad archive data for {name}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
                        temp = Path(directory) / "data"
                        with temp.open("wb") as dest:
                            if digest(stream, dest) != expected:
                                raise ValueError(f"Bad archive data for {name}")
                        if path.exists():
                            raise FileExistsError(path)
                        shutil.move(temp, path)
                    restored += 1
        checked.add(expected)
    print(f"Verified {len(manifest)} files. Restored {restored}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Check hashes without extracting")
    parser.add_argument("--extra", type=Path, help="Optional local PC archive with source material")
    args = parser.parse_args()
    manifest = json.loads((STORE / "manifest.json").read_text(encoding="utf-8"))
    verify_or_restore(manifest, lambda name: (STORE / name).open("rb"), args.verify)
    if args.extra:
        with ZipFile(args.extra) as archive:
            extra = json.loads(archive.read("manifest.json"))
            verify_or_restore(extra, archive.open, args.verify)


if __name__ == "__main__":
    main()

