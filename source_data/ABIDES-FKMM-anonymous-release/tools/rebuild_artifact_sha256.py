#!/usr/bin/env python3
"""Rebuild or verify the SHA-256 list for Git-tracked artifact files."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path


OUTPUT_NAME = "ARTIFACT_FILE_SHA256.txt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render(root: Path) -> str:
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    )
    paths = sorted(
        Path(raw.decode("utf-8"))
        for raw in completed.stdout.split(b"\0")
        if raw and raw.decode("utf-8") != OUTPUT_NAME
    )
    return "".join(
        f"{_sha256(root / path)}  {path.as_posix()}\n" for path in paths
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / OUTPUT_NAME
    rendered = render(root)
    if args.check:
        if not output.is_file() or output.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Artifact SHA-256 list is not current")
        print("Artifact SHA-256 list is current")
        return 0
    output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
