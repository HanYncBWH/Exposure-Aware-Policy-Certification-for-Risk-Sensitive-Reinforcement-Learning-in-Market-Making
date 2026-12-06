from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path


INCLUDED_ROOT_FILES = {
    "ANONYMITY_AUDIT.json",
    "EXPERIMENT_PACKAGE_INDEX.md",
    "EXPERIMENT_PACKAGE_SUMMARY.json",
    "README.md",
    "pyproject.toml",
}
INCLUDED_DIRECTORIES = {
    "ai_rl_continuation",
    "docs",
    "experiment_ai_rl",
    "experiment_benchmark",
    "experiment_trading_analysis",
    "licenses",
    "model",
    "requirements",
    "src",
    "tests",
    "tools",
    "vendor",
}
CACHE_DIRECTORIES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _included(path: Path, root: Path, manifest: Path) -> bool:
    if not path.is_file() or path.resolve() == manifest.resolve():
        return False
    relative = path.relative_to(root)
    if any(part in CACHE_DIRECTORIES for part in relative.parts) or path.suffix.lower() in {
        ".pyc",
        ".pyo",
    }:
        return False
    if len(relative.parts) == 1:
        return relative.name in INCLUDED_ROOT_FILES
    return relative.parts[0] in INCLUDED_DIRECTORIES


def render_manifest(root: Path) -> str:
    root = root.resolve()
    manifest = root / "integrity" / "file_manifest.csv"
    files = sorted(
        (path for path in root.rglob("*") if _included(path, root, manifest)),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n", quoting=csv.QUOTE_ALL)
    writer.writerow(("category", "relative_path", "bytes", "sha256"))
    for path in files:
        relative = path.relative_to(root).as_posix()
        category = relative.split("/", 1)[0]
        writer.writerow((category, relative, path.stat().st_size, _sha256(path)))
    return output.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild or verify the packaged file integrity manifest."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    manifest = root / "integrity" / "file_manifest.csv"
    rendered = render_manifest(root)
    if args.check:
        if not manifest.is_file() or manifest.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Integrity manifest is not current")
        print("Integrity manifest is current")
        return 0
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        handle.write(rendered)
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
