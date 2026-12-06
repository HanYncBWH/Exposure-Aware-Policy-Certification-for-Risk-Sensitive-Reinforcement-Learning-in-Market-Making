from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any


def _first_json_line(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                return value if isinstance(value, dict) else {"value_type": type(value).__name__}
    return {}


def _describe(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    description: dict[str, Any] = {
        "path": relative,
        "extension": path.suffix.lower(),
    }
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            description["columns"] = next(csv.reader(handle), [])
    elif suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            description["keys"] = sorted(value)
            if "schema" in value:
                description["schema"] = value["schema"]
        else:
            description["value_type"] = type(value).__name__
    elif suffix == ".jsonl":
        value = _first_json_line(path)
        description["record_keys"] = sorted(value)
    elif suffix == ".npz":
        with zipfile.ZipFile(path) as archive:
            description["array_members"] = sorted(
                name[:-4] for name in archive.namelist() if name.endswith(".npy")
            )
    return description


def capture(reference: Path) -> dict[str, Any]:
    phases: dict[str, Any] = {}
    for phase in sorted(path for path in reference.iterdir() if path.is_dir()):
        files = sorted(path for path in phase.rglob("*") if path.is_file())
        phases[phase.name] = {
            "artifact_count": len(files),
            "artifacts": [_describe(path, phase) for path in files],
        }
    return {
        "schema": "experiment_output_contract",
        "phases": phases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture filenames and record schemas without copying experiment data."
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    contract = capture(args.reference.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
