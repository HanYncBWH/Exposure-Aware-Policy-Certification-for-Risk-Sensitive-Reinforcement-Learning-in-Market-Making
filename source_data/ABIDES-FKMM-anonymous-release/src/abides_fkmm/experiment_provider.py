from __future__ import annotations

import csv
import io
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .trace_records import (
    FrozenEvaluationAudit,
    canonical_json,
    exact_integer,
    validate_neutral_relative_path,
)


@dataclass(frozen=True)
class ArtifactTable:
    columns: tuple[str, ...]
    rows: tuple[Mapping[str, Any], ...]


class SperlExperimentProvider:
    """Materializes genuine SPERL train/validation/selector extensions.

    The provider never derives critic, optimizer, replay, selector, or formal
    objective values from the exchange path.  Those records must come from the
    experiment that actually produced them.
    """

    def __init__(
        self,
        artifacts: Mapping[str, Any],
        *,
        frozen_audit: FrozenEvaluationAudit,
        selector_records: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self._artifacts = {str(path): value for path, value in artifacts.items()}
        self._frozen_audit = frozen_audit
        self._selector_records = tuple(dict(row) for row in selector_records)
        self._validate()

    def _validate(self) -> None:
        self._frozen_audit.validate()
        for relative, payload in self._artifacts.items():
            path = validate_neutral_relative_path(
                relative, "Experiment artifact path"
            )
            if any("selector" in part.casefold() for part in path.parts):
                raise ValueError(
                    "Selector artifacts must be supplied as validated selector_records"
                )
            if path.suffix.lower() == ".csv":
                self._validate_csv_payload(relative, payload)
        for row in self._selector_records:
            canonical_json(row)
            if not str(row.get("selection_group", "")).strip():
                raise ValueError("Every selector record requires a selection_group")
            if not str(row.get("candidate_policy_signature", "")).strip():
                raise ValueError(
                    "Every selector record requires a candidate_policy_signature"
                )
            if not isinstance(row.get("selected"), bool):
                raise ValueError("Selector selected must be a boolean")
            if not isinstance(row.get("residual_feasible"), bool):
                raise ValueError("Selector residual_feasible must be a boolean")
            selected_signature = str(row.get("selected_policy_signature", ""))
            candidate_signature = str(row.get("candidate_policy_signature", ""))
            selected = row["selected"]
            rank = row.get("objective_rank")
            feasible = row["residual_feasible"]
            normalized_rank = None
            if rank is not None:
                normalized_rank = exact_integer(
                    rank, "Selector objective_rank", minimum=1
                )
            if feasible and normalized_rank is None:
                raise ValueError(
                    "Every residual-feasible selector candidate requires an objective rank"
                )
            if selected and (
                not feasible
                or normalized_rank != 1
                or not selected_signature
                or selected_signature != candidate_signature
            ):
                raise ValueError(
                    "Selected SPERL policy must be residual-feasible, rank one, and signature-aligned"
                )
        grouped: dict[Any, list[Mapping[str, Any]]] = {}
        for row in self._selector_records:
            grouped.setdefault(row.get("selection_group"), []).append(row)
        for group, rows in grouped.items():
            if sum(bool(row.get("selected", False)) for row in rows) != 1:
                raise ValueError("Every selector group must have exactly one selected candidate policy")
            signatures = [str(row["candidate_policy_signature"]) for row in rows]
            if len(signatures) != len(set(signatures)):
                raise ValueError("Selector candidate signatures must be unique within a group")
            feasible_ranks = [
                exact_integer(
                    row["objective_rank"], "Selector objective_rank", minimum=1
                )
                for row in rows
                if row.get("residual_feasible") is True
            ]
            if len(feasible_ranks) != len(set(feasible_ranks)):
                raise ValueError("Residual-feasible selector ranks must be unique")
            selected = next(row for row in rows if row.get("selected") is True)
            selected_signature = str(selected["candidate_policy_signature"])
            for row in rows:
                declared_selected = str(
                    row.get("selected_policy_signature", "") or ""
                )
                if declared_selected and declared_selected != selected_signature:
                    raise ValueError(
                        "Selector group contains inconsistent selected policy signatures"
                    )
            for signature_field in ("selection_signature", "selector_signature"):
                values = {
                    str(row.get(signature_field))
                    for row in rows
                    if row.get(signature_field) not in {None, ""}
                }
                if len(values) > 1:
                    raise ValueError(
                        f"Selector group contains inconsistent {signature_field} values"
                    )
            rank_one = [
                row
                for row in rows
                if row.get("residual_feasible") is True
                and exact_integer(
                    row["objective_rank"], "Selector objective_rank", minimum=1
                )
                == 1
            ]
            if rank_one != [selected]:
                raise ValueError(
                    "The unique feasible rank-one candidate must be the selected policy"
                )

    @staticmethod
    def _validate_csv_text(relative: str, text: str) -> None:
        try:
            rows = csv.reader(io.StringIO(text))
            for row_index, row in enumerate(rows):
                for column_index, cell in enumerate(row):
                    stripped = cell.strip()
                    if not stripped:
                        continue
                    try:
                        numeric = float(stripped)
                    except ValueError:
                        continue
                    if not math.isfinite(numeric):
                        raise ValueError(
                            f"CSV artifact contains NaN or Inf at "
                            f"{relative}:{row_index + 1}:{column_index + 1}"
                        )
        except csv.Error as exc:
            raise ValueError(f"CSV artifact is malformed: {relative}") from exc

    @classmethod
    def _validate_csv_payload(cls, relative: str, payload: Any) -> None:
        if isinstance(payload, ArtifactTable):
            if not payload.columns or len(set(payload.columns)) != len(payload.columns):
                raise ValueError(f"CSV artifact columns must be present and unique: {relative}")
            for row in payload.rows:
                canonical_json(dict(row))
                for column in payload.columns:
                    value = row.get(column)
                    if isinstance(value, str):
                        cls._validate_csv_text(relative, value)
            return
        if isinstance(payload, Path):
            text = payload.read_text(encoding="utf-8-sig")
        elif isinstance(payload, bytes):
            text = payload.decode("utf-8-sig")
        elif isinstance(payload, str):
            text = payload
        else:
            raise TypeError(
                f"CSV artifact {relative} requires ArtifactTable, Path, bytes, or str"
            )
        cls._validate_csv_text(relative, text)

    def artifact_paths(self) -> Sequence[str]:
        return tuple(sorted(self._artifacts))

    def selector_records(self) -> Sequence[Mapping[str, Any]]:
        return tuple(dict(row) for row in self._selector_records)

    @staticmethod
    def _write_table(path: Path, table: ArtifactTable) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(table.columns), extrasaction="ignore"
            )
            writer.writeheader()
            for row in table.rows:
                canonical_json(dict(row))
                writer.writerow(
                    {
                        name: (
                            canonical_json(row.get(name))
                            if isinstance(row.get(name), (dict, list, tuple))
                            else "" if row.get(name) is None else row.get(name)
                        )
                        for name in table.columns
                    }
                )

    def materialize(self, output_directory: Path) -> None:
        root = Path(output_directory).resolve()
        for relative, payload in self._artifacts.items():
            destination = (root / relative).resolve()
            if root not in destination.parents:
                raise ValueError(f"Experiment artifact escapes output directory: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(
                    f"Experiment provider may not overwrite an existing artifact: {relative}"
                )
            if destination.suffix.lower() == ".csv":
                self._validate_csv_payload(relative, payload)
            if isinstance(payload, ArtifactTable):
                self._write_table(destination, payload)
            elif isinstance(payload, Path):
                shutil.copy2(payload, destination)
            elif isinstance(payload, bytes):
                destination.write_bytes(payload)
            elif isinstance(payload, str):
                destination.write_text(payload, encoding="utf-8")
            elif destination.suffix.lower() == ".jsonl" and isinstance(payload, Sequence):
                destination.write_text(
                    "".join(canonical_json(row) + "\n" for row in payload),
                    encoding="utf-8",
                )
            elif isinstance(payload, Mapping):
                destination.write_text(
                    json.dumps(
                        json.loads(canonical_json(payload)),
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            else:
                raise TypeError(
                    f"Unsupported payload for experiment artifact {relative}: {type(payload)!r}"
                )
