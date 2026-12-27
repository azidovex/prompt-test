"""Golden-dataset loaders for parametrized prompt tests.

Read JSONL or CSV evaluation data into :class:`DatasetCase` objects. Each case
carries its row data and an ``id`` that pytest uses as the node ID. The node ID
shows up in the terminal, HTML and JUnit reports, and diff reports.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from prompt_test.types import DatasetCase, DatasetError

__all__ = ["load_dataset"]

_SUPPORTED_SUFFIXES = (".jsonl", ".csv")


def load_dataset(path: Path | str, *, id_field: str | None = None) -> list[DatasetCase]:
    """Load a JSONL or CSV file into a list of :class:`DatasetCase` objects.

    Args:
        path: Path to a ``.jsonl`` or ``.csv`` file.
        id_field: Field (column or JSON key) that holds the case ``id``. If
            omitted, the id comes from the row field named ``id`` when present.
            Otherwise the id is the row number, counted from 1.

    Returns:
        One :class:`DatasetCase` per data row, in file order. Each ``id`` is
        unique. pytest uses it as the node ID.

    Raises:
        DatasetError: If the file type is not supported, the file cannot be
            read, a row is malformed, or an id is missing, blank, or repeated.
            The message names the file and the row number.

    Example:
        >>> cases = load_dataset("tickets.jsonl", id_field="case_id")
        >>> cases[0].id
        'billing-double-charge'
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        supported = ", ".join(_SUPPORTED_SUFFIXES)
        actual = suffix or "(no file extension)"
        msg = (
            f"Unsupported dataset file type {actual} for {file_path}. Supported types: {supported}."
        )
        raise DatasetError(msg)

    try:
        with file_path.open(encoding="utf-8-sig", newline="") as handle:
            if suffix == ".jsonl":
                rows = _read_jsonl_rows(handle.read(), file_path)
            else:
                rows = _read_csv_rows(handle, file_path)
    except OSError as exc:
        msg = f"Unable to read dataset file {file_path}: {exc}"
        raise DatasetError(msg) from exc
    except UnicodeDecodeError as exc:
        msg = f"Dataset file {file_path} is not valid UTF-8: {exc}"
        raise DatasetError(msg) from exc

    return _build_cases(rows, file_path=file_path, id_field=id_field)


def _read_jsonl_rows(text: str, file_path: Path) -> list[tuple[int, Mapping[str, Any]]]:
    """Parse JSONL text into ``(line_number, row)`` pairs."""
    rows: list[tuple[int, Mapping[str, Any]]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            msg = f"Malformed JSON in {file_path} at line {line_number}: {exc.msg}."
            raise DatasetError(msg) from exc
        if not isinstance(row, dict):
            msg = f"Invalid row in {file_path} at line {line_number}: expected a JSON object."
            raise DatasetError(msg)
        rows.append((line_number, row))
    if not rows:
        msg = f"Dataset file {file_path} contains no rows."
        raise DatasetError(msg)
    return rows


def _read_csv_rows(handle: TextIO, file_path: Path) -> list[tuple[int, Mapping[str, str | None]]]:
    """Parse CSV rows into ``(line_number, row)`` pairs."""
    try:
        reader = csv.DictReader(handle, restval=None)
        fieldnames = reader.fieldnames
        if not fieldnames:
            msg = f"Dataset file {file_path} contains no header row."
            raise DatasetError(msg)
        if any(not name.strip() for name in fieldnames):
            msg = f"Dataset file {file_path} has a blank column name in its header."
            raise DatasetError(msg)
        duplicates = sorted({name for name in fieldnames if fieldnames.count(name) > 1})
        if duplicates:
            names = ", ".join(duplicates)
            msg = f"Dataset file {file_path} has duplicate column names in its header: {names}."
            raise DatasetError(msg)

        rows: list[tuple[int, Mapping[str, str | None]]] = []
        for row in reader:
            line_number = reader.line_num
            if None in row:
                msg = (
                    f"Malformed row in {file_path} at line {line_number}: "
                    "it has more values than the header has columns."
                )
                raise DatasetError(msg)
            missing = [name for name, value in row.items() if value is None]
            if missing:
                msg = (
                    f"Malformed row in {file_path} at line {line_number}: "
                    f"missing values for columns: {', '.join(missing)}."
                )
                raise DatasetError(msg)
            rows.append((line_number, row))
    except csv.Error as exc:
        msg = f"Malformed CSV in {file_path}: {exc}"
        raise DatasetError(msg) from exc
    if not rows:
        msg = f"Dataset file {file_path} contains no rows."
        raise DatasetError(msg)
    return rows


def _build_cases(
    rows: list[tuple[int, Mapping[str, Any]]],
    *,
    file_path: Path,
    id_field: str | None,
) -> list[DatasetCase]:
    """Build cases from parsed rows and check that ids are unique."""
    cases: list[DatasetCase] = []
    seen: dict[str, int] = {}
    for index, (line_number, row) in enumerate(rows, start=1):
        raw_id = _resolve_raw_id(
            row,
            id_field=id_field,
            index=index,
            file_path=file_path,
            line_number=line_number,
        )
        try:
            case = DatasetCase(id=raw_id, data=dict(row))
        except ValidationError as exc:
            msg = f"Invalid case id in {file_path} at line {line_number}: {exc.errors()[0]['msg']}."
            raise DatasetError(msg) from exc
        if case.id in seen:
            msg = (
                f"Duplicate case id '{case.id}' in {file_path} at line {line_number}. "
                f"Line {seen[case.id]} uses the same id."
            )
            raise DatasetError(msg)
        seen[case.id] = line_number
        cases.append(case)
    return cases


def _resolve_raw_id(
    row: Mapping[str, Any],
    *,
    id_field: str | None,
    index: int,
    file_path: Path,
    line_number: int,
) -> Any:
    """Pick the id value for one row, or raise a clear error."""
    if id_field is None:
        return row["id"] if "id" in row else str(index)
    if id_field not in row:
        available = ", ".join(sorted(row)) or "none"
        msg = (
            f"Missing id_field '{id_field}' in {file_path} at line {line_number}. "
            f"Available fields: {available}."
        )
        raise DatasetError(msg)
    return row[id_field]
