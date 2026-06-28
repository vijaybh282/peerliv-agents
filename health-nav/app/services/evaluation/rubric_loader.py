from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.services.evaluation.rubric_models import Rubric


DEFAULT_RUBRICS_PATH = Path(__file__).resolve().parents[3] / "evals" / "rubrics"
_RUBRIC_CACHE: dict[str, Rubric] | None = None


class RubricLoadError(ValueError):
    """Raised when a rubric file cannot be loaded or validated."""


def load_rubrics(path: str | Path = DEFAULT_RUBRICS_PATH) -> dict[str, Rubric]:
    rubrics_path = Path(path)
    if not rubrics_path.exists():
        raise RubricLoadError(f"Rubric folder does not exist: {rubrics_path}")
    if not rubrics_path.is_dir():
        raise RubricLoadError(f"Rubric path is not a folder: {rubrics_path}")

    rubrics: dict[str, Rubric] = {}
    for file_path in sorted(rubrics_path.glob("*.json")):
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except json.JSONDecodeError as exc:
            raise RubricLoadError(f"Invalid JSON in rubric file {file_path}: {exc}") from exc

        rubric = validate_rubric(raw, source=str(file_path))
        if rubric.id in rubrics:
            raise RubricLoadError(f"Duplicate rubric id '{rubric.id}' in {file_path}")
        rubrics[rubric.id] = rubric

    if not rubrics:
        raise RubricLoadError(f"No rubric JSON files found in {rubrics_path}")
    return rubrics


def get_rubric(rubric_id: str) -> Rubric:
    global _RUBRIC_CACHE
    if _RUBRIC_CACHE is None:
        _RUBRIC_CACHE = load_rubrics(DEFAULT_RUBRICS_PATH)

    try:
        return _RUBRIC_CACHE[rubric_id]
    except KeyError as exc:
        available = ", ".join(sorted(_RUBRIC_CACHE))
        raise RubricLoadError(f"Rubric '{rubric_id}' not found. Available rubrics: {available}") from exc


def validate_rubric(raw: dict[str, Any], source: str = "<rubric>") -> Rubric:
    if not isinstance(raw, dict):
        raise RubricLoadError(f"Invalid rubric schema in {source}: expected JSON object")

    required_fields = ["id", "name", "description", "scoringMode", "maxScore", "passThreshold", "criteria"]
    missing = [field for field in required_fields if field not in raw]
    if missing:
        raise RubricLoadError(f"Invalid rubric schema in {source}: missing required field(s): {', '.join(missing)}")

    if not isinstance(raw.get("criteria"), list) or not raw["criteria"]:
        raise RubricLoadError(f"Invalid rubric schema in {source}: criteria must be a non-empty list")

    criterion_ids: set[str] = set()
    for index, criterion in enumerate(raw["criteria"]):
        if not isinstance(criterion, dict):
            raise RubricLoadError(f"Invalid rubric schema in {source}: criteria[{index}] must be an object")
        for field in ["id", "name", "description"]:
            if field not in criterion:
                raise RubricLoadError(
                    f"Invalid rubric schema in {source}: criteria[{index}] missing required field '{field}'"
                )
        criterion_id = str(criterion["id"])
        if criterion_id in criterion_ids:
            raise RubricLoadError(f"Invalid rubric schema in {source}: duplicate criterion id '{criterion_id}'")
        criterion_ids.add(criterion_id)

    try:
        rubric = Rubric.model_validate(raw)
    except ValidationError as exc:
        raise RubricLoadError(f"Invalid rubric schema in {source}: {exc}") from exc

    if rubric.max_score <= 0:
        raise RubricLoadError(f"Invalid rubric schema in {source}: maxScore must be greater than 0")
    if rubric.pass_threshold < 0 or rubric.pass_threshold > rubric.max_score:
        raise RubricLoadError(f"Invalid rubric schema in {source}: passThreshold must be between 0 and maxScore")
    if any(criterion.weight <= 0 for criterion in rubric.criteria):
        raise RubricLoadError(f"Invalid rubric schema in {source}: criterion weights must be greater than 0")

    return rubric
