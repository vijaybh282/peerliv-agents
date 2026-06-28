import json
import tempfile
import unittest
from pathlib import Path

from app.services.evaluation.rubric_loader import RubricLoadError, load_rubrics, validate_rubric


class RubricLoaderTests(unittest.TestCase):
    def test_loads_valid_rubric_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.json"
            path.write_text(
                json.dumps({
                    "id": "sample",
                    "name": "Sample",
                    "description": "Sample rubric",
                    "scoringMode": "deterministic",
                    "maxScore": 1,
                    "passThreshold": 1,
                    "criteria": [
                        {
                            "id": "present",
                            "name": "Present",
                            "description": "Output exists",
                            "weight": 1,
                            "required": True,
                        }
                    ],
                }),
                encoding="utf-8",
            )

            rubrics = load_rubrics(temp_dir)

        self.assertIn("sample", rubrics)
        self.assertEqual("Sample", rubrics["sample"].name)

    def test_fails_clearly_on_missing_required_fields(self) -> None:
        with self.assertRaisesRegex(RubricLoadError, "missing required field"):
            validate_rubric({
                "id": "broken",
                "name": "Broken",
                "description": "Missing score fields",
                "criteria": [],
            })


if __name__ == "__main__":
    unittest.main()
