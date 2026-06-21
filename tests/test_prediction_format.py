import json
from pathlib import Path


def test_sample_predictions_have_expected_shape():
    repo_root = Path(__file__).resolve().parents[1]
    sample_path = repo_root / "examples" / "sample_predictions.json"
    payload = json.loads(sample_path.read_text(encoding="utf-8"))

    assert isinstance(payload, list)
    assert payload, "sample_predictions.json should contain at least one record"

    required_keys = {
        "id",
        "question",
        "choices",
        "answer",
        "model_prediction",
        "model_output",
        "task",
        "difficulty",
        "category",
    }

    for record in payload:
        assert isinstance(record, dict)
        assert required_keys.issubset(record.keys())
        assert isinstance(record["choices"], list)
        assert record["choices"], "choices should not be empty"
