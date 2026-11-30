import json
from pathlib import Path

import pytest

from app.config import get_settings
from app.predictor import ChurnModel, ModelIntegrityError, risk_level


@pytest.fixture(scope="module")
def model():
    s = get_settings()
    return ChurnModel.load(s.model_path, s.metadata_path)


def test_prediction_shape_and_range(model):
    out = model.predict(12, 70)
    assert set(out) == {"churn_probability", "prediction", "risk_level", "model_version"}
    assert 0 <= out["churn_probability"] <= 1
    assert out["prediction"] in (0, 1)


def test_direction_of_effects(model):
    assert model.predict(60, 50)["churn_probability"] < model.predict(1, 50)["churn_probability"]
    assert model.predict(12, 150)["churn_probability"] > model.predict(12, 20)["churn_probability"]


@pytest.mark.parametrize("args", [(-1, 60), (121, 60), (5, 501), (5, -0.01)])
def test_out_of_range_rejected(model, args):
    with pytest.raises(ValueError):
        model.predict(*args)


@pytest.mark.parametrize("args", [(True, 20), ("5", 10), (3, float("nan")), (3, float("inf")), (None, 1)])
def test_bad_types_rejected(model, args):
    with pytest.raises(ValueError):
        model.predict(*args)


def test_boundaries_accepted(model):
    for args in [(0, 0), (120, 500), (0, 500), (120, 0)]:
        model.predict(*args)


def test_risk_levels_follow_threshold():
    assert risk_level(0.1, 0.2) == "low"
    assert risk_level(0.3, 0.2) == "medium"
    assert risk_level(0.6, 0.2) == "high"


def test_tampered_artifact_is_refused(tmp_path):
    s = get_settings()
    tampered = tmp_path / "model.joblib"
    tampered.write_bytes(s.model_path.read_bytes() + b"\x00")
    with pytest.raises(ModelIntegrityError):
        ChurnModel.load(tampered, s.metadata_path)


def test_metadata_has_provenance():
    meta = json.loads(Path(get_settings().metadata_path).read_text())
    for key in ("model_version", "trained_at_utc", "features", "threshold", "artifact", "training_data", "metrics"):
        assert key in meta
