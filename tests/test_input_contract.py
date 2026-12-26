import numpy as np
import pytest


def test_missing_required_feature_is_rejected(fitted_pipeline, sample_features):
    broken = sample_features.drop(columns=["temperature_2m"])
    with pytest.raises(ValueError, match="columns are missing"):
        fitted_pipeline.predict(broken)


def test_supported_input_variation(fitted_pipeline, sample_features):
    modified = sample_features.copy()
    modified.loc[0, "relative_humidity_2m"] = np.nan
    modified.loc[0, "day_of_week"] = "9"  # unseen category
    preds = fitted_pipeline.predict(modified)
    assert preds.shape == (len(modified),)
    assert np.isfinite(preds).all()
