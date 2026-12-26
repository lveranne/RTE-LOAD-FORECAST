import joblib
import numpy as np


def test_reload_preserves_predictions(tmp_path, fitted_pipeline, sample_features):
    artifact = tmp_path / "pipeline.joblib"
    before = fitted_pipeline.predict(sample_features)
    joblib.dump(fitted_pipeline, artifact)
    reloaded = joblib.load(artifact)
    after = reloaded.predict(sample_features)
    assert np.allclose(before, after, atol=1e-6)
