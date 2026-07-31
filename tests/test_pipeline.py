"""Smoke tests that don't require a trained model or network."""
import sys

sys.path.insert(0, "src")


def test_config_loads():
    from predictor.config.configuration import ConfigurationManager

    cfg = ConfigurationManager()
    di = cfg.get_data_ingestion_config()
    assert di.uci_id == 601


def test_prediction_feature_order():
    from predictor.pipeline.prediction import FEATURE_ORDER

    assert "Torque [Nm]" in FEATURE_ORDER
    assert len(FEATURE_ORDER) == 6


def test_evaluation_operating_point():
    """The operating-point helper should return a valid threshold."""
    import numpy as np
    from predictor.components.model_evaluation import ModelEvaluation
    from predictor.config.configuration import ConfigurationManager

    ev = ModelEvaluation(ConfigurationManager().get_model_evaluation_config())
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr, prec = ev._operating_point(y, p, 0.9)
    assert 0.0 <= thr <= 1.0