"""Inference wrapper used by the Flask API.

Loads the saved pipeline (preprocessor + model) once and exposes predict() on a
dict of raw sensor readings. Returns the failure probability, a risk band, and
per-feature SHAP contributions so the UI can show WHY the model decided.
"""
import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL = "artifacts/model_trainer/model.joblib"

FEATURE_ORDER = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Map the one-hot / scaled feature names back to friendly sensor labels for the UI.
FRIENDLY = {
    "Air temperature [K]": "Air temp",
    "Process temperature [K]": "Process temp",
    "Rotational speed [rpm]": "Rot. speed",
    "Torque [Nm]": "Torque",
    "Tool wear [min]": "Tool wear",
    "Type": "Quality class",
}


def _friendly(name: str) -> str:
    """Turn a transformed feature name (e.g. 'num__Torque [Nm]', 'cat__Type_L')
    into a readable sensor label."""
    base = name.split("__", 1)[-1]        # strip num__ / cat__
    for raw, nice in FRIENDLY.items():
        if base.startswith(raw):
            return nice
    return base


class PredictionPipeline:
    def __init__(self, model_file: str = DEFAULT_MODEL, threshold: float = 0.5):
        self.bundle = joblib.load(model_file)      # preprocessor + model
        self.threshold = threshold
        self.pre = self.bundle.named_steps["preprocess"]
        self.model = self.bundle.named_steps["model"]
        self._explainer = None                     # lazy — built on first use
        try:
            self._names = list(self.pre.get_feature_names_out())
        except Exception:  # noqa: BLE001
            self._names = None

    def _get_explainer(self):
        if self._explainer is None:
            import shap
            # Modern unified API — avoids the legacy TreeExplainer model-dump
            # parser that fails with newer XGBoost ("could not convert '[5E-1]'").
            self._explainer = shap.Explainer(self.model)
        return self._explainer

    def predict(self, payload: dict, explain: bool = True) -> dict:
        row = {k: payload.get(k) for k in FEATURE_ORDER}
        X = pd.DataFrame([row])
        prob = float(self.bundle.predict_proba(X)[:, 1][0])
        label = "Failure" if prob >= self.threshold else "Healthy"
        band = "high" if prob >= 0.66 else "medium" if prob >= 0.33 else "low"

        result = {
            "prediction": label,
            "failure_probability": round(prob, 4),
            "risk_band": band,
        }

        if explain:
            try:
                result["contributions"] = self._shap_contributions(X)
            except Exception as e:  # noqa: BLE001
                result["contributions_error"] = str(e)

        return result

    def _shap_contributions(self, X: pd.DataFrame):
        """Return per-sensor contributions toward the failure class.

        Uses SHAP's modern Explainer, which returns an Explanation object.
        One-hot Type_* columns are collapsed into a single 'Quality class'.
        """
        Xt = self.pre.transform(X)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()

        explanation = self._get_explainer()(Xt)
        vals = np.asarray(explanation.values)
        # Shape can be (1, n_features) or (1, n_features, n_classes).
        vals = vals[0]
        if vals.ndim > 1:
            vals = vals[:, -1]                      # last class = failure

        names = self._names or [f"f{i}" for i in range(len(vals))]

        agg = {}
        for name, v in zip(names, vals):
            label = _friendly(name)
            agg[label] = agg.get(label, 0.0) + float(v)

        items = [
            {
                "feature": k,
                "value": round(v, 4),
                "direction": "increases" if v >= 0 else "decreases",
            }
            for k, v in agg.items()
        ]
        items.sort(key=lambda d: abs(d["value"]), reverse=True)
        return items