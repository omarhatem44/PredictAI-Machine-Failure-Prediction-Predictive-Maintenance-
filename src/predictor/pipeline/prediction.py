"""Inference wrapper used by the Flask API.

Loads the saved pipeline (preprocessor + model) once and exposes predict() on a
dict of raw sensor readings. Returns the failure probability, a risk band, and
per-feature SHAP contributions so the UI can show WHY the model decided.

Robust to unit-bracket naming: incoming keys like "Torque [Nm]" are normalized
to whatever the fitted preprocessor expects ("Torque"), and vice-versa.
"""
import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL = "artifacts/model_trainer/model.joblib"

# The UI / API may send either bracketed or bare names; we accept both.
INPUT_KEYS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Bracketed -> bare, so we can match whatever the model was trained on.
STRIP_UNITS = {
    "Air temperature [K]": "Air temperature",
    "Process temperature [K]": "Process temperature",
    "Rotational speed [rpm]": "Rotational speed",
    "Torque [Nm]": "Torque",
    "Tool wear [min]": "Tool wear",
}

FRIENDLY = {
    "Air temperature": "Air temp",
    "Process temperature": "Process temp",
    "Rotational speed": "Rot. speed",
    "Torque": "Torque",
    "Tool wear": "Tool wear",
    "Type": "Quality class",
}


def _friendly(name: str) -> str:
    base = name.split("__", 1)[-1]
    # tolerate bracketed variants too
    base = base.replace(" [K]", "").replace(" [rpm]", "").replace(" [Nm]", "").replace(" [min]", "")
    for raw, nice in FRIENDLY.items():
        if base.startswith(raw):
            return nice
    return base


class PredictionPipeline:
    def __init__(self, model_file: str = DEFAULT_MODEL, threshold: float = 0.5):
        self.bundle = joblib.load(model_file)
        self.threshold = threshold
        self.pre = self.bundle.named_steps["preprocess"]
        self.model = self.bundle.named_steps["model"]
        try:
            self._names = list(self.pre.get_feature_names_out())
        except Exception:  # noqa: BLE001
            self._names = None

        # Discover the exact column names the fitted preprocessor expects.
        self._expected_cols = []
        try:
            for _, _, cols in self.pre.transformers_:
                self._expected_cols.extend(list(cols))
        except Exception:  # noqa: BLE001
            self._expected_cols = None

    def _build_row(self, payload: dict) -> pd.DataFrame:
        """Map an incoming payload (bracketed or bare keys) to the exact
        column names the model was trained on."""
        # First, normalize the payload so both naming styles are available.
        norm = dict(payload)
        for bracketed, bare in STRIP_UNITS.items():
            if bracketed in payload and bare not in norm:
                norm[bare] = payload[bracketed]
            if bare in payload and bracketed not in norm:
                norm[bracketed] = payload[bare]

        cols = self._expected_cols or INPUT_KEYS
        row = {c: norm.get(c) for c in cols}
        return pd.DataFrame([row])

    def predict(self, payload: dict, explain: bool = True) -> dict:
        X = self._build_row(payload)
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

        Tries SHAP explainers in order of preference and falls back gracefully
        across shap/xgboost version differences. One-hot Type_* columns are
        collapsed into a single 'Quality class'.
        """
        import shap

        Xt = self.pre.transform(X)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        Xt = np.asarray(Xt, dtype=float)

        vals = None
        # 1) TreeExplainer via the model's raw prediction (most compatible).
        try:
            expl = shap.TreeExplainer(
                self.model, feature_perturbation="tree_path_dependent"
            )
            raw = expl.shap_values(Xt, check_additivity=False)
            vals = raw[1] if isinstance(raw, list) else raw
        except Exception:
            # 2) Modern unified API.
            try:
                explanation = shap.Explainer(self.model)(Xt)
                vals = np.asarray(explanation.values)
                if vals.ndim == 3:
                    vals = vals[:, :, -1]
            except Exception:
                # 3) Model-agnostic fallback via the predict_proba function.
                bg = np.zeros((1, Xt.shape[1]))
                expl = shap.KernelExplainer(
                    lambda d: self.model.predict_proba(d)[:, 1], bg
                )
                vals = np.asarray(expl.shap_values(Xt, silent=True))

        vals = np.asarray(vals)[0]                  # single row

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