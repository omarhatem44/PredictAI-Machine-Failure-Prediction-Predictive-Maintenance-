"""Stage 4 — evaluate on the RIGHT metrics for an imbalanced problem.

Reports PR-AUC, ROC-AUC, and precision/recall/F1 at a business-chosen operating
point (the threshold that hits target_precision). Accuracy is logged for
reference but is deliberately NOT the headline metric — a 'never fails' model
scores ~96% accuracy here and is useless.

Optionally logs everything to MLflow and computes SHAP feature importance.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from predictor.entity.config_entity import ModelEvaluationConfig
from predictor.utils.common import save_json


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def _operating_point(self, y_true, y_prob, target_precision):
        """Find the highest-recall threshold that still meets target precision."""
        prec, rec, thr = precision_recall_curve(y_true, y_prob)
        # prec/rec have len = len(thr)+1; align by dropping the last point.
        prec, rec = prec[:-1], rec[:-1]
        ok = prec >= target_precision
        if not ok.any():
            return 0.5, float(prec.max())
        idx = np.argmax(rec * ok)  # best recall among thresholds meeting precision
        return float(thr[idx]), float(prec[idx])

    def run(self, log_mlflow: bool = False):
        c = self.config
        bundle = joblib.load(c.model_file)  # preprocessor + model pipeline
        df = pd.read_csv(c.test_file)
        y = df[c.target_column].astype(int).values
        X = df.drop(columns=[c.target_column])

        y_prob = bundle.predict_proba(X)[:, 1]

        pr_auc = average_precision_score(y, y_prob)
        roc_auc = roc_auc_score(y, y_prob)

        thr, prec_at_thr = self._operating_point(y, y_prob, c.target_precision)
        y_pred = (y_prob >= thr).astype(int)

        metrics = {
            "pr_auc": round(float(pr_auc), 4),
            "roc_auc": round(float(roc_auc), 4),
            "operating_threshold": round(thr, 4),
            "precision_at_op": round(float(precision_score(y, y_pred, zero_division=0)), 4),
            "recall_at_op": round(float(recall_score(y, y_pred, zero_division=0)), 4),
            "f1_at_op": round(float(f1_score(y, y_pred, zero_division=0)), 4),
            "accuracy_ref_only": round(float((y_pred == y).mean()), 4),
            "target_precision": c.target_precision,
            "test_failure_rate": round(float(y.mean()), 4),
        }
        save_json(c.metrics_file, metrics)
        print("[eval] metrics:", json.dumps(metrics, indent=2))

        # SHAP summary (best-effort; skips cleanly if it can't run).
        try:
            self._shap_summary(bundle, X)
        except Exception as e:  # noqa: BLE001
            print(f"[eval] SHAP skipped: {e}")

        if log_mlflow:
            self._log_mlflow(metrics, bundle)
        return metrics

    def _shap_summary(self, bundle, X):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        pre = bundle.named_steps["preprocess"]
        model = bundle.named_steps["model"]
        Xt = pre.transform(X)
        try:
            names = pre.get_feature_names_out()
        except Exception:  # noqa: BLE001
            names = [f"f{i}" for i in range(Xt.shape[1])]

        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(Xt)
        shap.summary_plot(vals, Xt, feature_names=names, show=False)
        plt.tight_layout()
        plt.savefig(self.config.shap_summary, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"[eval] SHAP summary -> {self.config.shap_summary}")

    def _log_mlflow(self, metrics, bundle):
        import mlflow

        mlflow.set_experiment(self.config.mlflow_experiment)
        with mlflow.start_run():
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.sklearn.log_model(
                bundle, "model", registered_model_name=self.config.registered_model_name
            )
        print("[eval] logged to MLflow")