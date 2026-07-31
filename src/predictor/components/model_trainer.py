"""Stage 3 — train the failure classifier with imbalance handling.

Strategies:
  * scale_pos_weight : tell XGBoost the neg/pos ratio (default, cheapest, robust).
  * smote            : oversample the minority class on the training fold.
  * class_weight     : balanced logistic-regression baseline.
The fitted preprocessor + estimator are stored together as one pipeline so
inference is a single joblib.load + predict.
"""
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from predictor.entity.config_entity import ModelTrainerConfig


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig, preprocessor_file: str, target_column: str):
        self.config = config
        self.preprocessor = joblib.load(preprocessor_file)
        self.target_column = target_column

    def _make_estimator(self, pos_weight: float):
        c = self.config
        if c.algorithm in ("xgboost", "lightgbm"):
            from xgboost import XGBClassifier

            params = dict(c.xgboost)
            if c.imbalance_strategy == "scale_pos_weight":
                params["scale_pos_weight"] = pos_weight
            return XGBClassifier(
                random_state=c.random_state,
                n_jobs=-1,
                **params,
            )
        # logistic baseline
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if c.imbalance_strategy == "class_weight" else None,
        )

    def run(self):
        c = self.config
        df = pd.read_csv(c.train_file)
        y = df[self.target_column].astype(int)
        X = df.drop(columns=[self.target_column])

        pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
        Xt = self.preprocessor.transform(X)

        if c.imbalance_strategy == "smote":
            Xt, y = SMOTE(random_state=c.random_state).fit_resample(Xt, y)
            print(f"[train] SMOTE applied -> {Xt.shape}, balance {y.mean():.2f}")

        estimator = self._make_estimator(pos_weight)
        estimator.fit(Xt, y)

        # Persist preprocessor + estimator as one artifact for simple serving.
        bundle = Pipeline([("preprocess", self.preprocessor), ("model", estimator)])
        joblib.dump(bundle, c.model_file)
        print(f"[train] {c.algorithm} trained (strategy={c.imbalance_strategy}), "
              f"saved -> {c.model_file}")
        return c.model_file