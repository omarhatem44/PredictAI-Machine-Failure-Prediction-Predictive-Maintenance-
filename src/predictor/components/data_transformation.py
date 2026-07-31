"""Stage 2 — clean, split, and build the preprocessing pipeline.

Key decisions:
  * Drop ID columns (no signal) and the 5 sub-failure flags (target leakage).
  * One-hot encode Type (L/M/H); scale the numeric sensors.
  * Stratified train/test split to preserve the ~3.4% failure rate in both.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from predictor.entity.config_entity import DataTransformationConfig


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    def run(self):
        c = self.config
        df = pd.read_csv(c.ingested_file)

        # Drop leakage + id columns if present (be tolerant of naming variants).
        drop = [col for col in (c.leakage_columns + c.id_columns) if col in df.columns]
        df = df.drop(columns=drop)
        print(f"[transform] dropped columns: {drop}")

        y = df[c.target_column].astype(int)
        X = df.drop(columns=[c.target_column])

        num_cols = [col for col in X.columns if col not in c.categorical]
        cat_cols = [col for col in c.categorical if col in X.columns]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=c.test_size, random_state=c.random_state, stratify=y
        )

        # Fit on train only, then persist the fitted preprocessor.
        preprocessor.fit(X_train)
        joblib.dump(preprocessor, c.preprocessor_file)

        # Save raw (unscaled) splits — the trainer re-applies the preprocessor.
        X_train.assign(**{c.target_column: y_train}).to_csv(c.train_file, index=False)
        X_test.assign(**{c.target_column: y_test}).to_csv(c.test_file, index=False)

        pos_rate = 100 * y_train.mean()
        print(f"[transform] train {X_train.shape}  test {X_test.shape}  "
              f"train failure rate {pos_rate:.2f}%")
        return c.train_file, c.test_file