"""Typed config objects passed between pipeline stages."""
from dataclasses import dataclass


@dataclass
class DataIngestionConfig:
    root_dir: str
    local_data_file: str
    ingested_file: str
    uci_id: int


@dataclass
class DataTransformationConfig:
    root_dir: str
    ingested_file: str
    train_file: str
    test_file: str
    preprocessor_file: str
    target_column: str
    leakage_columns: list
    id_columns: list
    categorical: list
    test_size: float
    random_state: int


@dataclass
class ModelTrainerConfig:
    root_dir: str
    train_file: str
    model_file: str
    algorithm: str
    imbalance_strategy: str
    xgboost: dict
    random_state: int


@dataclass
class ModelEvaluationConfig:
    root_dir: str
    test_file: str
    model_file: str
    preprocessor_file: str
    metrics_file: str
    shap_summary: str
    target_column: str
    target_precision: float
    mlflow_experiment: str
    registered_model_name: str
