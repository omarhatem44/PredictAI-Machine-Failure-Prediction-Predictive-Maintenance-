"""Reads config.yaml + params.yaml and builds the typed config objects."""
from predictor.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
)
from predictor.utils.common import create_directories, read_yaml


class ConfigurationManager:
    def __init__(self, config_path="config/config.yaml", params_path="params.yaml"):
        self.config = read_yaml(config_path)
        self.params = read_yaml(params_path)
        create_directories([self.config["artifacts_root"]])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        c = self.config["data_ingestion"]
        create_directories([c["root_dir"]])
        return DataIngestionConfig(
            root_dir=c["root_dir"],
            local_data_file=c["local_data_file"],
            ingested_file=c["ingested_file"],
            uci_id=self.params["data"]["uci_id"],
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        c = self.config["data_transformation"]
        d = self.params["data"]
        create_directories([c["root_dir"]])
        return DataTransformationConfig(
            root_dir=c["root_dir"],
            ingested_file=self.config["data_ingestion"]["ingested_file"],
            train_file=c["train_file"],
            test_file=c["test_file"],
            preprocessor_file=c["preprocessor_file"],
            target_column=d["target_column"],
            leakage_columns=d["leakage_columns"],
            id_columns=d["id_columns"],
            categorical=d["categorical"],
            test_size=d["test_size"],
            random_state=d["random_state"],
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        c = self.config["model_trainer"]
        m = self.params["model"]
        create_directories([c["root_dir"]])
        return ModelTrainerConfig(
            root_dir=c["root_dir"],
            train_file=self.config["data_transformation"]["train_file"],
            model_file=c["model_file"],
            algorithm=m["algorithm"],
            imbalance_strategy=m["imbalance_strategy"],
            xgboost=m["xgboost"],
            random_state=self.params["data"]["random_state"],
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        c = self.config["model_evaluation"]
        create_directories([c["root_dir"]])
        return ModelEvaluationConfig(
            root_dir=c["root_dir"],
            test_file=self.config["data_transformation"]["test_file"],
            model_file=self.config["model_trainer"]["model_file"],
            preprocessor_file=self.config["data_transformation"]["preprocessor_file"],
            metrics_file=c["metrics_file"],
            shap_summary=c["shap_summary"],
            target_column=self.params["data"]["target_column"],
            target_precision=self.params["model"]["target_precision"],
            mlflow_experiment=self.params["mlflow"]["experiment_name"],
            registered_model_name=self.params["mlflow"]["registered_model_name"],
        )
