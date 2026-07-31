"""Run the full pipeline end-to-end: ingest -> transform -> train -> evaluate.

Usage:
    python main.py                # run all stages
    python main.py --mlflow       # also log evaluation to MLflow + registry
"""
import argparse
import sys

sys.path.insert(0, "src")

from predictor.components.data_ingestion import DataIngestion          # noqa: E402
from predictor.components.data_transformation import DataTransformation  # noqa: E402
from predictor.components.model_trainer import ModelTrainer            # noqa: E402
from predictor.components.model_evaluation import ModelEvaluation      # noqa: E402
from predictor.config.configuration import ConfigurationManager       # noqa: E402


def main(log_mlflow: bool = False):
    cfg = ConfigurationManager()

    print("\n=== STAGE 1: Data Ingestion ===")
    DataIngestion(cfg.get_data_ingestion_config()).run()

    print("\n=== STAGE 2: Data Transformation ===")
    t_cfg = cfg.get_data_transformation_config()
    DataTransformation(t_cfg).run()

    print("\n=== STAGE 3: Model Training ===")
    ModelTrainer(
        cfg.get_model_trainer_config(),
        preprocessor_file=t_cfg.preprocessor_file,
        target_column=t_cfg.target_column,
    ).run()

    print("\n=== STAGE 4: Model Evaluation ===")
    ModelEvaluation(cfg.get_model_evaluation_config()).run(log_mlflow=log_mlflow)

    print("\nPipeline complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlflow", action="store_true", help="log evaluation to MLflow")
    args = ap.parse_args()
    main(log_mlflow=args.mlflow)