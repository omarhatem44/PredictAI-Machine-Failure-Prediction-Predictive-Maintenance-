"""Stage 1 - pull the AI4I 2020 dataset.

Prefers a local CSV (data/ai4i2020.csv). If absent, fetches from the UCI repo.
"""
import os

import pandas as pd

from predictor.entity.config_entity import DataIngestionConfig


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def run(self) -> str:
        if os.path.exists(self.config.local_data_file):
            print(f"[ingestion] using local file: {self.config.local_data_file}")
            df = pd.read_csv(self.config.local_data_file)
        else:
            print("[ingestion] local file not found - fetching from UCI...")
            from ucimlrepo import fetch_ucirepo

            ds = fetch_ucirepo(id=self.config.uci_id)
            df = pd.concat([ds.data.features, ds.data.targets], axis=1)

        df.to_csv(self.config.ingested_file, index=False)
        print(f"[ingestion] saved {df.shape} -> {self.config.ingested_file}")
        return self.config.ingested_file
