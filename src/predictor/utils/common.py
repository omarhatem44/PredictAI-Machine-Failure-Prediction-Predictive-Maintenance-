"""Small shared helpers: YAML reading, directory creation, JSON I/O."""
import json
import os
from pathlib import Path

import yaml


def read_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def create_directories(paths: list) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def save_json(path: str, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)
