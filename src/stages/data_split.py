import sys
import os
sys.path.append(os.getcwd())

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from src.loggers import get_logger


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def data_split(config: dict) -> None:
    logger = get_logger("DATA_SPLIT")

    df = pd.read_csv(config["featurize"]["features_path"])
    logger.info(f"Загружено строк: {len(df)}")

    train_df, test_df = train_test_split(
        df,
        test_size=config["data_split"]["test_size"],
        random_state=42,
        shuffle=True,
    )

    os.makedirs("data", exist_ok=True)
    train_df.to_csv(config["data_split"]["trainset_path"], index=False)
    test_df.to_csv(config["data_split"]["testset_path"],  index=False)

    logger.info(f"Train: {len(train_df)} строк → {config['data_split']['trainset_path']}")
    logger.info(f"Test:  {len(test_df)} строк → {config['data_split']['testset_path']}")


if __name__ == "__main__":
    config = load_config("src/config.yaml")
    data_split(config)
