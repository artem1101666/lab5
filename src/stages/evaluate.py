import sys
import os
sys.path.append(os.getcwd())

import json
import numpy as np
import pandas as pd
import yaml
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.loggers import get_logger


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def evaluate(config: dict) -> None:
    logger = get_logger("EVALUATE")

    model       = joblib.load(config["test"]["model_path"])
    power_trans = joblib.load(config["test"]["power_path"])
    logger.info(f"Модель загружена: {config['test']['model_path']}")

    df_test = pd.read_csv(config["test"]["testset_path"])
    X_test  = df_test.drop(columns=["Close"]).values
    y_test  = df_test["Close"].values

    y_pred_t = model.predict(X_test)
    y_pred   = power_trans.inverse_transform(y_pred_t.reshape(-1, 1)).ravel()

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))
    r2   = float(r2_score(y_test, y_pred))
    mape = float(np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100)

    logger.info(f"RMSE : {rmse:.4f}")
    logger.info(f"MAE  : {mae:.4f}")
    logger.info(f"R2   : {r2:.6f}")
    logger.info(f"MAPE : {mape:.2f}%")

    metrics = {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}
    metrics_path = config["test"]["metrics_path"]
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Метрики сохранены: {metrics_path}")

    print("\n" + "="*45)
    print("="*45)
    for k, v in metrics.items():
        print(f"  {k.upper():<6} : {v:.4f}")
    print("="*45)


if __name__ == "__main__":
    config = load_config("src/config.yaml")
    evaluate(config)
