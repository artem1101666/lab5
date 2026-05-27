import sys
import os
sys.path.append(os.getcwd())

import pandas as pd
import numpy as np
import yaml
import joblib
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from mlflow.models import infer_signature
import mlflow
import mlflow.sklearn

from src.loggers import get_logger


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def eval_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return rmse, mae, r2


def train(config: dict) -> None:
    logger = get_logger("TRAIN")

    df_train = pd.read_csv(config["data_split"]["trainset_path"])
    df_test  = pd.read_csv(config["data_split"]["testset_path"])
    logger.info(f"Train: {df_train.shape}, Test: {df_test.shape}")

    X_train = df_train.drop(columns=["Close"]).values
    y_train = df_train["Close"].values
    X_test  = df_test.drop(columns=["Close"]).values
    y_test  = df_test["Close"].values

    power_trans = PowerTransformer()
    y_train_t = power_trans.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_t  = power_trans.transform(y_test.reshape(-1, 1)).ravel()

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("NKE_DVC_Pipeline")

    with mlflow.start_run(run_name=f"DVC_{config['train']['model_type']}"):

        if config["train"]["model_type"] == "forest":
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model",  RandomForestRegressor(random_state=42, n_jobs=-1)),
            ])
            params = {"model__n_estimators": config["train"]["n_estimators"]}
            logger.info("Модель: RandomForestRegressor")

        elif config["train"]["model_type"] == "extra":
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model",  ExtraTreesRegressor(random_state=42, n_jobs=-1)),
            ])
            params = {"model__n_estimators": config["train"]["n_estimators"]}
            logger.info("Модель: ExtraTreesRegressor")

        else:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model",  SGDRegressor(random_state=42, max_iter=2000)),
            ])
            params = {
                "model__alpha":         config["train"]["alpha"],
                "model__fit_intercept": [True, False],
            }
            logger.info("Модель: SGDRegressor")

        clf = GridSearchCV(pipe, params, cv=config["train"]["cv"],
                           scoring="neg_mean_squared_error", n_jobs=-1)
        clf.fit(X_train, y_train_t)
        best = clf.best_estimator_

        logger.info(f"Лучшие параметры: {clf.best_params_}")

        y_pred_t = best.predict(X_test)
        y_pred   = power_trans.inverse_transform(y_pred_t.reshape(-1, 1)).ravel()
        rmse, mae, r2 = eval_metrics(y_test, y_pred)

        logger.info(f"Test RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.6f}")

        mlflow.log_params(clf.best_params_)
        mlflow.log_param("model_type", config["train"]["model_type"])
        mlflow.log_param("cv_folds",   config["train"]["cv"])
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("r2",   r2)

        signature = infer_signature(X_train, best.predict(X_train))
        mlflow.sklearn.log_model(best, "model", signature=signature)

        os.makedirs(os.path.dirname(config["train"]["model_path"]), exist_ok=True)
        joblib.dump(best,        config["train"]["model_path"])
        joblib.dump(power_trans, config["train"]["power_path"])
        logger.info(f"Модель сохранена: {config['train']['model_path']}")


if __name__ == "__main__":
    config = load_config("src/config.yaml")
    train(config)
