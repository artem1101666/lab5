
import sys
import os
sys.path.append(os.getcwd())

import pandas as pd
import yaml
from sklearn.preprocessing import OrdinalEncoder
from src.loggers import get_logger


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def clear_data(path: str) -> pd.DataFrame:
    logger = get_logger("CLEAR_DATA")
    df = pd.read_csv(path)
    logger.info(f"Загружено строк: {len(df)}, колонки: {list(df.columns)}")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df["year"]    = df["Date"].dt.year
        df["month"]   = df["Date"].dt.month
        df["day"]     = df["Date"].dt.day
        df["weekday"] = df["Date"].dt.dayofweek
        df = df.drop(columns=["Date"])
        logger.info("Колонка Date разложена на year/month/day/weekday")

    non_num = df.select_dtypes(exclude=["number"]).columns.tolist()
    if non_num:
        df = df.drop(columns=non_num)
        logger.info(f"Удалены нечисловые колонки: {non_num}")

    before = len(df)

    df = df.dropna()

    df = df[df["Close"] > 0]

    df = df[df["Volume"] > 0]

    q99 = df["Volume"].quantile(0.99)
    df = df[df["Volume"] <= q99]

    df = df.reset_index(drop=True)
    logger.info(f"После очистки: {len(df)} строк (удалено {before - len(df)})")
    return df


def featurize(df: pd.DataFrame, config: dict) -> None:
    
    logger = get_logger("FEATURIZE")

    if "High" in df.columns and "Low" in df.columns:
        df["price_range"] = df["High"] - df["Low"]
        logger.info("Признак price_range создан")

    if all(c in df.columns for c in ["Open", "High", "Low", "Close"]):
        df["body_ratio"] = (df["Close"] - df["Open"]) / (df["High"] - df["Low"] + 1e-8)
        logger.info("Признак body_ratio создан")

    if "Volume" in df.columns:
        df["vol_ma5"] = df["Volume"].rolling(window=5, min_periods=1).mean()
        logger.info("Признак vol_ma5 создан")

    if "Close" in df.columns:
        df["close_lag1"] = df["Close"].shift(1).bfill()
        df["close_pct"]  = df["Close"].pct_change().fillna(0)
        logger.info("Признаки close_lag1 и close_pct созданы")

    out_path = config["featurize"]["features_path"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"Итоговый датасет сохранён: {out_path} | shape: {df.shape}")


if __name__ == "__main__":
    config = load_config("src/config.yaml")
    df_clean = clear_data(config["data_load"]["dataset_csv"])
    featurize(df_clean, config)
