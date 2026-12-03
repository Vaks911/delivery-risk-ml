"""
Общие преобразования признаков. Используется и при обучении (train.py),
и в API (main.py), чтобы логика фич совпадала 1-в-1.
Это защита от train/serve skew - одной из самых частых ошибок в ML-сервисах.
"""
import pandas as pd

WEATHER_RISK = {"Clear": 0, "Rain": 1, "Fog": 2, "Snow": 3}
CAT_FEATURES = ["road_type", "time_of_day"]
DROP_COLUMNS = ["weather", "date"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Принимает сырой датафрейм, возвращает датафрейм с фичами для модели."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["is_weekend"] = df["date"].dt.day_of_week.isin([5, 6]).astype(int)
    df["weather_risk_index"] = df["weather"].map(WEATHER_RISK)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    return df
