"""
Шаг 2. Симуляция логов заказов. Нет реального датасета - синтезируем его
с осмысленной бизнес-логикой и шумом, чтобы задача была похожа на боевую.
"""
import numpy as np
import pandas as pd
import os

N_ROWS = 5000
rng = np.random.default_rng(42)

def generate(n: int = N_ROWS) -> pd.DataFrame:
    df = pd.DataFrame({
        "distance_km": rng.integers(50, 3000, n),
        "weather": rng.choice(["Clear", "Rain", "Snow", "Fog"], n, p=[0.55, 0.2, 0.15, 0.1]),
        "road_type": rng.choice(["Трасса", "Город", "Деревня"], n, p=[0.5, 0.3, 0.2]),
        "time_of_day": rng.choice(["Утро", "День", "Ночь"], n, p=[0.3, 0.45, 0.25]),
        "cargo_weight_tons": np.round(rng.uniform(0.5, 20, n), 1),
        "gibdd_activity": rng.integers(1, 11, n),
        "date": rng.choice(pd.date_range("2025-01-01", periods=365), n),
    })

    weather_penalty = df["weather"].map({"Clear": 0.0, "Rain": 1.5, "Fog": 1.0, "Snow": 3.0})
    road_penalty = df["road_type"].map({"Трасса": 0.0, "Город": 1.0, "Деревня": 2.0})
    tod_penalty = df["time_of_day"].map({"Утро": 0.5, "День": 0.0, "Ночь": 1.5})

    df["delay_hours"] = (
        df["distance_km"] / 100 * 0.3
        + weather_penalty
        + road_penalty
        + tod_penalty
        + df["cargo_weight_tons"] * 0.05
        + df["gibdd_activity"] * 0.2
        + df["date"].dt.day_of_week.isin([5, 6]) * 1.0
        + rng.normal(0, 0.8, n)          # шум
    ).clip(lower=0).round(2)
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv("data/logistics_data.csv", index=False)
    print(f"Сохранено {len(df)} строк в data/logistics_data.csv")
    print(df.head())
    print(df["delay_hours"].describe())
