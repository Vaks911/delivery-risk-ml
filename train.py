"""
Шаги 3-4. Обучение CatBoost с фиченжинирингом и сохранением артефактов.
"""
import json
import os
import joblib
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from src.features import build_features, CAT_FEATURES, DROP_COLUMNS

CSV_PATH = "data/logistics_data.csv"
MODEL_PATH = "models/delivery_model.pkl"
METRICS_PATH = "models/metrics.json"


def main():
    df = pd.read_csv(CSV_PATH)
    print(f"Загружено строк: {len(df)}")
    print("Пропуски по колонкам:\n", df.isna().sum())
    print(df.describe())

    df = build_features(df)

    X = df.drop(columns=["delay_hours"])
    y = df["delay_hours"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function="MAE",
        random_seed=42,
        verbose=100,
        early_stopping_rounds=50,
    )
    model.fit(X_train, y_train, cat_features=CAT_FEATURES, eval_set=(X_test, y_test))

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"MAE на тесте: {mae:.2f} часов")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({"mae_test": round(mae, 3), "n_train": len(X_train), "n_test": len(X_test)}, f, indent=2)

    for name, imp in sorted(zip(X.columns, model.get_feature_importance()), key=lambda p: -p[1]):
        print(f"  {name}: {imp:.1f}")


if __name__ == "__main__":
    main()
