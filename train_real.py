"""
train_real.py — обучение двух моделей на реальных данных:

  1. model_rate.joblib   — прогноз ставки рейса (rate_rub)
  2. model_delay.joblib  — прогноз задержки (delay_hours)

Особенности:
- CatBoost-подобная стабильность не нужна: используем
  GradientBoostingRegressor + OneHotEncoder в Pipeline (артефакт самодостаточен,
  handle_unknown='ignore' не падает на новых городах/погоде).
- Задержка по умолчанию прогнозируется БЕЗ пост-фактум признаков (утечка!).
  Переключатель --post-fact включает их для отладочного «разбора полётов».
- После обучения печатает метрики и топ важностей — готовые слайды для интервью.
"""

import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from load_real_data import load_raw, add_features, make_features


def build_model(num_cols, cat_cols):
    pre = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             cat_cols),
        ]
    )
    return Pipeline([
        ("pre", pre),
        ("gb", GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            subsample=0.9, random_state=42,
        )),
    ])


def feature_importances(model, num_cols, cat_cols):
    """Восстанавливает имена признаков после OneHot."""
    names = list(num_cols)
    enc = model.named_steps["pre"].named_transformers_["cat"]
    names += list(enc.get_feature_names_out(cat_cols))
    imp = model.named_steps["gb"].feature_importances_
    return sorted(zip(names, imp), key=lambda x: -x[1])[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-fact", action="store_true",
                    help="включить часы простоев в фичи задержки (утечка, только для анализа)")
    args = ap.parse_args()

    df = add_features(load_raw())
    X, num_cols, cat_cols = make_features(df, post_fact=args.post_fact)

    results = {}
    for target, fname in [("rate_rub", "model_rate.joblib"),
                          ("delay_hours", "model_delay.joblib")]:
        y = df[target]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = build_model(num_cols, cat_cols)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        mae = mean_absolute_error(y_te, pred)
        r2 = r2_score(y_te, pred)
        results[target] = (mae, r2)
        joblib.dump(model, fname)

        unit = "₽" if target == "rate_rub" else "ч"
        print(f"\n=== {target} -> {fname} ===")
        print(f"MAE: {mae:,.1f} {unit}   R2: {r2:.3f}")
        print("Топ-признаки:")
        for name, w in feature_importances(model, num_cols, cat_cols):
            print(f"  {name:<28s} {w:.3f}")

    print("\nОбе модели сохранены: model_rate.joblib, model_delay.joblib")


if __name__ == "__main__":
    main()
