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
- После обучения печатает метрики и топ важностей + пишет metrics.json —
  единый источник цифр для README и для сравнения версий модели.
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from load_real_data import add_features, load_raw, make_features

METRICS_PATH = "metrics.json"
MODEL_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=4,
    subsample=0.9, random_state=42,
)
# Единицы для человекочитаемого вывода. Кириллица безопасна в cp1251,
# символ рубля (U+20BD) — нет, из-за чего скрипт падал на Windows-консоли.
UNITS = {"rate_rub": "руб", "delay_hours": "ч"}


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
        ("gb", GradientBoostingRegressor(**MODEL_PARAMS)),
    ])


def feature_importances(model, num_cols, cat_cols):
    """Восстанавливает имена признаков после OneHot."""
    names = list(num_cols)
    enc = model.named_steps["pre"].named_transformers_["cat"]
    names += list(enc.get_feature_names_out(cat_cols))
    imp = model.named_steps["gb"].feature_importances_
    return sorted(zip(names, imp), key=lambda x: -x[1])[:10]


def median_baseline_mae(y_train, y_test):
    """MAE тривиального бейзлайна: всегда предсказываем медиану трейна.
    Без этой планки MAE модели не интерпретируется."""
    return float(mean_absolute_error(y_test, np.full(len(y_test), np.median(y_train))))


def target_stats(y):
    return {
        "median": round(float(y.median()), 1),
        "mean": round(float(y.mean()), 1),
        "p90": round(float(y.quantile(0.9)), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-fact", action="store_true",
                    help="включить часы простоев в фичи задержки (утечка, только для анализа)")
    ap.add_argument("--metrics", default=METRICS_PATH,
                    help=f"куда сохранить метрики (по умолчанию {METRICS_PATH})")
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

        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        base_mae = median_baseline_mae(y_tr, y_te)
        gain = (1 - mae / base_mae) * 100 if base_mae else 0.0
        imp = feature_importances(model, num_cols, cat_cols)

        results[target] = {
            "artifact": fname,
            "mae_test": round(mae, 2),
            "r2_test": round(r2, 3),
            "mae_baseline_median": round(base_mae, 2),
            "mae_improvement_pct": round(gain, 1),
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "target_stats": target_stats(y_te),
            "top_features": [
                {"name": name, "importance": round(float(w), 4)}
                for name, w in imp
            ],
        }

        joblib.dump(model, fname)

        unit = UNITS[target]
        print(f"\n=== {target} -> {fname} ===")
        print(f"MAE: {mae:,.1f} {unit}   R2: {r2:.3f}")
        print(f"Бейзлайн (медиана): MAE {base_mae:,.1f} {unit} "
              f"-> модель лучше на {gain:.1f}%")
        print("Топ-признаки:")
        for name, w in imp:
            print(f"  {name:<28s} {w:.3f}")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "post_fact_features": bool(args.post_fact),
        "model": {
            "type": "sklearn.pipeline.Pipeline",
            "regressor": "GradientBoostingRegressor",
            "params": MODEL_PARAMS,
            "preprocessing": "ColumnTransformer(num=passthrough, "
                             "cat=OneHotEncoder(handle_unknown='ignore'))",
        },
        "targets": results,
    }
    with open(args.metrics, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\nОбе модели сохранены: model_rate.joblib, model_delay.joblib")
    print(f"Метрики записаны в {args.metrics}")


if __name__ == "__main__":
    sys.exit(main())
