"""
train_real.py — обучение трёх моделей на реальных данных:

  1. model_rate.joblib   — прогноз ставки рейса (rate_rub), регрессия
  2. model_delay.joblib  — прогноз задержки (delay_hours), регрессия
  3. model_risk.joblib   — вероятность задержки > 12 ч, классификация

Зачем классификатор риска: распределение задержки бимодальное (рейс либо
едет почти без задержки, либо встаёт надолго). Регрессор предсказывает
условное среднее, поэтому его прогнозы «сжимаются» к середине диапазона и
почти всегда попадают в бакет MEDIUM. Классификатор отдаёт вероятность, и
уровень риска выставляется уже по ней (пороги RISK_*_PROBA).

Особенности:
- Pipeline (ColumnTransformer + OneHotEncoder(handle_unknown='ignore'))
  делает артефакт самодостаточным: энкодер не нужно тащить в прод отдельно.
- Задержка прогнозируется БЕЗ пост-фактум признаков (утечка!).
  Переключатель --post-fact включает их для отладочного «разбора полётов».
- Пишет metrics.json — единый источник цифр для README и сравнения версий.
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from load_real_data import (
    HIGH_DELAY_HOURS,
    RISK_HIGH_PROBA,
    RISK_MEDIUM_PROBA,
    add_features,
    load_raw,
    make_features,
)

METRICS_PATH = "metrics.json"
RISK_ARTIFACT = "model_risk.joblib"
GB_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=4,
    subsample=0.9, random_state=42,
)
# Единицы для человекочитаемого вывода. Кириллица безопасна в cp1251,
# символ рубля (U+20BD) — нет, из-за чего скрипт падал на Windows-консоли.
UNITS = {"rate_rub": "руб", "delay_hours": "ч"}
OPERATING_POINTS = (RISK_MEDIUM_PROBA, 0.5, RISK_HIGH_PROBA)


def build_preprocessor(num_cols, cat_cols):
    """Общая предобработка: числа как есть, категории — в one-hot."""
    return ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         cat_cols),
    ])


def build_regressor(num_cols, cat_cols):
    return Pipeline([
        ("pre", build_preprocessor(num_cols, cat_cols)),
        ("gb", GradientBoostingRegressor(**GB_PARAMS)),
    ])


def build_classifier(num_cols, cat_cols):
    return Pipeline([
        ("pre", build_preprocessor(num_cols, cat_cols)),
        ("gb", GradientBoostingClassifier(**GB_PARAMS)),
    ])


def feature_importances(model, num_cols, cat_cols):
    """Восстанавливает имена признаков после OneHot."""
    names = list(num_cols)
    enc = model.named_steps["pre"].named_transformers_["cat"]
    names += list(enc.get_feature_names_out(cat_cols))
    imp = model.named_steps["gb"].feature_importances_
    return sorted(zip(names, imp), key=lambda x: -x[1])[:10]


def top_features_payload(model, num_cols, cat_cols):
    return [
        {"name": name, "importance": round(float(weight), 4)}
        for name, weight in feature_importances(model, num_cols, cat_cols)
    ]


def median_baseline_mae(y_train, y_test):
    """MAE тривиального бейзлайна: всегда предсказываем медиану трейна.
    Без этой планки MAE модели не интерпретируется."""
    return float(mean_absolute_error(
        y_test, np.full(len(y_test), np.median(y_train))
    ))


def target_stats(y):
    return {
        "median": round(float(y.median()), 1),
        "mean": round(float(y.mean()), 1),
        "p90": round(float(y.quantile(0.9)), 1),
    }


def train_regressors(X, df, num_cols, cat_cols):
    """Две регрессии: ставка и задержка в часах."""
    results = {}
    for target, fname in [("rate_rub", "model_rate.joblib"),
                          ("delay_hours", "model_delay.joblib")]:
        y = df[target]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = build_regressor(num_cols, cat_cols)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)

        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        base_mae = median_baseline_mae(y_tr, y_te)
        gain = (1 - mae / base_mae) * 100 if base_mae else 0.0

        results[target] = {
            "artifact": fname,
            "mae_test": round(mae, 2),
            "r2_test": round(r2, 3),
            "mae_baseline_median": round(base_mae, 2),
            "mae_improvement_pct": round(gain, 1),
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "target_stats": target_stats(y_te),
            "top_features": top_features_payload(model, num_cols, cat_cols),
        }

        joblib.dump(model, fname)

        unit = UNITS[target]
        print(f"\n=== {target} -> {fname} ===")
        print(f"MAE: {mae:,.1f} {unit}   R2: {r2:.3f}")
        print(f"Бейзлайн (медиана): MAE {base_mae:,.1f} {unit} "
              f"-> модель лучше на {gain:.1f}%")
        print("Топ-признаки:")
        for name, weight in feature_importances(model, num_cols, cat_cols):
            print(f"  {name:<28s} {weight:.3f}")

    return results


def train_risk_classifier(X, df, num_cols, cat_cols):
    """Классификатор «задержка > HIGH_DELAY_HOURS»: отдаёт вероятность риска.

    Для бимодального таргета это честнее регрессии: ROC-AUC и PR-AUC
    показывают, насколько модель умеет ранжировать проблемные рейсы.
    """
    y = (df["delay_hours"] > HIGH_DELAY_HOURS).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = build_classifier(num_cols, cat_cols)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]

    roc_auc = float(roc_auc_score(y_te, proba))
    pr_auc = float(average_precision_score(y_te, proba))
    baseline = float(y_te.mean())

    operating_points = []
    for threshold in OPERATING_POINTS:
        selected = proba > threshold
        if selected.sum():
            operating_points.append({
                "threshold": threshold,
                "precision": round(float((y_te[selected] == 1).mean()), 3),
                "recall": round(float(
                    (y_te[selected] == 1).sum() / (y_te == 1).sum()
                ), 3),
                "flagged_share": round(float(selected.mean()), 3),
            })

    result = {
        "artifact": RISK_ARTIFACT,
        "target": f"delay_hours > {HIGH_DELAY_HOURS}",
        "roc_auc": round(roc_auc, 3),
        "pr_auc": round(pr_auc, 3),
        "pr_auc_baseline": round(baseline, 3),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "positive_rate_test": round(baseline, 3),
        "operating_points": operating_points,
        "top_features": top_features_payload(model, num_cols, cat_cols),
    }

    joblib.dump(model, RISK_ARTIFACT)

    print(f"\n=== risk (delay > {HIGH_DELAY_HOURS} ч) -> {RISK_ARTIFACT} ===")
    print(f"ROC-AUC: {roc_auc:.3f}   PR-AUC: {pr_auc:.3f} "
          f"(бейзлайн = доля класса {baseline:.3f})")
    print("Рабочие точки:")
    for point in operating_points:
        print(f"  порог {point['threshold']:.2f}: "
              f"precision {point['precision']:.3f}  "
              f"recall {point['recall']:.3f}  "
              f"помечено {point['flagged_share']:.3f}")
    print("Топ-признаки:")
    for item in result["top_features"]:
        print(f"  {item['name']:<28s} {item['importance']:.3f}")

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-fact", action="store_true",
                    help="включить часы простоев в фичи задержки (утечка, только для анализа)")
    ap.add_argument("--metrics", default=METRICS_PATH,
                    help=f"куда сохранить метрики (по умолчанию {METRICS_PATH})")
    args = ap.parse_args()

    df = add_features(load_raw())
    X, num_cols, cat_cols = make_features(df, post_fact=args.post_fact)

    targets = train_regressors(X, df, num_cols, cat_cols)
    risk = train_risk_classifier(X, df, num_cols, cat_cols)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "post_fact_features": bool(args.post_fact),
        "model": {
            "type": "sklearn.pipeline.Pipeline",
            "regressor": "GradientBoostingRegressor",
            "classifier": "GradientBoostingClassifier",
            "params": GB_PARAMS,
            "preprocessing": "ColumnTransformer(num=passthrough, "
                             "cat=OneHotEncoder(handle_unknown='ignore'))",
        },
        "risk_thresholds": {
            "high_delay_hours": HIGH_DELAY_HOURS,
            "proba_medium": RISK_MEDIUM_PROBA,
            "proba_high": RISK_HIGH_PROBA,
        },
        "targets": targets,
        "risk_classifier": risk,
    }
    with open(args.metrics, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\nМодели сохранены: model_rate.joblib, model_delay.joblib, "
          f"{RISK_ARTIFACT}")
    print(f"Метрики записаны в {args.metrics}")


if __name__ == "__main__":
    sys.exit(main())
