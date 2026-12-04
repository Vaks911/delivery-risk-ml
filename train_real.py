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
- Монотонные ограничения для модели ставки (MONO_FEATURES): ставка не может
  падать при росте превышения габаритов. В данных сигнал слабый (важность
  width_excess_m ~0.003), и деревья выучивали локальный шум — отсюда
  инверсия «шире груз — дешевле». В зависимости от версии sklearn ограничение
  живёт либо у классического GradientBoostingRegressor, либо у
  HistGradientBoostingRegressor — класс выбирается адаптивно
  (см. build_regressor), а фактический класс фиксируется в metrics.json.
- Взвешивание строк (REAL_TRIP_WEIGHT): реальные рейсы (is_real_trip=1)
  весят в N раз больше синтетических. Без этого 15 реальных строк (0.17%
  выборки) не влияют на модель, и она систематически завышает ставку
  (симптом: реальный рейс за 270 тыс. предсказывается как 400+ тыс.).
  Переключатели --real-weight и --no-weight — для A/B-сравнения.
- Пишет metrics.json — единый источник цифр для README и сравнения версий.
  Туда же пишется rate_correction — медианное отношение true/pred на
  реальных рейсах; app.py может применить его как safety net.
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.inspection import permutation_importance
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

# --- Вес реальных рейсов (адаптивный) ---
# Реальные строки весят в W раз больше синтетических. Константный вес
# (500) при росте числа реальных рейсов давил весь лосс в 3% строк
# (130 × 500 = 65 000 против 3900 у синтетики — 94% веса в 3% данных,
# модель начинала memorize реальные строки). Адаптивный вес удерживает
# долю реальных строк в суммарном весе лосса на уровне 46% — как при
# исходных 15 строках ×500 — при любом объёме данных.
REAL_TRIP_WEIGHT = 500.0
REAL_WEIGHT_TARGET_SHARE = 0.46


GB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.9,
    random_state=42,
)
# Единицы для человекочитаемого вывода. Кириллица безопасна в cp1251,
# символ рубля (U+20BD) — нет, из-за чего скрипт падал на Windows-консоли.
UNITS = {"rate_rub": "руб", "delay_hours": "ч"}
OPERATING_POINTS = (RISK_MEDIUM_PROBA, 0.5, RISK_HIGH_PROBA)

# --- Монотонные ограничения для модели ставки (часть Б гибрида) ---
# Ставка не может падать при росте превышения габаритов. В данных сигнал
# слабый (важность width_excess_m ~0.003), и деревья выучивали локальный
# шум — отсюда инверсия «шире груз — дешевле». Ограничение делает обратное
# невозможным на уровне алгоритма.
MONO_FEATURES = {
    "length_m",
    "width_m",
    "height_m",
    "distance_km",
    "length_excess_m",
    "width_excess_m",
    "height_excess_m",
    "oversize_category",
}


def compute_sample_weights(df: pd.DataFrame, real_weight: float) -> np.ndarray:
    """Вес строк: реальные рейсы в real_weight раз тяжелее синтетических.

    Если колонки is_real_trip нет (например, обучение на чистой синтетике) —
    все строки получают вес 1.0.
    """
    if "is_real_trip" not in df.columns:
        return np.ones(len(df), dtype=float)
    is_real = df["is_real_trip"].fillna(0).astype(int).values
    return np.where(is_real == 1, float(real_weight), 1.0)


def real_row_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Метрики и correction factor только на реальных рейсах.

    correction = median(true / pred). Если модель систематически завышает
    в 1.5×, correction ≈ 0.67 и после умножения вернёт ставку к реальной.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"n_real": 0, "rate_correction": 1.0}
    mae = float(mean_absolute_error(y_true, y_pred))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = y_true / y_pred
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    correction = float(np.median(ratios)) if len(ratios) else 1.0
    return {
        "n_real": int(len(y_true)),
        "mae_real": round(mae, 2),
        "median_true": round(float(np.median(y_true)), 1),
        "median_pred": round(float(np.median(y_pred)), 1),
        "rate_correction": round(correction, 4),
    }


def build_preprocessor(num_cols, cat_cols):
    """Общая предобработка: числа как есть, категории — в one-hot."""
    return ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def build_regressor(num_cols, cat_cols, monotonic_cst=None):
    """Регрессор. Для ставки можно передать монотонные ограничения
    (+1 на MONO_FEATURES, 0 на остальные фичи).

    Адаптивный выбор класса: если в установленном sklearn параметр
    monotonic_cst есть у классического GradientBoostingRegressor —
    используем его; если удалён (свежие версии), переходим на
    HistGradientBoostingRegressor, где монотонность — штатная фича."""
    pre = build_preprocessor(num_cols, cat_cols)
    if monotonic_cst is None:
        return Pipeline([("pre", pre), ("gb", GradientBoostingRegressor(**GB_PARAMS))])
    try:
        gb = GradientBoostingRegressor(**GB_PARAMS, monotonic_cst=monotonic_cst)
    except TypeError:
        gb = HistGradientBoostingRegressor(
            max_iter=GB_PARAMS["n_estimators"],
            learning_rate=GB_PARAMS["learning_rate"],
            max_depth=GB_PARAMS["max_depth"],
            random_state=GB_PARAMS["random_state"],
            early_stopping=False,
            monotonic_cst=monotonic_cst,
        )
    return Pipeline([("pre", pre), ("gb", gb)])


def build_classifier(num_cols, cat_cols):
    return Pipeline(
        [
            ("pre", build_preprocessor(num_cols, cat_cols)),
            ("gb", GradientBoostingClassifier(**GB_PARAMS)),
        ]
    )


def rate_monotone_vector(X, num_cols, cat_cols):
    """Вектор ограничений по именам колонок ПОСЛЕ one-hot.

    Порядок выдачи ColumnTransformer: сначала num (passthrough),
    затем one-hot. Габаритным фичам — +1 (ставка только растёт), остальным 0.
    """
    pre = build_preprocessor(num_cols, cat_cols)
    pre.fit(X)
    enc = pre.named_transformers_["cat"]
    names = list(num_cols) + list(enc.get_feature_names_out(cat_cols))
    return [1 if n in MONO_FEATURES else 0 for n in names]


def feature_importances(model, num_cols, cat_cols, X=None, y=None):
    """Топ-10 важностей. У GradientBoosting — impurity-важности,
    у HistGradientBoosting атрибута feature_importances_ нет, там
    permutation_importance на переданных X/y (поэтому они обязательны)."""
    names = list(num_cols)
    enc = model.named_steps["pre"].named_transformers_["cat"]
    names += list(enc.get_feature_names_out(cat_cols))
    gb = model.named_steps["gb"]
    if hasattr(gb, "feature_importances_"):
        imp = gb.feature_importances_
    else:
        Xt = model[:-1].transform(X)
        imp = permutation_importance(
            gb, Xt, y, n_repeats=5, random_state=42
        ).importances_mean
    return sorted(zip(names, imp), key=lambda x: -x[1])[:10]


def top_features_payload(model, num_cols, cat_cols, X=None, y=None):
    return [
        {"name": name, "importance": round(float(weight), 4)}
        for name, weight in feature_importances(model, num_cols, cat_cols, X, y)
    ]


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


def train_regressors(X, df, num_cols, cat_cols, weights):
    """Две регрессии: ставка (с монотонными ограничениями) и задержка.

    Обучаются с весами строк (gb__sample_weight): реальные рейсы весят
    REAL_TRIP_WEIGHT раз больше. Метрики считаются как на полном тесте
    (MAE, R²), так и отдельно на реальных тестовых строках — только
    последнее отражает бизнес-качество."""
    results = {}
    is_real = (
        df["is_real_trip"].fillna(0).astype(int).values
        if "is_real_trip" in df.columns
        else np.zeros(len(df), dtype=int)
    )

    for target, fname in [
        ("rate_rub", "model_rate.joblib"),
        ("delay_hours", "model_delay.joblib"),
    ]:
        y = df[target]
        X_tr, X_te, y_tr, y_te, w_tr, w_te, r_tr, r_te = train_test_split(
            X, y, weights, is_real, test_size=0.2, random_state=42
        )

        # Монотонность — только для ставки: у задержки зависимость от
        # габаритов монотонна и так, а лишние ограничения не нужны.
        mono_cst = None
        if target == "rate_rub":
            mono_cst = rate_monotone_vector(X_tr, num_cols, cat_cols)
        model = build_regressor(num_cols, cat_cols, monotonic_cst=mono_cst)
        # В Pipeline параметры шага gb передаются через gb__sample_weight.
        model.fit(X_tr, y_tr, gb__sample_weight=w_tr)
        pred = model.predict(X_te)

        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        base_mae = median_baseline_mae(y_tr, y_te)
        gain = (1 - mae / base_mae) * 100 if base_mae else 0.0

        # Отдельно — MAE на реальных hold-out строках + correction factor.
        # Correction считаем на ПОЛНОМ датасете реальных (не только на тех
        # трёх, что попали в тест): при n=15 тестовый correction слишком шумный.
        real_mask_te = r_te == 1
        real_info_holdout = (
            real_row_metrics(y_te[real_mask_te].values, pred[real_mask_te])
            if real_mask_te.sum() > 0
            else {"n_real": 0, "rate_correction": 1.0}
        )

        if is_real.sum() > 0:
            real_full_metrics = real_row_metrics(
                y.values[is_real == 1],
                model.predict(X[is_real == 1]),
            )
        else:
            real_full_metrics = {"n_real": 0, "rate_correction": 1.0}

        results[target] = {
            "artifact": fname,
            "mae_test": round(mae, 2),
            "r2_test": round(r2, 4),
            "baseline_mae": round(base_mae, 2),
            "improvement_vs_median_pct": round(gain, 1),
            "units": UNITS[target],
            "target_stats": target_stats(y),
            "regressor_class": type(model.named_steps["gb"]).__name__,
            "monotonic_constraints": sorted(MONO_FEATURES) if mono_cst else [],
            "real_holdout": real_info_holdout,
            "real_full": real_full_metrics,
            "top_features": top_features_payload(model, num_cols, cat_cols, X_te, y_te),
        }

        print(
            f"\n=== {target} | MAE={mae:,.0f} {UNITS[target]} | "
            f"R2={r2:.3f} | бейзлайн {base_mae:,.0f} "
            f"(лучше на {gain:.0f}%) ==="
        )
        if real_info_holdout.get("n_real", 0) > 0:
            print(
                f"  hold-out на реальных (n={real_info_holdout['n_real']}): "
                f"MAE={real_info_holdout['mae_real']:,.0f} {UNITS[target]}, "
                f"median true={real_info_holdout['median_true']:,.0f}, "
                f"pred={real_info_holdout['median_pred']:,.0f}"
            )
        if real_full_metrics.get("n_real", 0) > 0:
            print(
                f"  все реальные (n={real_full_metrics['n_real']}): "
                f"correction={real_full_metrics['rate_correction']:.3f} "
                f"(median true/pred)"
            )
        for name, weight in feature_importances(model, num_cols, cat_cols, X_te, y_te)[
            :10
        ]:
            print(f"  {name:35s} {weight:.4f}")
        joblib.dump(model, fname)

    return results


def train_classifier(X, df, num_cols, cat_cols, weights):
    """Классификатор риска: цель — «задержка > HIGH_DELAY_HOURS».

    Обучается с весами строк (реальные рейсы важнее). Метрики считаются
    на нескольких рабочих точках порога вероятности, чтобы выбирать порог
    осознанно, а не по умолчанию 0.5."""
    y_cls = (df["delay_hours"] > HIGH_DELAY_HOURS).astype(int)
    X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(
        X, y_cls, weights, test_size=0.2, random_state=42, stratify=y_cls
    )
    model = build_classifier(num_cols, cat_cols)
    model.fit(X_tr, y_tr, gb__sample_weight=w_tr)
    proba = model.predict_proba(X_te)[:, 1]

    operating = {}
    for thr in OPERATING_POINTS:
        pred = (proba >= thr).astype(int)
        tp = int(((pred == 1) & (y_te == 1)).sum())
        fp = int(((pred == 1) & (y_te == 0)).sum())
        fn = int(((pred == 0) & (y_te == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        operating[f"proba>={thr:.2f}"] = {
            "accuracy": round(float((pred == y_te).mean()), 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
        }

    metrics = {
        "artifact": RISK_ARTIFACT,
        "auc_roc": round(float(roc_auc_score(y_te, proba)), 4),
        "average_precision": round(float(average_precision_score(y_te, proba)), 4),
        "positive_rate": round(float(y_cls.mean()), 4),
        "operating_points": operating,
        "top_features": top_features_payload(model, num_cols, cat_cols),
    }

    print(
        f"\n=== риск (задержка > {HIGH_DELAY_HOURS:.0f} ч) | "
        f"AUC={metrics['auc_roc']:.3f} | AP={metrics['average_precision']:.3f} ==="
    )
    for thr, m in operating.items():
        print(
            f"  порог {thr}: accuracy={m['accuracy']:.3f} "
            f"precision={m['precision']:.3f} recall={m['recall']:.3f}"
        )
    for feat in metrics["top_features"][:10]:
        print(f"  {feat['name']:35s} {feat['importance']:.4f}")
    joblib.dump(model, RISK_ARTIFACT)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Обучение моделей delivery-risk-ml")
    parser.add_argument(
        "--post-fact",
        action="store_true",
        help="включить пост-фактум часы простоя (УТЕЧКА! только для разбора полётов)",
    )
    parser.add_argument(
        "--real-weight",
        type=float,
        default=REAL_TRIP_WEIGHT,
        help=f"вес реальных рейсов относительно синтетических "
        f"(по умолчанию {REAL_TRIP_WEIGHT})",
    )
    parser.add_argument(
        "--no-weight",
        action="store_true",
        help="отключить взвешивание (все строки равны) — для A/B-сравнения",
    )
    args = parser.parse_args()

    print("Загрузка данных...")
    df = load_raw()
    X, num_cols, cat_cols = make_features(add_features(df), post_fact=args.post_fact)

    real_weight = 1.0 if args.no_weight else float(args.real_weight)
    n_real = int((df["is_real_trip"] == 1).sum())
    n_synth = int((df["is_real_trip"] == 0).sum())
    real_weight = min(
        REAL_TRIP_WEIGHT,
        REAL_WEIGHT_TARGET_SHARE
        / (1 - REAL_WEIGHT_TARGET_SHARE)
        * n_synth
        / max(n_real, 1),
    )
    print(f"Вес реальной строки: x{real_weight:.1f} (реальных: {n_real})")
    weights = compute_sample_weights(df, real_weight)

    n_real = int((weights > 1.0).sum())

    print(
        f"Строк: {len(df)}, фичей: {X.shape[1]} "
        f"(пост-фактум: {'ВКЛЮЧЁН — утечка!' if args.post_fact else 'выключен'})"
    )
    print(
        f"Реальных рейсов: {n_real} (вес x{real_weight:g}); "
        f"синтетических: {len(df) - n_real} (вес x1)"
    )

    results = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "post_fact": args.post_fact,
        "rows": int(len(df)),
        "n_real": n_real,
        "n_synthetic": int(len(df) - n_real),
        "real_trip_weight": real_weight,
        "n_features": int(X.shape[1]),
        "monotonic_features": sorted(MONO_FEATURES),
    }
    results.update(train_regressors(X, df, num_cols, cat_cols, weights))
    results["risk"] = train_classifier(X, df, num_cols, cat_cols, weights)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(
        "\nМодели сохранены: model_rate.joblib, model_delay.joblib, "
        "model_risk.joblib"
    )
    print(f"Метрики записаны в {METRICS_PATH}")
    # Подсказка про safety net: rate_correction из metrics.json можно
    # применить в app.py как `base_rate *= rate_correction`, если после
    # взвешивания модель всё ещё систематически смещена.
    rate_corr = results.get("rate_rub", {}).get("real_full", {}).get("rate_correction")
    if rate_corr is not None:
        print(
            f"RATE_CORRECTION (из metrics.json): {rate_corr:.3f} — "
            f"опционально применить в app.py как safety net"
        )


if __name__ == "__main__":
    main()
