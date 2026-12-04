"""check_case.py — контрольная точка пайплайна.

Проверяет связку модель_ставки + модель_задержки + модель_риска на
калибровочном кейсе: Воронеж → Мелитополь, 700 км, спецтехника,
13.7 × 2.9 × 3.1, 16.5 т, риск-зона, Снег.

Кейс взят из реального рейса 12.12.2025 (факт: ставка 195 000 ₽,
задержка 4.8 ч). Ожидания: ставка в пределах ±15% от якоря 270 000 ₽,
задержка 4–9 ч, риск LOW/MEDIUM (фактическая задержка рейса была ниже
порога — LOW валиден в hindsight).


Список фичей берётся из обученного артефакта (model_rate.joblib),
а не копируется руками: скрипт не ломается при изменении фичеринга.

Запуск: python check_case.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd

from load_real_data import HIGH_DELAY_HOURS, RISK_HIGH_PROBA, RISK_MEDIUM_PROBA

METRICS_PATH = "metrics.json"

# Сырые значения кейса. Всё, что не числится здесь, заполняется нейтрально:
# числовые фичи — 0.0, категориальные — пустая строка (OneHotEncoder с
# handle_unknown='ignore' выдаст нули — безопасный «неизвестный уровень»).
CASE = {
    "origin": "Воронеж",
    "destination": "Мелитополь",
    "distance_km": 700.0,
    "cargo_type": "спецтехника",
    "length_m": 13.7,
    "width_m": 2.9,
    "height_m": 3.1,
    "cargo_weight_tons": 16.5,
    "is_oversize": 1,
    "risk_zone": 1,
    "weather": "Снег",
    "month": 12,
    "is_winter": 1,
}

# Те же пороги превышений, что в add_features (см. augment_data.py).
EXCESS_THRESHOLDS = {"length_m": 13.6, "width_m": 2.55, "height_m": 3.0}

EXPECTED_RATE = 270_000  # якорь калибровки, ₽


def split_feature_cols(model):
    """Достаёт num/cat колонки из обученного pipeline."""
    pre = model.named_steps["pre"]
    num_cols, cat_cols = [], []
    for name, _, cols in pre.transformers_:
        if name == "num":
            num_cols = list(cols)
        elif name == "cat":
            cat_cols = list(cols)
    return num_cols, cat_cols


def build_case(num_cols, cat_cols):
    """Собирает строку кейса: известные поля — из CASE, производные
    (превышения) — считаем, остальное — нейтральные дефолты."""
    known = dict(CASE)
    for dim, thr in EXCESS_THRESHOLDS.items():
        known[f"{dim.split('_')[0]}_excess_m"] = max(0.0, CASE[dim] - thr)
    if "oversize_category" in num_cols:
        known["oversize_category"] = 1  # длина 13.7 > 13.6, ширина в норме

    x = {}
    for f in num_cols:
        x[f] = float(known.get(f, 0.0))
    for f in cat_cols:
        x[f] = known.get(f, "")
    return pd.DataFrame([x])


def risk_label(proba):
    if proba >= RISK_HIGH_PROBA:
        return "HIGH"
    if proba >= RISK_MEDIUM_PROBA:
        return "MEDIUM"
    return "LOW"


def main():
    models = {
        name: joblib.load(f"model_{name}.joblib") for name in ("rate", "delay", "risk")
    }
    num_cols, cat_cols = split_feature_cols(models["rate"])
    X = build_case(num_cols, cat_cols)

    filled = [c for c in X.columns if X.iloc[0][c] not in (0.0, 0, "")]
    print("Активные фичи кейса:", ", ".join(filled))

    rate = float(models["rate"].predict(X)[0])
    delay = float(models["delay"].predict(X)[0])
    proba = float(models["risk"].predict_proba(X)[0][1])

    correction = 1.0
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            correction = float(json.load(f).get("rate_correction", 1.0))

    print(f"\nСтавка (модель):  {rate:,.0f} ₽  ({rate / 700:,.0f} ₽/км)")
    print(f"Ставка (safety net x{correction:.3f}): {rate * correction:,.0f} ₽")
    print(f"Задержка:         {delay:.1f} ч (порог риска {HIGH_DELAY_HOURS:.0f} ч)")
    print(f"Риск задержки:    {proba:.0%} → {risk_label(proba)}")
    print(
        f"\nОриентир калибровки: {EXPECTED_RATE:,} ₽; "
        f"отклонение модели: {(rate / EXPECTED_RATE - 1) * 100:+.1f}%"
    )


if __name__ == "__main__":
    main()
