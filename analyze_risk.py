"""Анализ того, как прогноз задержки раскладывается по уровням риска.

Зачем нужен: регрессор предсказывает условное среднее, а распределение
задержки бимодальное (рейсы либо почти без задержки, либо с крупной).
Поэтому прогнозы «сжимаются» к середине и валятся в бакет MEDIUM.

Скрипт показывает это на цифрах и сравнивает варианты выставления уровня:
  1. фиксированные пороги по часам (3 / 12 ч);
  2. квантильные пороги по распределению прогнозов;
  3. вероятностный классификатор model_risk.joblib (текущая логика в main.py).

Скрипт только читает артефакты, ничего не обучает и не меняет.
Запуск:  python analyze_risk.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from load_real_data import (
    HIGH_DELAY_HOURS,
    RISK_HIGH_PROBA,
    RISK_MEDIUM_PROBA,
    add_features,
    load_raw,
    make_features,
)

MEDIUM_THRESHOLD_HOURS = 3.0
PERCENTILES = [5, 25, 50, 75, 90, 95, 99]


def hours_band(hours):
    """Пороги по часам (историческая логика)."""
    return np.where(hours > HIGH_DELAY_HOURS, "HIGH",
                    np.where(hours > MEDIUM_THRESHOLD_HOURS, "MEDIUM", "LOW"))


def proba_band(probability):
    """Пороги по вероятности (текущая логика main.py)."""
    return np.where(probability > RISK_HIGH_PROBA, "HIGH",
                    np.where(probability > RISK_MEDIUM_PROBA, "MEDIUM", "LOW"))


def main():
    df = add_features(load_raw())
    X, _, _ = make_features(df)

    pred = joblib.load("model_delay.joblib").predict(X)
    actual = df["delay_hours"].to_numpy()

    print("=== Распределение прогнозов по часам (пороги 3/12 ч) ===")
    print(pd.Series(hours_band(pred)).value_counts().to_string())
    print(f"std прогнозов: {pred.std():.2f}")

    print("\n=== Распределение факта ===")
    print(pd.Series(hours_band(actual)).value_counts().to_string())
    print(f"std факта:     {actual.std():.2f}")

    print("\n=== Перцентили, ч ===")
    print("прогноз:", np.round(np.percentile(pred, PERCENTILES), 2))
    print("факт:   ", np.round(np.percentile(actual, PERCENTILES), 2))
    print(f"\nдоля факта >12ч:      {(actual > HIGH_DELAY_HOURS).mean():.3f}")
    print(f"доля прогнозов >12ч:  {(pred > HIGH_DELAY_HOURS).mean():.3f}")

    print("\n=== Что на самом деле в предсказанных бакетах ===")
    frame = pd.DataFrame({"pred": pred, "actual": actual})
    frame["pband"] = hours_band(pred)
    print(frame.groupby("pband")["actual"]
          .agg(["count", "mean", "median"]).round(2).to_string())

    print("\n=== Вариант 2: квантильные пороги по прогнозам ===")
    hi_cut = float(np.quantile(pred, 0.90))
    lo_cut = float(np.quantile(pred, 0.25))
    print(f"HIGH = 90-й перцентиль прогнозов = {hi_cut:.2f} ч, "
          f"LOW = 25-й = {lo_cut:.2f} ч")
    flag = pred > hi_cut
    if flag.sum():
        print(f"  precision: {(actual[flag] > HIGH_DELAY_HOURS).mean():.3f}  "
              f"recall: {((actual > HIGH_DELAY_HOURS) & flag).sum() / (actual > HIGH_DELAY_HOURS).sum():.3f}")

    print("\n=== Вариант 3: классификатор риска (текущая логика) ===")
    risk_model = joblib.load("model_risk.joblib")
    probability = risk_model.predict_proba(X)[:, 1]

    print("Распределение бакетов по вероятности "
          f"({RISK_MEDIUM_PROBA} / {RISK_HIGH_PROBA}):")
    print(pd.Series(proba_band(probability)).value_counts().to_string())

    # Качество считаем на тестовой части: классификатор обучен не на ней
    _, X_te, _, y_hours_te = train_test_split(
        X, df["delay_hours"], test_size=0.2, random_state=42
    )
    y_te = (y_hours_te > HIGH_DELAY_HOURS).astype(int)
    proba_te = risk_model.predict_proba(X_te)[:, 1]

    print(f"\nдоля положительного класса в тесте: {y_te.mean():.3f}")
    print(f"ROC-AUC: {roc_auc_score(y_te, proba_te):.3f}")
    print(f"PR-AUC:  {average_precision_score(y_te, proba_te):.3f} "
          f"(бейзлайн = доля класса {y_te.mean():.3f})")
    for threshold in (RISK_MEDIUM_PROBA, 0.5, RISK_HIGH_PROBA):
        selected = proba_te > threshold
        if selected.sum():
            print(f"  порог {threshold:.2f}: "
                  f"precision {(y_te[selected] == 1).mean():.3f}  "
                  f"recall {(y_te[selected] == 1).sum() / (y_te == 1).sum():.3f}  "
                  f"помечено {selected.mean():.3f}")


if __name__ == "__main__":
    main()
