"""
load_real_data.py — загрузка и подготовка реального датасета перевозок негабарита.

Источник: real_logistics_data.csv (5000+ строк, июнь 2025 — ноябрь 2026).
Часть строк — реальные рейсы логиста (is_real_trip=1), остальное — генерация,
откалиброванная по реальным ставкам, простоям и инцидентам.

Схема CSV:
date, origin, destination, distance_km, cargo_type, length_m, width_m, height_m,
is_oversize, cargo_weight_tons, risk_zone, weather, load_wait_hours,
unload_wait_hours, gibdd_stop_hours, customs_stop_hours, rate_rub, delay_hours,
trip_duration_hours, military_escort, road_closure_hours, is_real_trip

Два таргета в одной таблице:
  rate_rub    — ставка рейса (предсказывается на этапе заказа)
  delay_hours — итоговая задержка (простои, ГИБДД, таможня, перекрытия)

Важно про утечку: часы простоя (load/unload/gibdd/customs/closure) известны
только ПОСЛЕ рейса. По умолчанию в фичи они НЕ входят — модель прогнозирует
задержку по тому, что известно при заказе: маршрут, погода, сезон, габариты.
Режим post_fact=True включает их для разборов «что именно ломало рейс».
"""

import pandas as pd
import numpy as np
import functools

CSV_PATH = "real_logistics_data.csv"

# --- Категориальные признаки (фиксированные списки — чтобы энкодинг был стабилен
# --- и на проде не падал на незнакомых значениях) ---
CARGO_TYPES = [
    "спецтехника",
    "домики/блок-модули",
    "металлоконструкции/бочки",
    "ж/б изделия",
    "прочее",
]
WEATHERS = ["Ясно", "Дождь", "Снег", "Туман"]
DESTINATIONS = [
    "Воронеж",
    "Липецк",
    "Рязань",
    "Тамбов",
    "Елец",
    "Старый Оскол",
    "Курск",
    "Белгород",
    "Домодедово",
    "Москва",
    "Казань",
    "Саратов",
    "Ростов-на-Дону",
    "Мелитополь",
    "Луганск",
    "Донецк",
]
RISK_ZONE_CITIES = {"Мелитополь", "Луганск", "Донецк", "Ростов-на-Дону", "Бердянск"}

# --- Пороги риска: единый источник правды для обучения и API ---
# Задержка свыше суток для негабарита — уже авария, а не норма.
HIGH_DELAY_HOURS = 12.0
# Пороги вероятности классификатора (обучен на "задержка > HIGH_DELAY_HOURS").
# Уровень риска выставляется по вероятности, а не по прогнозу часов:
# регрессор предсказывает условное среднее и «сжимает» прогноз к середине.
RISK_MEDIUM_PROBA = 0.3
RISK_HIGH_PROBA = 0.6
# --- Бизнес-надбавка за категорию негабарита: модель + правило ---
# Модель ставки видит превышения габаритов слабо (важность ~0.003), поэтому
# ступень категории применяем явно поверх базового прогноза:
# 1 — разрешение, 2 — машина прикрытия, 3 — ПОДД/сопровождение.
RATE_SURCHARGE = {0: 1.00, 1: 1.00, 2: 1.00, 3: 1.00}


def oversize_category(length_m: float, width_m: float, height_m: float) -> int:
    """0 — в норме, 1/2/3 — отраслевые категории негабарита."""
    cat = 0
    # ширина: 2.55 / 3.5 / 4.0
    if width_m > 4.0:
        cat = 3
    elif width_m > 3.5:
        cat = max(cat, 2)
    elif width_m > 2.55:
        cat = max(cat, 1)
    # высота: 4.0 / 4.5
    if height_m > 4.5:
        cat = max(cat, 2)
    elif height_m > 4.0:
        cat = max(cat, 1)
    # длина: в датасете длина груза, официальная норма — автопоезд 20 м,
    # поэтому используем проектные пороги (груз + типовой трал ~6 м)
    if length_m > 20:
        cat = max(cat, 3)
    elif length_m > 16:
        cat = max(cat, 2)
    elif length_m > 13.6:
        cat = max(cat, 1)
    return cat


def load_raw(path: str = CSV_PATH) -> pd.DataFrame:
    """Читает CSV, приводит типы и даты."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%d.%m.%Y")
    num_cols = [
        "distance_km",
        "length_m",
        "width_m",
        "height_m",
        "is_oversize",
        "cargo_weight_tons",
        "risk_zone",
        "load_wait_hours",
        "unload_wait_hours",
        "gibdd_stop_hours",
        "customs_stop_hours",
        "rate_rub",
        "delay_hours",
        "trip_duration_hours",
        "military_escort",
        "road_closure_hours",
        "is_real_trip",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # Числовые NaN в таргетах и времени — выбрасываем
    df = df.dropna(subset=["rate_rub", "delay_hours", "distance_km"])
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Фиче-инжиниринг. Добавляет признаки, известные на момент заказа."""
    df = df.copy()

    # Календарь
    df["month"] = df["date"].dt.month
    df["dow"] = df["date"].dt.dayofweek
    # Ажиотажные сезоны: декабрь и май (майские) — по опыту логиста
    df["is_peak_season"] = df["month"].isin([12, 5]).astype(int)
    df["is_winter"] = df["month"].isin([12, 1, 2]).astype(int)

    # Превышения габаритов над стандартом (бизнес-приближение):
    # ширина: норма 2.55 м; высота груза на трале: >3.0 м — уже габарит по высоте;
    # длина: платформа ~13.6 м, длиннее — негабарит по длине
    df["width_excess_m"] = (df["width_m"] - 2.55).clip(lower=0)
    df["height_excess_m"] = (df["height_m"] - 3.0).clip(lower=0)
    df["length_excess_m"] = (df["length_m"] - 13.6).clip(lower=0)

    # Тяжеловес: свыше 44 т — отдельное разрешение и своя «лига» ставок
    df["is_heavy"] = (df["cargo_weight_tons"] > 44).astype(int)

    # Категория маршрута по плечу
    df["short_haul"] = (df["distance_km"] <= 50).astype(int)  # город/короткое плечо
    df["long_haul"] = (df["distance_km"] >= 700).astype(int)

    # Отраслевая категория негабарита (0 — в норме, 1/2/3 — ступени)
    df["oversize_category"] = df.apply(
        lambda r: oversize_category(r["length_m"], r["width_m"], r["height_m"]),
        axis=1,
    )

    # Зона риска: по флагу или по направлению (страховка от рассинхрона в данных)
    if "risk_zone" not in df.columns:
        df["risk_zone"] = df["destination"].isin(RISK_ZONE_CITIES).astype(int)
    else:
        df["risk_zone"] = (
            df["risk_zone"]
            .fillna(df["destination"].isin(RISK_ZONE_CITIES).astype(int))
            .astype(int)
        )

    # Обрезка редких категорий к фиксированным спискам (неизвестное -> ближайшее)
    df["cargo_type"] = df["cargo_type"].where(
        df["cargo_type"].isin(CARGO_TYPES), "прочее"
    )
    df["weather"] = df["weather"].where(df["weather"].isin(WEATHERS), "Ясно")
    df["destination"] = df["destination"].where(
        df["destination"].isin(DESTINATIONS), "прочее"
    )
    df["origin"] = df["origin"].where(df["origin"] == "Воронеж", "прочее")

    return df


# Признаки, известные при заказе (для продакшн-прогноза)
BOOKING_NUMERIC = [
    "distance_km",
    "cargo_weight_tons",
    "length_m",
    "width_m",
    "height_m",
    "is_oversize",
    "width_excess_m",
    "height_excess_m",
    "length_excess_m",
    "is_heavy",
    "risk_zone",
    "month",
    "is_peak_season",
    "is_winter",
    "short_haul",
    "long_haul",
]
BOOKING_CATEGORICAL = ["cargo_type", "weather", "destination", "origin"]

# Пост-фактум признаки (для анализа причин, не для продакшн-прогноза)
POST_FACT_NUMERIC = [
    "load_wait_hours",
    "unload_wait_hours",
    "gibdd_stop_hours",
    "customs_stop_hours",
    "military_escort",
    "road_closure_hours",
]


def make_features(df: pd.DataFrame, post_fact: bool = False):
    """Возвращает X (числовые + категориальные) и списки колонок."""
    num = list(BOOKING_NUMERIC)
    if "oversize_category" in df.columns:
        num.append("oversize_category")
    if post_fact:
        num += [c for c in POST_FACT_NUMERIC if c in df.columns]
    X = df[num + BOOKING_CATEGORICAL].copy()
    return X, num, BOOKING_CATEGORICAL


# --- Щит экстраполяции: предупреждение о выходе за обучающий диапазон ---
# Границы НЕ хардкодим: считаем по фактическому CSV при первом вызове и
# кэшируем. После перегенерации данных (augment_data.py) диапазоны
# подстроятся сами — дрейф между щитом и данными исключён по построению.
RANGE_COLS = ["length_m", "width_m", "height_m", "distance_km", "cargo_weight_tons"]
RANGE_MARGIN = 0.05  # 5% запаса: на самой границе не пугаем пользователя
COL_LABEL = {
    "length_m": "длина",
    "width_m": "ширина",
    "height_m": "высота",
    "distance_km": "расстояние",
    "cargo_weight_tons": "вес",
}


@functools.lru_cache(maxsize=1)
def data_ranges():
    """Фактические min/max обучающих данных по ключевым числовым полям."""
    df = load_raw()
    return {c: (float(df[c].min()), float(df[c].max())) for c in RANGE_COLS}


def extrapolation_warnings(length_m, width_m, height_m, distance_km, cargo_weight_tons):
    """Список сообщений о выходе входа заказа за обучающий диапазон.
    Пустой список = прогноз в зоне интерполяции, полный ход."""
    values = {
        "length_m": length_m,
        "width_m": width_m,
        "height_m": height_m,
        "distance_km": distance_km,
        "cargo_weight_tons": cargo_weight_tons,
    }
    msgs = []
    for col, v in values.items():
        lo, hi = data_ranges()[col]
        pad = (hi - lo) * RANGE_MARGIN
        unit = (
            " т"
            if col == "cargo_weight_tons"
            else (" км" if col == "distance_km" else " м")
        )
        if v < lo - pad:
            msgs.append(
                f"{COL_LABEL[col]}: {v:g}{unit} ниже обученного "
                f"диапазона ({lo:.1f}–{hi:.1f}) — прогноз ориентировочный"
            )
        elif v > hi + pad:
            msgs.append(
                f"{COL_LABEL[col]}: {v:g}{unit} выше обученного "
                f"диапазона ({lo:.1f}–{hi:.1f}) — прогноз ориентировочный"
            )
    return msgs
