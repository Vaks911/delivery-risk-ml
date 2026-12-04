"""
augment_data.py — дозаполнение датасета негабаритным хвостом.

История калибровки (важно для README):
- v1: ступени вручную (x1.15/x1.30/x1.45) — кейс 362 тыс. при реальных 270.
- v3: премия по флагу is_real_trip=1 — чистый шум по 15 строкам, кейс 406 тыс.
- v4: единая база кат. 0 — у негабарита своя большая фикс-часть, провал.
- v5: своя прямая на категорию — фит неустойчив при узком диапазоне плеч.
- v7: якоря реальных рейсов (REAL_ANCHORS): прямая проводится ЧЕРЕЗ
  реальную точку. Контрольные точки печатаются при запуске.
- v8 (текущая): плечо синтетики равномерно по 60–900 км, донор — ближайший
  по расстоянию. Без этого модель не видела негабарит на длинных плечах:
  доноры кат. 0 сидят на медиане ~200 км, синтетика наследовала короткие
  плечи (симптом: 731–769 ₽/км на 550 км, кейс 402–423 тыс. вместо 270).
  --force восстанавливает чистый CSV из бэкапа — хвост не накапливается.

Запуск:
    python augment_data.py            # дозаполнить (если хвоста ещё нет)
    python augment_data.py --force    # перезаписать хвост заново
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd

from load_real_data import (
    CSV_PATH,
    DESTINATIONS,
    oversize_category,
)

BACKUP_PATH = "real_logistics_data_backup.csv"

# Сколько строк каждой категории добавить.
N_ADD = {1: 1200, 2: 1200, 3: 1500}

# Реальные якоря (подтверждены логистом): (категория, расстояние) -> ставка.
# Прямая категории проводится ЧЕРЕЗ якорь: точка 1 — медиана данных,
# точка 2 — якорь. Данные говорят, где данные живут; якорь — где реальность.
REAL_ANCHORS = {(1, 550.0): 270_000.0, (2, 600.0): 270_000.0}

# Запасные прямые (A — фикс. часть, B — за км): если строк категории < MIN_ROWS.
DEFAULT_LINEAR = {1: (96_000.0, 316.0), 2: (80_000.0, 310.0)}
MIN_ROWS = 30

# Диапазон плеч синтетики: равномерно по всему, а не как у доноров.
D_MIN_KM, D_MAX_KM = 60.0, 900.0

DELAY_SCALE = {1: 1.00, 2: 1.15, 3: 1.35}
MIN_DELAY_HOURS, JITTER_MAX_HOURS = (
    0.5,
    1.0,
)  # синтетический рейс не бывает без потерь времени

EXCESS_RATE = {"width_m": 0.06, "height_m": 0.04, "length_m": 0.02}
EXCESS_APPLY_CATS = {3}

DIM_RANGES = {
    1: {"width_m": (2.60, 3.45), "height_m": (4.05, 4.45), "length_m": (14.0, 15.8)},
    2: {"width_m": (3.55, 3.95), "height_m": (4.55, 5.20), "length_m": (16.5, 19.8)},
    3: {"width_m": (4.10, 6.50), "height_m": (5.25, 5.50), "length_m": (20.5, 25.0)},
}
NEUTRAL = {"width_m": 2.5, "height_m": 3.8, "length_m": 12.0}
WEIGHT_STATS = {1: (26.0, 5.0), 2: (31.0, 6.0), 3: (38.0, 8.0)}


def load_current():
    """Читает CSV напрямую (без add_features: дата тут не нужна)."""
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%d.%m.%Y", errors="coerce")
    for c in ["rate_rub", "delay_hours", "distance_km"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["rate_rub", "delay_hours", "distance_km"])


def with_categories(df):
    cats = [
        oversize_category(l, w, h)
        for l, w, h in zip(df["length_m"], df["width_m"], df["height_m"])
    ]
    return df.assign(oversize_category=cats)


def print_summary(df, title):
    d = with_categories(df)
    g = d.groupby("oversize_category").agg(
        рейсов=("rate_rub", "size"),
        медианная_ставка=("rate_rub", "median"),
        max_ширина=("width_m", "max"),
    )
    print(title)
    print(g.to_string())


def calibration(df):
    """v8: прямая rate = A_cat + B_cat*dist на каждую категорию.

    Если у категории есть якорь в REAL_ANCHORS — прямая проводится ЧЕРЕЗ
    него: точка 1 — медиана данных категории, точка 2 — якорь. Наклон
    зажат в [150, 600]; если двухточечный наклон вышел за границы —
    берём наклон базы B0 и проводим прямую через якорь.
    Если якоря нет — обычный фит по строкам, но при узком диапазоне плеч
    (IQR < 150 км) наклон ненадёжен: берём B0 и мерим только фикс-часть.
    Кат. 3 в данных нет — наследуем прямую кат. 2 с фикс-частью x1.3."""
    lines, counts = {}, {}
    sub0 = df[df["oversize_category"] == 0]
    counts[0] = int(len(sub0))
    B0, A0 = np.polyfit(sub0["distance_km"], sub0["rate_rub"], 1)
    B0 = float(np.clip(B0, 150.0, 600.0))
    A0 = float(np.clip(A0, 0.0, 250_000.0))
    lines[0] = (A0, B0)

    w_med = float(sub0["cargo_weight_tons"].median())
    resid = sub0["rate_rub"] / (A0 + B0 * sub0["distance_km"])
    s = float(np.polyfit(sub0["cargo_weight_tons"] - w_med, resid - 1.0, 1)[0])
    s = float(np.clip(s, 0.0, 0.02))

    for cat in (1, 2, 3):
        sub = df[df["oversize_category"] == cat]
        counts[cat] = int(len(sub))
        anchor = next(((d, r) for (c, d), r in REAL_ANCHORS.items() if c == cat), None)
        if anchor is not None:
            d_a, r_a = anchor
            d_med = float(sub["distance_km"].median()) if len(sub) else d_a
            r_med = float(sub["rate_rub"].median()) if len(sub) else r_a
            if len(sub) >= MIN_ROWS and d_a - d_med > 60:
                B_cat = (r_a - r_med) / (d_a - d_med)
            else:
                B_cat = B0
            if not (150.0 <= B_cat <= 600.0):
                B_cat, A_cat = B0, r_a - B0 * d_a
            else:
                A_cat = r_a - B_cat * d_a
            A_cat = float(np.clip(A_cat, 0.0, 250_000.0))
        elif len(sub) >= MIN_ROWS:
            iqr = sub["distance_km"].quantile(0.75) - sub["distance_km"].quantile(0.25)
            B_cat, A_cat = np.polyfit(sub["distance_km"], sub["rate_rub"], 1)
            if iqr < 150:
                B_cat, A_cat = B0, float(
                    (sub["rate_rub"] - B0 * sub["distance_km"]).median()
                )
            B_cat = float(np.clip(B_cat, 150.0, 600.0))
            A_cat = float(np.clip(A_cat, 0.0, 250_000.0))
        else:
            A2, B2 = lines.get(2, (80_000.0, 310.0))
            A_cat, B_cat = A2 * 1.30, B2
        lines[cat] = (float(A_cat), float(B_cat))

    print("Прямые по категориям (rate = A + B*dist), контрольные точки:")
    for cat in sorted(lines):
        A, B = lines[cat]
        pts = "  ".join(
            f"{int(d)}км->{(A + B * d) / 1000:,.0f}k" for d in (200, 400, 600)
        )
        print(
            f"  кат {cat}: n={counts.get(cat, 0):>5}, "
            f"A={A:>9,.0f}, B={B:5.1f} | {pts}"
        )
    return lines, s, w_med, counts


def sample_dimensions(cat, rng):
    """Габариты одной строки категории cat: одна размерность «водит» в
    категорию, остальные — в пределах нормы. Проверяем через саму
    oversize_category: источник правды один с обучением."""
    for _ in range(50):
        dims = dict(NEUTRAL)
        driver = rng.choice(list(DIM_RANGES[cat]))
        lo, hi = DIM_RANGES[cat][driver]
        dims[driver] = float(rng.uniform(lo, hi))
        if (
            oversize_category(dims["length_m"], dims["width_m"], dims["height_m"])
            == cat
        ):
            return dims
    dims = dict(NEUTRAL)
    lo, hi = DIM_RANGES[cat]["width_m"]
    dims["width_m"] = float((lo + hi) / 2)
    return dims


def build_augmented(df, seed=42):
    rng = np.random.default_rng(seed)
    lines, s, w_med, counts = calibration(df)

    # Доноры: только знакомые модели направления — для метаданных рейса.
    donors = df[
        (df["oversize_category"] == 0) & (df["destination"].isin(DESTINATIONS))
    ].copy()
    if len(donors) < 50:
        donors = df[df["destination"].isin(DESTINATIONS)].copy()

    # Плечо синтетики НЕ берём у донора: доноры кат. 0 сидят на медиане
    # ~200 км, и модель переносила пер-км коротких плеч на длинные
    # (симптом: 731 ₽/км на 550 км, кейс 402 тыс. вместо 270). Плечо
    # равномерно по всему диапазону, донор — ближайший по расстоянию,
    # чтобы маршрут/погода/простои оставались согласованными с плечом.
    donor_d = donors["distance_km"].values

    stop_cols = [
        "load_wait_hours",
        "unload_wait_hours",
        "gibdd_stop_hours",
        "customs_stop_hours",
        "road_closure_hours",
    ]

    dmin, dmax = df["date"].min(), df["date"].max()
    span_days = max((dmax - dmin).days, 1)

    rows = []
    for cat, n in N_ADD.items():
        for _ in range(n):
            d = float(rng.uniform(D_MIN_KM, D_MAX_KM))
            donor = donors.iloc[int(np.abs(donor_d - d).argmin())]
            dims = sample_dimensions(cat, rng)
            weight = float(np.clip(rng.normal(*WEIGHT_STATS[cat]), 8.0, 75.0))

            # Для кат. 3 — ступень + непрерывный рост от превышений
            # (те же пороги, что в add_features: 2.55 / 3.0 / 13.6).
            excess_mult = 1.0
            if cat in EXCESS_APPLY_CATS:
                w_ex = max(0.0, dims["width_m"] - 2.55)
                h_ex = max(0.0, dims["height_m"] - 3.0)
                l_ex = max(0.0, dims["length_m"] - 13.6)
                excess_mult = (
                    1.0
                    + EXCESS_RATE["width_m"] * w_ex
                    + EXCESS_RATE["height_m"] * h_ex
                    + EXCESS_RATE["length_m"] * l_ex
                )

            A, B = lines[cat]
            rate = A + B * d
            rate *= 1.0 + s * (weight - w_med)
            rate *= excess_mult
            rate = float(
                np.clip(rng.lognormal(np.log(max(rate, 1.0)), 0.08), 5000.0, None)
            )
            rate = round(rate / 1000) * 1000

            # Задержка: генерируем из признаков строки, а не случайным
            # выбором из донорского пула. Прежний бутстрап делал задержку
            # независимой от погоды/риска/плеча — на такой синтетике модель
            # не выучивает связь (симптом: R2=-0.08, AUC риска 0.515).
            snow = 1 if donor["weather"] == "Снег" else 0
            rain = 1 if donor["weather"] == "Дождь" else 0
            delay0 = (
                rng.uniform(0.5, 3.0)
                + 4.0 * snow
                + 2.0 * rain
                + float(donor["risk_zone"]) * rng.uniform(2.0, 8.0)
                + d / 300.0 * rng.uniform(0.0, 1.0)
                + weight / 40.0
            )
            delay = float(
                np.clip(
                    delay0 * DELAY_SCALE[cat] * float(rng.lognormal(0.0, 0.5)),
                    MIN_DELAY_HOURS,
                    60.0,
                )
            )
            scale = min(delay / delay0, 3.0) if delay0 > 0 else DELAY_SCALE[cat]

            row = {
                "date": (
                    dmin + pd.Timedelta(days=int(rng.integers(0, span_days)))
                ).strftime("%d.%m.%Y"),
                "origin": donor["origin"],
                "destination": donor["destination"],
                "distance_km": round(d, 0),
                "cargo_type": donor["cargo_type"],
                "length_m": round(dims["length_m"], 2),
                "width_m": round(dims["width_m"], 2),
                "height_m": round(dims["height_m"], 2),
                "is_oversize": 1,
                "cargo_weight_tons": round(weight, 1),
                "risk_zone": donor["risk_zone"],
                "weather": donor["weather"],
                **{c: round(max(0.0, float(donor[c]) * scale), 2) for c in stop_cols},
                "rate_rub": float(rate),
                "delay_hours": round(delay, 2),
                "trip_duration_hours": round(
                    max(
                        1.0,
                        float(donor["trip_duration_hours"])
                        - float(donor["delay_hours"])
                        + delay,
                    ),
                    2,
                ),
                "military_escort": int(donor["military_escort"]) if cat == 3 else 0,
                "is_real_trip": 0,
            }
            rows.append(row)

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Дозаполнение негабаритным хвостом")
    ap.add_argument(
        "--force",
        action="store_true",
        help="перезаписать хвост заново (старый удаляется)",
    )
    args = ap.parse_args()

    # Чистый исходник храним в бэкапе: с ним --force не накапливает хвост.
    if not os.path.exists(BACKUP_PATH):
        shutil.copyfile(CSV_PATH, BACKUP_PATH)
        print(f"Бэкап исходного CSV: {BACKUP_PATH}")

    n_backup = len(pd.read_csv(BACKUP_PATH))
    n_current = len(pd.read_csv(CSV_PATH))
    if n_current > n_backup and not args.force:
        print(
            f"Хвост уже есть (+{n_current - n_backup} строк). "
            f"Для перегенерации: python augment_data.py --force"
        )
        return
    if args.force:
        shutil.copyfile(BACKUP_PATH, CSV_PATH)
        print("Восстановлен чистый CSV из бэкапа (старый хвост удалён)")

    df = load_current()
    print_summary(df, "--- ДО дозаполнения ---")

    tail = build_augmented(with_categories(df))
    out = pd.concat([df, tail], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], format="mixed", dayfirst=True)
    out["date"] = out["date"].dt.strftime("%d.%m.%Y")
    out.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    print_summary(out, "--- ПОСЛЕ дозаполнения ---")
    print(f"Добавлено строк: {len(tail)}; всего теперь: {len(out)}.")


if __name__ == "__main__":
    main()
