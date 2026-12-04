"""
app.py — дружелюбный веб-интерфейс (Gradio) поверх трёх моделей.

Упрощённая форма для заказчика/логиста: маршрут, габариты, вес, флаг
негабарита, погода и дата — всё, что реально влияет на прогноз.
Расстояние подставляется автоматически по медиане датасета, но его можно
переопределить вручную (старые/новые дороги бывают разными).

Ставка считается моделью: после аугментации данных (augment_data.py) градиент
негабарита зашит в сам датасет, и монотонные ограничения в train_real.py
гарантируют отсутствие падений ставки. RATE_SURCHARGE оставлен нейтральным
(passthrough) — механизм надбавки включается одной строкой, если данные
снова разъедутся с реальностью.

Щит экстраполяции (extrapolation_warnings): если вход заказа выходит за
обученный диапазон данных, карточка честно предупреждает «прогноз
ориентировочный». Границы считаются по фактическому CSV и кэшируются.

Запуск локально:   python app.py     ->  http://127.0.0.1:7860
Запуск на хостинге: сервис читает PORT из переменной окружения, слушает
0.0.0.0 — готово к Netrun/Yandex Cloud/любому контейнеру.
"""

import os
from datetime import date

import gradio as gr
import joblib
import pandas as pd

from load_real_data import (
    CARGO_TYPES,
    DESTINATIONS,
    extrapolation_warnings,
    HIGH_DELAY_HOURS,
    RISK_HIGH_PROBA,
    RISK_MEDIUM_PROBA,
    RATE_SURCHARGE,
    WEATHERS,
    add_features,
    make_features,
    oversize_category,
)

# Медианные расстояния Воронеж -> город (из real_logistics_data.csv).
# Вшиты в код, чтобы интерфейсу не требовался CSV при деплое.
MEDIAN_DISTANCE_KM = {
    "Воронеж": 25,
    "Липецк": 130,
    "Рязань": 380,
    "Тамбов": 250,
    "Елец": 140,
    "Старый Оскол": 120,
    "Курск": 210,
    "Белгород": 250,
    "Домодедово": 520,
    "Москва": 520,
    "Казань": 870,
    "Саратов": 480,
    "Ростов-на-Дону": 570,
    "Мелитополь": 700,
    "Луганск": 550,
    "Донецк": 700,
}

# Нормативные габариты для автоперевозки (сверх этого — негабарит)
MAX_LENGTH_M = 13.6
MAX_WIDTH_M = 2.55
MAX_HEIGHT_M = 4.0
HEAVY_TONS = 20.0

model_rate = joblib.load("model_rate.joblib")
model_delay = joblib.load("model_delay.joblib")
model_risk = joblib.load("model_risk.joblib")

RISK_EMOJI = {"LOW": "🟢", "MEDIUM": "🟠", "HIGH": "🔴"}

# Тексты отраслевых категорий негабарита (та же логика, что в load_real_data)
CATEGORY_TEXT = {
    0: "",
    1: "Категория 1 — требуется разрешение",
    2: "Категория 2 — разрешение + машина прикрытия",
    3: "Категория 3 — ПОДД: обследование маршрута, сопровождение ГИБДД",
}


def risk_level(probability: float) -> str:
    if probability > RISK_HIGH_PROBA:
        return "HIGH"
    if probability > RISK_MEDIUM_PROBA:
        return "MEDIUM"
    return "LOW"


def oversize_hint(is_oversize, length_m, width_m, height_m):
    """Сверяет флаг с габаритами, показывает превышения и категорию."""
    overs = []
    if length_m > MAX_LENGTH_M:
        overs.append(f"длина +{length_m - MAX_LENGTH_M:.2f} м")
    if width_m > MAX_WIDTH_M:
        overs.append(f"ширина +{width_m - MAX_WIDTH_M:.2f} м")
    if height_m > MAX_HEIGHT_M:
        overs.append(f"высота +{height_m - MAX_HEIGHT_M:.2f} м")

    cat = oversize_category(length_m, width_m, height_m)
    cat_text = CATEGORY_TEXT.get(cat, "")
    cat_line = f" {cat_text}" if cat_text else ""
    if cat == 3:
        cat_line += (
            ". ⚠️ Кат. 3 — за пределами реальных данных (максимум в реальных "
            "рейсах: ширина 3.8, высота 5.0, длина 15.0 м) — ставка "
            "ориентировочная, ошибка может достигать ±50%"
        )

    flag_on = is_oversize == "Да"
    if overs and not flag_on:
        return (
            f"⚠️ Габариты превышают норму ({'; '.join(overs)}), но флаг «не негабарит». "
            f"Прогноз может быть занижен.{cat_line}"
        )
    if not overs and flag_on:
        return "ℹ️ Флаг негабарита включён, но габариты в пределах нормы — ставка будет с надбавкой."
    if overs:
        return f"📏 Негабарит: {'; '.join(overs)}.{cat_line}"
    return "📏 Габариты в норме"


def predict(
    origin,
    destination,
    distance_km,
    cargo_type,
    length_m,
    width_m,
    height_m,
    cargo_weight_tons,
    is_oversize,
    weather,
    date_str,
):
    raw = pd.DataFrame(
        [
            {
                "date": pd.to_datetime(date_str),
                "origin": origin,
                "destination": destination,
                "distance_km": float(distance_km),
                "cargo_type": cargo_type,
                "length_m": float(length_m),
                "width_m": float(width_m),
                "height_m": float(height_m),
                "is_oversize": 1 if is_oversize == "Да" else 0,
                "cargo_weight_tons": float(cargo_weight_tons),
                "weather": weather,
            }
        ]
    )
    X = make_features(add_features(raw))[0]

    # Гибрид: базовый прогноз модели + бизнес-надбавка за категорию негабарита.
    cat = int(X["oversize_category"].iloc[0])
    base_rate = float(model_rate.predict(X)[0])
    rate = round(base_rate * RATE_SURCHARGE[cat], -2)
    surcharge_pct = int(round((RATE_SURCHARGE[cat] - 1) * 100))

    hours = max(0.0, float(model_delay.predict(X)[0]))
    probability = float(model_risk.predict_proba(X)[0, 1])
    level = risk_level(probability)

    hint = oversize_hint(is_oversize, float(length_m), float(width_m), float(height_m))

    # Щит экстраполяции: выход за обученный диапазон входа заказа
    warn_msgs = extrapolation_warnings(
        float(length_m),
        float(width_m),
        float(height_m),
        float(distance_km),
        float(cargo_weight_tons),
    )
    warn_md = ""
    if warn_msgs:
        warn_md = (
            "\n### \u26a0\ufe0f Зона экстраполяции\n"
            "Прогноз выходит за обученные границы данных:\n"
            + "\n".join(f"- {m}" for m in warn_msgs)
            + "\n\nПрогноз ориентировочный: сверьте с практикой логиста."
        )

    unknown_city_note = ""
    if destination not in DESTINATIONS:
        unknown_city_note = (
            "ℹ️ Город **" + destination + "** вне обучающего списка: модель не знает "
            "его особенностей, прогноз усреднённый. Расстояние проверьте вручную."
        )

    rate_str = f"{int(rate):,}".replace(",", " ")
    base_str = f"{int(round(base_rate, -2)):,}".replace(",", " ")
    surcharge_line = ""
    if surcharge_pct > 0:
        surcharge_line = (
            f"\n📈 Надбавка за категорию {cat}: **+{surcharge_pct}%** "
            f"(базовая ставка модели: {base_str} ₽)"
        )

    md = f"""
## 💰 Ставка: **{rate_str} ₽**
{surcharge_line}

### ⏱ Задержка: **{hours:.1f} ч** сверх графика
{RISK_EMOJI[level]} **Риск: {level}** — вероятность задержки > {HIGH_DELAY_HOURS:.0f} ч: **{probability:.0%}**

{hint}

{unknown_city_note}
{warn_md}
"""
    return md


def fill_distance(destination):
    """Автоподстановка расстояния по медиане датасета."""
    return MEDIAN_DISTANCE_KM.get(destination, 300)


with gr.Blocks(title="Oversize Logistics — калькулятор рейса") as demo:
    gr.Markdown(
        "# 🚛 Калькулятор рейса негабарита\n"
        "Заполните заказ — сервис рассчитает ставку, задержку и риск.\n\n"
        "Дистанция подставится автоматически по медиане датасета — при необходимости поправьте вручную."
    )
    with gr.Row():
        with gr.Column(scale=1):
            origin = gr.Dropdown(["Воронеж"], value="Воронеж", label="Откуда")
            destination = gr.Dropdown(
                DESTINATIONS,
                value="Мелитополь",
                label="Куда",
                allow_custom_value=True,
                info="Можно ввести любой город — но для незнакомых прогноз усреднённый",
            )
            distance = gr.Number(value=700, label="Расстояние, км", precision=0)
            cargo_type = gr.Dropdown(
                CARGO_TYPES, value="спецтехника", label="Тип груза"
            )
            gr.Markdown("### Габариты груза, м")
            length_m = gr.Number(value=13.7, label="Длина", precision=2)
            width_m = gr.Number(value=2.94, label="Ширина", precision=2)
            height_m = gr.Number(value=3.41, label="Высота", precision=2)
            cargo_weight_tons = gr.Number(value=27.0, label="Вес, т", precision=1)
            is_oversize = gr.Radio(["Да", "Нет"], value="Да", label="Негабарит?")
            weather = gr.Dropdown(WEATHERS, value="Ясно", label="Погода")
            date_str = gr.Textbox(
                value=date.today().isoformat(), label="Дата рейса (ГГГГ-ММ-ДД)"
            )
            btn = gr.Button("Рассчитать", variant="primary")
        with gr.Column(scale=1):
            out = gr.Markdown("Заполните заказ и нажмите «Рассчитать»")

    destination.change(fill_distance, inputs=destination, outputs=distance)
    btn.click(
        predict,
        inputs=[
            origin,
            destination,
            distance,
            cargo_type,
            length_m,
            width_m,
            height_m,
            cargo_weight_tons,
            is_oversize,
            weather,
            date_str,
        ],
        outputs=out,
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        ssr_mode=False,
    )
