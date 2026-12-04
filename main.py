"""
FastAPI-сервис на трёх моделях:
  POST /predict/rate  — прогноз ставки рейса (₽) + надбавка за категорию негабарита
  POST /predict/delay — прогноз задержки (ч) + вероятность и уровень риска
  POST /predict       — оба прогноза разом

Ставка считается гибридно: базовый прогноз модели умножается на бизнес-надбавку
за категорию негабарита (RATE_SURCHARGE из load_real_data). Модель ставки видит
превышения габаритов слабо, поэтому ступень категории применяем явно — рост
ставки монотонен и объясним.
"""
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from load_real_data import (
    RISK_HIGH_PROBA,
    RISK_MEDIUM_PROBA,
    RATE_SURCHARGE,
    add_features,
    make_features,
)

RATE_MODEL_PATH = "model_rate.joblib"
DELAY_MODEL_PATH = "model_delay.joblib"
RISK_MODEL_PATH = "model_risk.joblib"

model_rate = None
model_delay = None
model_risk = None


class Booking(BaseModel):
    origin: str = "Воронеж"
    destination: str
    distance_km: float = Field(gt=0, description="Расстояние, км")
    cargo_type: str = "прочее"
    length_m: float = Field(gt=0, description="Длина груза, м")
    width_m: float = Field(gt=0, description="Ширина груза, м")
    height_m: float = Field(gt=0, description="Высота груза, м")
    cargo_weight_tons: float = Field(default=20.0, gt=0, description="Вес, т; по умолчанию 20")
    is_oversize: int = 1
    weather: str = Field(default="Ясно", pattern="^(Ясно|Дождь|Снег|Туман)$")
    date: Optional[str] = Field(default=None, description="YYYY-MM-DD; по умолчанию сегодня")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_rate, model_delay, model_risk
    model_rate = joblib.load(RATE_MODEL_PATH)
    model_delay = joblib.load(DELAY_MODEL_PATH)
    model_risk = joblib.load(RISK_MODEL_PATH)
    yield


app = FastAPI(title="Oversize Logistics API", version="3.1", lifespan=lifespan)


def booking_features(b: Booking) -> pd.DataFrame:
    """Собирает одну строку заказа и прогоняет через тот же фиче-инжиниринг,
    что использовался при обучении (load_real_data.py): месяц, сезон,
    превышения габаритов, is_heavy, зона риска — всё считается автоматически."""
    raw = pd.DataFrame([{
        "date": pd.to_datetime(b.date or datetime.now()),
        "origin": b.origin,
        "destination": b.destination,
        "distance_km": b.distance_km,
        "cargo_type": b.cargo_type,
        "length_m": b.length_m,
        "width_m": b.width_m,
        "height_m": b.height_m,
        "is_oversize": b.is_oversize,
        "cargo_weight_tons": b.cargo_weight_tons,
        "weather": b.weather,
    }])
    return make_features(add_features(raw))[0]


def risk_level(probability: float) -> str:
    """Уровень риска выставляется по вероятности классификатора, а не по
    прогнозу часов: регрессор предсказывает условное среднее и «сжимает»
    прогноз к середине диапазона, из-за чего почти всё попадало в MEDIUM."""
    if probability > RISK_HIGH_PROBA:
        return "HIGH"
    if probability > RISK_MEDIUM_PROBA:
        return "MEDIUM"
    return "LOW"


def rate_payload(X: pd.DataFrame) -> dict:
    """Гибридная ставка: базовый прогноз модели + бизнес-надбавка за категорию.

    В ответе показываем обе цифры и множитель — потребителю API видно,
    откуда взялась итоговая сумма."""
    cat = int(X["oversize_category"].iloc[0])
    base = float(model_rate.predict(X)[0])
    rate = round(base * RATE_SURCHARGE[cat], -2)
    return {
        "predicted_rate_rub": round(rate, -2),
        "base_model_rate_rub": round(base, -2),
        "oversize_category": cat,
        "surcharge_percent": int(round((RATE_SURCHARGE[cat] - 1) * 100)),
    }


def predict_delay_payload(b: Booking) -> dict:
    """Часы от регрессора + вероятность риска от классификатора.

    Прогноз часов зажимается снизу нулём: регрессия не ограничена по знаку и
    на части заказов выдаёт отрицательную задержку, что физически бессмысленно
    (потерять меньше нуля времени нельзя). Без зажима в API уходило бы
    "predicted_delay_hours": -0.4.
    """
    X = booking_features(b)
    hours = max(0.0, float(model_delay.predict(X)[0]))
    probability = float(model_risk.predict_proba(X)[0, 1])
    return {
        "predicted_delay_hours": round(hours, 1),
        "risk_probability": round(probability, 3),
        "risk_level": risk_level(probability),
    }


@app.get("/health")
def health():
    return {"status": "ok",
            "rate_loaded": model_rate is not None,
            "delay_loaded": model_delay is not None,
            "risk_loaded": model_risk is not None}


@app.post("/predict/rate")
def predict_rate(b: Booking):
    return rate_payload(booking_features(b))


@app.post("/predict/delay")
def predict_delay(b: Booking):
    return predict_delay_payload(b)


@app.post("/predict")
def predict_both(b: Booking):
    X = booking_features(b)
    payload = rate_payload(X)
    return {**payload, **predict_delay_payload(b)}
