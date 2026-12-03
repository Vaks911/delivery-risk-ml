"""
FastAPI-сервис на двух моделях:
  POST /predict/rate  — прогноз ставки рейса (₽)
  POST /predict/delay — прогноз задержки (ч) + риск-уровень
  POST /predict       — оба прогноза разом
"""
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from load_real_data import add_features, make_features

RATE_MODEL_PATH = "model_rate.joblib"
DELAY_MODEL_PATH = "model_delay.joblib"

# Пороги риска: у негабарита сутки простоя — норма, поэтому планка выше старой
HIGH_THRESHOLD_HOURS = 12.0
MEDIUM_THRESHOLD_HOURS = 3.0

model_rate = None
model_delay = None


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
    global model_rate, model_delay
    model_rate = joblib.load(RATE_MODEL_PATH)
    model_delay = joblib.load(DELAY_MODEL_PATH)
    yield


app = FastAPI(title="Oversize Logistics API", version="2.0", lifespan=lifespan)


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


def risk_level(hours: float) -> str:
    if hours > HIGH_THRESHOLD_HOURS:
        return "HIGH"
    if hours > MEDIUM_THRESHOLD_HOURS:
        return "MEDIUM"
    return "LOW"


@app.get("/health")
def health():
    return {"status": "ok",
            "rate_loaded": model_rate is not None,
            "delay_loaded": model_delay is not None}


@app.post("/predict/rate")
def predict_rate(b: Booking):
    rate = float(model_rate.predict(booking_features(b))[0])
    return {"predicted_rate_rub": round(rate, -2)}


@app.post("/predict/delay")
def predict_delay(b: Booking):
    hours = float(model_delay.predict(booking_features(b))[0])
    return {"predicted_delay_hours": round(hours, 1), "risk_level": risk_level(hours)}


@app.post("/predict")
def predict_both(b: Booking):
    X = booking_features(b)
    rate = float(model_rate.predict(X)[0])
    hours = float(model_delay.predict(X)[0])
    return {"predicted_rate_rub": round(rate, -2),
            "predicted_delay_hours": round(hours, 1),
            "risk_level": risk_level(hours)}
