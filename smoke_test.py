"""Смоук-тест API без внешних зависимостей (pytest/httpx не нужны).

Поднимает приложение в фоновом потоке, дёргает все эндпоинты и проверяет
контракт ответа: наличие полей, типы, допустимые значения. Это дешёвая
защита от «модель загрузилась, но фичи разъехались».

Отдельно проверяется регрессионный кейс NEGATIVE_PREDICTION_BOOKING:
на нём регрессия задержки выдавала отрицательное значение (−0.42 ч).
Прогноз обязан быть зажат в ноль, иначе в API уходит бессмысленный ответ.

Запуск:  python smoke_test.py
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

import uvicorn

from main import app

HOST = "127.0.0.1"
PORT = 8010
BASE_URL = f"http://{HOST}:{PORT}"
RISK_LEVELS = {"LOW", "MEDIUM", "HIGH"}

# Негабаритный рейс: длиннее платформы, шире и выше нормы, дождь
BOOKING = {
    "origin": "Воронеж",
    "destination": "Москва",
    "distance_km": 520.0,
    "cargo_type": "спецтехника",
    "length_m": 14.2,
    "width_m": 3.1,
    "height_m": 3.4,
    "cargo_weight_tons": 38.0,
    "is_oversize": 1,
    "weather": "Дождь",
    "date": "2026-06-15",
}

# Короткое плечо без негабарита: регрессия давала здесь −0.42 ч
NEGATIVE_PREDICTION_BOOKING = {
    "origin": "Воронеж",
    "destination": "Старый Оскол",
    "distance_km": 120.0,
    "cargo_type": "спецтехника",
    "length_m": 9.01,
    "width_m": 2.48,
    "height_m": 2.89,
    "cargo_weight_tons": 30.0,
    "is_oversize": 0,
    "weather": "Ясно",
    "date": "2025-07-16",
}


def request(path, payload=None):
    """GET без тела / POST с JSON. Возвращает (status, распарсенный ответ)."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def check_health(body):
    errors = []
    if body.get("status") != "ok":
        errors.append("status != ok")
    for key in ("rate_loaded", "delay_loaded", "risk_loaded"):
        if body.get(key) is not True:
            errors.append(f"{key} != True")
    return errors


def check_rate(body):
    errors = []
    value = body.get("predicted_rate_rub")
    if not isinstance(value, (int, float)) or value <= 0:
        errors.append(f"predicted_rate_rub невалидно: {value!r}")
    return errors


def check_delay(body):
    errors = []
    hours = body.get("predicted_delay_hours")
    probability = body.get("risk_probability")
    level = body.get("risk_level")
    if not isinstance(hours, (int, float)):
        errors.append(f"predicted_delay_hours не число: {hours!r}")
    elif hours < 0:
        # Задержка не может быть отрицательной: регрессия зажимается в ноль
        errors.append(f"predicted_delay_hours отрицательный: {hours!r}")
    if not isinstance(probability, (int, float)) or not 0.0 <= probability <= 1.0:
        errors.append(f"risk_probability вне [0, 1]: {probability!r}")
    if level not in RISK_LEVELS:
        errors.append(f"risk_level недопустим: {level!r}")
    return errors


def check_both(body):
    return check_rate(body) + check_delay(body)


def main() -> int:
    server = uvicorn.Server(
        uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Ждём готовности вместо фиксированного sleep
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)

    checks = [
        ("GET  /health", lambda: request("/health"), check_health),
        ("POST /predict/rate", lambda: request("/predict/rate", BOOKING), check_rate),
        ("POST /predict/delay", lambda: request("/predict/delay", BOOKING), check_delay),
        ("POST /predict", lambda: request("/predict", BOOKING), check_both),
        ("POST /predict/delay (неотрицательный прогноз)",
         lambda: request("/predict/delay", NEGATIVE_PREDICTION_BOOKING),
         check_delay),
    ]

    failures = []
    for name, call, validate in checks:
        try:
            status, body = call()
            if status != 200:
                print(f"FAIL {name} -> HTTP {status}")
                failures.append(name)
                continue
            errors = validate(body)
            if errors:
                print(f"FAIL {name} -> {json.dumps(body, ensure_ascii=False)}")
                for error in errors:
                    print(f"     ! {error}")
                failures.append(name)
            else:
                print(f"OK   {name} -> {json.dumps(body, ensure_ascii=False)}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            print(f"FAIL {name} -> HTTP {exc.code}: {detail}")
            failures.append(name)
        except Exception as exc:  # noqa: BLE001 - смоук-тест должен всё поймать
            print(f"FAIL {name} -> {exc!r}")
            failures.append(name)

    server.should_exit = True
    thread.join(timeout=5)

    if failures:
        print(f"\nПровалено проверок: {len(failures)}")
        return 1
    print("\nВсе проверки пройдены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
