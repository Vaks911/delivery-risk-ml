"""Смоук-тест API без внешних зависимостей (pytest/httpx не нужны).

Поднимает приложение в фоновом потоке, дёргает все эндпоинты и проверяет,
что контракт ответа не сломан. Это дешёвая защита от «модель загрузилась,
но фичи разъехались».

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
        ("GET  /health", lambda: request("/health")),
        ("POST /predict/rate", lambda: request("/predict/rate", BOOKING)),
        ("POST /predict/delay", lambda: request("/predict/delay", BOOKING)),
        ("POST /predict", lambda: request("/predict", BOOKING)),
    ]

    failures = []
    for name, call in checks:
        try:
            status, body = call()
            if status == 200:
                print(f"OK   {name} -> {json.dumps(body, ensure_ascii=False)}")
            else:
                print(f"FAIL {name} -> HTTP {status}")
                failures.append(name)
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
