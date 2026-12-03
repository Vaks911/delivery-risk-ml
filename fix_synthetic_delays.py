"""Ремонт нереалистичного минимума задержки в real_logistics_data.csv.

Проблема (найдена при разборе прогноза 0.7 ч на плече 870 км):
  генератор синтетических строк применял к задержке .clip(lower=0),
  поэтому 1 017 рейсов (20.3%) имеют задержку ровно 0 ч, а 34% — меньше
  часа. Для негабарита это неправдоподобно: погрузка, оформление допуска
  и досмотр занимают время даже в идеальном случае. Нулевая задержка
  означает «рейс не потерял ни минуты», чего в реальной логистике не бывает.

Что делает скрипт:
  у синтетических рейсов (is_real_trip=0) с задержкой ниже MIN_DELAY_HOURS
  поднимает задержку до MIN_DELAY_HOURS + небольшой разброс, а возникшую
  разницу прибавляет к trip_duration_hours. Это сохраняет структуру
  «время в пути = ход + задержка» (corr(trip - delay, distance) = 0.901).

Что НЕ делает:
  не трогает реальные рейсы (is_real_trip=1) — там нулей и нет;
  не меняет остальные признаки, поэтому ставка и риск-модель видят
  те же маршруты, габариты и погоду.

Скрипт идемпотентен: повторный запуск не меняет уже исправленные строки.

Запуск:
    python fix_synthetic_delays.py --dry-run   # показать, что изменится
    python fix_synthetic_delays.py             # записать изменения
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

CSV_PATH = Path("real_logistics_data.csv")
MIN_DELAY_HOURS = 0.5     # минимальные потери времени: 30 минут
JITTER_MAX_HOURS = 1.0    # разброс сверху, чтобы не было спайка в одной точке
RNG_SEED = 42             # фиксируем, чтобы ремонт был воспроизводим
COL_DELAY = "delay_hours"
COL_TRIP = "trip_duration_hours"
COL_REAL = "is_real_trip"


def format_number(value: float) -> str:
    """Повторяет формат pandas: 0.0, 23.5, 4.0 — минимальный repr float."""
    return repr(float(value))


def repair_rows(lines, dry_run):
    header = next(csv.reader([lines[0]]))
    idx_delay = header.index(COL_DELAY)
    idx_trip = header.index(COL_TRIP)
    idx_real = header.index(COL_REAL)

    rng = np.random.default_rng(RNG_SEED)
    out_rows = [header]
    fixed = 0
    deltas = []

    for line in lines[1:]:
        if not line.strip():
            continue
        row = next(csv.reader([line]))
        delay = float(row[idx_delay])
        if row[idx_real].strip() == "0" and delay < MIN_DELAY_HOURS:
            new_delay = round(
                MIN_DELAY_HOURS + float(rng.uniform(0.0, JITTER_MAX_HOURS)), 2
            )
            delta = new_delay - delay
            row[idx_delay] = format_number(new_delay)
            row[idx_trip] = format_number(float(row[idx_trip]) + delta)
            fixed += 1
            deltas.append(delta)
        out_rows.append(row)

    return out_rows, fixed, deltas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="только показать объём изменений, не писать файл")
    ap.add_argument("--path", default=str(CSV_PATH),
                    help=f"путь к CSV (по умолчанию {CSV_PATH})")
    args = ap.parse_args()

    path = Path(args.path)
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()

    out_rows, fixed, deltas = repair_rows(lines, args.dry_run)

    total = len(out_rows) - 1
    print(f"Всего рейсов:      {total}")
    print(f"Будет исправлено:  {fixed}")
    if deltas:
        print(f"Средний сдвиг:     {np.mean(deltas):.2f} ч")
        print(f"Максимальный:      {np.max(deltas):.2f} ч")
    print(f"Минимум задержки после ремонта: {MIN_DELAY_HOURS} ч")

    if args.dry_run:
        print("\n--dry-run: файл не изменён")
        return 0

    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(out_rows)
    print(f"\nЗаписано: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
