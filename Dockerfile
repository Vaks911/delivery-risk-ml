# Базовый образ совпадает по минорной версии с окружением, где обучены артефакты.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код сервиса. load_real_data.py обязателен: main.py импортирует из него
# фиче-инжиниринг (защита от train/serve skew), без него контейнер не стартует.
COPY load_real_data.py main.py ./

# Артефакты обучения (создаются train_real.py)
COPY model_rate.joblib model_delay.joblib model_risk.joblib ./
# Код сервиса. load_real_data.py обязателен: main.py импортирует из него
# фиче-инжиниринг (защита от train/serve skew), без него контейнер не стартует.
COPY load_real_data.py main.py app.py ./
# Артефакты обучения (создаются train_real.py)
COPY model_rate.joblib model_delay.joblib model_risk.joblib ./

# Данные: load_real_data.py читает CSV при расчёте предсказания
COPY real_logistics_data.csv ./



# Не работаем от root
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8501

# Проверка живости: Streamlit отвечает 200 на корень
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/', timeout=2).status == 200 else 1)"

CMD ["python", "app.py"]

