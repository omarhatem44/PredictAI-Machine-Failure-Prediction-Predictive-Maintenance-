# Lean image — scikit-learn/XGBoost only, no deep-learning frameworks.
# Expect ~300-500MB vs a multi-GB TensorFlow image.
FROM python:3.10-slim-bookworm

WORKDIR /app

# System deps for xgboost/shap wheels.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8080", "app:app"]