# PredictAI — Machine Failure Prediction (Predictive Maintenance)

Predicts industrial machine failure from live sensor readings (air/process temperature,
rotational speed, torque, tool wear, product type) so maintenance can be scheduled
**before** a breakdown. Built on the **AI4I 2020** dataset with the same production MLOps
pipeline pattern as an end-to-end deployment: DVC → MLflow → Flask API → Docker → Kubernetes → CI/CD.

## Why this project is different from a plain classifier

- **Severe class imbalance** — failures are ~3.4% of samples. Handled with `scale_pos_weight` / SMOTE.
- **The right metric** — evaluated on **PR-AUC** and **precision/recall at an operating point**, not accuracy (a "never fails" model scores ~96% accuracy and is useless).
- **Leakage control** — the 5 sub-failure flags (TWF/HDF/PWF/OSF/RNF) define the target and are dropped before modeling.
- **Explainability** — SHAP shows which sensor drove each prediction.
- **Lean container** — scikit-learn/XGBoost only, no deep-learning frameworks (~300–500MB image).

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. (optional) drop the real dataset at data/ai4i2020.csv, or let it fetch from UCI
#    download from: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

# 3. run the full pipeline
python main.py                 # ingest -> transform -> train -> evaluate
python main.py --mlflow        # also log to MLflow + Model Registry

# 4. reproduce via DVC
dvc repro

# 5. serve
python app.py                  # http://localhost:8080
# or containerized:
docker build -t predictai . && docker run -p 8080:8080 predictai
```

## API

`POST /predict`
```json
{
  "Type": "L",
  "Air temperature [K]": 298.1,
  "Process temperature [K]": 308.6,
  "Rotational speed [rpm]": 1551,
  "Torque [Nm]": 42.8,
  "Tool wear [min]": 210
}
```
returns
```json
{ "prediction": "Healthy", "failure_probability": 0.1024, "risk_band": "low" }
```

`GET /health` → `{"status": "healthy"}`

## Config

- `params.yaml` — model algorithm, imbalance strategy, target precision, MLflow names
- `config/config.yaml` — artifact paths

Switch imbalance strategy or algorithm by editing `params.yaml` (`xgboost` / `logistic`;
`scale_pos_weight` / `smote` / `class_weight`).

## Deployment

Mirror the standard path: build image → push to AWS ECR via GitHub Actions → deploy to EC2 →
Nginx reverse proxy + Let's Encrypt for HTTPS on a custom domain. K8s manifests in `K8s/`.

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI ML Repository (CC BY 4.0).
10,000 rows, binary `Machine failure` target. `fetch_ucirepo(id=601)`.