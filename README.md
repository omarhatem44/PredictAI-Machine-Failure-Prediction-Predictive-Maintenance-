<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=IBM+Plex+Mono&weight=700&size=26&pause=1000&color=F5A623&center=true&vCenter=true&width=760&lines=PredictAI+%C2%B7+Machine+Health+Monitor;Predictive+Maintenance+MLOps;XGBoost+%2B+SHAP+%2B+Docker+%2B+AWS" alt="Typing SVG" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-EB5E28?style=for-the-badge)](https://xgboost.ai)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-37C0D8?style=for-the-badge)](https://shap.readthedocs.io)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![DVC](https://img.shields.io/badge/DVC-Pipeline-945DD6?style=for-the-badge&logo=dvc&logoColor=white)](https://dvc.org)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org)
[![AWS](https://img.shields.io/badge/AWS-EC2%20%7C%20Nginx%20%7C%20TLS-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white)](https://aws.amazon.com)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Online-3DDC84?style=for-the-badge&logo=protondrive&logoColor=white)](https://machine-health.duckdns.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<br/>

> **A production-grade MLOps system for predictive maintenance** — predicting industrial machine failure from live sensor readings, with a reproducible DVC pipeline, MLflow tracking, **per-prediction SHAP explanations served live**, Docker containerization, and an HTTPS deployment behind an Nginx reverse proxy on AWS.

<br/>

[🏗️ Architecture](#️-system-architecture) · [⚡ Quick Start](#-getting-started) · [📊 Results](#-results) · [🌐 Live Demo](https://machine-health.duckdns.org)

<br/>

<!-- HERO — replace with a screenshot/GIF of the live UI: save as assets/demo.png and uncomment -->
<!-- <img src="assets/demo.png" alt="PredictAI live UI" width="820"/> -->

<img src="src/assets/architecture.png" alt="System architecture" width="920"/>

---

</div>

## 🔍 Overview

> 🎥 Building this project step by step on YouTube: [omarhatem44/predictai](https://github.com/omarhatem44/predictai), one Git tag per episode.

**PredictAI** takes a machine's live sensor readings — air temperature, process temperature, rotational speed, torque, tool wear, and product quality class — and predicts the **probability of imminent failure**, so maintenance can be scheduled *before* a breakdown rather than after.

Built on the **AI4I 2020** dataset with an end-to-end MLOps stack: a reproducible DVC pipeline, MLflow experiment tracking, a hardened Flask inference API that returns **live SHAP explanations**, Docker containerization, and a public HTTPS endpoint behind Nginx with an auto-renewing Let's Encrypt certificate.

### ✨ Key Highlights

| Feature | Description |
|---|---|
| ⚙️ **Failure Prediction** | Gradient-boosted model on 6 sensor channels |
| ⚖️ **Imbalance-Aware** | Failures are ~3.4% of data — handled with `scale_pos_weight` / SMOTE |
| 📊 **Strong Results** | 97.9% accuracy · 99.7% precision · 95.9% recall on a balanced test set |
| 🔬 **Live SHAP** | Every prediction returns per-sensor contributions explaining *why* |
| 🔁 **DVC Pipeline** | Reproducible 4-stage pipeline (`dvc repro`) |
| 📈 **MLflow Tracking** | Runs, metrics, Model Registry |
| 🐳 **Lean Container** | scikit-learn/XGBoost only — no deep-learning frameworks |
| 🔒 **HTTPS in Production** | Nginx reverse proxy + Let's Encrypt on a custom domain |
| 🚀 **Live Demo** | [Try it →](https://machine-health.duckdns.org) |

---

## 📊 Results

<div align="center">

<img src="src/assets/pdx_results.png" alt="Model performance" width="820"/>

<br/>

| Metric | Value |
|---|---|
| **Accuracy** (balanced test set) | **0.979** |
| **Precision** | **0.997** |
| **Recall** | **0.959** |
| **F1** | **0.977** |
| **PR-AUC** | **0.835** |
| **ROC-AUC** | **0.974** |
| Failures caught | **325 / 339** |

</div>

> **Measured on a balanced test set of 700 real machine records** (all 339 failures + 361 healthy), scored against the live API. The model catches **325 of 339 failures with only 1 false alarm**.
>
> **Why not raw accuracy on the full set?** The dataset is only ~3.4% failures, so a "never fails" model scores ~96.6% accuracy while catching nothing. Metrics are therefore reported on a **balanced** sample and with **PR-AUC**, which reflect real predictive value on an imbalanced problem.
>
> *Note: AI4I 2020 is a synthetic dataset with well-separated failure modes, which is why class separation is this clean; real-world sensor data would be noisier.*

---

## 🏗️ System Architecture

<div align="center">
<img src="src/assets/architecture.png" alt="Full architecture" width="960"/>
</div>

<details>
<summary>📐 View as Mermaid diagram</summary>

```mermaid
flowchart TB
    subgraph DATA["📦 Data · AI4I 2020"]
        RAW["UCI dataset"] --> DVCS["DVC-versioned"]
    end
    subgraph PIPE["🔁 DVC Pipeline"]
        direction LR
        I["Ingest"] --> T["Transform"] --> TR["Train"] --> E["Evaluate"]
    end
    subgraph TRACK["📈 MLflow + DagsHub"]
        M["Runs + Metrics"] --> R["Registry"]
    end
    subgraph SERVE["⚡ Serving"]
        API["Flask + SHAP"] --> D["Docker"]
    end
    subgraph EDGE["🔒 Nginx + TLS"]
        N["reverse proxy"] --> H["HTTPS · Let's Encrypt"]
    end
    subgraph CLOUD["☁️ AWS EC2 + Elastic IP"]
        EC2["container runtime"]
    end
    DATA --> PIPE --> TRACK --> SERVE --> EDGE --> CLOUD
    style DATA fill:#111418,stroke:#f5a623,color:#e8ebef
    style PIPE fill:#171b21,stroke:#2b323c,color:#e8ebef
    style TRACK fill:#171b21,stroke:#37c0d8,color:#e8ebef
    style SERVE fill:#111418,stroke:#f5a623,color:#e8ebef
    style EDGE fill:#111418,stroke:#3ddc84,color:#e8ebef
    style CLOUD fill:#171b21,stroke:#2b323c,color:#e8ebef
```
</details>

---

## 🔄 ML Pipeline (DVC)

Four sequential stages defined in `dvc.yaml`; DVC re-runs only stages whose inputs changed.

```mermaid
graph LR
    A["📥 data_ingestion"] --> B["🔧 data_transformation"] --> C["🏋️ model_trainer"] --> D["📊 model_evaluation"]
    style A fill:#111418,stroke:#f5a623,color:#e8ebef
    style B fill:#111418,stroke:#f5a623,color:#e8ebef
    style C fill:#111418,stroke:#f5a623,color:#e8ebef
    style D fill:#111418,stroke:#f5a623,color:#e8ebef
```

```bash
dvc repro          # reproduce the pipeline
dvc dag            # view the DAG
```

Key decisions baked into the pipeline: the **5 sub-failure flags (TWF/HDF/PWF/OSF/RNF) are dropped** before modeling because they define the target and would leak it; the split is **stratified** to preserve the failure rate; imbalance is handled with `scale_pos_weight`.

---

## 🔬 Live SHAP Explanations

The `/predict` endpoint doesn't just return a probability — it returns the **per-sensor SHAP contributions** behind that prediction, so the UI can show *which readings drove the risk*.

```json
{
  "prediction": "Failure",
  "failure_probability": 0.9997,
  "risk_band": "high",
  "contributions": [
    { "feature": "Torque",    "value": 5.49, "direction": "increases" },
    { "feature": "Tool wear", "value": 2.69, "direction": "increases" },
    { "feature": "Rot. speed","value": 0.29, "direction": "increases" }
  ]
}
```

The explainer uses a version-robust fallback chain so it works across shap/xgboost combinations. Contributions are aggregated back to friendly sensor names (one-hot `Type_*` columns collapse into "Quality class").

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology |
|---|---|
| **Model** | XGBoost (gradient-boosted trees), scikit-learn |
| **Imbalance** | `scale_pos_weight`, SMOTE (imbalanced-learn) |
| **Explainability** | SHAP (per-prediction, served live) |
| **Pipeline / Versioning** | DVC |
| **Tracking** | MLflow, DagsHub |
| **API** | Flask + Gunicorn, CORS |
| **Frontend** | Industrial HMI-style dashboard (vanilla JS/SVG) |
| **Container** | Docker (lean, no TensorFlow) |
| **Edge / TLS** | Nginx reverse proxy, Let's Encrypt (Certbot) |
| **Cloud** | AWS EC2 + static Elastic IP |
| **CI** | GitHub Actions (pytest) |
| **Language** | Python 3.10+ |

</div>

---

## 📁 Project Structure

```
├── .github/workflows/main.yaml
├── K8s/                          # deployment + service manifests
├── config/config.yaml
├── data/                         # dataset (DVC-tracked / auto-fetched)
├── research/01_eda.ipynb         # imbalance analysis, leakage check
├── src/predictor/
│   ├── components/               # ingestion, transformation, trainer, evaluation
│   ├── config/configuration.py
│   ├── entity/config_entity.py
│   ├── pipeline/prediction.py    # inference + live SHAP
│   └── utils/common.py
├── templates/index.html          # Machine Health Monitor UI
├── tests/test_pipeline.py
├── Dockerfile
├── dvc.yaml  ·  params.yaml
├── app.py  ·  main.py  ·  setup.py
├── requirements.txt
└── README.md
```

---

## 🧠 Model Details

| Property | Detail |
|---|---|
| **Task** | Binary classification — Failure / Healthy |
| **Algorithm** | XGBoost (`scale_pos_weight` for imbalance) |
| **Features** | Air/process temp, rotational speed, torque, tool wear, quality class |
| **Format** | `.joblib` (preprocessor + model as one pipeline) |
| **Output** | Probability + risk band + SHAP contributions |

### Training config (`params.yaml`)

```yaml
model:
  algorithm: "xgboost"
  imbalance_strategy: "scale_pos_weight"
  target_precision: 0.90         # operating point
```

Switch `algorithm` (`xgboost`/`logistic`) or `imbalance_strategy` (`scale_pos_weight`/`smote`/`class_weight`) in `params.yaml`, then `dvc repro`.

---

## 🌐 Backend API Reference

**Base URL:** [https://machine-health.duckdns.org](https://machine-health.duckdns.org) · CORS enabled · HTTPS.

### `POST /predict`
```json
{
  "Type": "L",
  "Air temperature [K]": 302.5,
  "Process temperature [K]": 311.8,
  "Rotational speed [rpm]": 1320,
  "Torque [Nm]": 64,
  "Tool wear [min]": 210
}
```
Returns probability, risk band, and SHAP contributions (see [Live SHAP](#-live-shap-explanations)). Accepts sensor keys with or without unit brackets.

### `GET /health` → `{"status": "healthy"}`

---

## 🚀 Getting Started

```bash
# 1. install
pip install -r requirements.txt

# 2. run the full pipeline (auto-fetches AI4I from UCI)
python main.py                 # ingest → transform → train → evaluate
python main.py --mlflow        # also log to MLflow

# 3. reproduce via DVC
dvc repro

# 4. serve
python app.py                  # http://localhost:8080
# or containerized:
docker build -t predictai . && docker run -p 8080:8080 predictai
```

### 🌐 Live Demo
👉 **[https://machine-health.duckdns.org](https://machine-health.duckdns.org)** — enter sensor readings (or "Load Sample") and get a real-time failure probability with a live SHAP breakdown.

---

## 🔒 Deployment (HTTPS)

Deployed on AWS EC2, served securely rather than on a raw IP:port.

- **Static Elastic IP** keeps the address stable across stop/start.
- A free **DuckDNS** subdomain points at the Elastic IP.
- **Nginx** listens on 80/443 and reverse-proxies to the container on `127.0.0.1:8080`.
- **Certbot** issues and **auto-renews** the Let's Encrypt certificate; HTTP redirects to HTTPS.

<details>
<summary>🔧 Reproduce the HTTPS setup</summary>

```bash
sudo apt install -y nginx certbot python3-certbot-nginx
# nginx site: server_name <domain>; proxy_pass http://127.0.0.1:8080;
sudo certbot --nginx -d <your-domain> --agree-tos -m you@example.com --redirect
```
</details>

---

## ⚠️ Engineering Notes & Challenges

Real problems solved during deployment, not a happy-path tutorial:

- **Severe class imbalance** — chose PR-AUC + precision-at-recall over accuracy; handled with `scale_pos_weight`.
- **Target leakage** — identified and dropped the 5 sub-failure flags that define the label.
- **SHAP/XGBoost version conflicts** — the legacy `TreeExplainer` failed in the container (`feature_weights`, `[5E-1]` parse errors); solved with a version-robust explainer fallback chain plus pinned dependencies.
- **Constrained cloud host** — worked around a t2.micro's tiny disk and RAM-backed `/tmp` (redirected pip's `TMPDIR`, added swap, installed build tools for SHAP).
- **Column-name drift** — the UCI fetch returned bare column names vs. the API's bracketed ones; made the inference layer tolerant of both.

---

## 🚀 Future Improvements

| Improvement | Description |
|---|---|
| **Streaming inference** | Kafka/MQTT ingest for real-time sensor feeds |
| **Monitoring** | Prometheus + Grafana on prediction latency & drift |
| **Full CI/CD to cloud** | Auto build → ECR → EC2 on push |
| **Model registry gating** | Promote Staging→Production on PR-AUC threshold |
| **Multi-machine** | Per-asset models + a fleet dashboard |

---

## 👤 Author

<div align="center">

**Omar Hatem Mohamed**

🎓 Computer Science Student — Modern Academy for Computer Science, Cairo, Egypt
💼 ML Engineer · MLOps Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-omarhatem44-181717?style=for-the-badge&logo=github)](https://github.com/omarhatem44)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/omar-hatem-mohamed)

</div>

---

<div align="center">

*End-to-end predictive-maintenance MLOps — imbalanced-data modeling, live SHAP explanations, Docker, HTTPS, and cloud deployment* ⚙️🚀

⭐ **Star this repo** if you found it useful!

</div>
