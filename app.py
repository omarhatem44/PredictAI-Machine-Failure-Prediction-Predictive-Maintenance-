"""PredictAI inference API.

Endpoints:
  GET  /         -> web UI (templates/index.html)
  POST /predict  -> {sensor readings} -> failure probability + risk band
  GET  /health   -> readiness/liveness probe for Kubernetes
"""
import sys

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

sys.path.insert(0, "src")
from predictor.pipeline.prediction import PredictionPipeline  # noqa: E402

app = Flask(__name__)
CORS(app)

# Load the model once at startup.
model = PredictionPipeline()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    try:
        result = model.predict(data)
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)