# 🛡️ Phishing Website Detection

An AI-powered phishing website detector using an **XGBoost + ANN (MLP) ensemble**, served via a **FastAPI** web interface with **MLflow** experiment tracking.

---

## 📁 Project Structure

```
phishing-website-detection/
├── api/
│   ├── __init__.py
│   └── main.py              ← FastAPI app
├── src/
│   ├── __init__.py
│   ├── data_loader.py       ← Load & preprocess CSV
│   ├── feature_extractor.py ← Extract 30 features from a URL
│   ├── trainer.py           ← Train XGBoost & MLP models
│   ├── pipeline.py          ← Full training pipeline
│   └── predictor.py         ← Load models & predict
├── templates/
│   ├── index.html           ← Home page UI
│   └── result.html          ← Prediction result UI
├── data/                    ← ⬅ Place phising.csv here
├── artifacts/               ← Auto-created after training
├── config.yaml              ← All model & data config
├── main.py                  ← Server entry point
├── run_pipeline.py          ← Training entry point
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Prerequisites
- Python 3.11+
- Your dataset: `phising.csv` (UCI Phishing Websites dataset)

### 2. Place the Dataset
```
data/phising.csv
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Models
```bash
python run_pipeline.py
```
Trained models are saved to `artifacts/`.

### 5. Start the Web Server
```bash
python main.py
```
Open: **http://localhost:8000**

---

## 🐳 Docker

```bash
# Build
docker build -t phishing-detection .

# Run (mount your data folder)
docker run -p 8000:8000 -v $(pwd)/data:/app/data -v $(pwd)/artifacts:/app/artifacts phishing-detection
```

---

## 📡 API

### `POST /api/predict`
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com"}'
```

Response:
```json
{
  "url": "https://example.com",
  "prediction": "Legitimate",
  "confidence": 92.5,
  "xgboost": { "prediction": "Legitimate", "probability": 7.1 },
  "ann":     { "prediction": "Legitimate", "probability": 8.0 },
  "features": { "having_ip_address": 1, "url_length": 1, ... }
}
```

### `GET /health`
```bash
curl http://localhost:8000/health
```

---

## 📊 MLflow Tracking
```bash
mlflow ui
```
Open: **http://localhost:5000**

---

## 🔬 Models

| Model    | Description |
|----------|-------------|
| XGBoost  | Gradient boosted trees — fast, high accuracy |
| ANN/MLP  | 3-layer neural network (128→64→32) |
| Ensemble | Average probability from both models |

Features are extracted from the URL using the standard **30-feature UCI phishing dataset** scheme.
