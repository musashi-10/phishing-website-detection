import os
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.data_loader import load_config
from src.predictor import predict_url, load_artifacts

app = FastAPI(
    title="Phishing Website Detection API",
    description="Detect phishing websites using XGBoost + ANN ensemble",
    version="1.0.0",
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
_static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(_static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=_static_dir), name="static")

config = load_config(os.path.join(BASE_DIR, "config.yaml"))

# ── Check artifacts exist ─────────────────────────────────────────────────────
def artifacts_ready() -> bool:
    art_dir = config["artifacts"]["directory"]
    files = [
        config["artifacts"]["scaler_filename"],
        config["artifacts"]["xgb_model_filename"],
        config["artifacts"]["ann_model_filename"],
    ]
    return all(os.path.exists(os.path.join(art_dir, f)) for f in files)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    ready = artifacts_ready()
    return templates.TemplateResponse("index.html", {
        "request": request,
        "models_ready": ready,
    })


@app.post("/predict", response_class=HTMLResponse)
async def predict_form(request: Request, url: str = Form(...)):
    if not artifacts_ready():
        return templates.TemplateResponse("index.html", {
            "request": request,
            "models_ready": False,
            "error": "Models not trained yet. Run 'python run_pipeline.py' first.",
        })
    try:
        result = predict_url(url, config)
        return templates.TemplateResponse("result.html", {
            "request": request,
            "result": result,
        })
    except Exception as e:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "models_ready": True,
            "error": str(e),
        })


@app.post("/api/predict")
async def predict_api(request: Request):
    """JSON API endpoint for programmatic use."""
    body = await request.json()
    url = body.get("url", "").strip()
    if not url:
        return JSONResponse({"error": "No URL provided"}, status_code=400)
    if not artifacts_ready():
        return JSONResponse({"error": "Models not trained yet."}, status_code=503)
    try:
        result = predict_url(url, config)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "ok", "models_ready": artifacts_ready()}
