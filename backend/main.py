import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.predictor import TextPredictor


MODEL_DETAILS = {
    "rnn": "Vanilla RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "attention": "Attention + GRU",
    "transformer": "Transformer",
}

predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    print("Starting AI Text Prediction Studio...")
    try:
        predictor = TextPredictor()
        print("Backend initialized successfully!")
    except Exception as error:
        print("Backend initialization failed:", error)
        predictor = None
    yield
    print("Shutting down AI Text Prediction Studio...")


app = FastAPI(
    title="AI Text Prediction Studio",
    description="Next Word Prediction using RNN, LSTM, GRU, Attention and Transformer",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# REQUEST MODELS

class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    model: str = "transformer"
    top_k: int = Field(default=5, ge=1, le=20)


class CompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    top_k: int = Field(default=5, ge=1, le=20)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=5000)
    model: str = "transformer"
    max_new_words: int = Field(default=30, ge=1, le=100)


# HELPERS

def require_predictor():
    if predictor is None:
        raise HTTPException(503, "Prediction service is not initialized.")
    return predictor


def run_model(function, **kwargs):
    """Run a predictor call, returning (result, milliseconds)."""
    start = time.perf_counter()
    try:
        result = function(**kwargs)
    except ValueError as error:
        raise HTTPException(400, str(error))
    except Exception as error:
        print("Model error:", repr(error))
        raise HTTPException(500, "Model failed. Check the server terminal.")
    return result, round((time.perf_counter() - start) * 1000, 1)


# API

@app.get("/api/status")
def get_status():
    if predictor is None:
        return {"status": "error", "message": "Models could not be initialized."}
    return {
        "status": "running",
        "device": str(predictor.device),
        "vocabulary_size": predictor.vocab_size,
        "context_length": predictor.context_length,
        "loaded_models": list(predictor.models.keys()),
    }


@app.get("/api/models")
def get_models():
    service = require_predictor()
    return {
        "models": [
            {"id": key, "name": name, "available": key in service.models}
            for key, name in MODEL_DETAILS.items()
        ]
    }


@app.post("/api/predict")
def predict_next_word(request: PredictionRequest):
    service = require_predictor()
    model = request.model.lower()
    predictions, latency = run_model(
        service.predict, text=request.text, model_name=model, top_k=request.top_k
    )
    return {
        "input_text": request.text,
        "model": model,
        "predictions": predictions,
        "latency_ms": latency,
    }


@app.post("/api/compare")
def compare_models(request: CompareRequest):
    service = require_predictor()
    results = []
    for key, name in MODEL_DETAILS.items():
        if key not in service.models:
            continue
        try:
            predictions, latency = run_model(
                service.predict, text=request.text, model_name=key, top_k=request.top_k
            )
            results.append({"model": key, "name": name,
                            "predictions": predictions, "latency_ms": latency})
        except HTTPException as error:
            results.append({"model": key, "name": name, "error": error.detail})
    return {"results": results}


@app.post("/api/generate")
def generate_text(request: GenerationRequest):
    service = require_predictor()
    model = request.model.lower()
    text, latency = run_model(
        service.generate_text,
        prompt=request.prompt,
        model_name=model,
        max_new_words=request.max_new_words,
    )
    return {
        "prompt": request.prompt,
        "model": model,
        "generated_text": text,
        "latency_ms": latency,
    }


# FRONTEND
# Only these three files are served, so model weights and source stay private.

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = next(
    (folder for folder in (PROJECT_DIR / "frontend", PROJECT_DIR, BACKEND_DIR)
     if (folder / "index.html").is_file()),
    None,
)


def frontend_file(name: str):
    if FRONTEND_DIR is None or not (FRONTEND_DIR / name).is_file():
        raise HTTPException(404, f"{name} not found. Put it in the 'frontend' folder.")
    return FileResponse(FRONTEND_DIR / name)


@app.get("/", include_in_schema=False)
def home():
    return frontend_file("index.html")


@app.get("/style.css", include_in_schema=False)
def stylesheet():
    return frontend_file("style.css")


@app.get("/script.js", include_in_schema=False)
def javascript():
    return frontend_file("script.js")