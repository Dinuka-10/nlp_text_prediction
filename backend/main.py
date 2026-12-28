
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from backend.predictor import TextPredictor


# INITIALIZE PREDICTOR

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


# CREATE FASTAPI APP

app = FastAPI(
    title="AI Text Prediction Studio",
    description="Next Word Prediction using RNN, LSTM, GRU, Attention and Transformer",
    version="1.0.0",
    lifespan=lifespan
)


# CORS CONFIGURATION

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# REQUEST MODELS

class PredictionRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=5000
    )

    model: str = "transformer"

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )


class GenerationRequest(BaseModel):

    prompt: str = Field(
        min_length=1,
        max_length=5000
    )

    model: str = "transformer"

    max_new_words: int = Field(
        default=30,
        ge=1,
        le=100
    )


# ROOT ENDPOINT

@app.get("/")
def home():

    return {
        "message": "Welcome to AI Text Prediction Studio!",
        "status": "running",
        "documentation": "/docs"
    }


# STATUS ENDPOINT

@app.get("/api/status")
def get_status():

    if predictor is None:

        return {
            "status": "error",
            "message": "Models could not be initialized."
        }

    return {
        "status": "running",
        "device": str(predictor.device),
        "vocabulary_size": predictor.vocab_size,
        "context_length": predictor.context_length,
        "loaded_models": list(predictor.models.keys())
    }


# AVAILABLE MODELS

@app.get("/api/models")
def get_models():

    if predictor is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction service is not initialized."
        )

    model_details = {

        "rnn": "Vanilla Recurrent Neural Network",

        "lstm": "Long Short-Term Memory",

        "gru": "Gated Recurrent Unit",

        "attention": "Attention-based GRU",

        "transformer": "Decoder-only Transformer"
    }

    return {
        "models": [
            {
                "id": name,
                "name": model_details[name],
                "available": name in predictor.models
            }

            for name in model_details
        ]
    }


# NEXT WORD PREDICTION

@app.post("/api/predict")
def predict_next_word(request: PredictionRequest):

    if predictor is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction service is not initialized."
        )

    try:

        predictions = predictor.predict(
            text=request.text,
            model_name=request.model.lower(),
            top_k=request.top_k
        )

        return {
            "input_text": request.text,
            "model": request.model.lower(),
            "predictions": predictions
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# TEXT GENERATION

@app.post("/api/generate")
def generate_text(request: GenerationRequest):

    if predictor is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction service is not initialized."
        )

    try:

        generated_text = predictor.generate_text(
            prompt=request.prompt,
            model_name=request.model.lower(),
            max_new_words=request.max_new_words
        )

        return {
            "prompt": request.prompt,
            "model": request.model.lower(),
            "generated_text": generated_text
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )