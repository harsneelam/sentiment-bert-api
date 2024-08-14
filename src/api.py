"""
BERT Sentiment Analysis - FastAPI Inference Server
Run with: uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR = "models/bert_sentiment"
MAX_LEN = 128
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API",
    description="Fine-tuned BERT model for sentiment classification (positive/negative/neutral)",
    version="1.0.0",
)

# ── Load model at startup ─────────────────────────────────────────────────────
@app.on_event("startup")
async def load_model():
    global model, tokenizer, device
    logger.info("Loading BERT sentiment model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
        model = BertForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
        model.eval()
        logger.info(f"✅ Model loaded on {device}")
    except Exception as e:
        logger.warning(f"Model not found at {MODEL_DIR}. Loading base BERT. Train first for better results. Error: {e}")
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3).to(device)
        model.eval()


# ── Schemas ───────────────────────────────────────────────────────────────────
class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=512, example="The product was absolutely fantastic!")

class BatchInput(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=32)

class SentimentResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    scores: dict
    inference_time_ms: float

class BatchResult(BaseModel):
    results: List[SentimentResult]
    total_time_ms: float


# ── Inference Helper ──────────────────────────────────────────────────────────
def predict(texts: List[str]) -> List[dict]:
    encodings = tokenizer(
        texts,
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(outputs.logits, dim=-1)

    results = []
    for i, text in enumerate(texts):
        prob_vec = probs[i].cpu().numpy()
        pred_id = int(prob_vec.argmax())
        results.append({
            "text": text,
            "sentiment": ID2LABEL[pred_id],
            "confidence": round(float(prob_vec[pred_id]), 4),
            "scores": {
                "negative": round(float(prob_vec[0]), 4),
                "neutral":  round(float(prob_vec[1]), 4),
                "positive": round(float(prob_vec[2]), 4),
            },
        })
    return results


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running 🚀", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy", "device": str(device)}


@app.post("/predict", response_model=SentimentResult)
def predict_single(payload: TextInput):
    t0 = time.time()
    try:
        result = predict([payload.text])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    result["inference_time_ms"] = round((time.time() - t0) * 1000, 2)
    return result


@app.post("/predict/batch", response_model=BatchResult)
def predict_batch(payload: BatchInput):
    t0 = time.time()
    try:
        results = predict(payload.texts)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    elapsed = round((time.time() - t0) * 1000, 2)
    for r in results:
        r["inference_time_ms"] = round(elapsed / len(results), 2)
    return {"results": results, "total_time_ms": elapsed}
