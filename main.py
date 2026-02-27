from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np
import re

# Import all models from loader
from model.loader import (
    model, le, tfidf_vectorizer,
    spam_model, spam_le, spam_tfidf,
    sentiment_model, sentiment_le, sentiment_tfidf,
    priority_model, priority_le, priority_tfidf,
)

app = FastAPI(
    title="Manthan AI Microservice",
    description="AI-powered microservice: Intent Classification, Spam Detection, Sentiment Analysis, Priority Classification",
    version="2.0.0"
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Shared text cleaner ─────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

# ─── Request / Response schemas ───────────────────────────────────────────────

class MessageRequest(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: dict


class IntentResponse(BaseModel):
    message: str
    intent: str
    confidence: float


class SpamResponse(BaseModel):
    message: str
    is_spam: bool
    label: str
    confidence: float


class SentimentResponse(BaseModel):
    message: str
    sentiment: str        # "positive" | "negative"
    is_positive: bool
    confidence: float


class PriorityResponse(BaseModel):
    message: str
    priority: str         # "critical" | "high" | "medium" | "low"
    confidence: float


class FullAnalysisResponse(BaseModel):
    message: str
    intent: str
    intent_confidence: float
    is_spam: bool
    spam_label: str
    spam_confidence: float
    sentiment: str
    sentiment_confidence: float
    priority: str
    priority_confidence: float


# ─── Health check ─────────────────────────────────────────────────────────────

@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        models_loaded={
            "intent":    model is not None,
            "spam":      spam_model is not None,
            "sentiment": sentiment_model is not None,
            "priority":  priority_model is not None,
        }
    )


# ─── Intent Classification ────────────────────────────────────────────────────

@app.post("/predict/intent", response_model=IntentResponse)
async def predict_intent(request: MessageRequest):
    """Predict the customer intent from a message."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        vec = tfidf_vectorizer.transform([request.message])
        prediction = model.predict(vec)
        confidence = float(np.max(model.predict_proba(vec)))
        intent = le.inverse_transform(prediction)[0]
        return IntentResponse(message=request.message, intent=intent, confidence=round(confidence, 4))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Intent prediction error: {str(e)}")


@app.get("/intents")
async def get_intents():
    """List all available intent categories."""
    try:
        return {"intents": le.classes_.tolist(), "count": len(le.classes_)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/spam/labels")
async def get_spam_labels():
    """List spam model labels (ham / spam)."""
    try:
        return {"labels": spam_le.classes_.tolist(), "count": len(spam_le.classes_)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sentiment/labels")
async def get_sentiment_labels():
    """List sentiment model labels (negative / positive)."""
    try:
        return {"labels": sentiment_le.classes_.tolist(), "count": len(sentiment_le.classes_)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/priority/labels")
async def get_priority_labels():
    """List priority model labels (critical / high / medium / low)."""
    try:
        return {"labels": priority_le.classes_.tolist(), "count": len(priority_le.classes_)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Spam Detection ───────────────────────────────────────────────────────────

@app.post("/predict/spam", response_model=SpamResponse)
async def predict_spam(request: MessageRequest):
    """Detect whether a message is spam or ham."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        if spam_model is None:
            raise HTTPException(status_code=503, detail="Spam model not loaded yet. Train it first.")
        cleaned = clean_text(request.message)
        vec = spam_tfidf.transform([cleaned])
        prediction = spam_model.predict(vec)
        confidence = float(np.max(spam_model.predict_proba(vec)))
        label = spam_le.inverse_transform(prediction)[0]
        return SpamResponse(
            message=request.message,
            is_spam=label == "spam",
            label=label,
            confidence=round(confidence, 4)
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Spam prediction error: {str(e)}")


# ─── Sentiment Analysis ───────────────────────────────────────────────────────

@app.post("/predict/sentiment", response_model=SentimentResponse)
async def predict_sentiment(request: MessageRequest):
    """Predict the sentiment (positive/negative) of a message."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        if sentiment_model is None:
            raise HTTPException(status_code=503, detail="Sentiment model not loaded yet. Train it first.")
        cleaned = clean_text(request.message)
        vec = sentiment_tfidf.transform([cleaned])
        prediction = sentiment_model.predict(vec)
        confidence = float(np.max(sentiment_model.predict_proba(vec)))
        label = sentiment_le.inverse_transform(prediction)[0]
        return SentimentResponse(
            message=request.message,
            sentiment=label,
            is_positive=label == "positive",
            confidence=round(confidence, 4)
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sentiment prediction error: {str(e)}")


# ─── Priority Classification ──────────────────────────────────────────────────

@app.post("/predict/priority", response_model=PriorityResponse)
async def predict_priority(request: MessageRequest):
    """Classify the urgency/priority of a customer support message."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        if priority_model is None:
            raise HTTPException(status_code=503, detail="Priority model not loaded yet. Train it first.")
        cleaned = clean_text(request.message)
        vec = priority_tfidf.transform([cleaned])
        prediction = priority_model.predict(vec)
        confidence = float(np.max(priority_model.predict_proba(vec)))
        label = priority_le.inverse_transform(prediction)[0]
        return PriorityResponse(
            message=request.message,
            priority=label,
            confidence=round(confidence, 4)
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Priority prediction error: {str(e)}")


# ─── Full Analysis (all 4 models in one request) ──────────────────────────────

@app.post("/predict/all", response_model=FullAnalysisResponse)
async def predict_all(request: MessageRequest):
    """Run all 4 models on a single message and return combined results."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")

        msg = request.message
        cleaned = clean_text(msg)

        # Intent
        intent_vec = tfidf_vectorizer.transform([msg])
        intent_pred = model.predict(intent_vec)
        intent_conf = float(np.max(model.predict_proba(intent_vec)))
        intent_label = le.inverse_transform(intent_pred)[0]

        # Spam
        spam_vec = spam_tfidf.transform([cleaned])
        spam_pred = spam_model.predict(spam_vec)
        spam_conf = float(np.max(spam_model.predict_proba(spam_vec)))
        spam_label = spam_le.inverse_transform(spam_pred)[0]

        # Sentiment
        sent_vec = sentiment_tfidf.transform([cleaned])
        sent_pred = sentiment_model.predict(sent_vec)
        sent_conf = float(np.max(sentiment_model.predict_proba(sent_vec)))
        sent_label = sentiment_le.inverse_transform(sent_pred)[0]

        # Priority
        pri_vec = priority_tfidf.transform([cleaned])
        pri_pred = priority_model.predict(pri_vec)
        pri_conf = float(np.max(priority_model.predict_proba(pri_vec)))
        pri_label = priority_le.inverse_transform(pri_pred)[0]

        return FullAnalysisResponse(
            message=msg,
            intent=intent_label,
            intent_confidence=round(intent_conf, 4),
            is_spam=spam_label == "spam",
            spam_label=spam_label,
            spam_confidence=round(spam_conf, 4),
            sentiment=sent_label,
            sentiment_confidence=round(sent_conf, 4),
            priority=pri_label,
            priority_confidence=round(pri_conf, 4),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full analysis error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
