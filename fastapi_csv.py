"""
IMDB Sentiment Analysis - FastAPI
FOR CSV DATASET VERSION (with saved tokenizer)

RUN:
uvicorn fastapi_csv:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from typing import List
import uvicorn

# Initialize FastAPI
app = FastAPI(
    title="Movie Review Sentiment Analysis API",
    description="Bidirectional LSTM sentiment analysis with 85% accuracy",
    version="1.0.0",
    contact={
        "name": "Aksh Singhal",
        "url": "https://github.com/Aksh123100",
    }
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration (MATCH YOUR TRAINING)
MAX_LENGTH = 250
VOCAB_SIZE = 10000

# Load model and tokenizer
print("Loading model and tokenizer...")
try:
    model = load_model('imdb_sentiment_model.h5')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("✓ Model and tokenizer loaded successfully!")
except Exception as e:
    print(f"✗ Error: {e}")
    model = None
    tokenizer = None

# Pydantic models
class ReviewRequest(BaseModel):
    review: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "review": "This movie was absolutely fantastic!"
            }
        }

class BatchReviewRequest(BaseModel):
    reviews: List[str]
    
    class Config:
        json_schema_extra = {
            "example": {
                "reviews": [
                    "This movie was great!",
                    "Terrible film."
                ]
            }
        }

class SentimentResponse(BaseModel):
    review: str
    sentiment: str
    confidence: float
    score: float
    word_count: int
    char_count: int

class BatchSentimentResponse(BaseModel):
    results: List[SentimentResponse]
    total_processed: int

# Helper functions
def preprocess_text(text: str) -> np.ndarray:
    """Convert text to padded sequence"""
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH, padding='post', truncating='post')
    return padded

def predict_sentiment(text: str) -> dict:
    """Predict sentiment"""
    if not text.strip():
        raise HTTPException(status_code=400, detail="Review cannot be empty")
    
    # Preprocess
    processed = preprocess_text(text)
    
    # Predict
    prediction = model.predict(processed, verbose=0)[0][0]
    
    # Determine sentiment
    sentiment = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
    
    return {
        "review": text,
        "sentiment": sentiment,
        "confidence": round(confidence, 2),
        "score": round(float(prediction), 4),
        "word_count": len(text.split()),
        "char_count": len(text)
    }

# Endpoints
@app.get("/", response_class=HTMLResponse)
async def root():
    """Landing page"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Sentiment Analysis API</title>
        <style>
            body {
                font-family: Arial;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .container {
                background: white;
                color: #333;
                padding: 40px;
                border-radius: 10px;
            }
            h1 { color: #667eea; }
            .endpoint {
                background: #f5f5f5;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
            }
            a { color: #667eea; text-decoration: none; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎬 Sentiment Analysis API</h1>
            <p><strong>Model:</strong> Bidirectional LSTM</p>
            <p><strong>Accuracy:</strong> 85%</p>
            
            <h2>📚 Documentation</h2>
            <div class="endpoint">
                <strong>Swagger UI:</strong> <a href="/docs">/docs</a>
            </div>
            <div class="endpoint">
                <strong>ReDoc:</strong> <a href="/redoc">/redoc</a>
            </div>
            
            <h2>🔗 Endpoints</h2>
            <div class="endpoint"><strong>GET /health</strong> - Health check</div>
            <div class="endpoint"><strong>POST /predict</strong> - Single prediction</div>
            <div class="endpoint"><strong>POST /predict/batch</strong> - Batch predictions</div>
            
            <p><strong>Created by:</strong> Aksh Singhal</p>
        </div>
    </body>
    </html>
    """

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None
    }

@app.post("/predict", response_model=SentimentResponse)
async def predict_single(request: ReviewRequest):
    """Predict sentiment for single review"""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        result = predict_sentiment(request.review)
        return SentimentResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=BatchSentimentResponse)
async def predict_batch(request: BatchReviewRequest):
    """Predict sentiment for multiple reviews"""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(request.reviews) > 100:
        raise HTTPException(status_code=400, detail="Max 100 reviews per batch")
    
    try:
        results = []
        for review in request.reviews:
            result = predict_sentiment(review)
            results.append(SentimentResponse(**result))
        
        return BatchSentimentResponse(
            results=results,
            total_processed=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats():
    """Get model statistics"""
    return {
        "model": {
            "name": "Bidirectional LSTM",
            "accuracy": "85%",
            "max_length": MAX_LENGTH,
            "vocab_size": VOCAB_SIZE
        }
    }

if __name__ == "__main__":
    uvicorn.run("fastapi_csv:app", host="0.0.0.0", port=8000, reload=True)
