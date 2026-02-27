# BizChat Intent Classification Microservice

AI-powered customer intent classification API using FastAPI and scikit-learn.

## Prerequisites

- Python 3.10+
- pip

## Installation

### 1. Navigate to microservice folder
```bash
cd bizchat-api/microservice
```

### 2. Create virtual environment
```bash
python -m venv venv
```

### 3. Activate virtual environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.\venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirement.txt
```

## Running the Server

```bash
uvicorn main:app --reload --port 8000
```

Server will be available at: `http://localhost:8000`

## API Endpoints

### Health Check
```
GET http://localhost:8000/
GET http://localhost:8000/health
```

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true
}
```

### Predict Intent
```
POST http://localhost:8000/predict
Content-Type: application/json
```

**Request Body:**
```json
{
    "message": "I want to cancel my order"
}
```

**Response:**
```json
{
    "intent": "cancel_order",
    "confidence": 0.9523,
    "message": "I want to cancel my order"
}
```

### Get All Intents
```
GET http://localhost:8000/intents
```

**Response:**
```json
{
    "intents": ["cancel_order", "change_order", "track_order", ...],
    "count": 27
}
```

## Testing with cURL

```bash
# Health check
curl http://localhost:8000/health

# Predict intent
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"I want to cancel my order\"}"

# Get all intents
curl http://localhost:8000/intents
```

## Testing with Postman

1. Open Postman
2. Create a new request
3. Set method to `POST`
4. Enter URL: `http://localhost:8000/predict`
5. Go to **Body** tab → Select **raw** → Choose **JSON**
6. Enter:
   ```json
   {
       "message": "I want to cancel my order"
   }
   ```
7. Click **Send**
	