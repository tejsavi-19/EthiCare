# Neonatal Facial Expression Recognition – Infant Pain Detection

## Overview

A production-quality **FastAPI** backend that accepts infant images or camera frames, detects the infant's face, classifies pain level using **MobileNetV2 transfer learning**, generates **Grad-CAM heatmaps**, stores results in **MySQL**, and exposes a clean JSON API for a frontend dashboard.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | FastAPI + Uvicorn |
| Database | MySQL 8.x |
| ORM | SQLAlchemy 2.x |
| Validation | Pydantic v2 |
| Face Detection | MediaPipe + OpenCV Haar cascade fallback |
| Deep Learning | TensorFlow / Keras – MobileNetV2 |
| Explainability | Grad-CAM |
| Logging | Loguru (rotating daily logs) |

---

## Project Structure

```
backend/
├── app/
│   ├── main.py                  # FastAPI app, lifespan, CORS
│   ├── database/
│   │   ├── db.py                # Engine, session, Base
│   │   └── models.py            # ORM: Infant, PainPrediction, Alert
│   ├── schemas/
│   │   └── common_schemas.py    # Pydantic schemas (shared with frontend)
│   ├── routes/
│   │   └── pain_routes.py       # All API endpoints
│   ├── services/
│   │   ├── face_detection.py    # MediaPipe face detector
│   │   ├── heatmap_service.py   # Grad-CAM implementation
│   │   └── prediction_service.py# MobileNetV2 inference pipeline
│   ├── constants/
│   │   └── pain_levels.py       # Pain level maps, thresholds
│   └── utils/
│       └── image_utils.py       # Image helpers + logging setup
├── uploads/                     # Saved images & heatmaps (auto-created)
├── logs/                        # Rotating log files (auto-created)
├── model/                       # Trained model (pain_model.keras)
└── requirements.txt
```

---

## Database Setup

### 1. Create the MySQL database

```sql
CREATE DATABASE IF NOT EXISTS infant_pain_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

### 2. Tables (auto-created on startup)

| Table | Description |
|---|---|
| `infants` | Registered infants |
| `pain_predictions` | Every prediction result |
| `alerts` | Severe pain alerts |

---

## Installation

```bash
# 1. Clone / navigate to backend folder
cd backend

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt
```

### MySQL credentials (db.py)

The connection string is pre-configured for:

```
host     : localhost
user     : root
password : rehan15
database : infant_pain_db
```

Edit `app/database/db.py → DATABASE_URL` if your credentials differ.

---

## Running the Project

### 1. Start the Backend API

```bash
# From the backend/ folder
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- **Swagger UI** → [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  
- **ReDoc**      → [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

On first start the server will:
1. Create all MySQL tables automatically
2. Verify the database connection
3. Load (or build) the MobileNetV2 model

### 2. Start the Frontend Application

The frontend is built with React + Vite.

```bash
# Navigate to the frontend folder
cd "../ETHICARE HACKATHON/ETHICARE"

# Install dependencies if you haven't already
npm install

# Run the development server
npm run dev
```

The frontend will typically run at **http://localhost:5173**. Ensure your backend is running before testing the AI analysis features or checking reports.

---

## AI Model

### First run (no trained model)

A fresh MobileNetV2 architecture is built with **random weights** and saved to `model/pain_model.keras`.
Predictions will not be meaningful until the model is trained.

### Training your own model

1. Prepare a dataset of labelled infant face images with subdirectories:
   ```
   dataset/
   ├── 0_no_pain/
   ├── 1_mild_pain/
   ├── 2_moderate_pain/
   └── 3_severe_pain/
   ```
2. Use the builder inside `prediction_service.py`:
   ```python
   from app.services.prediction_service import build_mobilenetv2_model
   import tensorflow as tf

   model = build_mobilenetv2_model()
   train_ds = tf.keras.preprocessing.image_dataset_from_directory("dataset", image_size=(224,224))
   model.fit(train_ds, epochs=20)
   model.save("model/pain_model.keras")
   ```
3. Restart the server – the trained model is loaded automatically.

---

## API Reference

### POST `/infant` – Register infant

```json
{
  "infant_id": "B101",
  "name": "Baby John",
  "age_days": 3
}
```

---

### POST `/predict` – Run pain prediction

- **Content-Type**: `multipart/form-data`
- **Fields**: `infant_id` (string), `file` (image)

**Response:**

```json
{
  "infant_id": "B101",
  "pain_level": "Moderate Pain",
  "pain_score": 0.73,
  "confidence": 0.73,
  "image_path": "uploads/abc123.jpg",
  "timestamp": "2026-03-12T12:10:20",
  "alert_created": false
}
```

---

### POST `/heatmap` – Grad-CAM heatmap

Same form fields as `/predict`.

**Response:**

```json
{
  "infant_id": "B101",
  "heatmap_image_url": "/uploads/heatmap_xyz.jpg",
  "pain_level": "Moderate Pain",
  "pain_score": 0.73,
  "confidence": 0.73,
  "timestamp": "2026-03-12T12:10:20"
}
```

---

### GET `/history/{infant_id}` – Prediction history

```json
{
  "infant_id": "B101",
  "total_records": 3,
  "history": [
    {"id": 3, "pain_level": "Moderate Pain", "pain_score": 0.73, "confidence": 0.73, "timestamp": "2026-03-12T10:07:00"},
    {"id": 2, "pain_level": "Mild Pain",     "pain_score": 0.60, "confidence": 0.60, "timestamp": "2026-03-12T10:05:00"},
    {"id": 1, "pain_level": "No Pain",       "pain_score": 0.91, "confidence": 0.91, "timestamp": "2026-03-12T10:01:00"}
  ]
}
```

---

### GET `/alerts` – Severe pain alerts

Optional query param: `status_filter=active|acknowledged|resolved`

```json
[
  {
    "id": 1,
    "infant_id": "B101",
    "pain_level": "Severe Pain",
    "confidence": 0.92,
    "alert_status": "active",
    "created_at": "2026-03-12T12:10:20"
  }
]
```

---

### GET `/status/{infant_id}` – Latest status

```json
{
  "infant_id": "B101",
  "pain_level": "Moderate Pain",
  "pain_score": 0.73,
  "confidence": 0.73,
  "last_updated": "2026-03-12T12:10:20",
  "alert_active": false
}
```

---

## Logging

Logs are written to the `logs/` directory:

| File | Level | Retention |
|---|---|---|
| `app_YYYY-MM-DD.log` | DEBUG+ | 14 days |
| `errors_YYYY-MM-DD.log` | ERROR+ | 30 days |

Console output is at **INFO** level with colour formatting.

---

## Pain Level Reference

| Index | Label | Trigger Alert |
|---|---|---|
| 0 | No Pain | ✗ |
| 1 | Mild Pain | ✗ |
| 2 | Moderate Pain | ✗ |
| 3 | Severe Pain | ✓ |

---

## Environment Notes

- Python **3.10+** recommended
- TensorFlow **2.16** requires a 64-bit Python build
- MediaPipe requires **OpenCV ≥ 4.5**
- MySQL server must be running before starting the API
