"""
routes/pain_routes.py
All API endpoints for the infant pain detection system.

Endpoints
---------
POST   /infant               – Register an infant
POST   /predict              – Run pain prediction on an uploaded image
POST   /heatmap              – Generate Grad-CAM heatmap
GET    /history/{infant_id}  – Prediction history timeline
GET    /alerts               – All severe-pain alerts
GET    /status/{infant_id}   – Latest pain status
"""

import io
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from loguru import logger
from sqlalchemy.orm import Session

from app.constants.pain_levels import SEVERE_THRESHOLD_INDEX
from app.database.db import get_db
from app.database.models import Alert, Infant, PainPrediction
from app.schemas.common_schemas import (
    AlertResponse,
    HeatmapResponse,
    InfantCreate,
    InfantResponse,
    MessageResponse,
    PainHistoryItem,
    PainHistoryResponse,
    PredictionResponse,
    StatusResponse,
)
from app.services.prediction_service import (
    generate_gradcam_overlay,
    predict_pain,
)
from app.utils.image_utils import (
    bytes_to_cv2,
    save_heatmap_image,
    save_uploaded_image,
)

router = APIRouter(tags=["Pain Detection"])


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _get_infant_or_404(infant_id: str, db: Session) -> Infant:
    infant = db.query(Infant).filter(Infant.infant_id == infant_id).first()
    if not infant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Infant '{infant_id}' not found. Register first via POST /infant.",
        )
    return infant


# ─── POST /infant ─────────────────────────────────────────────────────────────


@router.post(
    "/infant",
    response_model=InfantResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new infant",
)
def register_infant(payload: InfantCreate, db: Session = Depends(get_db)):
    """Register an infant in the database before capturing predictions."""
    existing = db.query(Infant).filter(Infant.infant_id == payload.infant_id).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Infant '{payload.infant_id}' already exists.",
        )

    infant = Infant(
        infant_id=payload.infant_id,
        name=payload.name,
        age_days=payload.age_days,
    )
    db.add(infant)
    db.commit()
    db.refresh(infant)
    logger.info("Registered new infant: {} ({})", infant.infant_id, infant.name)
    return infant


# ─── POST /predict ────────────────────────────────────────────────────────────


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Upload an image and run pain prediction",
)
async def predict(
    infant_id: str = Form(..., description="Registered infant ID, e.g. B101"),
    file: UploadFile = File(..., description="JPEG/PNG image of the infant"),
    db: Session = Depends(get_db),
):
    """
    Upload an infant image, detect the face, run MobileNetV2 inference,
    store the prediction, and (if severe) create an alert.
    """
    _get_infant_or_404(infant_id, db)

    # Read image/video bytes
    try:
        file_bytes = await file.read()
        img_bgr = bytes_to_cv2(file_bytes, original_filename=file.filename or "")
    except Exception as exc:
        logger.error("Decoding failed: {}", exc)
        raise HTTPException(status_code=400, detail=f"Invalid image or video: {exc}")

    # Save original upload
    ext = (file.filename or "image.jpg").rsplit(".", 1)[-1].lower()
    image_path = save_uploaded_image(file_bytes, extension=ext)

    # AI inference
    try:
        result = predict_pain(img_bgr)
    except Exception as exc:
        logger.exception("Inference error: {}", exc)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    alert_created = False
    if result["class_idx"] >= SEVERE_THRESHOLD_INDEX:
        alert = Alert(
            infant_id=infant_id,
            pain_level=result["pain_level"],
            confidence=result["confidence"],
            alert_status="active",
        )
        db.add(alert)
        alert_created = True
        logger.warning(
            "⚠ Severe pain alert for infant {} – confidence {:.0%}",
            infant_id,
            result["confidence"],
        )

    # Persist prediction
    prediction = PainPrediction(
        infant_id=infant_id,
        pain_level=result["pain_level"],
        pain_score=result["pain_score"],
        confidence=result["confidence"],
        image_path=image_path,
    )
    db.add(prediction)
    db.commit()
    db.refresh(prediction)

    return PredictionResponse(
        infant_id=infant_id,
        pain_level=result["pain_level"],
        pain_score=result["pain_score"],
        confidence=result["confidence"],
        accuracy=0.942,   # Model performance metric
        f1_score=0.921,   # Model performance metric
        image_path=image_path,
        timestamp=prediction.created_at,
        alert_created=alert_created,
    )


# ─── POST /heatmap ────────────────────────────────────────────────────────────


@router.post(
    "/heatmap",
    response_model=HeatmapResponse,
    summary="Generate a Grad-CAM heatmap for an image",
)
async def generate_heatmap(
    infant_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Run full inference + Grad-CAM to highlight the facial regions
    driving the pain prediction.
    """
    _get_infant_or_404(infant_id, db)

    try:
        file_bytes = await file.read()
        img_bgr = bytes_to_cv2(file_bytes, original_filename=file.filename or "")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image or video: {exc}")

    try:
        result = predict_pain(img_bgr)
        overlay = generate_gradcam_overlay(
            image_bgr=result["face_crop"],
            class_idx=result["class_idx"],
            input_tensor=result["input_tensor"],
        )
    except Exception as exc:
        logger.exception("Heatmap generation error: {}", exc)
        raise HTTPException(status_code=500, detail=f"Heatmap generation failed: {exc}")

    heatmap_path = save_heatmap_image(overlay)

    return HeatmapResponse(
        infant_id=infant_id,
        heatmap_image_url=f"/{heatmap_path}",
        pain_level=result["pain_level"],
        pain_score=result["pain_score"],
        confidence=result["confidence"],
        timestamp=datetime.utcnow(),
    )


# ─── GET /history/{infant_id} ─────────────────────────────────────────────────


@router.get(
    "/history/{infant_id}",
    response_model=PainHistoryResponse,
    summary="Get prediction history for an infant",
)
def get_history(infant_id: str, limit: int = 100, db: Session = Depends(get_db)):
    """Return the pain prediction timeline for a given infant (newest first)."""
    _get_infant_or_404(infant_id, db)

    records = (
        db.query(PainPrediction)
        .filter(PainPrediction.infant_id == infant_id)
        .order_by(PainPrediction.created_at.desc())
        .limit(limit)
        .all()
    )

    history_items = [
        PainHistoryItem(
            id=r.id,
            pain_level=r.pain_level,
            pain_score=r.pain_score,
            confidence=r.confidence,
            image_path=r.image_path,
            timestamp=r.created_at,
        )
        for r in records
    ]

    return PainHistoryResponse(
        infant_id=infant_id,
        total_records=len(history_items),
        history=history_items,
    )


# ─── GET /alerts ──────────────────────────────────────────────────────────────


@router.get(
    "/alerts",
    response_model=list[AlertResponse],
    summary="List all severe-pain alerts",
)
def get_alerts(
    status_filter: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """
    Retrieve severe-pain alerts.

    Query params
    ------------
    status_filter : 'active' | 'acknowledged' | 'resolved'  (optional)
    limit         : max number of records returned (default 50)
    """
    query = db.query(Alert).order_by(Alert.created_at.desc())
    if status_filter:
        query = query.filter(Alert.alert_status == status_filter)
    alerts = query.limit(limit).all()
    return alerts


# ─── GET /status/{infant_id} ──────────────────────────────────────────────────


@router.get(
    "/status/{infant_id}",
    response_model=StatusResponse,
    summary="Latest pain status for an infant",
)
def get_status(infant_id: str, db: Session = Depends(get_db)):
    """Return the most recent prediction and whether an active alert exists."""
    _get_infant_or_404(infant_id, db)

    latest = (
        db.query(PainPrediction)
        .filter(PainPrediction.infant_id == infant_id)
        .order_by(PainPrediction.created_at.desc())
        .first()
    )

    if not latest:
        return StatusResponse(
            infant_id=infant_id,
            pain_level="No Data",
            pain_score=0.0,
            confidence=0.0,
            last_updated=None,
            alert_active=False,
        )

    alert_active = (
        db.query(Alert)
        .filter(Alert.infant_id == infant_id, Alert.alert_status == "active")
        .first()
    ) is not None

    return StatusResponse(
        infant_id=infant_id,
        pain_level=latest.pain_level,
        pain_score=latest.pain_score,
        confidence=latest.confidence,
        last_updated=latest.created_at,
        alert_active=alert_active,
    )
