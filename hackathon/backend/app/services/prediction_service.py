"""
services/prediction_service.py
MobileNetV2 transfer-learning inference pipeline for 4-class pain classification.

The first time this module is imported, it builds (or loads) the Keras model.
Subsequent calls reuse the singleton to avoid overhead.

Pain classes
-----------
0 → No Pain
1 → Mild Pain
2 → Moderate Pain
3 → Severe Pain
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from loguru import logger

from app.constants.pain_levels import MODEL_INPUT_SIZE, NUM_CLASSES, PAIN_LEVEL_MAP
from app.services.face_detection import get_face_detector
from app.services.heatmap_service import GradCAM
from app.utils.image_utils import preprocess_for_model

# ─── Paths ───────────────────────────────────────────────────────────────────

_MODEL_DIR = Path(__file__).resolve().parents[3] / "model"
_MODEL_DIR.mkdir(parents=True, exist_ok=True)
_MODEL_PATH = _MODEL_DIR / "pain_video_model.keras"

# ─── Globals ─────────────────────────────────────────────────────────────────

_model: Optional[tf.keras.Model] = None
_gradcam: Optional[GradCAM] = None


# ─── Model builder ────────────────────────────────────────────────────────────

def build_mobilenetv2_model() -> tf.keras.Model:
    """
    Build MobileNetV2 transfer-learning model for 4-class pain classification.

    Architecture
    ------------
    Input (224,224,3)
      → MobileNetV2 backbone (pretrained ImageNet, top removed, frozen)
      → GlobalAveragePooling2D
      → Dropout(0.3)
      → Dense(128, relu)
      → Dropout(0.2)
      → Dense(4, softmax)
    """
    logger.info("Building MobileNetV2 model …")

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*MODEL_INPUT_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # freeze backbone for transfer learning

    inputs = tf.keras.Input(shape=(*MODEL_INPUT_SIZE, 3))
    # MobileNetV2 expects inputs in [-1, 1]; our preprocessing is [0,1]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="infant_pain_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.info("Model built: {} trainable params", model.count_params())
    return model


# ─── Load / save helpers ─────────────────────────────────────────────────────

def load_or_build_model() -> tf.keras.Model:
    """
    Load a pre-trained model from disk, or build a fresh one.

    In production, place a trained ``pain_model.keras`` in the ``model/``
    directory.  During development / demo the model weights are random, so
    predictions are illustrative only.
    """
    if _MODEL_PATH.exists():
        logger.info("Loading saved model from {}", _MODEL_PATH)
        return tf.keras.models.load_model(str(_MODEL_PATH))
    else:
        logger.warning(
            "No saved model found at {}. Building a fresh model with random weights. "
            "Predictions will NOT be meaningful until the model is trained.",
            _MODEL_PATH,
        )
        model = build_mobilenetv2_model()
        # Save the untrained model so subsequent restarts load faster
        model.save(str(_MODEL_PATH))
        logger.info("Saved initialised model to {}", _MODEL_PATH)
        return model


# ─── Singleton initialiser ───────────────────────────────────────────────────

def initialise_model() -> None:
    """Called once at application startup to warm-up the model."""
    global _model, _gradcam
    if _model is None:
        _model = load_or_build_model()
        _gradcam = GradCAM(_model)
        logger.info("Prediction service initialised.")


def get_model() -> tf.keras.Model:
    if _model is None:
        initialise_model()
    return _model  # type: ignore[return-value]


def get_gradcam() -> GradCAM:
    if _gradcam is None:
        initialise_model()
    return _gradcam  # type: ignore[return-value]


# ─── Inference pipeline ──────────────────────────────────────────────────────

def predict_pain(
    image_bgr: np.ndarray,
) -> dict:
    """
    Full inference pipeline.

    Parameters
    ----------
    image_bgr : OpenCV BGR ndarray (raw camera frame or uploaded image)

    Returns
    -------
    dict with keys:
        face_detected  : bool
        pain_level     : str   (e.g. "Moderate Pain")
        pain_score     : float (probability of predicted class)
        confidence     : float (same as pain_score for single-label output)
        probabilities  : list[float]  (all 4 class probabilities)
        class_idx      : int
    """
    model = get_model()
    detector = get_face_detector()

    # Step 1 – face detection
    face_crop = detector.detect_and_crop(image_bgr)
    face_detected = face_crop is not None

    if face_crop is None:
        logger.warning("No face detected; running inference on the full image.")
        face_crop = image_bgr  # degrade gracefully

    # Step 2 – pre-process
    input_tensor = preprocess_for_model(face_crop, size=MODEL_INPUT_SIZE)

    # Step 3 – inference
    predictions = model.predict(input_tensor, verbose=0)  # (1, 4)
    probs = predictions[0].tolist()

    class_idx = int(np.argmax(probs))
    pain_level = PAIN_LEVEL_MAP[class_idx]
    pain_score = float(probs[class_idx])
    confidence = pain_score  # for a 4-class softmax these are the same

    logger.info(
        "Prediction → level='{}' score={:.3f} face_detected={}",
        pain_level,
        pain_score,
        face_detected,
    )

    return {
        "face_detected": face_detected,
        "pain_level": pain_level,
        "pain_score": round(pain_score, 4),
        "confidence": round(confidence, 4),
        "probabilities": [round(p, 4) for p in probs],
        "class_idx": class_idx,
        "face_crop": face_crop,
        "input_tensor": input_tensor,
    }


def generate_gradcam_overlay(
    image_bgr: np.ndarray,
    class_idx: int,
    input_tensor: np.ndarray,
) -> np.ndarray:
    """
    Run Grad-CAM and return the coloured overlay as a BGR ndarray.
    """
    gradcam = get_gradcam()
    overlay = gradcam.generate_heatmap(
        preprocessed_input=input_tensor,
        class_idx=class_idx,
        alpha=0.4,
        original_bgr=image_bgr,
    )
    return overlay
