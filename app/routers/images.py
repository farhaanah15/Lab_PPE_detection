"""Analyze a single photo."""
from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import settings
from ..pipeline import ModelError, analyze_image

router = APIRouter(prefix="/analyze", tags=["images"])
ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@router.post("/image")
def analyze_photo(file: UploadFile = File(...)):
    """Returns per-person PPE results, raw detections, and an annotated image URL."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported image type. Allowed: {sorted(ALLOWED)}")
    data = file.file.read(settings.max_image_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_image_mb * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {settings.max_image_mb} MB")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Could not decode image")
    try:
        out = analyze_image(frame)
    except ModelError as e:
        raise HTTPException(503, str(e))
    name = f"{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(settings.image_dir / name), out.pop("annotated"), [cv2.IMWRITE_JPEG_QUALITY, 92])
    out["annotated_image_url"] = f"/media/images/{name}"
    return out
