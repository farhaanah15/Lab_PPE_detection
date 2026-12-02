"""Health, config and overview stats."""
from __future__ import annotations

from collections import Counter
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Camera, Job, Violation, get_db, utcnow
from ..live import camera_manager

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/config")
def get_config():
    """What the frontend needs to label things: PPE items, required list, behaviors."""
    return {
        "items": list(settings.items.keys()),
        "required": settings.required,
        "behaviors": list(settings.behaviors.keys()),
        "live_fps": settings.live_fps,
        "violation_seconds": settings.violation_seconds,
        "person_states": ["pending", "ok", "unverified", "missing"],
        "item_states": ["wearing", "missing", "unknown"],
    }


@router.get("/model")
def model():
    from ..pipeline import ModelError, model_info
    try:
        return model_info()
    except ModelError as e:
        raise HTTPException(503, str(e))


@router.get("/stats/overview")
def overview(db: Session = Depends(get_db)):
    since = utcnow() - timedelta(hours=24)
    jobs_by_status = dict(db.query(Job.status, func.count(Job.id)).group_by(Job.status).all())
    cams = db.query(Camera).all()
    running = sum(1 for c in cams if camera_manager.state(c.id)["status"] == "running")
    recent = db.query(Violation).filter(Violation.created_at >= since).all()
    by_type = Counter(v.violation_type for v in recent)
    by_item = Counter(i for v in recent for i in v.missing)
    return {
        "jobs_total": sum(jobs_by_status.values()),
        "jobs_by_status": jobs_by_status,
        "cameras_total": len(cams),
        "cameras_running": running,
        "violations_total": db.query(func.count(Violation.id)).scalar(),
        "violations_24h": len(recent),
        "violations_24h_by_type": dict(by_type),
        "violations_24h_by_missing_item": dict(by_item),
    }
