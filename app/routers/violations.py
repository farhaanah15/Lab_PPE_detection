"""Violations across all sources."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Violation, get_db
from ..schemas import ViolationOut
from .jobs import violation_to_out

router = APIRouter(prefix="/violations", tags=["violations"])


@router.get("", response_model=list[ViolationOut])
def list_violations(source_type: str | None = Query(None, pattern="^(job|camera)$"),
                    source_id: int | None = None, violation_type: str | None = None,
                    since: datetime | None = None, limit: int = Query(100, le=1000), offset: int = 0,
                    db: Session = Depends(get_db)):
    q = db.query(Violation)
    if source_type:
        q = q.filter(Violation.source_type == source_type)
    if source_id is not None:
        q = q.filter(Violation.source_id == source_id)
    if violation_type:
        q = q.filter(Violation.violation_type == violation_type)
    if since:
        q = q.filter(Violation.created_at >= since.replace(tzinfo=None))
    return [violation_to_out(v) for v in q.order_by(Violation.id.desc()).offset(offset).limit(limit).all()]


@router.get("/{vid}", response_model=ViolationOut)
def get_violation(vid: int, db: Session = Depends(get_db)):
    v = db.get(Violation, vid)
    if not v:
        raise HTTPException(404, "Violation not found")
    return violation_to_out(v)


@router.delete("/{vid}", status_code=204)
def delete_violation(vid: int, db: Session = Depends(get_db)):
    v = db.get(Violation, vid)
    if not v:
        raise HTTPException(404, "Violation not found")
    if v.image_rel:
        (settings.media_dir / v.image_rel).unlink(missing_ok=True)
    db.delete(v)
    db.commit()
    return Response(status_code=204)
