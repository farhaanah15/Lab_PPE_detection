"""Uploaded-video analysis jobs."""
from __future__ import annotations

import csv
import io
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Job, Snapshot, Track, Violation, get_db
from ..jobs import job_manager
from ..schemas import JobOut, SnapshotOut, TrackOut, ViolationOut

router = APIRouter(prefix="/jobs", tags=["jobs"])


def job_to_out(job: Job) -> JobOut:
    out = JobOut.model_validate(job)
    if job.output_rel:
        out.output_video_url = f"/media/{job.output_rel}"
    return out


def violation_to_out(v: Violation) -> ViolationOut:
    out = ViolationOut.model_validate(v)
    if v.image_rel:
        out.image_url = f"/media/{v.image_rel}"
    return out


def _get_job(db: Session, job_id: int) -> Job:
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@router.post("", response_model=JobOut, status_code=202)
async def create_job(file: UploadFile = File(...), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in settings.allowed_ext:
        raise HTTPException(400, f"Unsupported file type. Allowed: {sorted(settings.allowed_ext)}")
    dest = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"
    limit = settings.max_upload_mb * 1024 * 1024
    size = 0
    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
                f.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    job = Job(original_name=file.filename or dest.name, video_path=str(dest), status="queued")
    db.add(job)
    db.commit()
    db.refresh(job)
    job_manager.submit(job.id)
    return job_to_out(job)


@router.get("", response_model=list[JobOut])
def list_jobs(status: str | None = None, limit: int = Query(50, le=500), offset: int = 0,
              db: Session = Depends(get_db)):
    q = db.query(Job)
    if status:
        q = q.filter(Job.status == status)
    return [job_to_out(j) for j in q.order_by(Job.id.desc()).offset(offset).limit(limit).all()]


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: int, db: Session = Depends(get_db)):
    return job_to_out(_get_job(db, job_id))


@router.post("/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: int, db: Session = Depends(get_db)):
    job = _get_job(db, job_id)
    if job.status not in ("queued", "processing"):
        raise HTTPException(409, f"Job is already {job.status}")
    job_manager.cancel(job_id)
    return job_to_out(job)


@router.delete("/{job_id}", status_code=204)
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = _get_job(db, job_id)
    if job.status in ("queued", "processing"):
        raise HTTPException(409, "Cancel the job before deleting it")
    for v in db.query(Violation).filter(Violation.source_type == "job", Violation.source_id == job_id):
        if v.image_rel:
            (settings.media_dir / v.image_rel).unlink(missing_ok=True)
    for model in (Snapshot, Track, Violation):
        db.query(model).filter(model.source_type == "job", model.source_id == job_id).delete()
    if job.output_rel:
        (settings.media_dir / job.output_rel).unlink(missing_ok=True)
    if job.video_path:
        Path(job.video_path).unlink(missing_ok=True)
    db.delete(job)
    db.commit()
    return Response(status_code=204)


@router.get("/{job_id}/timeline", response_model=list[SnapshotOut])
def timeline(job_id: int, max_points: int = Query(600, ge=10, le=5000), db: Session = Depends(get_db)):
    _get_job(db, job_id)
    rows = (db.query(Snapshot).filter(Snapshot.source_type == "job", Snapshot.source_id == job_id)
            .order_by(Snapshot.video_time_s).all())
    step = max(1, len(rows) // max_points)
    return rows[::step]


@router.get("/{job_id}/tracks", response_model=list[TrackOut])
def tracks(job_id: int, db: Session = Depends(get_db)):
    _get_job(db, job_id)
    return (db.query(Track).filter(Track.source_type == "job", Track.source_id == job_id)
            .order_by(Track.first_seen_s).all())


@router.get("/{job_id}/violations", response_model=list[ViolationOut])
def job_violations(job_id: int, db: Session = Depends(get_db)):
    _get_job(db, job_id)
    rows = (db.query(Violation).filter(Violation.source_type == "job", Violation.source_id == job_id)
            .order_by(Violation.video_time_s).all())
    return [violation_to_out(v) for v in rows]


@router.get("/{job_id}/export/{kind}")
def export_csv(job_id: int, kind: str, db: Session = Depends(get_db)):
    _get_job(db, job_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    items = list(settings.items.keys())
    if kind == "snapshots":
        w.writerow(["video_time_s", "people_in_frame", "evaluated", "pending", "fully_compliant",
                    "with_violations", "unique_total",
                    *[f"{i}_{k}" for i in items for k in ("wearing", "missing", "unknown")]])
        for r in (db.query(Snapshot).filter(Snapshot.source_type == "job", Snapshot.source_id == job_id)
                  .order_by(Snapshot.video_time_s)):
            w.writerow([r.video_time_s, r.people_in_frame, r.evaluated, r.pending, r.fully_compliant,
                        r.with_violations, r.unique_total,
                        *[r.counts.get(i, {}).get(k, 0) for i in items for k in ("wearing", "missing", "unknown")]])
    elif kind == "tracks":
        w.writerow(["track_id", "first_seen_s", "last_seen_s", "visible_frames", "compliant_pct",
                    *[f"{i}_{k}" for i in items for k in ("wearing_pct", "missing_pct")]])
        for r in (db.query(Track).filter(Track.source_type == "job", Track.source_id == job_id)
                  .order_by(Track.first_seen_s)):
            w.writerow([r.track_id, r.first_seen_s, r.last_seen_s, r.visible_frames, r.compliant_pct,
                        *[r.ppe_stats.get(i, {}).get(k, "") for i in items for k in ("wearing_pct", "missing_pct")]])
    elif kind == "violations":
        w.writerow(["id", "track_id", "type", "missing", "video_time_s", "image_url", "created_at"])
        for r in (db.query(Violation).filter(Violation.source_type == "job", Violation.source_id == job_id)
                  .order_by(Violation.video_time_s)):
            w.writerow([r.id, r.track_id, r.violation_type, "|".join(r.missing), r.video_time_s,
                        f"/media/{r.image_rel}" if r.image_rel else "", r.created_at.isoformat() + "Z"])
    else:
        raise HTTPException(404, "kind must be snapshots, tracks or violations")
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="job_{job_id}_{kind}.csv"'})
