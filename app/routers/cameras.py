"""Live cameras: CRUD, start/stop, live state, MJPEG stream, WebSocket."""
from __future__ import annotations

import asyncio
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Camera, Snapshot, Track, Violation, get_db, utcnow
from ..live import camera_manager
from ..schemas import CameraIn, CameraOut, CameraPatch, SnapshotOut, TrackOut, ViolationOut
from ..security import ws_key_ok
from .jobs import violation_to_out

router = APIRouter(prefix="/cameras", tags=["cameras"])
ws_router = APIRouter(tags=["cameras"])  # mounted without /api prefix


def cam_to_out(cam: Camera) -> CameraOut:
    out = CameraOut.model_validate(cam)
    st = camera_manager.state(cam.id)
    out.status, out.error, out.processing_fps = st["status"], st["error"], st["processing_fps"]
    return out


def _get_cam(db: Session, cam_id: int) -> Camera:
    cam = db.get(Camera, cam_id)
    if not cam:
        raise HTTPException(404, "Camera not found")
    return cam


@router.post("", response_model=CameraOut, status_code=201)
def create_camera(body: CameraIn, db: Session = Depends(get_db)):
    cam = Camera(**body.model_dump())
    db.add(cam)
    db.commit()
    db.refresh(cam)
    if cam.auto_start:
        camera_manager.start(cam.id, cam.name, cam.source)
    return cam_to_out(cam)


@router.get("", response_model=list[CameraOut])
def list_cameras(db: Session = Depends(get_db)):
    return [cam_to_out(c) for c in db.query(Camera).order_by(Camera.id).all()]


@router.get("/{cam_id}", response_model=CameraOut)
def get_camera(cam_id: int, db: Session = Depends(get_db)):
    return cam_to_out(_get_cam(db, cam_id))


@router.patch("/{cam_id}", response_model=CameraOut)
def update_camera(cam_id: int, body: CameraPatch, db: Session = Depends(get_db)):
    cam = _get_cam(db, cam_id)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(cam, k, v)
    db.commit()
    return cam_to_out(cam)  # restart the camera for a changed source to take effect


@router.delete("/{cam_id}", status_code=204)
def delete_camera(cam_id: int, purge_data: bool = False, db: Session = Depends(get_db)):
    cam = _get_cam(db, cam_id)
    camera_manager.stop(cam_id)
    if purge_data:
        for v in db.query(Violation).filter(Violation.source_type == "camera", Violation.source_id == cam_id):
            if v.image_rel:
                (settings.media_dir / v.image_rel).unlink(missing_ok=True)
        for model in (Snapshot, Track, Violation):
            db.query(model).filter(model.source_type == "camera", model.source_id == cam_id).delete()
    db.delete(cam)
    db.commit()
    return Response(status_code=204)


@router.post("/{cam_id}/start", response_model=CameraOut)
def start_camera(cam_id: int, db: Session = Depends(get_db)):
    cam = _get_cam(db, cam_id)
    camera_manager.start(cam.id, cam.name, cam.source)
    return cam_to_out(cam)


@router.post("/{cam_id}/stop", response_model=CameraOut)
def stop_camera(cam_id: int, db: Session = Depends(get_db)):
    cam = _get_cam(db, cam_id)
    camera_manager.stop(cam_id)
    return cam_to_out(cam)


@router.get("/{cam_id}/live")
def live_state(cam_id: int, db: Session = Depends(get_db)):
    """Latest counts + per-person states + frame size. Poll this or use the WebSocket."""
    cam = _get_cam(db, cam_id)
    r = camera_manager.get(cam_id)
    if r is None:
        return {"camera_id": cam.id, "name": cam.name, "status": "stopped", "snapshot": None}
    return r.public_state()


@router.get("/{cam_id}/timeline", response_model=list[SnapshotOut])
def timeline(cam_id: int, minutes: int = Query(60, ge=1, le=60 * 24 * 30),
             max_points: int = Query(600, ge=10, le=5000), db: Session = Depends(get_db)):
    _get_cam(db, cam_id)
    since = utcnow() - timedelta(minutes=minutes)
    rows = (db.query(Snapshot).filter(Snapshot.source_type == "camera", Snapshot.source_id == cam_id,
                                      Snapshot.created_at >= since).order_by(Snapshot.created_at).all())
    return rows[::max(1, len(rows) // max_points)]


@router.get("/{cam_id}/tracks", response_model=list[TrackOut])
def cam_tracks(cam_id: int, limit: int = Query(100, le=1000), db: Session = Depends(get_db)):
    _get_cam(db, cam_id)
    return (db.query(Track).filter(Track.source_type == "camera", Track.source_id == cam_id)
            .order_by(Track.id.desc()).limit(limit).all())


@router.get("/{cam_id}/violations", response_model=list[ViolationOut])
def cam_violations(cam_id: int, limit: int = Query(100, le=1000), db: Session = Depends(get_db)):
    _get_cam(db, cam_id)
    rows = (db.query(Violation).filter(Violation.source_type == "camera", Violation.source_id == cam_id)
            .order_by(Violation.id.desc()).limit(limit).all())
    return [violation_to_out(v) for v in rows]


@router.get("/{cam_id}/frame.jpg")
def latest_frame(cam_id: int):
    r = camera_manager.get(cam_id)
    if not r or not r.latest_jpeg:
        raise HTTPException(404, "No frame available (camera not running)")
    return Response(r.latest_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{cam_id}/mjpeg")
async def mjpeg(cam_id: int):
    """Annotated live video. Use directly as <img src="/api/cameras/1/mjpeg">."""
    if not camera_manager.is_active(cam_id):
        raise HTTPException(409, "Camera is not running; POST /api/cameras/{id}/start first")

    async def gen():
        last = -1
        while True:
            r = camera_manager.get(cam_id)
            if r is None or r.stop_event.is_set():
                break
            if r.latest_jpeg is not None and r.frame_version != last:
                last = r.frame_version
                jpg = r.latest_jpeg
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@ws_router.websocket("/ws/cameras/{cam_id}")
async def ws_camera(ws: WebSocket, cam_id: int):
    """Pushes the same payload as GET /api/cameras/{id}/live every WS_INTERVAL seconds."""
    if not ws_key_ok(ws):
        await ws.close(code=4401)
        return
    await ws.accept()
    try:
        while True:
            r = camera_manager.get(cam_id)
            await ws.send_json(r.public_state() if r else
                               {"camera_id": cam_id, "status": "stopped", "snapshot": None})
            await asyncio.sleep(settings.ws_interval)
    except (WebSocketDisconnect, RuntimeError):
        pass
