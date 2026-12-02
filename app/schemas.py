"""Pydantic response/request models (the API contract for the frontend)."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, PlainSerializer

UTCDatetime = Annotated[datetime, PlainSerializer(lambda d: d.isoformat() + "Z", return_type=str)]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class JobOut(ORM):
    id: int
    original_name: str
    status: str
    progress: float
    error: str | None = None
    fps: float | None = None
    total_frames: int | None = None
    processed_frames: int = 0
    summary: dict[str, Any] | None = None
    output_video_url: str | None = None
    created_at: UTCDatetime
    started_at: UTCDatetime | None = None
    finished_at: UTCDatetime | None = None


class SnapshotOut(ORM):
    video_time_s: float
    created_at: UTCDatetime
    people_in_frame: int
    evaluated: int
    pending: int
    fully_compliant: int
    with_violations: int
    unique_total: int
    counts: dict[str, Any]
    behaviors: dict[str, Any]


class TrackOut(ORM):
    track_id: int
    first_seen_s: float
    last_seen_s: float
    visible_frames: int
    compliant_pct: float | None
    ppe_stats: dict[str, Any]
    behaviors: dict[str, Any]


class ViolationOut(ORM):
    id: int
    source_type: str
    source_id: int
    track_id: int
    violation_type: str
    missing: list[str]
    video_time_s: float
    image_url: str | None = None
    created_at: UTCDatetime


class CameraIn(BaseModel):
    name: str
    source: str            # "rtsp://...", "0" for webcam, or a video file path
    location: str | None = None
    auto_start: bool = False


class CameraPatch(BaseModel):
    name: str | None = None
    source: str | None = None
    location: str | None = None
    auto_start: bool | None = None


class CameraOut(ORM):
    id: int
    name: str
    source: str
    location: str | None = None
    auto_start: bool
    created_at: UTCDatetime
    status: str = "stopped"            # stopped|starting|running|reconnecting|error
    error: str | None = None
    processing_fps: float | None = None
