"""Central configuration (env vars / .env) and PPE item definitions."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv optional
    pass

BASE_DIR = Path(__file__).resolve().parent.parent


def _env(name, default=None):
    v = os.getenv(name)
    return v if v not in (None, "") else default


def _bool(name, default):
    v = _env(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def _int(name, default):
    return int(_env(name, default))


def _float(name, default):
    return float(_env(name, default))


def _path(value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else BASE_DIR / p


# Class names below match the trained model's names (case-insensitive):
# Drinking, Eating, Gloves, Googles, Head Mask, Lab Coat, Mask, No Gloves,
# No Head Mask, No Lab coat, No Mask, No googles, Safety Shoes
DEFAULT_ITEMS = {
    "lab_coat":     {"positive": ["Lab Coat"],     "negative": ["No Lab coat"],  "zone": [0.15, 0.90], "infer_missing": False},
    "mask":         {"positive": ["Mask"],         "negative": ["No Mask"],      "zone": [0.00, 0.40], "infer_missing": False},
    "goggles":      {"positive": ["Googles"],      "negative": ["No googles"],   "zone": [0.00, 0.35], "infer_missing": False},
    "head_mask":    {"positive": ["Head Mask"],    "negative": ["No Head Mask"], "zone": [0.00, 0.30], "infer_missing": False},
    "gloves":       {"positive": ["Gloves"],       "negative": ["No Gloves"],    "zone": [0.25, 1.00], "infer_missing": False},
    # The model has no "No Safety Shoes" class, so absence is treated as missing.
    "safety_shoes": {"positive": ["Safety Shoes"], "negative": [],               "zone": [0.80, 1.10], "infer_missing": True},
}
DEFAULT_BEHAVIORS = {
    "eating":   {"classes": ["Eating"],   "zone": [0.0, 0.8]},
    "drinking": {"classes": ["Drinking"], "zone": [0.0, 0.8]},
}


class Settings:
    def __init__(self):
        # models
        self.ppe_model_path = _path(_env("PPE_MODEL_PATH", "models/best.pt"))
        pm = _env("PERSON_MODEL_PATH", "yolo11s.pt")
        local = BASE_DIR / "models" / pm
        if Path(pm).is_absolute() or "/" in pm:
            self.person_model_path = str(_path(pm))
        else:  # bare name: prefer models/ dir, otherwise let ultralytics auto-download
            self.person_model_path = str(local) if local.exists() else pm
        self.device = _env("DEVICE")
        self.ppe_conf = _float("PPE_CONF", 0.40)
        self.person_conf = _float("PERSON_CONF", 0.40)
        self.ppe_imgsz = _int("PPE_IMGSZ", 960)
        self.person_imgsz = _int("PERSON_IMGSZ", 960)
        self.tracker = _env("TRACKER", "bytetrack.yaml")

        # items / behaviors
        self.items = copy.deepcopy(DEFAULT_ITEMS)
        self.behaviors = copy.deepcopy(DEFAULT_BEHAVIORS)
        self.required = list(self.items.keys())
        cfg_file = _env("PPE_CONFIG_FILE")
        if cfg_file:
            data = json.loads(_path(cfg_file).read_text())
            self.items = data.get("items", self.items)
            self.behaviors = data.get("behaviors", self.behaviors)
            self.required = data.get("required", list(self.items.keys()))
        for c in self.items.values():
            c.setdefault("negative", [])
            c.setdefault("infer_missing", False)

        # timing
        self.window_seconds = _float("WINDOW_SECONDS", 1.5)
        self.warmup_seconds = _float("WARMUP_SECONDS", 0.5)
        self.lost_seconds = _float("LOST_SECONDS", 3.0)
        self.min_track_seconds = _float("MIN_TRACK_SECONDS", 1.5)
        self.log_interval_sec = _float("LOG_INTERVAL_SEC", 1.0)
        self.violation_seconds = _float("VIOLATION_SECONDS", 3.0)
        self.behavior_min_seconds = _float("BEHAVIOR_MIN_SECONDS", 0.5)

        # jobs
        self.max_concurrent_jobs = _int("MAX_CONCURRENT_JOBS", 1)
        self.max_upload_mb = _int("MAX_UPLOAD_MB", 2048)
        self.video_stride = max(1, _int("VIDEO_STRIDE", 1))
        self.save_annotated_video = _bool("SAVE_ANNOTATED_VIDEO", True)
        self.delete_upload_after = _bool("DELETE_UPLOAD_AFTER_PROCESSING", False)
        self.allowed_ext = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

        # live
        self.live_fps = _float("LIVE_FPS", 10)
        self.reconnect_seconds = _float("RECONNECT_SECONDS", 5)
        self.stream_max_width = _int("STREAM_MAX_WIDTH", 960)
        self.jpeg_quality = _int("JPEG_QUALITY", 70)
        self.ws_interval = _float("WS_INTERVAL", 0.5)

        # server / storage
        self.data_dir = _path(_env("DATA_DIR", "data"))
        self.upload_dir = self.data_dir / "uploads"
        self.media_dir = self.data_dir / "media"
        self.output_dir = self.media_dir / "outputs"
        self.violation_dir = self.media_dir / "violations"
        self.image_dir = self.media_dir / "images"
        self.max_image_mb = _int("MAX_IMAGE_MB", 25)
        default_db = "sqlite:///" + (self.data_dir / "ppe.db").as_posix()
        self.database_url = _env("DATABASE_URL", default_db)
        self.api_key = _env("API_KEY", "")
        self.cors_origins = [o.strip() for o in _env("CORS_ORIGINS", "*").split(",")]
        self.retention_days = _int("RETENTION_DAYS", 0)

    def make_dirs(self):
        for d in (self.data_dir, self.upload_dir, self.output_dir, self.violation_dir, self.image_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.make_dirs()
