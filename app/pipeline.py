"""
Inference pipeline shared by uploaded-video jobs and live cameras.

Two models are used because the PPE model has no "person" class:
  1. A COCO person model (per pipeline instance, because tracker state lives in the model object)
  2. The trained PPE model (loaded once, shared, guarded by a lock)
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path

import cv2

from .annotate import draw
from .config import settings
from .counter import PPECounter, norm
from .db import Snapshot, Track, Violation, session_scope


class ModelError(RuntimeError):
    pass


_ppe_model = None
_ppe_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def _validate_names(names: dict, counter: PPECounter):
    have = {norm(v) for v in names.values()}
    missing = sorted(counter.required_class_names() - have)
    if missing:
        raise ModelError(
            f"PPE model is missing configured classes {missing}. "
            f"Model classes are: {list(names.values())}. Fix app/config.py or PPE_CONFIG_FILE."
        )


def get_ppe_model():
    global _ppe_model
    with _ppe_load_lock:
        if _ppe_model is None:
            from ultralytics import YOLO
            path = Path(settings.ppe_model_path)
            if not path.exists():
                raise ModelError(f"PPE model not found at {path}. Put your best.pt there or set PPE_MODEL_PATH.")
            _ppe_model = YOLO(str(path))
        return _ppe_model


def model_info() -> dict:
    m = get_ppe_model()
    return {"classes": {int(k): v for k, v in m.names.items()}, "path": str(settings.ppe_model_path)}


def load_person_model():
    from ultralytics import YOLO
    m = YOLO(settings.person_model_path)
    ids = [int(k) for k, v in m.names.items() if str(v).lower() == "person"]
    if not ids:
        raise ModelError("PERSON_MODEL_PATH model has no 'person' class (use a COCO model such as yolo11s.pt).")
    return m, ids


class FrameProcessor:
    def __init__(self, fps: float, annotate: bool = True):
        self.counter = PPECounter(fps)
        self.annotate = annotate
        self.ppe_model = get_ppe_model()
        _validate_names(self.ppe_model.names, self.counter)
        self.person_model, self.person_ids = load_person_model()
        self.device = settings.device or None

    def process(self, frame, frame_idx: int):
        """Returns (snapshot, violation_events, annotated_frame_or_None)."""
        res = self.person_model.track(
            frame, persist=True, tracker=settings.tracker, classes=self.person_ids,
            conf=settings.person_conf, imgsz=settings.person_imgsz, device=self.device, verbose=False,
        )[0]
        persons = {}
        b = res.boxes
        if b is not None and len(b) and b.id is not None:
            for pid, xy in zip(b.id.int().tolist(), b.xyxy.tolist()):
                persons[pid] = xy

        dets = []
        if persons:  # skip PPE inference on empty frames
            with _infer_lock:
                pr = self.ppe_model.predict(frame, conf=settings.ppe_conf, imgsz=settings.ppe_imgsz,
                                            device=self.device, verbose=False)[0]
            pb = pr.boxes
            if pb is not None and len(pb):
                for c, cf, xy in zip(pb.cls.int().tolist(), pb.conf.tolist(), pb.xyxy.tolist()):
                    dets.append((pr.names[c], cf, xy))

        snap, events = self.counter.update(frame_idx, persons, dets)
        h, w = frame.shape[:2]
        snap["frame"] = {"w": w, "h": h}
        annotated = draw(frame.copy(), snap) if self.annotate else None
        return snap, events, annotated


def save_violation_image(frame, box, source_type, source_id) -> str | None:
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.10
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        rel = Path("violations") / f"{source_type}_{source_id}" / f"{uuid.uuid4().hex}.jpg"
        full = settings.media_dir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(full), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return rel.as_posix()
    except Exception:
        return None


class Recorder:
    """Writes snapshots / violations / finished tracks to the database."""

    def __init__(self, source_type: str, source_id: int):
        self.st, self.sid = source_type, source_id
        self.next_log = 0.0
        self.all_tracks: list[dict] = []
        self.violation_count = 0
        self.sum_people = 0
        self.max_people = 0
        self.n_frames = 0

    def observe(self, snap):
        self.n_frames += 1
        self.sum_people += snap["people_in_frame"]
        self.max_people = max(self.max_people, snap["people_in_frame"])

    def log_snapshot(self, t: float, snap: dict, force=False):
        if not force and t < self.next_log:
            return
        self.next_log = t + settings.log_interval_sec
        with session_scope() as s:
            s.add(Snapshot(
                source_type=self.st, source_id=self.sid, video_time_s=round(t, 2),
                people_in_frame=snap["people_in_frame"], evaluated=snap["evaluated"], pending=snap["pending"],
                fully_compliant=snap["fully_compliant"], with_violations=snap["with_violations"],
                unique_total=snap["unique_total"], counts=snap["counts"], behaviors=snap["behaviors"],
            ))

    def handle_events(self, frame, events):
        for e in events:
            img = save_violation_image(frame, e["box"], self.st, self.sid)
            with session_scope() as s:
                s.add(Violation(source_type=self.st, source_id=self.sid, track_id=e["track_id"],
                                violation_type=e["violation_type"], missing=e["missing"],
                                video_time_s=e["time_s"], image_rel=img))
            self.violation_count += 1

    def flush_tracks(self, counter: PPECounter):
        recs = counter.drain_finished()
        if not recs:
            return
        self.all_tracks.extend(recs)
        with session_scope() as s:
            for r in recs:
                s.add(Track(source_type=self.st, source_id=self.sid, track_id=r["track_id"],
                            first_seen_s=r["first_seen_s"], last_seen_s=r["last_seen_s"],
                            visible_frames=r["visible_frames"], compliant_pct=r["compliant_pct"],
                            ppe_stats=r["ppe_stats"], behaviors=r["behaviors"]))

    def summary(self, counter: PPECounter) -> dict:
        tr = self.all_tracks
        w = sum(t["frames_eval"] for t in tr) or 0
        overall = round(sum((t["compliant_pct"] or 0) * t["frames_eval"] for t in tr) / w, 1) if w else None
        per_item = {}
        for item in counter.items:
            tot = sum(t["visible_frames"] for t in tr)
            per_item[item] = round(sum(t["ppe_stats"][item]["wearing_pct"] * t["visible_frames"] for t in tr) / tot, 1) if tot else None
        return {
            "unique_people": counter.unique_count(),
            "max_people_in_frame": self.max_people,
            "avg_people_in_frame": round(self.sum_people / self.n_frames, 2) if self.n_frames else 0,
            "violations": self.violation_count,
            "overall_compliance_pct": overall,
            "item_wearing_pct": per_item,
        }


# ---------------------------------------------------------------- single photo
_person_pred = None
_person_pred_lock = threading.Lock()
_person_infer_lock = threading.Lock()


def _get_person_predictor():
    global _person_pred
    with _person_pred_lock:
        if _person_pred is None:
            _person_pred = load_person_model()
        return _person_pred


def analyze_image(frame) -> dict:
    """Stateless analysis of one photo: no tracking, no smoothing (single-frame evidence)."""
    ppe_model = get_ppe_model()
    counter = PPECounter(1.0)
    _validate_names(ppe_model.names, counter)
    counter.warmup_frames = 0       # judge everyone immediately
    counter.behavior_min = 1
    pmodel, pids = _get_person_predictor()
    dev = settings.device or None

    with _person_infer_lock:
        pres = pmodel.predict(frame, classes=pids, conf=settings.person_conf,
                              imgsz=settings.person_imgsz, device=dev, verbose=False)[0]
    persons = {}
    if pres.boxes is not None and len(pres.boxes):
        for i, xy in enumerate(pres.boxes.xyxy.tolist(), start=1):
            persons[i] = xy

    with _infer_lock:
        pr = ppe_model.predict(frame, conf=settings.ppe_conf, imgsz=settings.ppe_imgsz,
                               device=dev, verbose=False)[0]
    dets = []
    if pr.boxes is not None and len(pr.boxes):
        for c, cf, xy in zip(pr.boxes.cls.int().tolist(), pr.boxes.conf.tolist(), pr.boxes.xyxy.tolist()):
            dets.append((pr.names[c], cf, xy))

    snap, _ = counter.update(0, persons, dets)
    snap["unique_total"] = len(persons)
    h, w = frame.shape[:2]
    snap["frame"] = {"w": w, "h": h}

    annotated = draw(frame.copy(), snap)
    for name, cf, (x1, y1, x2, y2) in dets:  # raw PPE detections (thin blue) to help tuning
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (255, 140, 0), 1)
        cv2.putText(annotated, f"{name} {cf:.2f}", (int(x1), int(y2) + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 140, 0), 1)
    return {
        "snapshot": snap,
        "detections": [{"class": n, "conf": round(c, 3), "box": [round(v, 1) for v in b]} for n, c, b in dets],
        "annotated": annotated,
    }
