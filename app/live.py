"""Live camera runners (RTSP / HTTP / webcam index / video file)."""
from __future__ import annotations

import logging
import os
import threading
import time

import cv2

from .config import settings
from .pipeline import FrameProcessor, ModelError, Recorder

log = logging.getLogger("ppe.live")


def parse_source(src: str):
    src = src.strip()
    return int(src) if src.isdigit() else src


class _Grabber(threading.Thread):
    """Continuously reads the capture and keeps only the newest frame (avoids RTSP lag)."""

    def __init__(self, cap, throttle_fps: float | None):
        super().__init__(daemon=True)
        self.cap, self.throttle = cap, throttle_fps
        self.lock = threading.Lock()
        self.frame, self.frame_id, self.alive = None, 0, True
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self.alive = False
                return
            with self.lock:
                self.frame, self.frame_id = frame, self.frame_id + 1
            if self.throttle:  # local video file: play at real speed
                time.sleep(1.0 / self.throttle)

    def latest(self):
        with self.lock:
            return self.frame, self.frame_id

    def stop(self):
        self._halt.set()


class CameraRunner(threading.Thread):
    def __init__(self, cam_id: int, name: str, source: str):
        super().__init__(daemon=True, name=f"cam-{cam_id}")
        self.cam_id, self.name_, self.source = cam_id, name, source
        self.stop_event = threading.Event()
        self.status, self.error = "starting", None
        self.processing_fps = 0.0
        self.started_at = time.time()
        self.latest_snapshot = None
        self.latest_jpeg: bytes | None = None
        self.frame_version = 0
        self.updated_at = None

    # ---------------------------------------------------------------- public
    def public_state(self) -> dict:
        return {
            "camera_id": self.cam_id, "name": self.name_, "status": self.status, "error": self.error,
            "processing_fps": round(self.processing_fps, 1),
            "uptime_s": round(time.time() - self.started_at, 1),
            "updated_at": self.updated_at, "snapshot": self.latest_snapshot,
        }

    def stop(self):
        self.stop_event.set()

    # ------------------------------------------------------------------ loop
    def _open(self):
        src = parse_source(self.source)
        cap = cv2.VideoCapture(src)
        if isinstance(src, str) and not src.lower().startswith(("rtsp", "http", "rtmp")) and os.path.isfile(src):
            fps = cap.get(cv2.CAP_PROP_FPS)
            return cap, (fps if fps and fps > 1 else 25.0)
        return cap, None

    def run(self):
        try:
            proc = FrameProcessor(settings.live_fps, annotate=True)
        except ModelError as e:
            self.status, self.error = "error", str(e)
            return
        except Exception as e:  # noqa: BLE001
            log.exception("Camera %s failed to init", self.cam_id)
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
            return

        recorder = Recorder("camera", self.cam_id)
        interval = 1.0 / settings.live_fps
        t0 = time.monotonic()
        n = 0
        last_id = -1
        ema = None

        try:
            while not self.stop_event.is_set():
                cap, throttle = self._open()
                if not cap.isOpened():
                    cap.release()
                    self.status, self.error = "reconnecting", "Cannot open stream"
                    self.stop_event.wait(settings.reconnect_seconds)
                    continue
                grabber = _Grabber(cap, throttle)
                grabber.start()
                self.status, self.error = "running", None

                next_t = time.monotonic()
                while not self.stop_event.is_set() and grabber.alive:
                    frame, fid = grabber.latest()
                    if frame is None or fid == last_id:
                        time.sleep(0.005)
                        continue
                    last_id = fid
                    ts = time.monotonic()
                    snap, events, annotated = proc.process(frame, n)
                    n += 1
                    elapsed = time.monotonic() - t0
                    recorder.observe(snap)
                    recorder.log_snapshot(elapsed, snap)
                    if events:
                        recorder.handle_events(frame, events)
                    recorder.flush_tracks(proc.counter)

                    self._publish(snap, annotated)
                    dt = time.monotonic() - ts
                    inst = 1.0 / dt if dt > 0 else 0.0
                    ema = inst if ema is None else 0.9 * ema + 0.1 * inst
                    self.processing_fps = min(ema, settings.live_fps)

                    next_t += interval
                    delay = next_t - time.monotonic()
                    if delay > 0:
                        self.stop_event.wait(delay)
                    else:
                        next_t = time.monotonic()  # we are behind; don't try to catch up

                grabber.stop()
                cap.release()
                if not self.stop_event.is_set():
                    self.status, self.error = "reconnecting", "Stream lost"
                    self.stop_event.wait(settings.reconnect_seconds)
        except Exception as e:  # noqa: BLE001
            log.exception("Camera %s crashed", self.cam_id)
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
        finally:
            try:
                proc.counter.finalize_all()
                recorder.flush_tracks(proc.counter)
            except Exception:  # noqa: BLE001
                log.exception("Camera %s flush failed", self.cam_id)
            if self.status != "error":
                self.status = "stopped"

    def _publish(self, snap, annotated):
        self.latest_snapshot = snap
        self.updated_at = time.time()
        if annotated is not None:
            h, w = annotated.shape[:2]
            if w > settings.stream_max_width:
                sc = settings.stream_max_width / w
                annotated = cv2.resize(annotated, (settings.stream_max_width, int(h * sc)))
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
            if ok:
                self.latest_jpeg = buf.tobytes()
                self.frame_version += 1


class CameraManager:
    def __init__(self):
        self.runners: dict[int, CameraRunner] = {}
        self.lock = threading.Lock()

    def get(self, cam_id: int) -> CameraRunner | None:
        return self.runners.get(cam_id)

    def is_active(self, cam_id: int) -> bool:
        r = self.runners.get(cam_id)
        return bool(r and r.is_alive())

    def start(self, cam_id: int, name: str, source: str) -> CameraRunner:
        with self.lock:
            if self.is_active(cam_id):
                return self.runners[cam_id]
            r = CameraRunner(cam_id, name, source)
            self.runners[cam_id] = r
            r.start()
            return r

    def stop(self, cam_id: int, wait: bool = True):
        r = self.runners.get(cam_id)
        if r:
            r.stop()
            if wait and r.is_alive():
                r.join(timeout=15)

    def stop_all(self):
        for r in list(self.runners.values()):
            r.stop()
        for r in list(self.runners.values()):
            if r.is_alive():
                r.join(timeout=10)

    def state(self, cam_id: int) -> dict:
        r = self.runners.get(cam_id)
        if r is None:
            return {"status": "stopped", "error": None, "processing_fps": None}
        return {"status": r.status if r.is_alive() or r.status == "error" else "stopped",
                "error": r.error, "processing_fps": round(r.processing_fps, 1)}


camera_manager = CameraManager()
