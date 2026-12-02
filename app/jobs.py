"""Background processing of uploaded videos."""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from .config import settings
from .db import Job, SessionLocal, session_scope, utcnow
from .pipeline import FrameProcessor, ModelError, Recorder

log = logging.getLogger("ppe.jobs")


def _update(job_id: int, **fields):
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job:
            for k, v in fields.items():
                setattr(job, k, v)


def _transcode_h264(raw: Path, final: Path) -> bool:
    """Browser-playable H.264 mp4 (needs ffmpeg). Falls back to the raw file."""
    if not shutil.which("ffmpeg"):
        return False
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-preset", "veryfast", "-movflags", "+faststart", "-an", str(final)],
            capture_output=True, timeout=3600)
        return r.returncode == 0 and final.exists()
    except Exception:
        return False


class JobManager:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=settings.max_concurrent_jobs, thread_name_prefix="job")
        self.cancel_flags: dict[int, threading.Event] = {}

    def submit(self, job_id: int):
        self.cancel_flags[job_id] = threading.Event()
        self.executor.submit(self._run, job_id)

    def cancel(self, job_id: int) -> bool:
        flag = self.cancel_flags.get(job_id)
        if flag:
            flag.set()
            return True
        return False

    def recover(self):
        """On startup: fail interrupted jobs, re-queue queued ones."""
        with SessionLocal() as s:
            for job in s.query(Job).filter(Job.status == "processing").all():
                job.status, job.error, job.finished_at = "failed", "Server restarted during processing", utcnow()
            s.commit()
            queued = [j.id for j in s.query(Job).filter(Job.status == "queued").order_by(Job.id).all()]
        for jid in queued:
            self.submit(jid)

    def shutdown(self):
        for f in self.cancel_flags.values():
            f.set()
        self.executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    def _run(self, job_id: int):
        flag = self.cancel_flags[job_id]
        with SessionLocal() as s:
            job = s.get(Job, job_id)
            if job is None:
                return
            video_path = job.video_path
        if flag.is_set():
            _update(job_id, status="cancelled", finished_at=utcnow())
            return

        _update(job_id, status="processing", started_at=utcnow(), progress=0.0)
        cap = writer = None
        recorder = counter = None
        raw_out = None
        status, error = "completed", None
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError("Could not open video file")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 1 else 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = settings.video_stride
            eff_fps = fps / stride
            _update(job_id, fps=fps, total_frames=total or None)

            proc = FrameProcessor(eff_fps, annotate=settings.save_annotated_video)
            counter = proc.counter
            recorder = Recorder("job", job_id)

            if settings.save_annotated_video:
                raw_out = settings.output_dir / f"job_{job_id}_raw.mp4"

            read_idx = n = 0
            last_prog = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                read_idx += 1
                if (read_idx - 1) % stride:
                    continue
                if flag.is_set():
                    status = "cancelled"
                    break

                snap, events, annotated = proc.process(frame, n)
                t = n / eff_fps
                n += 1
                recorder.observe(snap)
                recorder.log_snapshot(t, snap)
                if events:
                    recorder.handle_events(frame, events)
                recorder.flush_tracks(counter)

                if annotated is not None:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (w, h))
                    writer.write(annotated)

                now = time.monotonic()
                if now - last_prog >= 1.0:
                    last_prog = now
                    pct = min(99.0, 100.0 * read_idx / total) if total else 0.0
                    _update(job_id, progress=round(pct, 1), processed_frames=n)
        except ModelError as e:
            status, error = "failed", str(e)
        except Exception as e:  # noqa: BLE001
            log.exception("Job %s failed", job_id)
            status, error = "failed", f"{type(e).__name__}: {e}"
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()

        fields = {"status": status, "error": error, "finished_at": utcnow()}
        try:
            if counter is not None and recorder is not None:
                counter.finalize_all()
                recorder.flush_tracks(counter)
                fields["summary"] = recorder.summary(counter)
                fields["processed_frames"] = recorder.n_frames
            if status == "completed":
                fields["progress"] = 100.0
            if raw_out is not None and raw_out.exists():
                final = settings.output_dir / f"job_{job_id}_{uuid.uuid4().hex[:8]}.mp4"
                if _transcode_h264(raw_out, final):
                    raw_out.unlink(missing_ok=True)
                else:
                    raw_out.rename(final)
                fields["output_rel"] = f"outputs/{final.name}"
        except Exception as e:  # noqa: BLE001
            log.exception("Job %s finalisation failed", job_id)
            fields.setdefault("error", str(e))
        _update(job_id, **fields)

        if settings.delete_upload_after:
            Path(video_path).unlink(missing_ok=True)
        self.cancel_flags.pop(job_id, None)


job_manager = JobManager()
