"""FastAPI entrypoint.  Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000  (single worker!)"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .db import Camera, Snapshot, Track, Violation, SessionLocal, init_db, utcnow
from .jobs import job_manager
from .live import camera_manager
from .routers import cameras, images, jobs, system, violations
from .security import require_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ppe")


def cleanup_old_data():
    if settings.retention_days <= 0:
        return
    cutoff = utcnow() - timedelta(days=settings.retention_days)
    with SessionLocal() as s:
        for v in s.query(Violation).filter(Violation.source_type == "camera", Violation.created_at < cutoff):
            if v.image_rel:
                (settings.media_dir / v.image_rel).unlink(missing_ok=True)
        for m in (Snapshot, Track, Violation):
            s.query(m).filter(m.source_type == "camera", m.created_at < cutoff).delete()
        s.commit()
    log.info("Retention cleanup done (older than %s days)", settings.retention_days)


async def _retention_loop():
    while True:
        try:
            await asyncio.to_thread(cleanup_old_data)
        except Exception:  # noqa: BLE001
            log.exception("Retention cleanup failed")
        await asyncio.sleep(6 * 3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    job_manager.recover()
    with SessionLocal() as s:
        for cam in s.query(Camera).filter(Camera.auto_start.is_(True)).all():
            camera_manager.start(cam.id, cam.name, cam.source)
    task = asyncio.create_task(_retention_loop())
    yield
    task.cancel()
    await asyncio.to_thread(camera_manager.stop_all)
    job_manager.shutdown()


app = FastAPI(title="Lab PPE Monitoring API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

secured = [Depends(require_api_key)]
app.include_router(system.router, prefix="/api", dependencies=secured)
app.include_router(jobs.router, prefix="/api", dependencies=secured)
app.include_router(cameras.router, prefix="/api", dependencies=secured)
app.include_router(images.router, prefix="/api", dependencies=secured)
app.include_router(violations.router, prefix="/api", dependencies=secured)
app.include_router(cameras.ws_router)  # /ws/cameras/{id}  (auth handled inside)

# Annotated videos + violation snapshots. Filenames contain random UUIDs.
app.mount("/media", StaticFiles(directory=str(settings.media_dir)), name="media")
