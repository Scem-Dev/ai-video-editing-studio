"""Abstract TaskQueue + local SQLite-backed AsyncTaskQueue with SSE streaming, cancellation & crash recovery."""

from __future__ import annotations

import asyncio
import contextvars
import json
import subprocess
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.database import SessionLocal
from app.db.models import Job

ProgressCallback = Callable[[float, str], None]
JobRunner = Callable[[ProgressCallback], Any]

_ACTIVE_JOB_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("studio_active_job_id", default=None)


class JobCancelledError(RuntimeError):
    """Raised inside a running background job when the user explicitly presses Stop."""


def get_active_job_id() -> str | None:
    return _ACTIVE_JOB_ID.get()


def is_current_job_cancelled() -> bool:
    jid = _ACTIVE_JOB_ID.get()
    if not jid:
        return False
    return task_queue.is_cancelled(jid)


def check_not_cancelled() -> None:
    if is_current_job_cancelled():
        raise JobCancelledError("Stopped by user")


def register_job_subprocess(proc: subprocess.Popen[Any]) -> None:
    jid = _ACTIVE_JOB_ID.get()
    if jid:
        task_queue.register_subprocess(jid, proc)


def unregister_job_subprocess(proc: subprocess.Popen[Any]) -> None:
    jid = _ACTIVE_JOB_ID.get()
    if jid:
        task_queue.unregister_subprocess(jid, proc)


class TaskQueue(ABC):
    @abstractmethod
    def submit(self, project_id: str, job_type: str, runner: JobRunner) -> Job:
        raise NotImplementedError

    @abstractmethod
    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        raise NotImplementedError


class LocalAsyncTaskQueue(TaskQueue):
    """In-process asyncio task queue persisting state to SQLite and fanning out SSE updates."""

    def __init__(self, session_factory: sessionmaker[Session] | None = None) -> None:
        self._session_factory = session_factory or SessionLocal
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)
        self._tasks: set[asyncio.Task[Any]] = set()
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_procs: dict[str, set[subprocess.Popen[Any]]] = defaultdict(set)

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            return bool(ev and ev.is_set())

    def register_subprocess(self, job_id: str, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._active_procs[job_id].add(proc)
            ev = self._cancel_events.get(job_id)
            should_kill = bool(ev and ev.is_set())
        if should_kill:
            self._kill_proc_quiet(proc)

    def unregister_subprocess(self, job_id: str, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            procs = self._active_procs.get(job_id)
            if procs:
                procs.discard(proc)

    @staticmethod
    def _kill_proc_quiet(proc: subprocess.Popen[Any]) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:  # noqa: BLE001
            pass

    def cancel_job(self, job_id: str, *, reason: str = "Stopped by user.") -> bool:
        """Signal cooperative cancellation and terminate any active FFmpeg/child subprocesses."""
        with self._lock:
            ev = self._cancel_events.setdefault(job_id, threading.Event())
            ev.set()
            procs = list(self._active_procs.get(job_id, set()))
        for proc in procs:
            self._kill_proc_quiet(proc)

        updated = self._update_job(
            job_id,
            status="cancelled",
            message=reason,
            error="cancelled_by_user",
        )
        return updated is not None

    def cancel_project_jobs(self, project_id: str, *, job_type: str | None = None) -> list[str]:
        with self._session_factory() as db:
            q = select(Job).where(Job.project_id == project_id, Job.status.in_(["running", "queued"]))
            if job_type:
                q = q.where(Job.job_type == job_type)
            active = list(db.scalars(q).all())
        cancelled_ids: list[str] = []
        for job in active:
            if self.cancel_job(job.id):
                cancelled_ids.append(job.id)
        return cancelled_ids

    def get_active_job(self, project_id: str, *, job_type: str | None = None) -> dict[str, Any] | None:
        """Return currently running/queued job so reopening a closed browser tab reconnects immediately."""
        with self._session_factory() as db:
            q = (
                select(Job)
                .where(Job.project_id == project_id, Job.status.in_(["running", "queued"]))
                .order_by(desc(Job.created_at))
            )
            if job_type:
                q = q.where(Job.job_type == job_type)
            job = db.scalars(q).first()
            return self._serialize_job(job) if job else None

    def recover_interrupted_jobs(self) -> int:
        """Mark stale `running`/`queued` jobs from a crashed/rebooted process as interrupted."""
        with self._session_factory() as db:
            stale = db.scalars(select(Job).where(Job.status.in_(["running", "queued"]))).all()
            if not stale:
                return 0
            now = datetime.now(UTC)
            for job in stale:
                job.status = "interrupted"
                job.message = "Interrupted by power loss or server restart — open project to Resume or Restart."
                job.error = "interrupted_by_restart"
                job.updated_at = now
            db.commit()
            return len(stale)

    @staticmethod
    def _iso_utc(dt: datetime | None) -> str:
        val = dt or datetime.now(UTC)
        if val.tzinfo is None:
            val = val.replace(tzinfo=UTC)
        return val.isoformat()

    def _serialize_job(self, job: Job) -> dict[str, Any]:
        from app.core.eta_estimator import eta_registry

        eta_obj = eta_registry.get_live_eta(
            job.id,
            status=job.status,
            progress=job.progress,
            message=job.message,
        )
        return {
            "id": job.id,
            "project_id": job.project_id,
            "job_type": job.job_type,
            "status": job.status,
            "progress": job.progress,
            "message": job.message,
            "result": json.loads(job.result_json) if job.result_json else None,
            "error": job.error,
            "eta": eta_obj.model_dump(mode="json") if eta_obj is not None else None,
            "created_at": self._iso_utc(job.created_at),
            "updated_at": self._iso_utc(job.updated_at),
        }

    def _publish(self, job_id: str, payload: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        with self._session_factory() as db:
            job = db.get(Job, job_id)
            if not job:
                return None
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0.0, min(1.0, float(progress)))
            if message is not None:
                job.message = message
            if result is not None:
                job.result_json = json.dumps(result)
            if error is not None:
                job.error = error
            job.updated_at = datetime.now(UTC)
            db.commit()
            db.refresh(job)
            payload = self._serialize_job(job)
        self._publish(job_id, payload)
        return payload

    def submit(self, project_id: str, job_type: str, runner: JobRunner) -> Job:
        with self._session_factory() as db:
            job = Job(
                project_id=project_id,
                job_type=job_type,
                status="queued",
                progress=0.0,
                message="Queued",
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            job_id = job.id
            from app.core.eta_estimator import eta_registry

            eta_registry.start_job(job_id=job_id, project_id=project_id, job_type=job_type, db=db)

        loop = asyncio.get_running_loop()
        with self._lock:
            self._cancel_events[job_id] = threading.Event()

        def on_progress(progress: float, message: str) -> None:
            if self.is_cancelled(job_id):
                return
            loop.call_soon_threadsafe(
                lambda: self._update_job(job_id, status="running", progress=progress, message=message)
            )

        def _run_in_worker() -> Any:
            from app.core.cost_tracker import api_cost_context

            tok = _ACTIVE_JOB_ID.set(job_id)
            try:
                with api_cost_context(project_id, job_type):
                    return runner(on_progress)
            finally:
                _ACTIVE_JOB_ID.reset(tok)

        async def _execute() -> None:
            self._update_job(job_id, status="running", progress=0.02, message="Starting...")
            try:
                result = await asyncio.to_thread(_run_in_worker)
                if self.is_cancelled(job_id):
                    self._update_job(
                        job_id,
                        status="cancelled",
                        message="Stopped by user and cleaned up.",
                        error="cancelled_by_user",
                    )
                    return
                result_dict = result if isinstance(result, dict) else {"value": result}
                self._update_job(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message="Completed",
                    result=result_dict,
                )
            except JobCancelledError:
                self._update_job(
                    job_id,
                    status="cancelled",
                    message="Stopped by user and temporary process data deleted.",
                    error="cancelled_by_user",
                )
            except Exception as exc:
                if self.is_cancelled(job_id):
                    self._update_job(
                        job_id,
                        status="cancelled",
                        message="Stopped by user and temporary process data deleted.",
                        error="cancelled_by_user",
                    )
                else:
                    self._update_job(
                        job_id,
                        status="failed",
                        message=f"Failed: {exc}",
                        error=str(exc),
                    )
            finally:
                from app.core.eta_estimator import eta_registry

                with self._session_factory() as db_fin:
                    j_fin = db_fin.get(Job, job_id)
                    fin_status = j_fin.status if j_fin else "failed"
                eta_registry.finish_job(job_id, status=fin_status)
                with self._lock:
                    self._cancel_events.pop(job_id, None)
                    self._active_procs.pop(job_id, None)

        task = loop.create_task(_execute())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers[job_id].append(queue)
        try:
            with self._session_factory() as db:
                job = db.get(Job, job_id)
                if not job:
                    return
                initial = self._serialize_job(job)
            yield initial
            if initial["status"] in ("completed", "failed", "cancelled", "interrupted"):
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event
                    if event["status"] in ("completed", "failed", "cancelled", "interrupted"):
                        return
                except TimeoutError:
                    yield {"type": "heartbeat", "id": job_id}
        finally:
            if queue in self._subscribers.get(job_id, []):
                self._subscribers[job_id].remove(queue)
            if not self._subscribers.get(job_id):
                self._subscribers.pop(job_id, None)


task_queue = LocalAsyncTaskQueue()
