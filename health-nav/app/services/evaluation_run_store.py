from __future__ import annotations

import asyncio
import json
import threading
import uuid
from dataclasses import dataclass

from app.schemas.evals import EvalResult, EvalRunStaticRequest, EvalRunStatus
from app.services.evaluation_workbench import load_cases_from_export, run_static_evaluation
from shared.evaluation_telemetry import record_evaluation_failure, record_evaluation_summary


@dataclass
class EvaluationRunRecord:
    run_id: str
    evaluation_id: str
    status: str
    progress_percent: int
    progress_message: str
    request: EvalRunStaticRequest
    result: EvalResult | None = None
    error: str | None = None


class EvaluationRunStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, EvaluationRunRecord] = {}

    def start_static_run(self, request: EvalRunStaticRequest) -> EvalRunStatus:
        run_id = f"eval_run_{uuid.uuid4().hex}"
        record = EvaluationRunRecord(
            run_id=run_id,
            evaluation_id=request.evaluation_id,
            status="running",
            progress_percent=0,
            progress_message="Evaluation queued.",
            request=request,
        )

        with self._lock:
            self._runs[run_id] = record

        asyncio.create_task(asyncio.to_thread(self._run_static, run_id))
        return self.get_status(run_id)

    def get_status(self, run_id: str) -> EvalRunStatus:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise KeyError(run_id)

            return EvalRunStatus(
                runId=record.run_id,
                evaluationId=record.evaluation_id,
                status=record.status,
                progressPercent=record.progress_percent,
                progressMessage=record.progress_message,
                result=record.result,
                error=record.error,
            )

    async def stream_status_events(self, run_id: str):
        last_payload: str | None = None
        while True:
            status = self.get_status(run_id)
            payload = status.model_dump_json(by_alias=True)
            if payload != last_payload:
                yield f"event: progress\ndata: {payload}\n\n"
                last_payload = payload

            if status.status in {"completed", "failed"}:
                yield f"event: done\ndata: {json.dumps({'runId': run_id})}\n\n"
                return

            await asyncio.sleep(1)

    def _run_static(self, run_id: str) -> None:
        request = self.get_status(run_id)
        run_request = self._get_request(run_id)

        try:
            self._update_progress(run_id, 2, "Loading evaluation cases.")
            cases = load_cases_from_export(run_request.content)
            result = run_static_evaluation(
                request.evaluation_id,
                cases,
                run_request,
                progress_callback=lambda percent, message: self._update_progress(run_id, percent, message),
            )
            result = result.model_copy(
                update={
                    "run_id": run_id,
                    "progress_percent": 100,
                    "progress_message": "Evaluation completed.",
                },
            )
            with self._lock:
                record = self._runs[run_id]
                record.status = "completed"
                record.progress_percent = 100
                record.progress_message = "Evaluation completed."
                record.result = result
            record_evaluation_summary(result)
        except Exception as exc:  # pragma: no cover - exercised by API integration tests
            with self._lock:
                record = self._runs[run_id]
                record.status = "failed"
                record.progress_percent = 100
                record.progress_message = "Evaluation failed."
                record.error = f"{type(exc).__name__}: {exc}"
            record_evaluation_failure()

    def _get_request(self, run_id: str) -> EvalRunStaticRequest:
        with self._lock:
            record = self._runs[run_id]
            return record.request

    def _update_progress(
        self,
        run_id: str,
        progress_percent: int,
        progress_message: str,
    ) -> None:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None or record.status != "running":
                return
            record.progress_percent = max(0, min(100, progress_percent))
            record.progress_message = progress_message


evaluation_run_store = EvaluationRunStore()
