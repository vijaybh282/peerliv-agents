"""Privacy-first Azure Monitor and Microsoft Foundry tracing for PeerLiv services."""

from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Iterator, Mapping

from .observability_policy import azure_enabled_by_policy


logger = logging.getLogger(__name__)

_CONFIGURE_LOCK = Lock()
_CONFIGURED = False
_REDACTED = "[REDACTED]"
_MAX_ATTRIBUTE_LENGTH = 256

# Only bounded, operational fields are accepted from application code. Trace and
# span identifiers are supplied by OpenTelemetry and must not be duplicated here.
SAFE_ATTRIBUTE_KEYS = frozenset(
    {
        "peerliv.agent.name",
        "peerliv.environment",
        "peerliv.operation",
        "peerliv.route",
        "peerliv.status",
        "peerliv.decision",
        "peerliv.model",
        "peerliv.model.deployment",
        "peerliv.error.category",
        "peerliv.search.mode",
        "peerliv.trace.kind",
        "peerliv.evaluation.suite",
        "peerliv.evaluation.metric",
        "peerliv.evaluation.result",
        "peerliv.evaluation.run_kind",
        "peerliv.evaluation.total_cases",
        "peerliv.evaluation.passed",
        "peerliv.evaluation.failed",
        "peerliv.evaluation.warnings",
        "peerliv.evaluation.score",
        "peerliv.evaluation.drift_status",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.total_tokens",
    }
)

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_JWT = re.compile(r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+")
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/\-=]+")
_OPENAI_KEY = re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b")
_CONNECTION_STRING = re.compile(
    r"(?i)(InstrumentationKey|AccountKey|SharedAccessKey|Password)\s*=\s*[^;\s]+"
)


def _truthy(value: str | bool | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _sampling_ratio(value: str | float | None, environment: str) -> float:
    default = 0.05 if environment.lower() in {"prod", "production"} else 1.0
    try:
        ratio = float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        logger.warning("Invalid PEERLIV_TRACE_SAMPLE_RATE; using %.2f", default)
        return default
    if not 0.0 <= ratio <= 1.0:
        logger.warning("PEERLIV_TRACE_SAMPLE_RATE outside 0..1; using %.2f", default)
        return default
    return ratio


@dataclass(frozen=True)
class AzureObservabilitySettings:
    enabled: bool
    connection_string: str
    project_endpoint: str
    service_name: str
    environment: str
    sampling_ratio: float
    capture_content: bool

    @classmethod
    def from_environment(cls, service_name: str) -> "AzureObservabilitySettings":
        environment = os.getenv("APP_ENV", "dev").strip().lower() or "dev"
        capture_content = _truthy(os.getenv("PEERLIV_TRACE_CONTENT_ENABLED"))
        if environment in {"prod", "production"} and capture_content:
            raise ValueError("Trace content capture is prohibited in production")
        return cls(
            enabled=azure_enabled_by_policy(
                _truthy(os.getenv("AZURE_OBSERVABILITY_ENABLED"))
            ),
            connection_string=os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING", "").strip(),
            project_endpoint=os.getenv("AZURE_AI_PROJECT_ENDPOINT", "").strip(),
            service_name=os.getenv("OTEL_SERVICE_NAME", service_name).strip() or service_name,
            environment=environment,
            sampling_ratio=_sampling_ratio(os.getenv("PEERLIV_TRACE_SAMPLE_RATE"), environment),
            capture_content=capture_content,
        )


@dataclass(frozen=True)
class AzureObservabilityResult:
    enabled: bool
    configured: bool
    service_name: str
    environment: str
    sampling_ratio: float
    reason: str


def sanitize_text(value: str) -> str:
    """Redact common secrets and PII, then bound attribute cardinality/size."""
    redacted = _JWT.sub(_REDACTED, value)
    redacted = _BEARER.sub(_REDACTED, redacted)
    redacted = _OPENAI_KEY.sub(_REDACTED, redacted)
    redacted = _CONNECTION_STRING.sub(_REDACTED, redacted)
    redacted = _EMAIL.sub(_REDACTED, redacted)
    if len(redacted) > _MAX_ATTRIBUTE_LENGTH:
        return redacted[: _MAX_ATTRIBUTE_LENGTH - 3] + "..."
    return redacted


def safe_span_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return an allow-listed, redacted set of span attributes."""
    safe: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if key not in SAFE_ATTRIBUTE_KEYS or value is None:
            continue
        if isinstance(value, bool):
            safe[key] = value
        elif isinstance(value, (int, float)):
            safe[key] = value
        elif isinstance(value, str):
            safe[key] = sanitize_text(value)
    return safe


def _configure_content_capture(enabled: bool) -> None:
    if enabled:
        os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = "SPAN_AND_EVENT"
        os.environ["OTEL_SEMCONV_STABILITY_OPT_IN"] = "gen_ai_latest_experimental"
        os.environ["AZURE_EXPERIMENTAL_ENABLE_GENAI_TRACING"] = "true"
        return
    os.environ.pop("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", None)
    os.environ.pop("OTEL_SEMCONV_STABILITY_OPT_IN", None)
    os.environ["AZURE_EXPERIMENTAL_ENABLE_GENAI_TRACING"] = "false"


def configure_azure_observability(
    service_name: str,
    *,
    initializer: Callable[..., Any] | None = None,
) -> AzureObservabilityResult:
    """Configure Microsoft OpenTelemetry once, without making telemetry a startup dependency."""
    global _CONFIGURED
    settings = AzureObservabilitySettings.from_environment(service_name)
    base_result = {
        "service_name": settings.service_name,
        "environment": settings.environment,
        "sampling_ratio": settings.sampling_ratio,
    }
    if not settings.enabled:
        return AzureObservabilityResult(False, False, reason="disabled", **base_result)
    if not settings.connection_string:
        logger.error("Azure observability requested without an Application Insights connection string")
        return AzureObservabilityResult(True, False, reason="missing_connection_string", **base_result)

    with _CONFIGURE_LOCK:
        if _CONFIGURED:
            return AzureObservabilityResult(True, True, reason="already_configured", **base_result)
        try:
            if initializer is None:
                from microsoft.opentelemetry import use_microsoft_opentelemetry

                initializer = use_microsoft_opentelemetry

            os.environ["OTEL_SERVICE_NAME"] = settings.service_name
            resource_attributes = os.getenv("OTEL_RESOURCE_ATTRIBUTES", "").strip()
            required_attributes = (
                "service.namespace=peerliv,"
                f"deployment.environment.name={settings.environment}"
            )
            os.environ["OTEL_RESOURCE_ATTRIBUTES"] = (
                f"{resource_attributes},{required_attributes}"
                if resource_attributes
                else required_attributes
            )
            _configure_content_capture(settings.capture_content)
            initializer(
                enable_azure_monitor=True,
                azure_monitor_connection_string=settings.connection_string,
                sampling_ratio=settings.sampling_ratio,
                enable_sensitive_data=settings.capture_content,
                disable_logging=True,
                enable_trace_based_sampling_for_logs=True,
                instrumentation_options={
                    "fastapi": {"enabled": True},
                    "httpx": {"enabled": True},
                    "langchain": {
                        "enabled": True,
                        "agent_id": settings.service_name,
                        "agent_name": settings.service_name,
                    },
                },
            )
            _CONFIGURED = True
            logger.info(
                "Azure observability configured service=%s env=%s sample_rate=%.3f content=%s",
                settings.service_name,
                settings.environment,
                settings.sampling_ratio,
                settings.capture_content,
            )
            return AzureObservabilityResult(True, True, reason="configured", **base_result)
        except Exception as exc:  # pragma: no cover - exercised through injected failures.
            logger.exception("Azure observability initialization failed: %s", type(exc).__name__)
            return AzureObservabilityResult(True, False, reason="initialization_failed", **base_result)


@contextmanager
def peerliv_span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Any]:
    """Create a custom span containing only approved operational attributes."""
    try:
        from opentelemetry import trace
    except ImportError:
        yield None
        return

    tracer = trace.get_tracer("peerliv.observability")
    with tracer.start_as_current_span(name) as span:
        for key, value in safe_span_attributes(attributes).items():
            span.set_attribute(key, value)
        yield span


def flush_azure_observability(
    timeout_millis: int = 10000,
    *,
    provider: Any | None = None,
) -> bool:
    """Flush queued telemetry for short-lived evaluation and CI processes."""
    try:
        if provider is None:
            from opentelemetry import trace

            provider = trace.get_tracer_provider()
        force_flush = getattr(provider, "force_flush", None)
        if not callable(force_flush):
            return False
        result = force_flush(timeout_millis=timeout_millis)
        return result is not False
    except Exception as exc:  # pragma: no cover - provider-specific defensive path.
        logger.warning("Azure observability flush failed: %s", type(exc).__name__)
        return False


def install_fastapi_observability(app: Any, service_name: str) -> None:
    """Add a bounded PeerLiv request span; framework instrumentation supplies HTTP details."""
    environment = os.getenv("APP_ENV", "dev").strip().lower() or "dev"

    @app.middleware("http")
    async def _peerliv_observability_middleware(request: Any, call_next: Callable[..., Any]) -> Any:
        with peerliv_span(
            "peerliv.request",
            {
                "peerliv.agent.name": service_name,
                "peerliv.environment": environment,
                "peerliv.operation": "http.request",
            },
        ) as span:
            try:
                response = await call_next(request)
            except Exception as exc:
                if span is not None:
                    for key, value in safe_span_attributes(
                        {
                            "peerliv.status": "error",
                            "peerliv.error.category": type(exc).__name__,
                        }
                    ).items():
                        span.set_attribute(key, value)
                raise
            if span is not None:
                route = getattr(request.scope.get("route"), "path", "unmatched")
                status = "success" if response.status_code < 500 else "error"
                for key, value in safe_span_attributes(
                    {"peerliv.route": route, "peerliv.status": status}
                ).items():
                    span.set_attribute(key, value)
            return response
