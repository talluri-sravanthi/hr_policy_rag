"""Observability: Arize Phoenix tracing for every LangChain / LangGraph step and structured request logging."""
import logging
import time
import uuid
from contextlib import contextmanager

from openinference.instrumentation.langchain import LangChainInstrumentor
from phoenix.otel import register

from .config import settings

class _DefaultRequestId(logging.Filter):
    """Log lines written outside a request (startup, auth) get request=- instead of a formatting error."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = "-"
        return True


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s request=%(request_id)s %(name)s %(message)s")
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_DefaultRequestId())
log = logging.getLogger("hr_assistant")
_started = False


def init_tracing() -> None:
    global _started
    if _started:
        return
    provider = register(project_name="hr-policy-assistant", endpoint=settings.phoenix_endpoint)
    LangChainInstrumentor().instrument(tracer_provider=provider)
    _started = True


@contextmanager
def request_scope(user: str):
    request_id = uuid.uuid4().hex[:12]
    extra = {"request_id": request_id}
    start = time.perf_counter()
    log.info("start user=%s", user, extra=extra)
    try:
        yield request_id
    except Exception:
        log.exception("failed", extra=extra)
        raise
    finally:
        log.info("done in %.0f ms", (time.perf_counter() - start) * 1000, extra=extra)


def log_tokens(request_id: str, usage: dict | None) -> None:
    if usage:
        log.info("tokens in=%s out=%s", usage.get("input_tokens"), usage.get("output_tokens"),
                 extra={"request_id": request_id})
