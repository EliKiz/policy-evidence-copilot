"""Send answer steps and scores to Langfuse when it is configured. Off by default."""

from contextlib import contextmanager, nullcontext
from functools import cache
import logging
import os

logger = logging.getLogger("policy.tracing")


@cache
def client():
    """Return the Langfuse client, or None when LANGFUSE_PUBLIC_KEY is unset."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return None
    # Without an address the SDK would send questions to Langfuse Cloud.
    if not os.environ.get("LANGFUSE_BASE_URL") or not os.environ.get("LANGFUSE_SECRET_KEY"):
        raise ValueError("Langfuse needs LANGFUSE_BASE_URL and LANGFUSE_SECRET_KEY")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider

    # A private provider keeps other instrumentation out of Langfuse and these traces out of other exporters.
    return Langfuse(tracer_provider=TracerProvider())


@contextmanager
def _never_fail():
    """A tracing problem must not cost the user an answer."""
    try:
        yield
    except Exception as error:
        logger.warning("Langfuse tracing failed: %s", type(error).__name__)


class _Step:
    def __init__(self, observation=None):
        self.observation = observation
        self.trace_id = getattr(observation, "trace_id", None)

    def update(self, **fields):
        if self.observation is not None:
            with _never_fail():
                self.observation.update(**fields)


@contextmanager
def step(name, **fields):
    """Record one step. Never pass document text in the fields."""
    if client() is None:
        yield _Step()
        return
    observation = None
    with _never_fail():
        manager = client().start_as_current_observation(name=name, **fields)
        observation = manager.__enter__()
    current = _Step(observation)
    try:
        yield current
    except Exception as error:
        current.update(level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        if observation is not None:
            with _never_fail():
                # Leave out the exception: Langfuse would record its message, which can quote input.
                manager.__exit__(None, None, None)


def session(name):
    """Group the traces of one run."""
    if client() is None:
        return nullcontext()
    from langfuse import propagate_attributes

    return propagate_attributes(session_id=name)


def score(trace_id, name, passed):
    client().create_score(trace_id=trace_id, name=name, value=int(passed), data_type="BOOLEAN")


def rate(trace_id, helpful, reason, timestamp):
    """Store a reader's rating now and raise when Langfuse does not accept it.

    create_score only queues, so the reader would be thanked for a lost rating. Langfuse
    replaces a score when its ID, name and date are the same.
    """
    from langfuse.api import CreateScoreRequest

    result = client().api.scores.create(
        request=[CreateScoreRequest(
            id=f"{trace_id}-reader", trace_id=trace_id, name="helpful to the reader", value=int(helpful),
            data_type="BOOLEAN", comment=reason or "no reason given", timestamp=timestamp)],
        request_options={"max_retries": 0, "timeout_in_seconds": 5})
    if getattr(result, "errors", None):
        raise RuntimeError("Langfuse rejected the rating")
