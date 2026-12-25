"""Send answer steps and scores to Langfuse when it is configured. Off by default."""

from contextlib import contextmanager, nullcontext
from functools import cache
import os


class _Off:
    trace_id = None

    def update(self, **fields):
        pass


@cache
def client():
    """Return the Langfuse client, or None when LANGFUSE_PUBLIC_KEY is unset."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return None
    # Without an address the SDK would send questions to Langfuse Cloud.
    if not os.environ.get("LANGFUSE_BASE_URL") or not os.environ.get("LANGFUSE_SECRET_KEY"):
        raise ValueError("Langfuse needs LANGFUSE_BASE_URL and LANGFUSE_SECRET_KEY")
    from langfuse import Langfuse

    return Langfuse()


@contextmanager
def step(name, **fields):
    """Record one step. Never pass document text in the fields."""
    if client() is None:
        yield _Off()
        return
    failure = None
    with client().start_as_current_observation(name=name, **fields) as observation:
        try:
            yield observation
        except Exception as error:
            observation.update(level="ERROR", status_message=type(error).__name__)
            failure = error
    # Raised outside the step, because Langfuse would record the message, which can quote input.
    if failure is not None:
        raise failure


def session(name):
    """Group the traces of one run."""
    if client() is None:
        return nullcontext()
    from langfuse import propagate_attributes

    return propagate_attributes(session_id=name)


def score(trace_id, name, passed):
    client().create_score(trace_id=trace_id, name=name, value=int(passed), data_type="BOOLEAN")
