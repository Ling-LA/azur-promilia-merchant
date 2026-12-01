"""Timestamped step events for the desktop worker's live log."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import json


_output = ContextVar("merchant_step_output", default=None)


@contextmanager
def record_steps(stream):
    token = _output.set(stream)
    try:
        yield
    finally:
        _output.reset(token)


def step(action, detail="", *, state="执行中"):
    stream = _output.get()
    if stream is not None:
        event = {"action": action, "detail": detail, "state": state}
        stamp = datetime.now().strftime("%H:%M:%S")
        print(
            f"[{stamp}] @step " + json.dumps(event, ensure_ascii=False),
            file=stream,
            flush=True,
        )
