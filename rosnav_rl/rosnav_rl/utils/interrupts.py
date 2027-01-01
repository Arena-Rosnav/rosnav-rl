"""Ctrl-C handling of a training and the checkpoint files it must not break."""

import contextlib
import os
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import FrameType

REPEAT_S = 2.0


class InterruptHandler:
    """SIGINT handler that takes signals within REPEAT_S of a press as that press and holds the first press until a running save is done."""

    def __init__(self) -> None:
        self._pressed_at: float | None = None
        self._saves = 0
        self._held = False

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        now = time.monotonic()
        first = self._pressed_at is None
        if self._pressed_at is not None and now - self._pressed_at < REPEAT_S:
            return
        self._pressed_at = now
        if first and self._saves:
            self._held = True
            return
        raise KeyboardInterrupt

    @contextlib.contextmanager
    def holding(self) -> Iterator[None]:
        """Keep the first press back until the block is done."""
        self._saves += 1
        try:
            yield
        finally:
            self._saves -= 1
        if self._held and not self._saves:
            self._held = False
            raise KeyboardInterrupt


@contextlib.contextmanager
def handle_interrupts() -> Iterator[None]:
    """Handle SIGINT with an InterruptHandler, the installed one when there is one. Off the main thread nothing changes."""
    previous = signal.getsignal(signal.SIGINT)
    if isinstance(previous, InterruptHandler) or threading.current_thread() is not threading.main_thread():
        yield
        return
    signal.signal(signal.SIGINT, InterruptHandler())
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@contextlib.contextmanager
def saving(*paths: str | Path) -> Iterator[list[Path]]:
    """Yield a partial file name per path and rename the written ones to their paths once the block is done, or remove them when it fails."""
    targets = [Path(path) for path in paths]
    partial = [path.with_name(f"{path.name}.partial") for path in targets]
    handler = signal.getsignal(signal.SIGINT)
    with handler.holding() if isinstance(handler, InterruptHandler) else contextlib.nullcontext():
        try:
            yield partial
            for source, target in zip(partial, targets, strict=True):
                if source.exists():
                    os.replace(source, target)
        finally:
            for source in partial:
                source.unlink(missing_ok=True)
