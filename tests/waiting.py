"""Wait for a condition instead of the clock (the HX013 fix).

A fixed ``time.sleep(0.2)`` before an assertion is a bet that the code under test finishes within
0.2 s; on a loaded CI runner it loses and the test flakes. Poll the condition with a generous
deadline instead: a fast run returns in milliseconds, a slow one still passes, and a real hang
fails with a message naming what never happened.

    from tests.waiting import wait_until, async_wait_until

    wait_until(lambda: worker.done, what="worker finished")
    row = wait_until(lambda: db.get(key), timeout=10)      # returns the truthy value
    await async_wait_until(lambda: adapter.sent, what="message sent")

Prefer an Event the code under test sets (``threading.Event`` / ``asyncio.Event`` with
``.wait(timeout=...)``) when there is one; poll when the only signal is observable state.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

DEFAULT_TIMEOUT = 10.0  # a deadline, not a delay: only a hang ever waits this long
DEFAULT_INTERVAL = 0.01


def _timed_out(what: str | None, timeout: float) -> AssertionError:
    return AssertionError(f"timed out after {timeout}s waiting for {what or 'the condition'}")


def wait_until(predicate: Callable[[], T], timeout: float = DEFAULT_TIMEOUT,
               interval: float = DEFAULT_INTERVAL, what: str | None = None) -> T:
    """Return ``predicate()``'s first truthy value; raise AssertionError after ``timeout`` s."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise _timed_out(what, timeout)
        time.sleep(interval)


def wait_for_ctime_tick(directory: Path, after_ns: int, timeout: float = DEFAULT_TIMEOUT) -> None:
    """Block until the filesystem timestamp clock on ``directory``'s fs has passed ``after_ns``.

    Kernels without multigrain timestamps stamp inodes from a coarse, tick-granular clock (~4 ms),
    so an in-place rewrite inside the tick of an earlier write keeps ctime too and no stat-based
    signature can see it. Call this before a ``cp -p`` / pinned-mtime replacement test rewrites a
    file whose ``st_ctime_ns`` was ``after_ns``. A ``.ctime-probe`` file is left in ``directory``.
    """
    probe = Path(directory) / ".ctime-probe"

    def _ticked() -> bool:
        probe.touch()
        return probe.stat().st_ctime_ns > after_ns

    wait_until(_ticked, timeout=timeout, what="filesystem ctime clock to advance")


async def async_wait_until(predicate: Callable[[], T | Awaitable[T]], timeout: float = DEFAULT_TIMEOUT,
                           interval: float = DEFAULT_INTERVAL, what: str | None = None) -> T:
    """``wait_until`` for a coroutine: yields to the event loop between polls. ``predicate`` may be
    async (e.g. an RPC asking the code under test for its own view of the condition)."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if inspect.isawaitable(value):
            value = await value
        if value:
            return value
        if time.monotonic() >= deadline:
            raise _timed_out(what, timeout)
        await asyncio.sleep(interval)


def bounded_fake_sleep(calls: list, clock: dict, key: object, *,
                        max_polls: int = 2000, deadline_s: float = 5.0,
                        label: str = "sleep_fn") -> Callable[[float], None]:
    """A ``sleep_fn``/``time.sleep`` stub for a test's own fake clock, bounded against a
    production deadline guard that gets removed out from under it.

    Many tests fake out a polling loop's clock with a non-blocking stub (``clock[key] +=
    seconds``) so the real production deadline ends the loop without the test actually waiting.
    If that production guard is ever deleted, the stub never blocks and the loop spins calling
    it as fast as the CPU allows, growing ``calls`` without bound (F1444: a worker-pause test
    this shape grew at ~7 MB/s; two such runs reached several gigabytes before anyone noticed).
    This wraps the stub with its own poll budget and a real wall-clock deadline so that instead
    raises a named ``AssertionError`` within a fraction of a second.

    ``calls`` is appended once per call (for the caller's own assertions, e.g. ``sum(calls) >=
    N``); ``clock[key]`` is advanced by each call's seconds.

    Uses ``time.perf_counter()`` for its own real-time budget, never ``time.monotonic()`` --
    callers that bound a clock patched onto the global ``time`` module (``monkeypatch.setattr(
    some_module.time, "monotonic", ...)`` patches the same module object this file imports) would
    otherwise have this very deadline check read the fake clock instead of real wall time.
    """
    start = time.perf_counter()

    def _sleep(seconds: float) -> None:
        if time.perf_counter() - start >= deadline_s or len(calls) >= max_polls:
            raise AssertionError(
                f"{label} did not release within {deadline_s}s of real time / {max_polls} polls "
                f"({len(calls)} simulated so far) -- its deadline guard is probably gone and it "
                "is spinning"
            )
        calls.append(seconds)
        clock[key] += seconds

    return _sleep
