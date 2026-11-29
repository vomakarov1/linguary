"""Local worker pool: concurrency limits and shutdown orchestration.

Concurrency is configurable with a default of one task (PRD § 25): sequential processing
is predictable, avoids LLM provider rate limits, and yields identical results because tasks
are data-independent. Each worker is an independent coroutine claiming its own task from the queue;
their count defines the maximum concurrent workload.

No external task broker is used in the MVP (ADR § 3), so workers wait for available tasks
using short database polling.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from time import monotonic

from linguary.application.diagnostics import is_transient_lock_error
from linguary.application.task_runner import TaskHandler, TaskRunner
from linguary.domain import ProcessingTask

_MAX_CONSECUTIVE_DRAIN_LOCK_ERRORS = 10
_MAX_DRAIN_LOCK_WAIT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class WorkerSettings:
    """Local worker settings."""

    concurrency: int = 1
    idle_delay_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("параллелизм воркера должен быть положительным")
        if self.idle_delay_seconds < 0:
            raise ValueError("пауза опроса очереди не может быть отрицательной")


class _DrainState:
    """Coordination state shared by `_drain_worker` coroutines during one `drain()` call."""

    __slots__ = ("active", "done", "has_wakeup", "loop", "wake", "wakeup_gen")

    def __init__(
        self,
        concurrency: int,
        loop: asyncio.AbstractEventLoop,
        *,
        has_wakeup: bool,
    ) -> None:
        self.wake = asyncio.Event()
        self.active = concurrency
        self.wakeup_gen = 0
        self.done = False
        self.has_wakeup = has_wakeup
        self.loop = loop

    def wake_all(self) -> None:
        self.wakeup_gen += 1
        self.wake.set()

    def notify_threadsafe(self) -> None:
        if self.done or self.loop.is_closed():
            return
        with suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self.wake_all)


class TaskWorkerPool:
    """Worker pool managing a TaskRunner with concurrency limits."""

    def __init__(self, runner: TaskRunner, settings: WorkerSettings | None = None) -> None:
        self._runner = runner
        self._settings = settings or WorkerSettings()
        self._stop = asyncio.Event()
        self._concurrency = self._settings.concurrency
        self._changed = asyncio.Event()
        self._workers: dict[int, asyncio.Task[None]] = {}
        self._worker_wakes: dict[int, asyncio.Event] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._busy_slots: set[int] = set()
        self._capacity_waiters: set[int] = set()

    @property
    def concurrency(self) -> int:
        """Number of tasks the worker executes concurrently."""
        return self._concurrency

    def set_concurrency(self, value: int) -> None:
        """Adjusts target concurrency without cancelling in-flight work."""
        if type(value) is not int or value < 1:
            raise ValueError("параллелизм воркера должен быть положительным целым числом")
        self._concurrency = value
        if self._running and not self._stop.is_set():
            self._changed.set()
            for wake in self._worker_wakes.values():
                wake.set()

    def notify(self) -> None:
        """Thread-safely wakes idle workers when queue work becomes available."""
        loop = self._loop
        if not self._running or loop is None or loop.is_closed():
            return
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(self._wake_workers)

    def _wake_workers(self) -> None:
        if not self._running or self._stop.is_set():
            return
        for slot, wake in self._worker_wakes.items():
            if slot not in self._capacity_waiters:
                wake.set()

    async def drain(self) -> tuple[ProcessingTask, ...]:
        """Executes tasks until queue is empty and all in-flight tasks settle.

        Idle workers wait while any sibling worker is still active so tasks enqueued
        mid-execution (for example, pipelined `analyze_chapter` waves) run concurrently.
        """
        finished: list[ProcessingTask] = []
        queue = getattr(self._runner, "_queue", None)
        subscribe = getattr(queue, "subscribe_wakeup", None)
        unsubscribe = getattr(queue, "unsubscribe_wakeup", None)
        has_wakeup = callable(subscribe)
        state = _DrainState(
            self._concurrency,
            asyncio.get_running_loop(),
            has_wakeup=has_wakeup,
        )
        workers: list[asyncio.Task[None]] = []
        subscribed = False
        try:
            if has_wakeup:
                subscribe(state.notify_threadsafe)
                subscribed = True
            workers = [
                asyncio.create_task(self._drain_worker(finished, state))
                for _ in range(self._concurrency)
            ]
            await asyncio.gather(*workers)
        except BaseException:
            state.done = True
            state.wake_all()
            for worker in workers:
                if not worker.done():
                    worker.cancel()
            if workers:
                await asyncio.gather(*workers, return_exceptions=True)
            raise
        finally:
            state.done = True
            state.wake_all()
            if subscribed and callable(unsubscribe):
                unsubscribe(state.notify_threadsafe)
        return tuple(finished)

    @property
    def stop_requested(self) -> bool:
        """True once shutdown has disallowed new task claims."""
        return self._stop.is_set()

    async def run_forever(self) -> None:
        """Manages worker coroutines until stopped, then awaits their completion."""
        if self._running:
            raise RuntimeError("пул воркеров уже запущен")
        # Shutdown during startup recovery arrives before this loop. Clearing it
        # would ignore the stop and hold the grace window until cancellation.
        if self._stop.is_set():
            return
        self._loop = asyncio.get_running_loop()
        self._running = True
        self._stop.clear()
        queue = getattr(self._runner, "_queue", None)
        subscribe = getattr(queue, "subscribe_wakeup", None)
        unsubscribe = getattr(queue, "unsubscribe_wakeup", None)
        if callable(subscribe):
            subscribe(self.notify)
        try:
            while True:
                self._changed.clear()
                for slot, worker in tuple(self._workers.items()):
                    if worker.done():
                        del self._workers[slot]
                        del self._worker_wakes[slot]
                        worker.result()
                if not self._stop.is_set():
                    for slot in range(self._concurrency):
                        if slot not in self._workers:
                            wake = self._worker_wakes[slot] = asyncio.Event()
                            worker = asyncio.create_task(self._polling_worker(slot, wake))
                            self._workers[slot] = worker
                            worker.add_done_callback(self._worker_finished)
                elif not self._workers:
                    return
                await self._changed.wait()
        finally:
            if callable(unsubscribe):
                unsubscribe(self.notify)
            self._running = False
            self._loop = None
            workers = tuple(self._workers.values())
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            self._workers.clear()
            self._worker_wakes.clear()
            self._busy_slots.clear()
            self._capacity_waiters.clear()

    def _worker_finished(self, worker: asyncio.Task[None]) -> None:
        self._changed.set()

    def request_stop(self) -> None:
        """Disallows new task claims; in-flight tasks finish without cancellation."""
        self._stop.set()
        self._changed.set()
        for wake in self._worker_wakes.values():
            wake.set()

    async def _drain_worker(
        self,
        finished: list[ProcessingTask],
        state: _DrainState,
    ) -> None:
        """Drain worker coroutine: processes tasks and waits while siblings may enqueue more."""
        consecutive_locks = 0
        lock_wait_started: float | None = None
        while True:
            gen_before = state.wakeup_gen
            try:
                task = await self._runner.run_next()
                consecutive_locks = 0
                lock_wait_started = None
            except Exception as error:
                if not is_transient_lock_error(error):
                    raise
                now = monotonic()
                if lock_wait_started is None:
                    lock_wait_started = now
                consecutive_locks += 1
                if (
                    consecutive_locks >= _MAX_CONSECUTIVE_DRAIN_LOCK_ERRORS
                    or (now - lock_wait_started) >= _MAX_DRAIN_LOCK_WAIT_SECONDS
                ):
                    raise
                await asyncio.sleep(min(0.05 * consecutive_locks, 0.5))
                continue
            if task is not None:
                finished.append(task)
                state.wake_all()
                continue
            if state.wakeup_gen != gen_before:
                continue
            state.active -= 1
            if state.active == 0:
                state.done = True
                state.wake_all()
                return
            if state.done:
                return
            state.wake.clear()
            fallback_timeout = (
                max(self._settings.idle_delay_seconds, 0.5)
                if state.has_wakeup
                else min(max(self._settings.idle_delay_seconds, 0.01), 0.1)
            )
            with suppress(TimeoutError):
                await asyncio.wait_for(state.wake.wait(), timeout=fallback_timeout)
            if state.done:
                return
            state.active += 1

    async def _polling_worker(self, slot: int, wake: asyncio.Event) -> None:
        """Slot index is retained until completion of an already claimed task."""
        while not self._stop.is_set() and slot < self._concurrency:
            if len(self._busy_slots) >= self._concurrency:
                wake.clear()
                self._capacity_waiters.add(slot)
                try:
                    await wake.wait()
                finally:
                    self._capacity_waiters.discard(slot)
                continue
            wake.clear()
            self._busy_slots.add(slot)
            transient_busy = False
            try:
                task = await self._runner.run_next()
            except Exception as error:
                if not is_transient_lock_error(error):
                    raise
                task = None
                transient_busy = True
            finally:
                self._busy_slots.remove(slot)
                for waiting_slot in self._capacity_waiters:
                    self._worker_wakes[waiting_slot].set()
            if (task is None or transient_busy) and not self._stop.is_set():
                await self._wait_for_work(wake)

    async def _wait_for_work(self, wake: asyncio.Event) -> None:
        """Queue polling is interrupted by shutdown or pool resize."""
        with suppress(TimeoutError):
            await asyncio.wait_for(wake.wait(), timeout=self._settings.idle_delay_seconds)
        wake.clear()


def to_async_handler(handler: Callable[[ProcessingTask], None]) -> TaskHandler:
    """Adapts a synchronous task handler into an asynchronous one.

    `ImportBook` and `ExportBook` use cases are synchronous and spend non-trivial time
    in EPUB parsing and SQLite transactions. Executed directly in a coroutine, they would block
    the event loop alongside other workers and the Web UI, and are therefore offloaded to a thread.
    """

    async def run(task: ProcessingTask) -> None:
        await asyncio.to_thread(handler, task)

    return run


__all__ = ["TaskWorkerPool", "WorkerSettings", "to_async_handler"]
