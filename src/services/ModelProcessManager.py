from typing import Callable

import asyncio
import threading
import traceback
from dataclasses import dataclass


_STREAM_END = object()


class ProcessAlreadyRunning(Exception):
    pass


@dataclass
class ProcessRun:
    queue: asyncio.Queue
    stop_event: threading.Event
    task: asyncio.Task | None = None


class ModelProcessManager:
    def __init__(self):

        # This lock only protects access to _current_run.
        # It is NOT held for the whole duration of training.
        self._state_lock = asyncio.Lock()
        self._current_run: ProcessRun | None = None

    async def start(self, task:Callable[[threading.Event],None]) -> ProcessRun:
        """
        Atomically start training or raise TrainingAlreadyRunning.
        """

        async with self._state_lock:
            if self._current_run is not None:
                raise ProcessAlreadyRunning
            run = ProcessRun(
                queue=asyncio.Queue(),
                stop_event=threading.Event(),
            )
            # Important: Mark training as active BEFORE releasing _state_lock.
            self._current_run = run
            # prevent synchronous training from blocking other http requests
            # manage this training job independently from the current HTTP handler
            run.task = asyncio.create_task(
                self._execute_task(run, task),
                name="model-training",
            )
            return run

    async def _execute_task(self, run: ProcessRun, task:Callable[[threading.Event],None]) -> None:
        """
        Owns the complete lifetime of the actual training thread.
        """

        loop = asyncio.get_running_loop()
        def worker() -> None:
            for message in task(run.stop_event):
                loop.call_soon_threadsafe(
                    run.queue.put_nowait,
                    message,
                )
        try:
            # having it as an asouconous taks is already nice, but we also do not want to block our async event loop.
            # (Python's asyncio uses cooperative multitasking. An async function keeps running on the event-loop thread until it reaches an await that actually yields control. So they can still get blocked.)
            await asyncio.to_thread(worker)

        except Exception as exc:
            traceback.print_exc()
            await run.queue.put(
                f"ERROR: {type(exc).__name__}: {exc}"
            )

        finally:
            # Tell the SSE stream that this training run ended.
            await run.queue.put(_STREAM_END)

            # Only NOW is another training allowed.
            # asyncio.to_thread() has actually returned, so the worker
            # is no longer training.
            async with self._state_lock:
                if self._current_run is run:
                    self._current_run = None

    async def stop(self) -> bool:
        """
        Request cooperative cancellation.

        Returns False when nothing is currently running.
        """

        async with self._state_lock:
            run = self._current_run

            if run is None:
                return False

            run.stop_event.set()
            return True

    async def stop_is_scheduled(self):
        async with self._state_lock:
            run = self._current_run
            if run is None:
                return False
            if run.stop_event.is_set():
                return True
            return False


    async def is_running(self) -> bool:
        async with self._state_lock:
            return self._current_run is not None

    async def messages(self):
        async with self._state_lock:
            run = self._current_run

        if run is None:
            return

        while True:
            message = await run.queue.get()
            print(message)

            if message is _STREAM_END:
                break

            yield message

    async def is_aborting(self) -> bool:
        async with self._state_lock:
            if self._current_run is None:
                return False
            return self._current_run.stop_event.is_set()