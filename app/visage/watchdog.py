"""Hang detector: when a thread that should tick regularly stops ticking,
write where every thread is to the crash log.

A freeze leaves nothing in the logs on its own, and if the app then closes
(or the user ends it) the cause is lost. The UI thread and the processing
thread call ``beat`` every fraction of a second; a background thread checks
them and, once per stall, dumps all stacks with faulthandler.
"""

from __future__ import annotations

import faulthandler
import logging
import threading
import time
from typing import Optional, TextIO

log = logging.getLogger(__name__)

STALL_S = 5.0

_beats: dict[str, float] = {}
_reported: set[str] = set()
_lock = threading.Lock()
_thread: Optional[threading.Thread] = None


def beat(name: str) -> None:
    _beats[name] = time.perf_counter()


def stop(name: str) -> None:
    with _lock:
        _beats.pop(name, None)
        _reported.discard(name)


def start(out: Optional[TextIO]) -> None:
    """Start watching; stacks go to ``out`` (the crash log)."""
    global _thread
    if out is None or _thread is not None:
        return

    def watch():
        last = time.perf_counter()
        while True:
            time.sleep(1.0)
            now = time.perf_counter()
            if now - last > 3.0:
                # The whole process was suspended (sleep, debugger): every
                # thread "stalled" at once. Start counting afresh.
                with _lock:
                    for n in list(_beats):
                        _beats[n] = now
                last = now
                continue
            last = now
            with _lock:
                stalled = [(n, now - t) for n, t in list(_beats.items()) if now - t > STALL_S]
                for n in list(_reported):
                    if n not in dict(stalled):
                        _reported.discard(n)     # it ticks again: report the next stall
                new = [(n, age) for n, age in stalled if n not in _reported]
                _reported.update(n for n, _ in new)
            for n, age in new:
                try:
                    log.warning("The %s thread has not responded for %.0f s; "
                                "where every thread is was written to crash.log", n, age)
                    out.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                              f"{n} thread stalled for {age:.0f} s ===\n")
                    out.flush()
                    faulthandler.dump_traceback(file=out, all_threads=True)
                    out.flush()
                except Exception:
                    pass

    _thread = threading.Thread(target=watch, name="hang-watch", daemon=True)
    _thread.start()
