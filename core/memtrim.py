"""Low-RAM mode (v2.4): give memory back to the operating system instead of keeping it "just in case".

What it really does (all of it is switched off unless Settings -> Memory -> "Reduce heavy RAM use" is ticked):

* while a merge / bake / quantize job writes its file, and again when any job ends, it runs Python's garbage
  collector, empties the GPU cache and asks the OS to take back unused pages (Windows: trim the working set;
  Linux: ``malloc_trim``). Pages of the checkpoint files that are read through memory mapping count as "used RAM"
  in Task Manager even though the OS can reload them at any time; trimming makes the number drop;
* optionally, a loaded image model that has not been used for a chosen time is unloaded (it can be loaded again
  with one click).

It never changes any result: only *when* memory is returned. Trimming is rate-limited so it cannot slow a job down.
"""
from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import time
from typing import Callable, Dict, Optional

import devicecare

logger = logging.getLogger('model_breeder')

MIN_GAP_S = 3.0                      # never trim more often than this
_LOCK = threading.Lock()
_STATE = {'last_trim': 0.0, 'last_activity': time.monotonic(), 'trims': 0, 'freed': 0, 'idle_unloads': 0}


def enabled() -> bool:
    try:
        return bool(devicecare.CARE.prefs.get('low_ram', False))
    except Exception:
        return False


def idle_minutes() -> int:
    try:
        return int(devicecare.CARE.prefs.get('idle_min', 10))
    except Exception:
        return 10


def rss_bytes() -> Optional[int]:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def _os_trim(os_name: Optional[str] = None) -> bool:
    """Ask the OS to take back free pages. Returns True if a call was made."""
    os_name = os_name or os.name
    try:
        if os_name == 'nt':
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = ctypes.c_void_p(k32.GetCurrentProcess())
            try:
                psapi = ctypes.windll.psapi
                psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
                return bool(psapi.EmptyWorkingSet(handle))
            except Exception:
                return bool(k32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1)))
        if sys.platform.startswith('linux'):
            import ctypes
            libc = ctypes.CDLL('libc.so.6')
            libc.malloc_trim(0)
            return True
    except Exception:
        return False
    return False


def trim(force: bool = False) -> Dict:
    """Collect garbage, empty the GPU cache, trim. Rate-limited unless ``force``. -> {'ran', 'before', 'after'}."""
    with _LOCK:
        now = time.monotonic()
        if not force and now - _STATE['last_trim'] < MIN_GAP_S:
            return {'ran': False}
        _STATE['last_trim'] = now
    before = rss_bytes()
    gc.collect()
    tm = sys.modules.get('torch')
    if tm is not None:
        try:
            if tm.cuda.is_available():
                tm.cuda.empty_cache()
        except Exception:
            pass
    _os_trim()
    after = rss_bytes()
    with _LOCK:
        _STATE['trims'] += 1
        if before is not None and after is not None and after < before:
            _STATE['freed'] += before - after
    return {'ran': True, 'before': before, 'after': after}


def maybe_trim() -> None:
    """Called from inside jobs (every flush of the writer). Free when Low-RAM mode is off."""
    if enabled():
        try:
            trim()
        except Exception:
            pass


def touch() -> None:
    with _LOCK:
        _STATE['last_activity'] = time.monotonic()


def on_job_start(_name: str = '') -> None:
    touch()


def on_job_end(_name: str = '') -> None:
    touch()
    if enabled():
        try:
            trim(force=True)
        except Exception:
            pass


def idle_seconds() -> float:
    with _LOCK:
        return time.monotonic() - _STATE['last_activity']


def idle_due() -> bool:
    """True when Low-RAM mode wants the idle model unloaded now."""
    mins = idle_minutes()
    return enabled() and mins > 0 and idle_seconds() >= mins * 60


def stats() -> Dict:
    with _LOCK:
        return dict(_STATE)


_watcher = None


def start_watcher(unload_fn: Callable[[], int], busy_fn: Callable[[], bool], period_s: float = 20.0) -> None:
    """Background thread: when the app has been idle long enough, call ``unload_fn()`` (returns how many models
    it unloaded). Starts once; harmless if called again."""
    global _watcher
    if _watcher is not None:
        return

    def _loop():
        while True:
            time.sleep(period_s)
            try:
                if idle_due() and not busy_fn():
                    n = unload_fn()
                    if n:
                        with _LOCK:
                            _STATE['idle_unloads'] += n
                        logger.info('low-RAM mode: unloaded %d idle model(s)', n)
                        trim(force=True)
                    touch()                  # do not retry every 20 s
            except Exception:
                logger.exception('low-RAM watcher')
    _watcher = threading.Thread(target=_loop, daemon=True, name='mb-lowram')
    _watcher.start()
