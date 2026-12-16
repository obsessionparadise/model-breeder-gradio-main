"""
Model Breeder — start-up warm-up.

Why this exists: the first "Load checkpoint" used to stall for several seconds (and ~0.3 GB of RAM) while
diffusers and its pipeline classes were imported. That work is moved to a background thread that runs while
the splash screen is showing and the user is still choosing a file, so by the time they press Load the
libraries are already in memory. It also primes the nvidia-smi / CPU probes that the header polls.

Safe by construction:
  * never raises — a failure only marks the state "failed" (the normal lazy import still happens later);
  * skipped on machines that are short on free RAM (merging needs that memory more than a warm cache);
  * can be disabled with MODEL_BREEDER_WARMUP=0;
  * the state lives here (dependency-light) so the header can show a "Warming up" chip.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional

import guards

MIN_FREE_RAM_BYTES = 6 * 1024 ** 3          # below this, warming diffusers would only steal merge headroom
START_DELAY_S = 1.0                         # let the first page request be served before importing

_LOCK = threading.Lock()
STATE = {'state': 'idle', 'seconds': None, 'reason': '', 'steps': []}   # idle|running|done|skipped|failed


def enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get('MODEL_BREEDER_WARMUP', '1')).strip().lower() not in ('0', 'false', 'no', 'off')


def is_warming() -> bool:
    """True from the moment the thread is scheduled until it finishes (drives the header chip)."""
    return STATE['state'] in ('pending', 'running')


def _set(**kw) -> None:
    with _LOCK:
        STATE.update(kw)


def _steps(import_module: Callable[[str], object]):
    """(label, callable) pairs. `import_module` is injected so tests never import the real libraries."""
    def probe_gpu():
        guards.gpu_status()
        guards.cpu_percent()

    def diffusers_core():
        import_module('diffusers')

    def pipelines():
        d = import_module('diffusers')
        # attribute access is what triggers diffusers' lazy import of each class
        for name in ('StableDiffusionXLPipeline', 'StableDiffusionPipeline',
                     'DPMSolverMultistepScheduler', 'EulerAncestralDiscreteScheduler'):
            getattr(d, name, None)

    return [('system probes', probe_gpu), ('diffusers', diffusers_core), ('pipelines', pipelines)]


def run(available_ram: Optional[Callable[[], Optional[int]]] = None, import_module: Optional[Callable] = None,
        environ=None, log: Optional[Callable[[str], None]] = None) -> str:
    """Synchronous warm-up; returns the final state. Idempotent: a second call after 'done' is a no-op."""
    say = log or (lambda _m: None)
    with _LOCK:
        if STATE['state'] in ('running', 'done'):
            return STATE['state']
        STATE.update(state='running', seconds=None, reason='', steps=[])
    t0 = time.monotonic()
    try:
        if not enabled(environ):
            _set(state='skipped', reason='disabled by MODEL_BREEDER_WARMUP=0')
            return 'skipped'
        free = (available_ram or guards.available_ram_bytes)()
        if free is not None and free < MIN_FREE_RAM_BYTES:
            _set(state='skipped', reason=f'only {free / 1e9:.1f} GB RAM free — keeping it for merging')
            say(f'Warm-up skipped: {STATE["reason"]}')
            return 'skipped'
        if import_module is None:
            import importlib
            import_module = importlib.import_module
        try:
            import_module('diffusers')           # absent diffusers is a normal state (merge-only installs)
        except ImportError:
            _set(state='skipped', reason='diffusers is not installed')
            return 'skipped'
        done = []
        for label, step in _steps(import_module):
            step()
            done.append(label)
            _set(steps=list(done))
        _set(state='done', seconds=round(time.monotonic() - t0, 2))
        say(f'Warm-up finished in {STATE["seconds"]:.1f}s ({", ".join(done)})')
        return 'done'
    except Exception as e:                        # a warm-up must never take the app down
        _set(state='failed', reason=f'{type(e).__name__}: {e}'[:200], seconds=round(time.monotonic() - t0, 2))
        say(f'Warm-up failed (harmless, libraries load on first use): {STATE["reason"]}')
        return 'failed'
    finally:
        if STATE['state'] == 'running':           # defensive: never leave the header stuck on "Warming up"
            _set(state='failed', reason='interrupted')


def start_thread(log: Optional[Callable[[str], None]] = None, delay: float = START_DELAY_S) -> Optional[threading.Thread]:
    """Run `run()` in a daemon thread after `delay` seconds. Returns None when warm-up is disabled."""
    if not enabled():
        _set(state='skipped', reason='disabled by MODEL_BREEDER_WARMUP=0')
        return None
    _set(state='pending', seconds=None, reason='', steps=[])

    def _go():
        if delay > 0:
            time.sleep(delay)
        run(log=log)                              # run() accepts 'pending'; it refuses only 'running' / 'done'

    t = threading.Thread(target=_go, name='mb-warmup', daemon=True)
    t.start()
    return t


def reset() -> None:
    """Test helper."""
    _set(state='idle', seconds=None, reason='', steps=[])
