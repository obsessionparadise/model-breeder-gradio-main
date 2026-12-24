"""
Model Breeder — start-up log.

The splash screen shows what the app really did before it opened, so every entry here is recorded by the code that does
the work (`with BOOT.step('workspace', 'Preparing the workspace'): ...`) with its measured duration — nothing is scripted.
`snapshot()` adds the background warm-up's own steps, and `BootRoute` serves the result to the page as JSON
(GET /mb-boot/status; installed after the app lock, so a locked app answers nothing).

The log never contains file names or paths, only short fixed labels and timings.
"""
from __future__ import annotations

import contextlib
import json
import threading
import time
from typing import Dict, List, Optional

_LOCK = threading.Lock()


class BootLog:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._steps: List[Dict] = []
        self._t0 = clock()
        self._server_up_at: Optional[float] = None

    # ── recording ───────────────────────────────────────────────────────
    def _find(self, key: str) -> Optional[Dict]:
        for s in self._steps:
            if s['id'] == key:
                return s
        return None

    def begin(self, key: str, label: str) -> None:
        with _LOCK:
            s = self._find(key)
            if s is None:
                self._steps.append({'id': key, 'label': label, 'state': 'run', 'ms': None, '_t': self._clock(), 'note': ''})

    def end(self, key: str, state: str = 'done', note: str = '') -> None:
        with _LOCK:
            s = self._find(key)
            if s is None or s['state'] != 'run':
                return
            s['state'] = state if state in ('done', 'skip', 'fail') else 'done'
            s['ms'] = max(0, int(round((self._clock() - s['_t']) * 1000)))
            s['note'] = str(note)[:80]

    @contextlib.contextmanager
    def step(self, key: str, label: str):
        """Time a block. An exception marks the step failed and is re-raised — logging must never hide an error."""
        self.begin(key, label)
        try:
            yield
        except BaseException:
            self.end(key, 'fail')
            raise
        else:
            self.end(key, 'done')

    def skip(self, key: str, label: str, note: str = '') -> None:
        self.begin(key, label)
        self.end(key, 'skip', note)

    def server_started(self) -> None:
        """Called once, by the first request the server answers — proof the web server is really up."""
        with _LOCK:
            if self._server_up_at is None:
                self._server_up_at = self._clock()

    def reset(self) -> None:
        with _LOCK:
            self._steps = []
            self._t0 = self._clock()
            self._server_up_at = None

    # ── reading ─────────────────────────────────────────────────────────
    def snapshot(self, include_warmup: bool = True) -> Dict:
        with _LOCK:
            steps = [{'id': s['id'], 'label': s['label'], 'state': s['state'], 'ms': s['ms'], 'note': s['note']}
                     for s in self._steps]
            up = self._server_up_at is not None
            total_ms = int(round(((self._server_up_at or self._clock()) - self._t0) * 1000))
        steps.append({'id': 'server', 'label': 'Starting the web server', 'state': 'done' if up else 'run',
                      'ms': None, 'note': ''})
        if include_warmup:
            steps.extend(_warm_steps())
        return {'steps': steps, 'server_up': up, 'startup_ms': total_ms}


_WARM_LABELS = [('system probes', 'Reading CPU, RAM and GPU status'), ('diffusers', 'Loading the image-generation library'),
                ('pipelines', 'Preparing the pipeline classes')]


def _warm_steps() -> List[Dict]:
    """The warm-up thread's real progress, as boot steps."""
    import warmup                       # imported late: `import boot` must stay light so the start-up timings are honest
    st = dict(warmup.STATE)
    state = st.get('state', 'idle')
    done = list(st.get('steps') or [])
    out = []
    if state in ('skipped', 'failed'):
        out.append({'id': 'warm', 'label': 'Generator libraries load on first use', 'state': 'skip', 'ms': None,
                    'note': 'skipped' if state == 'skipped' else 'not preloaded'})
        return out
    if state == 'idle':
        return out
    running_marked = False
    for key, label in _WARM_LABELS:
        if key in done:
            out.append({'id': 'warm-' + key.replace(' ', '-'), 'label': label, 'state': 'done', 'ms': None, 'note': ''})
        elif state in ('pending', 'running') and not running_marked:
            out.append({'id': 'warm-' + key.replace(' ', '-'), 'label': label, 'state': 'run', 'ms': None, 'note': ''})
            running_marked = True
        else:
            out.append({'id': 'warm-' + key.replace(' ', '-'), 'label': label, 'state': 'wait', 'ms': None, 'note': ''})
    return out


BOOT = BootLog()


class BootRoute:
    """ASGI middleware: GET /mb-boot/status -> the boot log as JSON."""

    def __init__(self, app, log: BootLog = None):
        self.app, self.log = app, log or BOOT

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        self.log.server_started()
        root = scope.get('root_path', '') or ''
        path = scope.get('path', '')
        if root and path.startswith(root):
            path = path[len(root):]
        if path != '/mb-boot/status':
            return await self.app(scope, receive, send)
        ok = scope['method'] == 'GET'
        body = json.dumps(self.log.snapshot() if ok else {}).encode('utf-8')
        await send({'type': 'http.response.start', 'status': 200 if ok else 405,
                    'headers': [(b'content-type', b'application/json; charset=utf-8'), (b'cache-control', b'no-store'),
                                (b'x-content-type-options', b'nosniff')]})
        await send({'type': 'http.response.body', 'body': body})
