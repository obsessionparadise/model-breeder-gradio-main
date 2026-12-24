"""
Model Breeder — Device Care (SSD protection).

What actually wears an SSD is the *total amount of data written* to it over its life, not how fast it is written, and
reading does not wear it at all. So Device Care does the honest things that help:

  * MEASURE — the live disk write/read rate of this process (so "218 MB/s" is visible, with its source), and a log of
    the model data this app has written: this session, today, the last 7 days, and since tracking began;
  * ANNOUNCE — before a merge/bake it says how much it is about to write, and warns if that passes a daily budget you set,
    so a trial merge is a decision and not a surprise;
  * PACE (optional) — cap how fast model files are written (Gentle / Protective / Custom MB/s). This does not reduce the
    bytes written; it removes the sustained maximum-speed bursts that heat the drive, throttle other programs and can
    freeze a PC that shares the drive. A paced merge takes longer;
  * WATCH RAM — when free memory runs low, Windows starts writing memory to the page file on the SSD; that is the one
    big source of avoidable writes during a merge, so the header says so.

The log only counts files this app writes through its streaming writers (merges, bakes, quantisation, conversion) and
uploads it has to copy; the live meter covers everything the process writes. Nothing is claimed about drive health.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

FILE_NAME = 'device_care.json'
SLICE_BYTES = 8 * 1024 * 1024
KEEP_DAYS = 90
MAX_FILE_BYTES = 256 * 1024
PACE_PRESETS = {'off': 0, 'gentle': 120, 'protective': 50}          # MB/s
PACE_LABELS = {'off': 'Off', 'gentle': 'Gentle (120 MB/s)', 'protective': 'Protective (50 MB/s)', 'custom': 'Custom'}
PACE_KEYS = list(PACE_LABELS)
IDLE_LABELS = {0: 'Never', 5: 'After 5 minutes', 10: 'After 10 minutes', 30: 'After 30 minutes'}
DEFAULT_PREFS = {'track': True, 'pace': 'off', 'pace_custom_mbps': 80, 'budget_gb': 0.0, 'ram_warn': True,
                 'low_ram': False, 'idle_min': 10}


def idle_minutes(value) -> int:
    """A number of minutes or one of the IDLE_LABELS -> 0, 5, 10 or 30 (anything else -> 10)."""
    v = str(value).strip()
    for k, lab in IDLE_LABELS.items():
        if v == lab or v == str(k):
            return k
    return DEFAULT_PREFS['idle_min']
FLUSH_BYTES = 256 * 1024 * 1024
FLUSH_SECONDS = 30.0


def pace_key(value) -> str:
    v = str(value or '').strip()
    if v.lower() in PACE_LABELS:
        return v.lower()
    for k, lab in PACE_LABELS.items():
        if lab == v:
            return k
    return 'off'


def sanitize_prefs(raw) -> Dict:
    out = dict(DEFAULT_PREFS)
    if not isinstance(raw, dict):
        return out
    for k in ('track', 'ram_warn', 'low_ram'):
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    if 'pace' in raw:
        out['pace'] = pace_key(raw['pace'])
    if 'idle_min' in raw:
        out['idle_min'] = idle_minutes(raw['idle_min'])
    try:
        v = float(raw.get('pace_custom_mbps', out['pace_custom_mbps']))
        if v == v and 5 <= v <= 2000:
            out['pace_custom_mbps'] = int(round(v))
    except (TypeError, ValueError):
        pass
    try:
        b = float(raw.get('budget_gb', out['budget_gb']))
        if b == b and 0 <= b <= 100000:
            out['budget_gb'] = round(b, 3)
    except (TypeError, ValueError):
        pass
    return out


def human(n: Optional[float]) -> str:
    if n is None:
        return '—'
    n = float(n)
    for unit, div in (('TB', 1e12), ('GB', 1e9), ('MB', 1e6)):
        if n >= div:
            return f'{n / div:.1f} {unit}' if n >= 10 * div else f'{n / div:.2f} {unit}'
    return f'{n / 1e3:.0f} KB' if n >= 1e3 else f'{int(n)} B'


def _valid_pref(key, value) -> bool:
    try:
        if key in ('track', 'ram_warn', 'low_ram'):
            return isinstance(value, bool)
        if key == 'idle_min':
            return str(value).strip() in {str(k) for k in IDLE_LABELS} | set(IDLE_LABELS.values())
        if key == 'pace':
            return str(value).strip().lower() in PACE_LABELS or str(value).strip() in PACE_LABELS.values()
        v = float(value)
        if v != v:
            return False
        return 5 <= v <= 2000 if key == 'pace_custom_mbps' else 0 <= v <= 100000
    except (TypeError, ValueError):
        return False


class Pacer:
    """Keeps the average write speed at or under a limit by sleeping *before* a slice is written. Credit never builds up
    beyond one slice, so a long pause (e.g. while a tensor is computed) does not allow a later burst."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self._clock, self._sleep = clock, sleep
        self._t: Optional[float] = None
        self.slept = 0.0

    def wait(self, nbytes: int, limit_fn: Callable[[], float]) -> None:
        limit = limit_fn()
        if limit <= 0 or nbytes <= 0:
            self._t = None
            return
        now = self._clock()
        if self._t is None or self._t < now:
            self._t = now
        due = self._t
        self._t += nbytes / limit
        while True:
            left = due - self._clock()
            if left <= 0 or limit_fn() <= 0:
                break
            step = min(left, 0.25)                 # short sleeps: a changed setting or Stop is noticed quickly
            self._sleep(step)
            self.slept += step


class IOMonitor:
    """Disk read/write rate of this process, from the operating system's own counters."""

    def __init__(self, process_factory=None, clock: Callable[[], float] = time.monotonic, min_interval: float = 0.5):
        self._factory, self._clock, self._min = process_factory, clock, min_interval
        self._lock = threading.Lock()
        self._proc = None
        self._prev = None
        self._last: Dict = {'ok': False, 'w_bps': 0.0, 'r_bps': 0.0, 'w_total': 0, 'r_total': 0}
        self._base = None

    def _process(self):
        if self._proc is None:
            if self._factory is not None:
                self._proc = self._factory()
            else:
                import psutil
                self._proc = psutil.Process()
        return self._proc

    def sample(self) -> Dict:
        with self._lock:
            now = self._clock()
            if self._prev is not None and now - self._prev[0] < self._min:
                return dict(self._last)
            try:
                io = self._process().io_counters()
                w, r = int(io.write_bytes), int(io.read_bytes)
            except Exception:                      # psutil missing, or the OS offers no per-process counters (macOS)
                self._last = {'ok': False, 'w_bps': 0.0, 'r_bps': 0.0, 'w_total': 0, 'r_total': 0}
                return dict(self._last)
            if self._base is None:
                self._base = (w, r)
            if self._prev is not None:
                dt = max(1e-6, now - self._prev[0])
                self._last = {'ok': True, 'w_bps': max(0.0, (w - self._prev[1]) / dt), 'r_bps': max(0.0, (r - self._prev[2]) / dt),
                              'w_total': w - self._base[0], 'r_total': r - self._base[1]}
            else:
                self._last = {'ok': True, 'w_bps': 0.0, 'r_bps': 0.0, 'w_total': 0, 'r_total': 0}
            self._prev = (now, w, r)
            return dict(self._last)


class Ledger:
    """Bytes of model data this app wrote, per local day, kept in a small JSON file."""

    def __init__(self, path: Optional[Path] = None, today_fn: Callable[[], str] = None, clock: Callable[[], float] = time.time):
        self.path = Path(path) if path else None
        self._today = today_fn or (lambda: time.strftime('%Y-%m-%d'))
        self._clock = clock
        self._lock = threading.Lock()
        self.days: Dict[str, int] = {}
        self.total = 0
        self.since = clock()
        self.session = 0
        self._unsaved = 0
        self._last_flush = clock()
        self._load()

    def _load(self) -> None:
        try:
            if self.path and self.path.is_file() and self.path.stat().st_size <= MAX_FILE_BYTES:
                d = json.loads(self.path.read_text(encoding='utf-8'))
                led = d.get('ledger', {}) if isinstance(d, dict) else {}
                days = led.get('days', {})
                if isinstance(days, dict):
                    self.days = {str(k): int(v) for k, v in days.items() if isinstance(v, (int, float)) and v >= 0}
                self.total = max(0, int(led.get('total', sum(self.days.values()))))
                self.since = float(led.get('since', self.since))
        except Exception:
            self.days, self.total = {}, 0

    def add(self, n: int) -> None:
        if n <= 0:
            return
        flush = False
        with self._lock:
            d = self._today()
            self.days[d] = self.days.get(d, 0) + int(n)
            self.total += int(n)
            self.session += int(n)
            self._unsaved += int(n)
            flush = self._unsaved >= FLUSH_BYTES or (self._clock() - self._last_flush) >= FLUSH_SECONDS
        if flush:
            self.flush()

    def today(self) -> int:
        with self._lock:
            return self.days.get(self._today(), 0)

    def last_days(self, n: int = 7) -> List[tuple]:
        """[(date, bytes)] for the last n calendar days, oldest first (zeros included)."""
        import datetime as _dt
        try:
            end = _dt.date.fromisoformat(self._today())
        except ValueError:
            end = _dt.date.today()
        with self._lock:
            return [((end - _dt.timedelta(days=i)).isoformat(), self.days.get((end - _dt.timedelta(days=i)).isoformat(), 0))
                    for i in range(n - 1, -1, -1)]

    def flush(self, prefs: Optional[Dict] = None) -> bool:
        if self.path is None:
            return False
        with self._lock:
            keep = sorted(self.days)[-KEEP_DAYS:]
            self.days = {k: self.days[k] for k in keep}
            payload = {'version': 1, 'ledger': {'since': self.since, 'total': self.total, 'days': dict(self.days)}}
            self._unsaved = 0
            self._last_flush = self._clock()
        try:
            old = {}
            if self.path.is_file() and self.path.stat().st_size <= MAX_FILE_BYTES:
                try:
                    old = json.loads(self.path.read_text(encoding='utf-8'))
                except Exception:
                    old = {}
            payload['prefs'] = prefs if prefs is not None else (old.get('prefs') if isinstance(old, dict) else None) or {}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix='.device_care_', suffix='.tmp')
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=1)
            os.replace(tmp, self.path)
            return True
        except Exception:
            return False


class Care:
    def __init__(self):
        self.prefs = dict(DEFAULT_PREFS)
        self.ledger = Ledger(None)
        self.monitor = IOMonitor()
        self.pacer = Pacer()
        self._plan: Optional[Dict] = None
        self.path: Optional[Path] = None
        self._lock = threading.Lock()

    # ── setup / preferences ───────────────────────────────────────────
    def configure(self, data_dir) -> None:
        self.path = Path(data_dir) / FILE_NAME
        self.ledger = Ledger(self.path)
        try:
            if self.path.is_file() and self.path.stat().st_size <= MAX_FILE_BYTES:
                d = json.loads(self.path.read_text(encoding='utf-8'))
                self.prefs = sanitize_prefs(d.get('prefs') if isinstance(d, dict) else None)
        except Exception:
            self.prefs = dict(DEFAULT_PREFS)

    def set_prefs(self, **kw) -> Dict:
        merged = dict(self.prefs)
        for k, v in kw.items():                    # an invalid value leaves that one setting as it was
            if k in DEFAULT_PREFS and v is not None and _valid_pref(k, v):
                merged[k] = v
        self.prefs = sanitize_prefs(merged)
        self.ledger.flush(self.prefs)
        return dict(self.prefs)

    # ── pacing ────────────────────────────────────────────────────────
    def pace_bps(self) -> float:
        p = self.prefs
        mb = p['pace_custom_mbps'] if p['pace'] == 'custom' else PACE_PRESETS.get(p['pace'], 0)
        return float(mb) * 1e6

    def paced(self) -> bool:
        return self.pace_bps() > 0

    def throttle(self, nbytes: int) -> None:
        self.pacer.wait(nbytes, self.pace_bps)

    def record_write(self, nbytes: int) -> None:
        if self.prefs.get('track', True):
            self.ledger.add(nbytes)

    def finish_job(self) -> None:
        """Called when a streaming writer is closed: make sure the log on disk is current."""
        self.ledger.flush(self.prefs)
        self._plan = None

    # ── announcements ─────────────────────────────────────────────────
    def plan(self, nbytes: float, context: str) -> str:
        today = self.ledger.today()
        budget = self.prefs.get('budget_gb', 0.0) * 1e9
        text = f'Disk write: this run will write about {human(nbytes)} ({context}).'
        if budget and today + nbytes > budget:
            text += (f' That passes your daily budget of {human(budget)} (already written today: {human(today)}).')
        if self.paced():
            text += f' Writing is paced at {self.pace_bps() / 1e6:.0f} MB/s (Device Care), so it will take a little longer.'
        self._plan = {'bytes': float(nbytes), 'context': context, 'text': text, 't': time.time()}
        return text

    PLAN_SHOW_SECONDS = 120.0

    def plan_note(self) -> str:
        """The announcement, while the job runs and for two minutes after (a cancelled job must not leave it up for ever)."""
        p = self._plan
        if not p:
            return ''
        busy = False
        try:
            import guards
            busy = guards.JOB_LOCK.busy
        except Exception:
            pass
        return p['text'] if busy or time.time() - p['t'] <= self.PLAN_SHOW_SECONDS else ''

    def over_budget(self) -> bool:
        b = self.prefs.get('budget_gb', 0.0) * 1e9
        return bool(b) and self.ledger.today() >= b

    # ── live view ─────────────────────────────────────────────────────
    def ram_low(self) -> bool:
        if not self.prefs.get('ram_warn', True):
            return False
        try:
            import psutil
            vm = psutil.virtual_memory()
            return vm.available < max(1.0e9, 0.07 * vm.total)
        except Exception:
            return False

    def live(self) -> Optional[Dict]:
        if not self.prefs.get('track', True):
            return None
        s = self.monitor.sample()
        return s if s.get('ok') else None

    def status(self) -> Dict:
        s = self.monitor.sample()
        return {'prefs': dict(self.prefs), 'io': s, 'session': self.ledger.session, 'today': self.ledger.today(),
                'total': self.ledger.total, 'since': self.ledger.since, 'days': self.ledger.last_days(7),
                'plan': self.plan_note(), 'over_budget': self.over_budget(), 'ram_low': self.ram_low(),
                'pace_mbps': self.pace_bps() / 1e6}


CARE = Care()


def html_card(st: Optional[Dict] = None) -> str:
    """The live part of the Settings card. All numbers; nothing user-typed is inserted."""
    import html as _h
    st = st or CARE.status()
    io = st['io']
    if io.get('ok'):
        live = (f'<div class="mb-care-live"><div><b>{io["w_bps"] / 1e6:.1f}</b><span>MB/s writing</span></div>'
                f'<div><b>{io["r_bps"] / 1e6:.1f}</b><span>MB/s reading</span></div>'
                f'<div><b>{human(io["w_total"])}</b><span>written since start</span></div></div>')
    else:
        live = '<div class="mb-muted">Live disk speed is not available on this system.</div>'
    days = st['days']
    peak = max([b for _d, b in days] + [1])
    bars = ''.join(f'<div class="mb-care-bar" title="{_h.escape(d)}: {_h.escape(human(b))}">'
                   f'<i style="height:{max(3, int(100 * b / peak)) if b else 3}%"></i><span>{_h.escape(d[8:])}</span></div>'
                   for d, b in days)
    since = time.strftime('%Y-%m-%d', time.localtime(st['since']))
    flags = ''
    if st['over_budget']:
        flags += '<div class="mb-notice mb-notice-warn">Your daily write budget has been reached.</div>'
    if st['ram_low']:
        flags += ('<div class="mb-notice mb-notice-warn">Free RAM is low. When memory runs out Windows writes it to the page '
                  'file on your SSD — close other programs or merge smaller files.</div>')
    if st['plan']:
        flags += f'<div class="mb-notice mb-notice-info">{_h.escape(st["plan"])}</div>'
    return (f'<div class="mb-care">{flags}{live}'
            f'<div class="mb-care-totals"><div><b>{human(st["session"])}</b><span>model data written this session</span></div>'
            f'<div><b>{human(st["today"])}</b><span>today</span></div>'
            f'<div><b>{human(st["total"])}</b><span>since {since}</span></div></div>'
            f'<div class="mb-care-bars" aria-label="Model data written per day, last 7 days">{bars}</div></div>')


EXPLAIN_HTML = (
    '<div class="mb-muted"><b>How an SSD wears:</b> by the <i>total amount written</i> over its life, not by how fast. '
    'Reading never wears it. A merge must write its output file, so a few GB per merge is unavoidable; what you can control '
    'is how many trial merges you save, and whether the PC runs out of RAM and swaps to the drive. '
    '<b>Pacing</b> does not cut the bytes — it removes sustained full-speed bursts (heat, lag, other programs stalling). '
    'The meter shows everything this app writes (it includes data still in the OS cache); the log counts the model files it saves.</div>')
