"""
Model Breeder — resource modes (Eco · Balanced · Turbo · Extreme).

A mode is a small set of *real* knobs, not a label:

  * CPU threads PyTorch may use for tensor maths (merges, CPU generation) — applied process-wide and again at the start
    of every job (a worker thread reads its own thread count);
  * process priority on Windows (low / normal / high) and, there, I/O priority (low for Eco) — so Eco keeps the PC
    responsive and out of the way of other programs. On Linux/macOS a lowered priority cannot be raised again without
    admin rights, so priority is left alone there and the report says so;
  * how often written data is flushed to the disk (the durable-write cadence, in MB);
  * how often the header's live status refreshes;
  * Eco also switches the interface animations off; Extreme turns on cuDNN auto-tuning for generation.

Each mode has its own accent colour (the interface follows it unless the user turned that off in Settings).
This module is dependency-light and never imports torch itself: it only touches torch if the app already loaded it.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Dict, List, Optional, Tuple

ORDER = ['eco', 'balanced', 'turbo', 'extreme']
DEFAULT = 'balanced'

MODES: Dict[str, Dict] = {
    'eco': {
        'label': 'Eco', 'accent': '#059669', 'tag': 'Quiet and light',
        'blurb': 'Uses a quarter of the CPU cores, runs at low priority and refreshes slowly. Best when you work in other apps '
                 'while it merges, or on a laptop on battery.',
        'cpu': 'quarter', 'priority': 'low', 'io': 'low', 'sync_mb': 64, 'poll_s': 3.0, 'animations': False, 'cudnn_benchmark': False,
    },
    'balanced': {
        'label': 'Balanced', 'accent': '#4F46E5', 'tag': 'The default',
        'blurb': 'One thread per physical CPU core at normal priority (PyTorch\'s own default). Good speed while the PC stays comfortable to use.',
        'cpu': 'physical', 'priority': 'normal', 'io': 'normal', 'sync_mb': 200, 'poll_s': 1.0, 'animations': True, 'cudnn_benchmark': False,
    },
    'turbo': {
        'label': 'Turbo', 'accent': '#D97706', 'tag': 'Fast',
        'blurb': 'Every CPU core at normal priority and larger disk-write batches. Faster merges; other programs may feel slower.',
        'cpu': 'all', 'priority': 'normal', 'io': 'normal', 'sync_mb': 400, 'poll_s': 1.0, 'animations': True, 'cudnn_benchmark': False,
    },
    'extreme': {
        'label': 'Extreme', 'accent': '#E11D48', 'tag': 'Everything it has',
        'blurb': 'Every core, raised priority on Windows, the largest write batches and cuDNN auto-tuning. Fastest, but the PC '
                 'can lag and fans will spin up. Save your other work first.',
        'cpu': 'all', 'priority': 'high', 'io': 'normal', 'sync_mb': 800, 'poll_s': 1.0, 'animations': True, 'cudnn_benchmark': True,
    },
}
LABELS = [MODES[k]['label'] for k in ORDER]
_LABEL_TO_KEY = {MODES[k]['label']: k for k in ORDER}
ACCENTS = {k: MODES[k]['accent'] for k in ORDER}

_LOCK = threading.Lock()
_STATE = {'mode': DEFAULT, 'report': {}}


def key_for(value) -> str:
    """Accepts a key ('eco'), a label ('Eco'), or anything else (-> the default)."""
    v = str(value or '').strip()
    if v.lower() in MODES:
        return v.lower()
    return _LABEL_TO_KEY.get(v, DEFAULT)


def label_for(key) -> str:
    return MODES[key_for(key)]['label']


def current() -> str:
    with _LOCK:
        return _STATE['mode']


def cpu_count() -> int:
    return max(1, os.cpu_count() or 1)


def physical_cores() -> int:
    """Physical CPU cores (never more than the logical count). Balanced uses this, which is what PyTorch does by default."""
    n = cpu_count()
    try:
        import psutil
        p = psutil.cpu_count(logical=False)
        if p:
            return max(1, min(int(p), n))
    except Exception:
        pass
    return n


def threads(mode: Optional[str] = None, for_generation: bool = False) -> int:
    """CPU threads for the mode. CPU image generation keeps one core free for the interface unless the mode uses
    every core on purpose (Extreme)."""
    m = MODES[key_for(mode or current())]
    n = cpu_count()
    p = physical_cores()
    t = {'quarter': max(1, int(round(p * 0.25))), 'physical': p, 'all': n}[m['cpu']]
    if for_generation and n > 1 and key_for(mode or current()) != 'extreme':
        t = min(t, n - 1)
    return max(1, min(t, n))


def sync_bytes(mode: Optional[str] = None) -> int:
    return int(MODES[key_for(mode or current())]['sync_mb']) * 1024 * 1024


def poll_seconds(mode: Optional[str] = None) -> float:
    return float(MODES[key_for(mode or current())]['poll_s'])


def animations_enabled(mode: Optional[str] = None) -> bool:
    return bool(MODES[key_for(mode or current())]['animations'])


def describe(mode: Optional[str] = None) -> List[Tuple[str, str]]:
    """Human-readable list of what the mode changes (shown in Settings)."""
    k = key_for(mode or current())
    m = MODES[k]
    n = cpu_count()
    prio = {'low': 'Low (Windows)', 'normal': 'Normal', 'high': 'Raised (Windows)'}[m['priority']]
    return [('CPU threads', f'{threads(k)} of {n}'),
            ('Process priority', prio),
            ('Disk flush every', f'{m["sync_mb"]} MB'),
            ('Header refresh', f'{m["poll_s"]:g} s'),
            ('Animations', 'On' if m['animations'] else 'Off'),
            ('cuDNN auto-tune', 'On' if m['cudnn_benchmark'] else 'Off')]


def _set_priority(level: str, io_level: str, proc, psutil_mod, os_name: str) -> str:
    if os_name != 'nt' or psutil_mod is None or proc is None:
        return 'unchanged (changing priority is only done on Windows)'
    try:
        cls = {'low': psutil_mod.BELOW_NORMAL_PRIORITY_CLASS, 'normal': psutil_mod.NORMAL_PRIORITY_CLASS,
               'high': psutil_mod.ABOVE_NORMAL_PRIORITY_CLASS}[level]
        proc.nice(cls)
    except Exception as e:                       # never let a priority change break the app
        return f'unchanged ({type(e).__name__})'
    try:
        io = {'low': psutil_mod.IOPRIO_LOW, 'normal': psutil_mod.IOPRIO_NORMAL}[io_level]
        proc.ionice(io)
    except Exception:
        pass
    return level


def apply(mode: Optional[str] = None, psutil_mod=None, torch_mod=None, os_name: Optional[str] = None,
          set_threads: bool = True) -> Dict:
    """Apply a mode to this process; returns a report of what was done. Never raises."""
    k = key_for(mode or current())
    m = MODES[k]
    report: Dict = {'mode': k, 'threads': threads(k), 'priority': '', 'cudnn_benchmark': m['cudnn_benchmark']}
    with _LOCK:
        _STATE['mode'] = k
    if psutil_mod is None:
        try:
            import psutil as psutil_mod
        except ImportError:
            psutil_mod = None
    proc = None
    if psutil_mod is not None:
        try:
            proc = psutil_mod.Process()
        except Exception:
            proc = None
    report['priority'] = _set_priority(m['priority'], m['io'], proc, psutil_mod, os_name or os.name)
    tm = torch_mod if torch_mod is not None else sys.modules.get('torch')
    if tm is not None and set_threads:
        try:
            tm.set_num_threads(report['threads'])
        except Exception as e:
            report['threads_error'] = type(e).__name__
        try:
            tm.backends.cudnn.benchmark = bool(m['cudnn_benchmark'])
        except Exception:
            pass
    with _LOCK:
        _STATE['report'] = report
    return report


def on_job_start(_job_name: str = '') -> None:
    """Runs in the worker thread when a job takes the job lock: the thread count must be set where the maths runs."""
    tm = sys.modules.get('torch')
    if tm is not None:
        try:
            tm.set_num_threads(threads())
        except Exception:
            pass


def report() -> Dict:
    with _LOCK:
        return dict(_STATE['report'])


def info_html(mode: Optional[str] = None) -> str:
    """The Settings card body for the selected mode (static text built from the table above — no user input)."""
    import html as _h
    k = key_for(mode or current())
    m = MODES[k]
    rows = ''.join(f'<tr><td>{_h.escape(a)}</td><td>{_h.escape(b)}</td></tr>' for a, b in describe(k))
    rep = report()
    note = ''
    if rep.get('mode') == k and str(rep.get('priority', '')).startswith('unchanged'):
        note = f'<div class="mb-muted">Process priority: {_h.escape(str(rep["priority"]))}.</div>'
    return (f'<div class="mb-res-info" data-mode="{k}"><div class="mb-res-head"><span class="mb-res-dot"></span>'
            f'<b>{_h.escape(m["label"])}</b> — {_h.escape(m["tag"])}</div>'
            f'<div class="mb-muted">{_h.escape(m["blurb"])}</div><table class="mb-res-table">{rows}</table>{note}</div>')
