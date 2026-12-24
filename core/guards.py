"""
Model Breeder — Resource guards
=================================
Everything in this module exists to make one promise true: this app should
never OOM-crash, silently corrupt output, destroy a good file because a
later run failed, or let two heavy jobs race for the same RAM/VRAM.
See CRITIQUE.md for the audit that produced each guard here.

Deliberately dependency-light: RAM/disk introspection works from psutil, the
stdlib (`/proc/meminfo`), or — on Windows without psutil — `ctypes`, so this
module never becomes the reason a fresh environment fails to start.

Windows notes (these are the failure modes that only show up there):
  * `os.replace()`/`unlink()` on a file that Defender / Search Indexer /
    OneDrive is momentarily scanning raises PermissionError (WinError 5/32).
    `replace_with_retry()` / `unlink_quiet()` retry with back-off.
  * A memory-mapped file (every open safetensors handle) cannot be deleted
    or overwritten on Windows until the mapping is closed.
  * Reserved device names (CON, NUL, COM1 ...) and names ending in "." or
    " " are illegal or silently altered — `safe_filename()` handles them.
"""
from __future__ import annotations

import contextlib
import ctypes
import html
import json
import math
import os
import re
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

try:
    import psutil  # preferred cross-platform RAM source
except ImportError:  # pragma: no cover - psutil is in requirements.txt
    psutil = None
else:
    try:
        psutil.cpu_percent(interval=None)      # prime: the first reading is meaningless
    except Exception:
        pass

import torch


# ---------------------------------------------------------------------------
# Typed exceptions — so UI code can distinguish "expected, show the message"
# from "unexpected, show the full traceback".
# ---------------------------------------------------------------------------
class InsufficientResourceError(RuntimeError):
    """Raised when a preflight check determines an operation would not fit
    in available RAM or disk space (or another heavy job is running).
    Always raised *before* any destructive work starts."""


class GpuOutOfMemoryError(RuntimeError):
    """Raised when a CUDA allocation fails during model load or generation.
    Always raised after the CUDA cache has already been cleared, so the
    session is left in a recoverable state."""


class OperationCancelled(RuntimeError):
    """Raised when a CancelToken is tripped mid-operation. Callers treat
    this as a clean stop, not an error: any partial output file is deleted
    the same way it would be for a real failure."""


# ---------------------------------------------------------------------------
# RAM / VRAM introspection
# ---------------------------------------------------------------------------
class _MemStatusEx(ctypes.Structure):  # Windows fallback when psutil is absent
    _fields_ = [
        ('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
        ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
    ]


def _windows_mem() -> Optional[tuple]:
    if os.name != 'nt':
        return None
    try:
        st = _MemStatusEx()
        st.dwLength = ctypes.sizeof(_MemStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return int(st.ullAvailPhys), int(st.ullTotalPhys)
    except Exception:
        pass
    return None


def _proc_meminfo() -> dict:
    info = {}
    with open('/proc/meminfo', encoding='ascii', errors='ignore') as f:
        for line in f:
            parts = line.split(':')
            if len(parts) != 2:
                continue
            m = re.search(r'(\d+)', parts[1])
            if m:
                info[parts[0].strip()] = int(m.group(1)) * 1024  # kB -> bytes
    return info


def available_ram_bytes() -> Optional[int]:
    """Best-effort available RAM in bytes. Returns None if it genuinely
    cannot be determined (never raises) — callers must treat None as
    'unknown, proceed' rather than 'zero'."""
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available)
        except Exception:
            pass
    try:
        info = _proc_meminfo()
        if 'MemAvailable' in info:
            return info['MemAvailable']
        if 'MemFree' in info and 'Cached' in info:
            return info['MemFree'] + info['Cached']
    except Exception:
        pass
    w = _windows_mem()
    return w[0] if w else None


def total_ram_bytes() -> Optional[int]:
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().total)
        except Exception:
            pass
    try:
        info = _proc_meminfo()
        if 'MemTotal' in info:
            return info['MemTotal']
    except Exception:
        pass
    w = _windows_mem()
    return w[1] if w else None


def require_ram(min_free_mb: float, context: str) -> None:
    """Raise InsufficientResourceError if fewer than min_free_mb are
    available. Silently passes if availability can't be determined at all —
    an unknown environment shouldn't hard-block every operation, only a
    *known* shortfall should."""
    avail = available_ram_bytes()
    if avail is None:
        return
    min_free = min_free_mb * 1024 * 1024
    if avail < min_free:
        raise InsufficientResourceError(
            f'Not enough free RAM for {context}: needs ~{min_free_mb:.0f} MB, '
            f'only {avail / 1e6:.0f} MB available. Close other applications, '
            f'or use a machine with more RAM.')


def estimate_ckpt_ram_mb(path) -> float:
    """Conservative RAM estimate for loading a file as a full in-memory
    dict (torch.load) rather than streaming it. Assumes worst case: file is
    read, then upcast to fp32 (2x for an fp16 source), plus ~15% overhead."""
    size_mb = Path(path).stat().st_size / 1e6
    return size_mb * 2.0 * 1.15


def vram_info() -> Optional[tuple]:
    """(free_bytes, total_bytes) for CUDA device 0, or None."""
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return int(free), int(total)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# safetensors header — bounded, so a non-safetensors file can never make us
# try to allocate gigabytes just because its first 8 bytes look like a
# huge little-endian length.
# ---------------------------------------------------------------------------
MAX_HEADER_BYTES = 256 * 1024 * 1024


def read_safetensors_header(path) -> dict:
    """Return the parsed JSON header of a .safetensors file.
    Raises ValueError (never MemoryError) on anything that isn't one."""
    p = Path(path)
    size = p.stat().st_size
    if size < 8:
        raise ValueError(f'{p.name}: too small to be a safetensors file')
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        if n <= 0 or n > MAX_HEADER_BYTES or n > size - 8:
            raise ValueError(f'{p.name}: not a valid safetensors file (bad header length)')
        raw = f.read(n)
    try:
        hdr = json.loads(raw.decode('utf-8', 'ignore').rstrip('\x00 '))
    except json.JSONDecodeError as e:
        raise ValueError(f'{p.name}: corrupt safetensors header ({e})') from e
    if not isinstance(hdr, dict):
        raise ValueError(f'{p.name}: corrupt safetensors header')
    _validate_header_entries(hdr, p.name, size - 8 - n)
    return hdr


def _validate_header_entries(hdr: dict, name: str, data_bytes: int) -> None:
    """Structural checks, so a damaged file is rejected up front with a clear message instead of failing deep
    inside a long job with a raw library error. Unknown dtypes are left alone (a newer format may be fine; the
    code that needs a byte size rejects what it cannot size)."""
    meta = hdr.get('__metadata__')
    if meta is not None and (not isinstance(meta, dict)
                             or any(not isinstance(k, str) or not isinstance(v, str) for k, v in meta.items())):
        raise ValueError(f'{name}: corrupt safetensors header (metadata must be text)')
    end = 0
    for key, v in hdr.items():
        if key == '__metadata__':
            continue
        shape = v.get('shape') if isinstance(v, dict) else None
        offs = v.get('data_offsets') if isinstance(v, dict) else None
        if (not isinstance(v.get('dtype') if isinstance(v, dict) else None, str)
                or not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape)
                or not isinstance(offs, list) or len(offs) != 2
                or any(type(o) is not int or o < 0 for o in offs) or offs[0] > offs[1]):
            raise ValueError(f'{name}: corrupt safetensors header (bad entry for tensor {key[:60]!r})')
        end = max(end, offs[1])
    if end > data_bytes:
        def _sz(n):
            return f'{n / 1e6:.1f} MB' if n >= 1e6 else f'{n / 1e3:.1f} KB'
        raise ValueError(f'{name}: the file is truncated — its header describes {_sz(end)} of tensor data '
                         f'but only {_sz(max(0, data_bytes))} is present (incomplete download or copy?).')


_ST_BYTES = {'F16': 2, 'BF16': 2, 'F32': 4, 'F64': 8, 'I8': 1, 'U8': 1, 'BOOL': 1,
             'I16': 2, 'U16': 2, 'I32': 4, 'U32': 4, 'I64': 8, 'U64': 8,
             'F8_E4M3': 1, 'F8_E5M2': 1}
_ST_NONFLOAT = {'I64', 'I32', 'I16', 'I8', 'U8', 'U16', 'U32', 'U64', 'BOOL'}


# ---------------------------------------------------------------------------
# Disk
# ---------------------------------------------------------------------------
def check_disk_space(target_dir, required_bytes: float, context: str, margin: float = 1.15, announce: bool = True) -> None:
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(target_dir)).free
    needed = required_bytes * margin
    if free < needed:
        raise InsufficientResourceError(
            f'Not enough free disk space for {context}: needs ~{needed / 1e9:.2f} GB '
            f'(with safety margin), only {free / 1e9:.2f} GB free on {target_dir}.')
    if not announce:
        return
    try:                                           # Device Care: remember what this run is about to write
        import devicecare
        devicecare.CARE.plan(required_bytes, context)
    except Exception:
        pass


def estimate_output_bytes(*input_paths, fp16: bool = True) -> int:
    """Output size of a merge/bake. For safetensors inputs this is computed
    exactly from the headers (union of keys, floats re-encoded at the output
    precision, integers kept as-is). For pickle checkpoints, which have no
    header, it falls back to a size heuristic."""
    paths = [Path(p) for p in input_paths if p and Path(p).exists()]
    if not paths:
        return 0
    float_bytes = 2 if fp16 else 4
    union: dict = {}
    fallback = 0
    for p in paths:
        try:
            hdr = read_safetensors_header(p)
        except Exception:
            fallback = max(fallback, int(p.stat().st_size * (0.55 if fp16 else 1.1)))
            continue
        for k, v in hdr.items():
            if k == '__metadata__' or not isinstance(v, dict) or k in union:
                continue
            dt = v.get('dtype', 'F32')
            numel = math.prod(v.get('shape', []))
            union[k] = numel * (_ST_BYTES.get(dt, 4) if dt in _ST_NONFLOAT else float_bytes)
    return max(sum(union.values()), fallback)


# ---------------------------------------------------------------------------
# Windows-safe file operations
# ---------------------------------------------------------------------------
def replace_with_retry(src, dst, attempts: int = 30, delay: float = 0.5) -> None:
    """os.replace with retries. On Windows an antivirus/indexer scan of a
    freshly written multi-GB file routinely makes the first few attempts
    fail with PermissionError; waiting a moment fixes it."""
    last = None
    for i in range(attempts):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError as e:
            last = e
            time.sleep(delay * min(i + 1, 4))
        except OSError as e:
            # WinError 32 (sharing violation) / 1224 (mapped section) are OSError subclasses
            if getattr(e, 'winerror', None) in (5, 32, 1224):
                last = e
                time.sleep(delay * min(i + 1, 4))
            else:
                raise
    raise PermissionError(
        f'Could not replace {Path(dst).name}: the file is in use by another program '
        f'(antivirus scan, Explorer preview, or another Model Breeder tab). '
        f'Close whatever has it open and try again. ({last})')


def unlink_quiet(path, attempts: int = 10, delay: float = 0.3) -> bool:
    """Best-effort delete with retries; never raises. Returns True if gone."""
    p = Path(path)
    for i in range(attempts):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(delay)
    return not p.exists()


_PARTIAL_SUFFIX = '.partial'


def partial_path(final_path) -> Path:
    """A hidden temp name next to final_path. It is a dotfile AND ends in
    '.partial', so it can never match the *.safetensors / *.ckpt globs the
    listing functions use and never appears as a selectable model."""
    final_path = Path(final_path)
    return final_path.parent / f'.mb_{os.getpid()}_{time.time_ns()}{_PARTIAL_SUFFIX}'


@contextlib.contextmanager
def atomic_output(final_path):
    """Yield a temp path to write to; on success atomically move it over
    final_path, on any failure delete it. A previous good file at final_path
    is therefore never destroyed by a failed or cancelled re-run."""
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_path(final_path)
    try:
        yield tmp
        replace_with_retry(tmp, final_path)
    except BaseException:
        unlink_quiet(tmp)
        raise


def purge_stale_partials(*dirs, max_age_s: float = 1800.0) -> int:
    """Delete leftover '.partial' files (from a hard-killed process) that
    haven't been modified for max_age_s. Without this, a crash mid-merge
    leaves a multi-GB orphan on disk forever."""
    removed = 0
    now = time.time()
    for d in dirs:
        try:
            for f in Path(d).glob('.*' + _PARTIAL_SUFFIX):
                try:
                    if f.is_file() and now - f.stat().st_mtime > max_age_s:
                        if unlink_quiet(f, attempts=2):
                            removed += 1
                except OSError:
                    pass
        except OSError:
            pass
    return removed


# ---------------------------------------------------------------------------
# Input sanitization
# ---------------------------------------------------------------------------
_WIN_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                 *(f'LPT{i}' for i in range(1, 10))}
_MAX_STEM = 120


def safe_filename(name: str, default: str = 'output.safetensors') -> str:
    """Reduce arbitrary text to a single, legal filename on Windows, macOS and
    Linux: no path components (either slash style), no control/reserved
    characters, no reserved device names, no trailing dot/space, bounded
    length. Unicode letters/digits are kept (so non-English names survive)."""
    name = (name or '').strip()
    if not name:
        return default
    name = re.split(r'[\\/]', name)[-1]
    name = re.sub(r'[^\w.\-() ]', '_', name)
    name = name.lstrip('. ').rstrip('. ')
    if not name:
        return default
    stem, dot, ext = name.rpartition('.')
    if not dot:                      # no extension at all
        stem, ext = name, ''
    elif not stem:                   # something like ".safetensors"
        stem, ext, dot = name.lstrip('.'), '', ''
    stem = stem.rstrip('. ') or 'output'
    if stem.upper() in _WIN_RESERVED:
        stem = '_' + stem
    stem = stem[:_MAX_STEM].rstrip('. ') or 'output'
    return f'{stem}.{ext}' if ext else stem


def unique_path(dest_dir, name: str) -> Path:
    """dest_dir/name, or 'stem (1).ext', 'stem (2).ext' ... if it exists."""
    dest_dir = Path(dest_dir)
    cand = dest_dir / name
    if not cand.exists():
        return cand
    p = Path(name)
    for i in range(1, 10000):
        cand = dest_dir / f'{p.stem} ({i}){p.suffix}'
        if not cand.exists():
            return cand
    raise FileExistsError(f'Too many files named like {name} in {dest_dir}')


def safe_child(base_dir, name: str) -> Path:
    """base_dir / name, refusing anything that would escape base_dir.
    Uses lexical normalisation (not .resolve()), so a model file that is a
    symlink/junction to another drive — common on Windows — is still accepted."""
    base = os.path.abspath(str(base_dir))
    cand = os.path.abspath(os.path.join(base, name))
    if os.path.dirname(cand) != base:
        raise ValueError(f'Refusing path outside {Path(base).name}/: {name!r}')
    return Path(cand)


def require_finite(values, what: str) -> None:
    """Raise ValueError if any value is NaN/inf (or not a number at all).

    A non-finite multiplier does not fail loudly downstream: ``tensor * nan`` is all-NaN, and the
    NaN sanitiser that protects every output file then rewrites it as zeros — which silently erases
    the base layer it touched while still passing the post-flight scan. Refuse up front instead.
    `values` may be one number or an iterable of numbers (None / empty is fine = nothing to check)."""
    if values is None:
        return
    seq = [values] if isinstance(values, (int, float)) else list(values)
    for v in seq:
        try:
            ok = math.isfinite(float(v))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f'{what} must be finite numbers (found {v!r}) — NaN/inf would corrupt the output.')


def sanity_check_block_weights(vals, log_cb=None, lo=-3.0, hi=3.0):
    require_finite(vals, 'Block weights')
    if not vals:
        return
    out_of_range = [v for v in vals if v < lo or v > hi]
    if out_of_range and log_cb:
        log_cb(f'⚠ {len(out_of_range)} block weight(s) are outside the typical '
               f'[{lo}, {hi}] range ({out_of_range[:5]}{"..." if len(out_of_range) > 5 else ""}) '
               f'— this is allowed but double-check it wasn\'t a typo.')


def atomic_copy_into(src_path, dest_dir, delete_source: bool = False,
                     overwrite: bool = False) -> Path:
    """Copy (or move) src_path into dest_dir under a hidden temp name, then
    atomically rename — so a concurrent reader of dest_dir never observes a
    partially-written file.

    delete_source=True is for files Gradio already copied into its own temp
    cache: moving them avoids holding a second multi-GB copy on disk. It
    tries a same-volume rename first and falls back to copy+delete.
    overwrite=False (default) never clobbers an existing model: a clash gets
    a ' (1)' suffix instead.
    """
    src_path = Path(src_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_name = safe_filename(src_path.name, default='upload.bin')
    final_path = (dest_dir / final_name) if overwrite else unique_path(dest_dir, final_name)
    tmp_path = partial_path(final_path)
    try:
        moved = False
        if delete_source:
            try:
                os.replace(str(src_path), str(tmp_path))   # same-volume: instant
                moved = True
            except OSError:
                moved = False                                 # cross-volume: copy below
        if not moved:
            check_disk_space(dest_dir, src_path.stat().st_size, f'uploading {final_name}', announce=False)
            shutil.copyfile(str(src_path), str(tmp_path))
            try:
                import devicecare
                devicecare.CARE.record_write(src_path.stat().st_size)
            except Exception:
                pass
            if delete_source:
                unlink_quiet(src_path, attempts=2)
        replace_with_retry(tmp_path, final_path)
    except BaseException:
        unlink_quiet(tmp_path)
        raise
    return final_path


# ---------------------------------------------------------------------------
# Single-flight job lock (+ cancellation registry)
# ---------------------------------------------------------------------------
class CancelToken:
    """A cooperative cancellation flag. Long-running loops call .check()
    at safe boundaries (between tensors, between denoising steps); it
    raises OperationCancelled if .cancel() was called from the UI thread."""

    def __init__(self):
        self._event = threading.Event()

    def cancel(self):
        self._event.set()

    def check(self):
        if self._event.is_set():
            raise OperationCancelled('Cancelled by user.')

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


class JobLock:
    """A non-blocking, single-flight lock shared by every heavy operation
    (merge / bake / vae-bake / blend / checkpoint-load / generate). Only one
    such job may run at a time, process-wide — the single biggest OOM
    prevention measure: two multi-GB operations at once is the most reliable
    way to exhaust RAM/VRAM even when each fits individually.

    The lock also remembers the running job's CancelToken, so a job whose
    browser tab was closed or reloaded (and whose per-tab cancel button is
    therefore gone) can still be cancelled via cancel_current().

    Cancellation is cooperative: a job stuck inside something that cannot be interrupted (a hung
    network download) never sees it. force_release() is the escape hatch — it frees the lock so the
    app is usable again; the stuck worker thread is abandoned (Python cannot kill a thread) and its
    eventual late release is ignored via an epoch counter."""

    def __init__(self):
        self._run = threading.Lock()
        self._state = threading.Lock()
        self._holder: Optional[str] = None
        self._token: Optional[CancelToken] = None
        self._started: Optional[float] = None
        self._cancel_at: Optional[float] = None
        self._epoch = 0

    @contextlib.contextmanager
    def acquire(self, job_name: str, cancel_token: Optional[CancelToken] = None):
        if not self._run.acquire(blocking=False):
            raise InsufficientResourceError(
                f'Another job ("{self.holder or "unknown"}") is already running. Wait for it to '
                f'finish (or press Stop) before starting "{job_name}" — running two '
                f'heavy jobs at once is the most common cause of out-of-memory crashes.')
        with self._state:
            self._epoch += 1
            mine = self._epoch
            self._holder, self._token = job_name, cancel_token
            self._started, self._cancel_at = time.monotonic(), None
        for hook in tuple(JOB_START_HOOKS):          # e.g. the resource mode's CPU thread count (runs in the worker thread)
            try:
                hook(job_name)
            except Exception:
                pass
        try:
            yield
        finally:
            with self._state:
                released = self._epoch == mine
                if released:                       # not force-released in the meantime
                    self._holder = self._token = self._started = self._cancel_at = None
                    self._run.release()
            if released:
                for hook in tuple(JOB_END_HOOKS):    # e.g. Low-RAM mode giving memory back (never blocks or fails the job)
                    try:
                        hook(job_name)
                    except Exception:
                        pass

    @property
    def holder(self) -> Optional[str]:
        with self._state:
            return self._holder

    @property
    def busy(self) -> bool:
        return self._run.locked()

    @property
    def elapsed(self) -> Optional[float]:
        """Seconds the current job has been running, or None."""
        with self._state:
            return None if self._started is None else time.monotonic() - self._started

    def cancel_current(self) -> bool:
        """Trip the running job's CancelToken. True if there was one."""
        with self._state:
            tok = self._token
            if tok is not None and self._cancel_at is None:
                self._cancel_at = time.monotonic()
        if tok is not None:
            tok.cancel()
            return True
        return False

    def cancel_pending_seconds(self) -> Optional[float]:
        """Seconds since Stop was first requested for the current job (None if it wasn't)."""
        with self._state:
            return None if self._cancel_at is None else time.monotonic() - self._cancel_at

    def force_release(self) -> bool:
        """Free the lock even though its job has not finished. Use only after cancel_current() was ignored."""
        with self._state:
            if not self._run.locked():
                return False
            self._epoch += 1                       # the abandoned worker's late release becomes a no-op
            self._holder = self._token = self._started = self._cancel_at = None
            self._run.release()
            return True


# One process-wide lock, imported by both engine.py and app.py.
JOB_LOCK = JobLock()
JOB_START_HOOKS: list = []      # callables(job_name) run in the worker thread right after a job takes the lock
JOB_END_HOOKS: list = []        # callables(job_name) run right after a job released the lock


# ---------------------------------------------------------------------------
# GPU OOM handling
# ---------------------------------------------------------------------------
def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and 'out of memory' in str(exc).lower()


@contextlib.contextmanager
def gpu_oom_guard(context: str):
    """Wrap any CUDA-touching call. On OOM: empty the cache, collect
    garbage, and raise a friendly GpuOutOfMemoryError so the session stays
    usable for a retry at lower settings instead of being left corrupted."""
    try:
        yield
    except Exception as e:
        if _is_cuda_oom(e):
            release_gpu_memory()
            raise GpuOutOfMemoryError(
                f'Ran out of GPU memory during {context}. The GPU cache has been '
                f'cleared so you can retry — try a lower resolution, fewer images '
                f'per batch, or fewer steps. If this keeps happening, the model '
                f'may simply be too large for this GPU.') from e
        raise


SMI_CACHE_SECONDS = 1.0
_SMI = {'t': -100.0, 'val': None}


def _nvidia_smi_status():
    """{'name','free','total','util'} from nvidia-smi, cached for 1 s (so several open browser tabs share
    one probe), never opening a console window. `util` is the GPU busy % or None."""
    now = time.monotonic()
    if now - _SMI['t'] < SMI_CACHE_SECONDS:
        return _SMI['val']
    _SMI['t'], _SMI['val'] = now, None
    exe = shutil.which('nvidia-smi')
    for cand in (r'C:\Windows\System32\nvidia-smi.exe', r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'):
        if not exe and os.path.exists(cand):
            exe = cand
    if exe:
        try:
            kw = {'creationflags': 0x08000000} if os.name == 'nt' else {}     # CREATE_NO_WINDOW
            r = subprocess.run([exe, '--query-gpu=name,memory.free,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=3, **kw)
            if r.returncode == 0 and r.stdout.strip():
                parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
                name, free, total = parts[:3]
                try:
                    util = max(0, min(100, int(float(parts[3])))) if len(parts) > 3 else None
                except ValueError:                       # "[N/A]" on some drivers
                    util = None
                _SMI['val'] = {'name': name, 'free': int(float(free)) * 1024 ** 2,
                               'total': int(float(total)) * 1024 ** 2, 'util': util}
        except Exception:
            pass
    return _SMI['val']


def cpu_percent():
    """System-wide CPU busy % since the previous call (non-blocking), or None without psutil."""
    if psutil is None:
        return None
    try:
        return float(psutil.cpu_percent(interval=None))
    except Exception:
        return None


def gpu_status():
    """GPU name / free / total VRAM for the UI header — WITHOUT creating a CUDA context.
    torch.cuda.mem_get_info() / get_device_name() initialise CUDA in this process (a few hundred MB of
    VRAM and host RAM, taken even if you only ever merge), so they are used only once CUDA is already
    initialised (a model was loaded); before that nvidia-smi answers. Returns None if there is no GPU."""
    try:
        if torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            st = _nvidia_smi_status()                    # only for the busy %, cached; may be None
            return {'name': torch.cuda.get_device_name(0), 'free': int(free), 'total': int(total),
                    'util': (st or {}).get('util')}
    except Exception:
        pass
    st = _nvidia_smi_status()
    if st:
        return st
    try:
        if torch.cuda.is_available():
            return {'name': 'CUDA GPU', 'free': None, 'total': None}
    except Exception:
        pass
    return None


def release_gpu_memory():
    import gc as _gc
    _gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Generation-request clamping
# ---------------------------------------------------------------------------
GEN_LIMITS = {
    'width': (64, 2048), 'height': (64, 2048),
    'steps': (1, 150), 'cfg': (0.0, 30.0),
    'n_images': (1, 8), 'clip_skip': (1, 12),
}


def clamp_generation_request(width, height, steps, cfg, n_images, clip_skip, log_cb=None):
    def _clamp(name, value, lo, hi):
        try:
            v = float(value)
            if not math.isfinite(v):
                raise ValueError
        except (TypeError, ValueError):
            v = lo
        clamped = max(lo, min(hi, v))
        if clamped != v and log_cb:
            log_cb(f'⚠ {name}={value} out of allowed range [{lo}, {hi}] — clamped to {clamped}')
        return clamped

    L = GEN_LIMITS
    return (
        int(_clamp('width', width, *L['width'])),
        int(_clamp('height', height, *L['height'])),
        int(_clamp('steps', steps, *L['steps'])),
        _clamp('cfg', cfg, *L['cfg']),
        int(_clamp('n_images', n_images, *L['n_images'])),
        int(_clamp('clip_skip', clip_skip, *L['clip_skip'])),
    )


# ---------------------------------------------------------------------------
# Approximate latent -> RGB preview
# Small linear projection matrices from latent channels straight to RGB,
# skipping a real VAE decode (the same cheap "approx VAE" trick used across
# the open-source SD ecosystem). A blurry colour sketch, not a faithful
# preview — the accepted trade for being nearly free every few steps.
# ---------------------------------------------------------------------------
_LATENT_RGB_FACTORS = {
    4: [  # SD1.5 / SDXL (4-channel UNet latents)
        [0.3512, 0.2297, 0.3227],
        [0.3250, 0.4974, 0.2350],
        [-0.2829, 0.1762, 0.2721],
        [-0.2120, -0.2616, -0.7177],
    ],
    16: [  # Flux / Z-Image / Krea2(Qwen-Image) / Anima — 16-channel latents
        [-0.0346, 0.0244, 0.0681], [0.0034, 0.0210, 0.0687],
        [0.0275, -0.0668, -0.0433], [-0.0174, 0.0160, 0.0617],
        [0.0859, 0.0721, 0.0329], [0.0004, 0.0383, 0.0115],
        [0.0405, 0.0861, 0.0915], [-0.0236, -0.0185, -0.0259],
        [-0.0245, 0.0250, 0.1180], [0.1008, 0.0755, -0.0421],
        [-0.0515, 0.0201, 0.0011], [0.0428, -0.0012, -0.0161],
        [0.0187, 0.0091, 0.1200], [0.0148, 0.0364, -0.0231],
        [-0.0417, 0.0141, -0.0272], [-0.0407, 0.0067, -0.0349],
    ],
}
_FACTOR_TENSORS: dict = {}


def approx_latents_to_preview(latents):
    """latents: a torch tensor [B, C, H, W] (or [C, H, W]). Returns a PIL
    Image for the first item in the batch, or None if the channel/shape
    isn't one this app has a projection for (never raises — a missing
    preview must never break generation itself)."""
    try:
        from PIL import Image
        t = latents
        if t.dim() == 3:
            t = t.unsqueeze(0)
        if t.dim() != 4:           # e.g. 5-D video-style latents: no preview
            return None
        c = t.shape[1]
        if c not in _LATENT_RGB_FACTORS:
            return None
        if c not in _FACTOR_TENSORS:
            _FACTOR_TENSORS[c] = torch.tensor(_LATENT_RGB_FACTORS[c], dtype=torch.float32).T  # [3, C]
        x = t[0].detach().to('cpu', torch.float32)  # [C, H, W]
        rgb = torch.einsum('chw,rc->rhw', x, _FACTOR_TENSORS[c])
        rgb = (rgb / 2 + 0.5).clamp(0, 1)
        arr = (rgb.permute(1, 2, 0).numpy() * 255).astype('uint8')
        img = Image.fromarray(arr)
        # The projection is latent-sized (e.g. 64x64 for a 512px image): enlarge it so the preview is legible.
        return img.resize((img.width * 4, img.height * 4), Image.BICUBIC)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Hugging Face cache / download preflight
# ---------------------------------------------------------------------------
def resolve_hf_cache_dir() -> Path:
    """Where huggingface_hub will actually download model files, using the
    library's own resolved value when available and otherwise the same
    environment-variable precedence it uses (HF_HUB_CACHE, then the legacy
    HUGGINGFACE_HUB_CACHE, then HF_HOME/hub, then ~/.cache/huggingface/hub)."""
    try:
        from huggingface_hub import constants as _c
        v = getattr(_c, 'HF_HUB_CACHE', None)
        if v:
            return Path(v)
    except Exception:
        pass
    for var in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        if os.environ.get(var):
            return Path(os.environ[var])
    if os.environ.get('HF_HOME'):
        return Path(os.environ['HF_HOME']) / 'hub'
    return Path.home() / '.cache' / 'huggingface' / 'hub'


_NON_WEIGHT_DUPES = ('.bin', '.pt', '.pth', '.ckpt', '.msgpack', '.h5', '.onnx', '.gguf', '.onnx_data')


def check_hf_repo_disk_space(repo_id_or_path: str, log_cb=None, exclude_prefixes=()) -> None:
    """Best-effort preflight for the newer architectures (Z-Image/Krea2/
    Anima), which download a multi-GB diffusers repo on first use. The RAM
    check elsewhere doesn't cover this — a HF download lands in the HF cache
    directory, frequently a *different disk* than the workspace.

    Deliberately never blocks on failing to *determine* the size (gated
    repos, offline, library changes) — only blocks when the size IS known
    and clearly won't fit. Because a repo listing can include several
    alternative weight formats of which only one is downloaded, the hard
    block is at 60% of the listed total (a log warning appears below 100%)."""
    if not repo_id_or_path or Path(repo_id_or_path).exists():
        return  # empty, or a local folder — nothing to download
    try:
        from huggingface_hub import HfApi
        try:
            info = HfApi().model_info(repo_id_or_path, files_metadata=True, timeout=10)
        except TypeError:
            info = HfApi().model_info(repo_id_or_path, files_metadata=True)
        sibs = list(info.siblings or [])
        has_st = any(str(getattr(s, 'rfilename', '')).endswith('.safetensors') for s in sibs)
        total = 0
        for s in sibs:
            fn = str(getattr(s, 'rfilename', ''))
            if has_st and fn.endswith(_NON_WEIGHT_DUPES):
                continue
            if exclude_prefixes and fn.startswith(tuple(exclude_prefixes)):
                continue                       # e.g. 'transformer/': supplied from the user's own file, never downloaded
            total += (getattr(s, 'size', 0) or 0)
        if total <= 0:
            if log_cb:
                log_cb(f'  (could not determine download size for {repo_id_or_path} — skipping disk preflight)')
            return
        cache_dir = resolve_hf_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(str(cache_dir)).free
        if log_cb:
            log_cb(f'  Estimated download size: up to {total / 1e9:.1f} GB -> {cache_dir} '
                   f'({free / 1e9:.1f} GB free)')
        if free < total * 0.6:
            raise InsufficientResourceError(
                f'Not enough free disk space for downloading {repo_id_or_path}: it is about '
                f'{total / 1e9:.1f} GB but only {free / 1e9:.1f} GB is free on {cache_dir}. '
                f'Free some space, or set the HF_HOME environment variable (in webui-user.bat) '
                f'to a bigger drive.')
        if free < total * 1.05 and log_cb:
            log_cb('  ⚠ free space is close to the listed repo size — the download may still fit '
                   '(only one weight format is fetched), but keep an eye on it.')
    except InsufficientResourceError:
        raise
    except Exception as e:
        if log_cb:
            log_cb(f'  (could not preflight-check download size for {repo_id_or_path}: {e} — proceeding anyway)')


# ---------------------------------------------------------------------------
# Windows long-path risk
# ---------------------------------------------------------------------------
def _long_paths_enabled() -> bool:
    """True if Windows is configured for paths > 259 chars (HKLM ...\\FileSystem\\LongPathsEnabled = 1)."""
    try:
        import winreg  # type: ignore
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\FileSystem') as k:
            return int(winreg.QueryValueEx(k, 'LongPathsEnabled')[0]) == 1
    except Exception:
        return False


def windows_long_path_risk(cache_dir, repo_id: Optional[str] = None, os_name: Optional[str] = None,
                           long_paths_enabled: Optional[bool] = None):
    """Hugging Face stores files as  <cache>\\models--Org--Name\\snapshots\\<40 hex>\\<subfolder>\\<file>.
    With a long cache path that exceeds Windows' 259-character limit and the download then fails with an
    unhelpful FileNotFoundError. Returns (message, fix) when that is likely, else None."""
    if (os_name or os.name) != 'nt':
        return None
    if long_paths_enabled is None:
        long_paths_enabled = _long_paths_enabled()
    if long_paths_enabled:
        return None
    repo = (repo_id or 'Organisation/Typical-Model-Name-Turbo').replace('/', '--')
    worst = (len(str(cache_dir)) + 1 + len('models--') + len(repo) + 1 + len('snapshots') + 1 + 40 + 1
             + len('text_encoder') + 1 + len('diffusion_pytorch_model-00001-of-00003.safetensors'))
    if worst < 240:                  # Windows' limit is 259; warn a little early (file names vary)
        return None
    return (f'The Hugging Face cache path is long ({len(str(cache_dir))} chars; files can reach ~{worst}) and Windows '
            f'long-path support is off, so downloads may fail.',
            r'Set HF_HOME to a short folder such as C:\hf in webui-user.bat, or enable long paths '
            r'(Group Policy / registry LongPathsEnabled=1).')


# ---------------------------------------------------------------------------
# System status snapshot (surfaced in the UI so the guards are visible)
# ---------------------------------------------------------------------------
def system_status_markdown(workspace_dir) -> str:
    ram_avail, ram_total = available_ram_bytes(), total_ram_bytes()
    ram_line = (f'{ram_avail / 1e9:.1f} / {ram_total / 1e9:.1f} GB free'
                if ram_avail is not None and ram_total is not None else 'unknown')
    try:
        du = shutil.disk_usage(str(workspace_dir))
        disk_line = f'{du.free / 1e9:.1f} / {du.total / 1e9:.1f} GB free'
    except Exception:
        disk_line = 'unknown'
    vi = vram_info()
    if vi:
        try:
            gpu_line = (f'{html.escape(torch.cuda.get_device_name(0))} — '
                        f'{vi[0] / 1e9:.1f} / {vi[1] / 1e9:.1f} GB free VRAM')
        except Exception:
            gpu_line = 'CUDA available (details unknown)'
    elif torch.cuda.is_available():
        gpu_line = 'CUDA available (details unknown)'
    else:
        gpu_line = 'no CUDA GPU detected — running on CPU'
    holder = JOB_LOCK.holder
    if JOB_LOCK.busy:
        label = f'a job is currently running{": " + html.escape(holder) if holder else ""}'
        busy_line = ('<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
                     'background:var(--m3-error-container);color:var(--m3-on-error-container);'
                     f'font-weight:600;font-size:12.5px;">● {label}</span>')
    else:
        busy_line = ('<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
                     'background:var(--m3-success-container);color:var(--m3-on-success-container);'
                     'font-weight:600;font-size:12.5px;">● idle</span>')
    return (f'**RAM:** {ram_line}  ·  **Disk:** {disk_line}  ·  **GPU:** {gpu_line}\n\n'
            f'**Status:** {busy_line}')
